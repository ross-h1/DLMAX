"""Discount and prior helpers for the matrix-normal (Quintana/West) DLM.

The first piece of that model to land in DLMAX. Three pure functions, no state
and no IO:

:func:`congruence`
    Per-state discount **vector** -> the West & Harrison congruence **matrix**,
    ``D[i, j] = sqrt(d_i d_j)``.
:func:`component_discount_matrix`
    The same for a model described as blocks: one rate per block, expanded to
    one rate per state, then made congruent.
:func:`seasonal_prior`
    The zero-sum prior covariance for a seasonal-dummy block, from its diagonal.

Why the congruence matrix exists
--------------------------------
The matrix-normal filter discounts elementwise, ``R = P / D`` with
``P = G C G'``. The univariate engine discounts by congruence,
``R = D_v P D_v`` with ``D_v = diag(1/sqrt(delta))``. Those are the same
operation precisely when ``D[i, j] = sqrt(d_i d_j)`` — which is what this
returns, and why it is neither ``outer(d, d)`` nor ``diag(d)``. Both of those
agree on the diagonal and differ off it, so the two halves of the library would
compute different things while each looked correct.

Taking the **vector** as canonical is what lets DLMAX's ``Component`` API drive
this model: components emit per-state discount vectors, and the congruence is
formed here rather than being a second thing components must know how to emit.
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax import random, vmap
from jax.lax import scan

from DLMAX.wishart import wishart_step, wishart_step_expected, wishart_scan
from DLMAX.dlm_core import MVForecastBundle, AR_STATIONARITY_EPS


_MISSING_MODES = ("raise", "conditional_mean", "forecast")


def congruence(disc_rates):
    """Per-state discount rates ``(p,)`` -> congruence matrix ``(p, p)``.

    Parameters
    ----------
    disc_rates : array, shape ``(p,)``
        One discount in ``(0, 1]`` per state.

    Returns
    -------
    array, shape ``(p, p)``
        ``D[i, j] = sqrt(d_i d_j)``, symmetric, with ``d`` on the diagonal.
        Always float64: the filter runs in x64, and a float32 discount matrix
        would silently halve the precision of every covariance built from it.
    """
    d = jnp.asarray(disc_rates, dtype=jnp.float64)
    # sqrt of the product, NOT the product of the square roots. The two are
    # mathematically identical and differ by an ulp; this form is the one the
    # implementation being ported uses, and delta_M feeds the covariance path,
    # so the oracle gate for that move is exact rather than to-tolerance. The
    # only argument for the other form is underflow in the product, which
    # cannot arise for discounts in (0, 1].
    return jnp.sqrt(d[:, None] * d[None, :])


def _rates_from_shapes(shapes, delta):
    """``[(n, n), ...]`` + one rate per block -> the per-state rate vector.

    Only the row count of each shape is read: a block contributes that many
    states, all sharing its rate.
    """
    if len(shapes) != len(delta):
        raise ValueError(
            f"{len(shapes)} shapes against {len(delta)} rates: one rate per "
            "block is required. Silently zipping to the shorter of the two "
            "would drop states or rates without saying so.")
    return jnp.concatenate(
        [jnp.full(int(s[0]), float(r), dtype=jnp.float64)
         for s, r in zip(shapes, delta)])


def component_discount_matrix(shapes, delta):
    """Block description -> congruence matrix.

    Parameters
    ----------
    shapes : list of (rows, cols)
        One entry per component. A ``(4, 4)`` block means four states that
        share that component's rate.
    delta : list of float
        One discount per component, in the same order.

    Returns
    -------
    array, shape ``(p, p)`` where ``p`` is the total row count.

    Examples
    --------
    A level plus a 4-state seasonal dummy, at 0.99 and 0.995, gives a 5x5
    matrix whose diagonal is ``[0.99, 0.995, 0.995, 0.995, 0.995]`` and whose
    level/seasonal cross term is ``sqrt(0.99 * 0.995) = 0.9924968...``.
    """
    return congruence(_rates_from_shapes(shapes, delta))


def seasonal_prior(c0):
    """Zero-sum prior covariance for a seasonal-dummy block, given its diagonal.

    With ``period`` dummy states summing to a level, ``1'theta`` is not
    identified, so the prior is made to carry no mass in that direction. From
    ``C = diag(c0)``, with ``l = 1``, ``U = l'Cl`` and ``A = Cl/U``, the result
    is ``C - outer(A, A) U``. West & Harrison sec 8.6.

    Parameters
    ----------
    c0 : array, shape ``(period,)``
        The intended diagonal.

    Returns
    -------
    array, shape ``(period, period)``
        Symmetric, positive-semi-definite, and **singular** — ``C @ 1`` is
        exactly zero and the rank is ``period - 1``.

    Notes
    -----
    The singularity is the point of the function, not a defect to regularise.
    It is the case :func:`DLMAX.smoother._B_and_H`'s pseudo-inverse exists for;
    adding a ridge to make it invertible would remove the very path that code
    is written to handle, and would do so without any test noticing.
    """
    c = jnp.asarray(c0, dtype=jnp.float64)
    # For diagonal C, Cl is just c and U = l'Cl is sum(c), so the projection
    # reduces to diag(c) - outer(c, c)/sum(c). Written via A and U to stay
    # recognisable as the W&H expression.
    U = jnp.sum(c)
    A = c / U
    return jnp.diag(c) - jnp.outer(A, A) * U


class CovariancePath:
    """The scale-free filtered and smoothed covariance path of a QW model.

    Shared by every series and by every period with the same ``F``, ``G``,
    ``C0`` and discount. Every attribute is **data-independent**:

    ``C`` ``(T, p, p)``, ``R`` ``(T, p, p)``, ``Q`` ``(T, 1, 1)``,
    ``A`` ``(T, p, 1)``, ``B`` ``(T-1, p, p)``, ``H`` ``(T, p, p)``,
    ``sqrtH`` ``(T, p, p)``, ``S`` ``(T, p, p)``.

    A plain container rather than a dataclass or a pytree: it is built once,
    outside any traced region, and held. The filter's own per-step carry is
    what crosses ``jit`` boundaries.
    """

    def __init__(self, C, R, Q, A, B, H, sqrtH, S, delta_M, psd_clip):
        self.C, self.R, self.Q, self.A = C, R, Q, A
        self.B, self.H, self.sqrtH, self.S = B, H, sqrtH, S
        self.delta_M = delta_M
        self.psd_clip = psd_clip

    @property
    def T(self):
        return self.C.shape[0]


def design_path(F, T, p, X=None):
    """The per-step design ``F_t``, ``(T, p)`` -- the one definition of it.

    ``F_t = [F_structural ; x_t]`` where ``x_t`` is row ``t`` of ``X`` and
    ``F_structural`` is the leading ``p - k`` entries of ``F``. This is
    ``uv_dlm``'s convention: a ``regressors`` argument fills the LAST
    ``n_regressors`` slots of the design and leaves the structural part alone,
    and ``_build_covariance_path`` drives ``uv_dlm`` with exactly that.

    It exists because the design must reach BOTH the covariance path (through
    ``Q_t`` and ``A_t``) and the mean recursion (through ``f_t`` and the
    innovation). Building it twice invites the two to drift apart, and a filter
    whose gain assumes one design while its innovation uses another is
    internally inconsistent -- it drives the tail states with an error that
    does not belong to them, and returns finite, plausible, wrong numbers.
    ``X = None`` broadcasts the constant ``F`` over the ``T`` axis.
    """
    Fv = jnp.asarray(F).reshape(-1)
    if X is None:
        return jnp.broadcast_to(Fv, (T, p))
    X = jnp.asarray(X, dtype=jnp.float64)
    if X.ndim != 2 or X.shape[0] != T:
        raise ValueError(f"X must be (T, k) with T={T}; got {X.shape}")
    k = int(X.shape[1])
    if k >= p:
        raise ValueError(
            f"the regressor tail cannot be the whole state: X is {k} wide "
            f"and the state is {p}")
    return jnp.concatenate([jnp.broadcast_to(Fv[:p - k], (T, p - k)), X],
                           axis=1)


def var_design(Y, n_lags):
    """``(Y, n_lags) -> (Y_trim, X)``: a VAR's targets and its lag design.

    For ``Y`` of shape ``(T, q)`` and ``L = n_lags``::

        Y_trim = Y[L:]                                 (T - L, q)
        X[i]   = [Y[i+L-1] , Y[i+L-2] , ... , Y[i]]    (T - L, L * q)

    LAG-MAJOR and MOST-RECENT-FIRST, each lag contributing its ``q`` values in
    series order. That is exactly the block :meth:`mv_dlm.forecast_sample`
    rebuilds from its own draws with ``lags.reshape(-1)``, and the two must
    agree. A series-major ``X`` is just as good a regression, so the filter
    accepts it without complaint; only the forecast then disagrees with the
    fit, by a finite, plausible amount. With ``n_lags = 1`` the two layouts
    coincide, which is how the mismatch stays hidden until it is not.

    The first ``L`` rows have no complete lag window and are DROPPED, not
    zero-padded: a padded pre-sample is data the model never saw, fed to it as
    if it had.
    """
    Y = jnp.asarray(Y, dtype=jnp.float64)
    if Y.ndim != 2:
        raise ValueError(
            f"Y must be (T, q); got shape {Y.shape}. A single series is "
            "(T, 1): a length-T vector is not T series.")
    T = Y.shape[0]
    if int(n_lags) != n_lags or not 1 <= n_lags < T:
        raise ValueError(
            f"n_lags must be an integer in 1..{T - 1} for T={T}; got {n_lags}")
    L = int(n_lags)
    # Block j is lag j + 1: rows shifted down by j + 1, aligned on the target.
    X = jnp.concatenate([Y[L - 1 - j:T - 1 - j] for j in range(L)], axis=1)
    return Y[L:], X


class _SharedCovEngine:
    """The scale-free covariance recursion, as ONE step of ``uv_dlm``'s kernel.

    The single definition of how the shared covariance advances. Both faces of
    :class:`mv_dlm` reach it: :func:`_build_covariance_path` scans it over a
    known design, and :meth:`mv_dlm.fwd_filter` steps it once per observation
    when no cached path covers the step. Two faces, one recursion, so they
    cannot drift apart.

    It is ``dlm_uv_fwd_qr_step`` itself, the library's QR-root, Joseph-form
    update, fed exactly what ``uv_dlm.fwd_filter`` would feed it for a
    one-series model with a static discount, zero data, ``V0 = nu0 = 1`` and
    ``variance_power = 1``. Only the Python loop around it is gone. That loop
    ran the vmapped kernel EAGERLY, op by op, at about 6 ms a step; scanned, or
    jitted for one step, it costs microseconds.

    The data really is irrelevant: ``C* = Z'Z / s`` is independent of ``y``
    because the variance law is the identity. That is why the observation fed
    in is zero. A NaN instead makes the kernel take its missing-observation
    branch, ``C_t = R_t``, which is the exact update for a step on which no
    series is observed.
    """

    def __init__(self, F, G, C0, delta_M, k=0):
        from DLMAX.dlm_core import uv_dlm, vdlm_uv_fwd_qr_step
        from DLMAX.ffs import devices

        G = jnp.asarray(G)
        p = G.shape[0]
        Fv = jnp.asarray(F).reshape(-1)
        disc = jnp.diag(delta_M)    # per-state rate; the congruence is off-diag
        if k == 0:
            reg_kw = {"n_regressors": 0}
        else:
            reg_kw = dict(
                n_regressors=k,
                regression_G=jnp.eye(k),  # the tail's own transition
                # Three arguments that must be given together, none of which
                # names its cause when omitted: without regressors_0 an internal
                # concat comes out the wrong length, and mult_comps otherwise
                # defaults to the STRUCTURAL width rather than p.
                regressors_0=jnp.zeros(k),
                mult_comps=jnp.zeros(p),
            )
        model = uv_dlm(
            series_ids=[0], F=Fv[:p - k],
            G=G if k == 0 else G[:p - k, :p - k],
            m0=jnp.zeros((1, p)), C0=jnp.asarray(C0)[jnp.newaxis],
            V0=jnp.ones(1), nu0=jnp.ones(1),
            # adapt=None makes the discount static, which leaves
            # disc_rates_norm inert and disc_rates_damped as the applied rate.
            # This is the one place that slot is used for something other than
            # a damped trend's phi**2, and it is safe only because the adaptive
            # envelope is switched off.
            disc_rates_norm=jnp.ones(p),
            disc_rates_damped=disc,
            variance_disc=1.0, variance_power=1.0,
            device=devices.host_device, adapt=None, **reg_kw,
        )

        # Exactly the arguments uv_dlm.fwd_filter assembles, built once.
        n = model.n_series + model.n_pad
        disc_mtx = model._disc_mtx()
        vd = jnp.broadcast_to(
            jnp.atleast_1d(model.variance_disc).reshape(-1)[:1], (n, 1))
        vp = jnp.broadcast_to(
            jnp.atleast_1d(model.variance_power).reshape(-1)[:1], (n, 1))
        mc = jnp.broadcast_to(
            jnp.atleast_2d(model.mult_comps), (n, model.mult_comps.shape[-1]))
        Gb = (jnp.ones((n, 1, 1)) * model.G[jnp.newaxis] if k == 0
              else model._broadcast_G(None))

        def step(state, Ft, y):
            # Ft (p,) is this step's design; y is 0.0 (observed) or NaN (no
            # series observed at this step). Padding rows are never read.
            data_t = {"F": jnp.broadcast_to(Ft, (n, p)), "G": Gb,
                      "y": jnp.full((n, 1), y, dtype=jnp.float64)}
            state, _ = vdlm_uv_fwd_qr_step(disc_mtx, vd, vp, mc, state, data_t)
            return state

        self.n, self.p = n, p
        self._step = step
        self._jstep = jax.jit(step)
        # The kernel promotes s and nu from (n,) to (n, 1) on its first step;
        # start them there so the scan carry has a fixed shape. Values are
        # untouched.
        st = model.dlm_state
        self.state0 = {"m": st["m"], "Z": st["Z"],
                       "s": jnp.reshape(st["s"], (n, 1)),
                       "nu": jnp.reshape(st["nu"], (n, 1))}

    @staticmethod
    def C_of(state):
        """Scale-free ``C* = Z'Z / s`` for the one real series, ``(p, p)``."""
        Z = state["Z"][0]
        return (Z.T @ Z) / state["s"][0, 0]

    def state_from(self, C):
        """A kernel state whose scale-free covariance is ``C``.

        For resuming the recursion from a cached path's last ``C``. Exact,
        because ``C*`` does not depend on ``s`` or ``nu`` when the variance law
        is the identity: any root with ``Z'Z = C`` at ``s = 1`` continues it.
        The symmetric root, not a Cholesky, because seasonal priors make ``C``
        singular by construction.
        """
        from DLMAX.smoother import _sym_sqrt
        root, _clip = _sym_sqrt(jnp.asarray(C)[jnp.newaxis])
        Z = root[0].T                                   # Z'Z = root root' = C
        n, p = self.n, self.p
        return {"m": jnp.zeros((n, p)),
                "Z": jnp.broadcast_to(Z, (n, p, p)),
                "s": jnp.ones((n, 1)), "nu": jnp.ones((n, 1))}

    def advance(self, state, Ft, observed=True):
        """One step, jitted. ``observed=False`` takes ``C_t = R_t``."""
        return self._jstep(state, jnp.asarray(Ft, dtype=jnp.float64),
                           0.0 if observed else jnp.nan)

    def scan(self, Fts):
        """The covariance path over a ``(T, p)`` design, in one compiled scan.

        Returns ``Z`` ``(T, 1, p, p)`` and ``s`` ``(T, 1, 1)`` for the real
        series, the same trajectory ``uv_dlm.fwd_filter(trajectory=True)``
        records.
        """
        def body(state, Ft):
            state = self._step(state, Ft, 0.0)
            return state, (state["Z"][:1], state["s"][:1])

        _, (Z, s) = jax.jit(lambda st, F: scan(body, st, F))(
            self.state0, jnp.asarray(Fts, dtype=jnp.float64))
        return Z, s


def _build_covariance_path(T, F, G, C0, delta_M, X=None):
    """Run the QR filter ONCE, on a single dummy series, and read the path off.

    The Kronecker structure ``W_t (x) Sigma`` makes ``C``, ``R``, ``Q`` and
    ``A`` common to every series and independent of the data, so one run gives
    the path for all of them. At BayesFR's shape that is one 13x13 recursion
    instead of 304 copies.

    The data really is irrelevant, so zeros are filtered: driving it with
    anything else would invite the reader to wonder whether the choice mattered.
    Note the signature takes no observations at all — that is the property, made
    structural.

    Not a re-derivation of the recursion. The scale-free covariance recursion IS
    ``dlm_uv_fwd_qr_step``, set up through a one-series :class:`uv_dlm` with a
    static discount, so this inherits the library's QR roots and Joseph-form
    posterior rather than growing a second implementation free to drift. See
    :class:`_SharedCovEngine`, which :meth:`mv_dlm.fwd_filter` also steps.

    The kernel is SCANNED, not called from a Python loop. The loop ran it
    eagerly, op by op, at about 6 ms a step (17 s at ``T = 3000``); the scan
    compiles the same operations once. Compiling them is not bitwise-neutral:
    the path moves at the level of one ulp (about ``1e-15`` relative) against
    the eager loop.

    Parameters
    ----------
    X : array ``(T, k)``, optional
        A time-varying design, **common to every series**. The effective design
        at step ``t`` is ``[F_structural ; X[t]]``, where ``F_structural`` is
        the leading ``p - k`` entries of ``F``.

        Common is not a convenience: it is what keeps the ``(x) Sigma``
        collapse valid. A VAR satisfies it automatically -- every equation has
        the same right-hand side, which is the Zellner SUR condition -- but a
        per-series design would break the collapse and put you back to ``q``
        separate recursions.

        What survives with a time-varying design: the path is still shared
        across series, and still independent of ``Y``. What does not: reuse
        across rolling ORIGINS. The path becomes a function of the regressor
        window rather than a constant of the model, so a caller holding one
        must key it on that window.
    """
    from DLMAX.smoother import rts_smooth, _sym_sqrt

    G = jnp.asarray(G)
    p = G.shape[0]
    disc = jnp.diag(delta_M)        # per-state rate; the congruence is off-diag
    Fv = jnp.asarray(F).reshape(-1)

    if X is None:
        k = 0
    else:
        X = jnp.asarray(X, dtype=jnp.float64)
        if X.ndim != 2:
            raise ValueError(f"X must be (T, k); got shape {X.shape}.")
        if X.shape[0] != T:
            raise ValueError(
                f"X has {X.shape[0]} rows against T={T}. The design must cover "
                "exactly the steps being filtered; a shorter or longer one "
                "mis-indexes silently.")
        k = int(X.shape[1])
        if k >= p:
            raise ValueError(
                f"X is {k} wide against a {p}-state model: the design tail "
                "cannot be the whole state, there must be a structural part.")

    # uv_dlm's own kernel, scanned over the design. The design is
    # design_path's, which is uv_dlm's convention: the structural part, then
    # x_t in the last k slots -- exactly what its `regressors` argument fills.
    engine = _SharedCovEngine(Fv, G, C0, delta_M, k=k)
    Z, s_path = engine.scan(design_path(Fv, T, p, X))   # (T,1,p,p), (T,1,1)

    # C* = Z'Z / s. With var_power == 1 the stored s is the un-normalised scale,
    # so this is exact; a variance law would make C depend on the fitted mean
    # and the whole collapse would fail.
    s = s_path.reshape(T, 1, 1, 1)
    C = ((Z.swapaxes(-1, -2) @ Z) / s)[:, 0]            # (T, p, p), scale-free

    # The state means are never read here (the data is zero, so they stay at
    # zero); rts_smooth needs the array only for its smoothed-mean output.
    sm = rts_smooth({"m": jnp.zeros((T, 1, p)), "Z": Z, "s": s_path}, G, disc)

    # rts_smooth returns H for t = 0..T-2 (the step t -> t+1). The terminal
    # entry is C_T, because Theta_T is drawn from the filtered posterior.
    H_full = jnp.concatenate([sm["H"][:, 0], C[-1][jnp.newaxis]], 0)

    # The library's root, not a second convention. _sym_sqrt uses eigh and
    # CLIPS a negative eigenvalue, reporting how much as psd_clip; the code this
    # was ported from used svd, which takes the root of the SINGULAR values and
    # so REFLECTS an indefinite H instead, silently.
    #
    # The two agree wherever H is positive semi-definite, which on everything
    # measured so far it is -- minimum eigenvalue +2.7e-17 over 1728 matrices
    # across both model sizes, i.e. zero negative eigenvalues. So this is a
    # change of root CHOICE (eigh ascending against svd descending), not of
    # arithmetic: sqrtH's entries move, H does not.
    #
    # It still changes every backward draw. Any M with M M' = H is a valid root
    # and they are distributionally equivalent, but for a GIVEN random variate
    # they give different realisations. That is why it is a separate commit
    # from the port, with the oracle frozen beforehand.
    sqrtH, psd_clip = _sym_sqrt(H_full)

    # R_t is the prior at t, built from C_{t-1}; R_0 uses C0. The division by
    # delta_M is ELEMENTWISE -- delta_M is the congruence matrix, and P/Delta is
    # the same operation as the kernel's D P D, not P @ inv(Delta).
    C_prev = jnp.concatenate([jnp.asarray(C0)[jnp.newaxis], C[:-1]], 0)
    # R carries NO design -- and neither does rts_smooth, which is why they can
    # be built from the same C without either knowing about F.
    R = (1.0 / delta_M)[jnp.newaxis] * (G @ C_prev @ G.T)
    if k == 0:
        Fc = Fv.reshape(p, 1)
        Q = 1.0 + Fc.T @ R @ Fc                         # (T, 1, 1); the 1 is V
        A = (R @ Fc) / Q                                # (T, p, 1)
    else:
        # The effective design per step, (T, p). Only Q and A see it.
        Ft = design_path(Fv, T, p, X)
        Fc = Ft[:, :, jnp.newaxis]                      # (T, p, 1)
        # Written as the same matmul the constant branch uses rather than an
        # einsum. The two are mathematically identical but contract in a
        # different order, which put the constant-design reduction an ulp out
        # on 2 of 24 entries -- and that reduction is the gate for this whole
        # change, so it is worth being bitwise rather than nearly.
        Q = 1.0 + jnp.swapaxes(Fc, -1, -2) @ R @ Fc     # (T, 1, 1)
        A = (R @ Fc) / Q                                # (T, p, 1)

    return CovariancePath(
        C=C, R=R, Q=Q, A=A,
        B=sm["B"][:, 0], H=H_full, sqrtH=sqrtH,
        S=sm["S"][:, 0], delta_M=delta_M,
        # The larger of the two clips: the smoother's own, and ours on H_full.
        psd_clip=float(jnp.maximum(sm["psd_clip"], psd_clip)),
    )


class mv_dlm:
    """Quintana/West matrix-normal DLM with vector observations.

    ::

        y_t'    = F' Theta_t + nu_t' ,   nu_t ~ N(0, Sigma)        Sigma is q x q
        Theta_t = G Theta_{t-1} + Om_t,  Om_t ~ N(0, W_t (x) Sigma)
        Theta_0 ~ N(m_0, C_0 (x) Sigma)

    The ``(x) Sigma`` structure is what makes this cheap: ``C_t``, ``R_t``,
    ``Q_t`` and ``A_t`` are common across all ``q`` series and independent of
    the data, so they are built once (:class:`CovariancePath`) and only the mean
    ``m_t`` is per-series. The series couple *only* in the backward draw,
    through ``Sigma^(1/2)``.

    Parameters
    ----------
    data : array ``(T, q)``
    F : array ``(p, 1)``
    G : array ``(p, p)``
    m0 : array ``(p, q)``      initial state mean, per series
    C0 : array ``(p, p)``      initial state covariance, scale-free (``(x) Sigma``)
    V0 : array ``(1, q)``      prior observation variances, per series
    disc_mtx : array ``(p, p)``
        Component-discount matrix; use :func:`component_discount_matrix`.
    cov_path : CovariancePath, optional
        Reuse a path built for an earlier period with identical ``F``, ``G``,
        ``C0`` and discount. Since the path does not depend on the data, this is
        free across a rolling origin and is the single largest saving available.
        Without one, the path is built on first use (see :attr:`cov`), and only
        by the retrospective face; :meth:`fwd_filter` never needs it.

    Notes
    -----
    **Everything here is scale-free**: ``V == 1``, so predictive variances are
    in units of ``Sigma``. ``Sigma`` is not held by the model -- it is supplied
    at :meth:`backward_sample` time as ``chol(Sigma)``. Multiply a returned
    variance by ``diag(Sigma)`` for the per-series quantity.

    The API follows the rest of the library: :meth:`fwd_filter` advances one
    observation and returns the one-step-ahead predictive, :meth:`scan_filter`
    advances many, :meth:`forecast` projects from the held state.

    **Streaming has no horizon.** :meth:`fwd_filter` carries the shared
    covariance itself, so it runs past ``len(data)`` for as long as
    observations arrive; for a model that only streams, ``data`` may be an
    empty ``(0, q)`` array. Once it has run, :meth:`forecast` and
    :meth:`forecast_sample` start from the streamed state. The engines
    (``uv_dlm``, ``multi_model_dlm``) and the FFS blocks use the same three
    names for the same three things.
    """

    def __init__(self, data, F, G, m0, C0, V0, disc_mtx, cov_path=None,
                 mult_comps=None, delta_sigma=None, n0=1.0, S0=None, X=None,
                 missing="raise"):
        if delta_sigma is not None and not (0.0 < float(delta_sigma) <= 1.0):
            # Checked here rather than T steps later inside a scan, where it
            # would surface as a NaN with nothing to attribute it to.
            raise ValueError(
                f"delta_sigma must lie in (0, 1]; got {delta_sigma}")
        if missing not in _MISSING_MODES:
            raise ValueError(
                f"missing must be one of {_MISSING_MODES}; got {missing!r}")
        self.missing = missing
        Y = jnp.asarray(data)
        if bool(jnp.any(~jnp.isfinite(Y))):
            n_bad = int(jnp.sum(~jnp.isfinite(Y)))
            raise ValueError(
                f"data has {n_bad} non-finite entries. A gap makes the filter "
                "skip that step, desynchronising that series' covariance path "
                "from the shared one -- which invalidates the single-run "
                "construction this model is built on. Handle missingness with a "
                "data-augmentation Gibbs block, or group series by missingness "
                "pattern and build one path per pattern. To STREAM data with "
                "gaps, pass it to fwd_filter on a model built with "
                "missing='conditional_mean' (see fwd_filter).")
        if mult_comps is not None and bool(jnp.any(jnp.asarray(mult_comps))):
            # Required by the migration plan and never written until now.
            raise ValueError(
                "mult_comps makes the observation equation bilinear in the "
                "state, so the forward pass is an EKF and the backward "
                "recursion an extended -- not conjugate -- smoother. It would "
                "run cleanly and return plausible approximate numbers with "
                "nothing raising, which is exactly why this refuses instead.")

        self.data, self.F, self.G = Y, jnp.asarray(F), jnp.asarray(G)
        self.m0, self.V0 = jnp.asarray(m0), jnp.atleast_2d(V0)
        self.disc_mtx = jnp.asarray(disc_mtx)
        self.T, self.q = Y.shape
        self.p = self.G.shape[0]

        # -- the per-step design ----------------------------------------
        # `X` (T, k) drives the LAST k slots of F_t, exactly as
        # _build_covariance_path defines it: F_t = [F_structural ; x_t]. The
        # design has to reach the MEAN recursion as well as the covariance
        # path -- the gain A_t is built from F_t, so an innovation computed
        # against a different design makes the filter internally inconsistent
        # and drives the tail states with an error that does not belong to
        # them. `self._Ft` is (T, p) and is the single source of truth for
        # every place the mean is formed.
        self.X = None if X is None else jnp.asarray(X, dtype=jnp.float64)
        self._Ft = design_path(self.F, self.T, self.p, self.X)

        self.C0 = jnp.asarray(C0)
        if cov_path is None:
            # Built on first use, by the `cov` property -- only the
            # retrospective face (scan_filter, backward_sample, params, ...)
            # needs the whole path. The streaming face carries the covariance
            # itself, so a model that only streams never builds one.
            pass
        elif cov_path.T < self.T:
            raise ValueError(
                f"cov_path covers {cov_path.T} steps, data has {self.T}.")
        else:
            # A supplied path is otherwise taken on trust, and one built for a
            # different design recreates the defect F_t was wired in to fix:
            # the gain A_t from the path's design, the innovation from ours.
            # Q_t = 1 + F_t' R_t F_t must hold for THIS model's F_t, and the
            # path carries both R and Q, so that is checked. Same matmul form
            # as _build_covariance_path. Only the leading self.T steps are
            # compared: a longer path is reuse across a rolling origin.
            Fc = self._Ft[:, :, jnp.newaxis]                 # (T, p, 1)
            Q_check = 1.0 + jnp.swapaxes(Fc, -1, -2) @ cov_path.R[:self.T] @ Fc
            if not bool(jnp.allclose(Q_check, cov_path.Q[:self.T],
                                     rtol=1e-10, atol=0.0)):
                raise ValueError(
                    "cov_path was built for a different design from this "
                    "model's: its Q_t does not equal 1 + F_t' R_t F_t for "
                    "this model's F_t. The gain would come from one design "
                    "and the innovation from another, which returns finite, "
                    "plausible, wrong numbers. Build the path with the same "
                    "F and X, or let the constructor build it.")
        self._cov = cov_path
        self._filtered = None
        self._t = 0                      # observations absorbed by fwd_filter
        self._carry = (self.m0, 1, self.V0)

        # -- the streaming face's shared covariance ---------------------
        # The scale-free C_{t-1}, carried step by step so that fwd_filter has
        # no horizon. While a cached path covers the step, A_t, Q_t and C_t
        # are read from it (bitwise what they always were); past it, or with
        # no path at all, one step of _SharedCovEngine advances it. The engine
        # and its kernel state are created on first need.
        self._C_now = self.C0
        self._engine = None
        self._kstate = None
        self._off_path = False           # an empty step left the cached path
        self._y_seen = []                # streamed observations, for seeds

        # -- missing-data bookkeeping (fwd_filter, missing != "raise") ------
        self._n_cells_missing = 0
        self._n_steps_partial = 0
        self._n_steps_empty = 0
        self._gap_run = np.zeros(self.q, dtype=int)
        self._gap_max = np.zeros(self.q, dtype=int)
        self._warned_fill = False

        # -- Sigma learning, opt-in -------------------------------------
        # OFF by default, and deliberately so. The full path is (T, q, q);
        # at BayesFR's q = 304 over 131 periods that is ~97 MB allocated on
        # every Gibbs sweep to hold something that project does not read --
        # it takes Sigma from its factor model. With delta_sigma None the
        # model runs exactly the diagonal recursion it always ran, and
        # params() gains no keys, so the pytree csrec jits is unchanged.
        self.delta_sigma = delta_sigma
        self.n0 = float(n0)
        self.S0 = (jnp.diag(self.V0.reshape(self.q)) if S0 is None
                   else jnp.asarray(S0))
        self.sigma_scale = None          # (T, q, q), filled by scan_filter
        self.sigma_dof = None            # (T,)
        # the streaming face's running state
        self.sigma_scale_now = self.S0 if delta_sigma is not None else None
        self.sigma_dof_now = self.n0 if delta_sigma is not None else None

    # -- the covariance path, built on first use ---------------------------

    @property
    def cov(self):
        """The :class:`CovariancePath` over the held data, built on first use.

        A supplied ``cov_path`` is returned as given. Otherwise the path is
        built for ``len(data)`` steps the first time anything needs it -- the
        retrospective face does; :meth:`fwd_filter` does not.
        """
        if self._cov is None:
            self._cov = _build_covariance_path(
                self.T, self.F, self.G, self.C0, self.disc_mtx, X=self.X)
        return self._cov

    @cov.setter
    def cov(self, value):
        self._cov = value

    # -- streaming face ----------------------------------------------------

    def _step_design(self, x):
        """``F_t`` ``(p,)`` for the step about to be taken.

        From ``X`` while it covers the step; from ``x`` beyond it. Taking both
        for the same step is refused rather than resolved, since silently
        preferring either would leave the caller unsure which design ran.
        """
        t = self._t
        if self.X is None:
            if x is not None:
                raise ValueError(
                    "x was supplied but this model has no regressor tail (it "
                    "was built without X), so there is nothing to put it in.")
            return self._Ft[0] if self.T else jnp.asarray(self.F).reshape(-1)
        k = int(self.X.shape[1])
        if t < self.X.shape[0]:
            if x is not None:
                raise ValueError(
                    f"step {t} is covered by the X given at construction; x is "
                    "only for steps beyond it.")
            return self._Ft[t]
        if x is None:
            raise ValueError(
                f"step {t} is past the {self.X.shape[0]} rows of X, so this "
                f"step's regressors must be passed as x ({k},).")
        xv = jnp.asarray(x, dtype=jnp.float64).reshape(-1)
        if xv.shape != (k,):
            raise ValueError(f"x must be ({k},); got {jnp.shape(x)}")
        return design_path(self.F, 1, self.p, xv[jnp.newaxis])[0]

    def _cached(self):
        """Does a cached path cover the step about to be taken?

        A path built or supplied for this model is validated against its design
        over the leading ``T`` steps only, so with a regressor tail the cache
        is trusted for exactly those. A constant design has nothing to
        mismatch, so a longer supplied path covers its whole length.
        """
        if self._cov is None or self._off_path:
            return False
        limit = self._cov.T if self.X is None else min(self._cov.T, self.T)
        return self._t < limit

    def _step_gain(self, Ft):
        """``(A_t, Q_t)`` for the step about to be taken, without advancing.

        Read from the cached path while it covers the step. Otherwise formed
        from the carried ``C_{t-1}`` exactly as :func:`_build_covariance_path`
        forms them from its ``C``: the prior ``R = (G C G') / Delta``
        (elementwise -- ``Delta`` is the congruence matrix), then
        ``Q = 1 + F' R F`` and ``A = R F / Q``.
        """
        if self._cached():
            return self._cov.A[self._t], self._cov.Q[self._t]
        R = (1.0 / self.disc_mtx) * (self.G @ self._C_now @ self.G.T)
        Fc = Ft.reshape(self.p, 1)
        Q = 1.0 + Fc.T @ R @ Fc                          # (1, 1); the 1 is V
        return (R @ Fc) / Q, Q

    def _advance_cov(self, Ft, observed=True):
        """Move the carried shared covariance on by one step.

        ``observed=False`` is a step on which NO series was observed: the
        kernel's missing-observation branch, ``C_t = R_t``. A cached path
        assumes every step observed, so from then on it no longer describes
        this stream and is not read again.
        """
        if not observed:
            self._off_path = True
        if self._cached():
            self._C_now = self._cov.C[self._t]
            self._kstate = None          # resume from C if the cache runs out
            return
        if self._engine is None:
            k = 0 if self.X is None else int(self.X.shape[1])
            self._engine = _SharedCovEngine(self.F, self.G, self.C0,
                                            self.disc_mtx, k=k)
        if self._kstate is None:
            self._kstate = (self._engine.state0 if self._t == 0
                            else self._engine.state_from(self._C_now))
        self._kstate = self._engine.advance(self._kstate, Ft, observed)
        self._C_now = self._engine.C_of(self._kstate)

    def fwd_filter(self, yt, x=None):
        """Advance one observation; return the one-step-ahead predictive.

        The STEP face, with the same contract as ``uv_dlm.fwd_filter`` and
        ``multi_model_dlm.fwd_filter``: the predictive belongs to the carry as
        it stood BEFORE ``yt``, which is what ``yt`` is scored against.

        **No horizon.** The shared covariance is carried step by step, so this
        runs for as long as observations arrive, independent of ``len(data)``.
        While a cached :attr:`cov` covers the step, ``A_t`` and ``Q_t`` come
        from it; past it, or when no path was ever built, one step of the same
        QR kernel the path is built from advances the covariance. Only the
        retrospective face (:meth:`scan_filter`, :meth:`backward_sample`,
        :meth:`params`, ...) needs a whole path, and builds it on first use.

        Parameters
        ----------
        yt : array ``(q,)``
        x : array ``(k,)``, optional
            This step's regressors, for a model with a regressor tail, at steps
            beyond the ``X`` given at construction. Refused at a step ``X``
            already covers, and for a model with no tail.

        Returns
        -------
        ForecastBundle
            ``loc`` ``(q,)`` and ``var`` ``(q,)``, the per-series predictive
            variance ``Q_t * scale_{t-1}``.

        Missing values
        --------------
        Non-finite entries of ``yt`` are refused unless the model was built
        with ``missing="conditional_mean"`` or ``missing="forecast"``.
        :meth:`scan_filter` and the constructor's ``data`` always refuse them.

        * **No series observed:** the exact update. The means are not updated
          (``m_t = a_t``), the shared covariance takes ``C_t = R_t``, and the
          scale, its degrees of freedom and any learned ``Sigma`` carry forward
          unchanged, as ``uv_dlm`` does.
        * **Some series observed:** the missing block ``y_m`` is filled with
          an estimate and the step proceeds as if complete.
          ``"conditional_mean"`` uses ``E[y_m | y_o]``,
          ``f_m + Sigma_mo Sigma_oo^-1 (y_o - f_o)`` under the current
          ``Sigma`` estimate (``Q_t`` cancels). The state mean is linear in
          ``y``, so this gives the EXACT posterior mean given ``Sigma``, and
          the missing series borrow strength from the observed ones.
          ``"forecast"`` uses ``f_m`` and ignores the other series. The two
          coincide while ``Sigma`` is diagonal, which it is whenever
          ``delta_sigma`` is ``None``.

          The scale and ``Sigma`` are updated from the EXPECTED sufficient
          statistic ``E[e e' | e_o] / Q``
          (:func:`DLMAX.wishart.wishart_step_expected`), never from the
          filled value as if it had been seen, which would shrink them. A
          missing series uncorrelated with the rest keeps its variance
          estimate. ``"forecast"`` takes the missing block as independent of
          the observed one in that statistic, matching its fill.

          **The approximation:** the shared covariance contracts as if ``y_m``
          had been observed, because one shared ``C`` cannot both contract for
          the observed series and not for the missing ones. The filled series
          are therefore somewhat overconfident afterwards. The effect is small
          for an isolated gap, grows with the gap's length, and decays at the
          discount rate once data resumes. :meth:`missing_summary` reports how
          much was filled, and the first partial fill warns.

        Notes
        -----
        ``Q_t`` is common to every series -- that is the Kronecker structure,
        not an approximation -- and ``scale`` is the running estimate of
        ``diag(Sigma)``, so the product is the per-series quantity. This mirrors
        ``uv_dlm.fwd_filter``, whose variance is likewise ``s * (1 + F'RF)``
        with the LEARNED observation scale rather than a scale-free factor.

        ``scale`` is taken from the carry as it stood BEFORE ``yt``, since a
        one-step-ahead predictive may only use ``D_{t-1}``. It is the DIAGONAL
        of ``S_t / n_t`` at ``delta_Sigma = 1``. The scale-free factor on its
        own is ``self.cov.Q``, if that is what you want.

        **Variance learning enters here.** With ``delta_sigma`` set, ``scale``
        above is the diagonal of the discount-Wishart estimate rather than the
        undiscounted running average -- choosing a variance discount and then
        reporting intervals that ignore it would be half a feature. At
        ``delta_sigma = 1`` the two are bitwise identical, and the parameter
        defaults to ``None``, so no existing caller moves. The learned
        ``Sigma`` is also surfaced whole as :attr:`sigma_scale`, for the draw in
        :meth:`forecast_sample` and as ``right_factor`` for ``ffbs``.
        """
        from DLMAX.dlm_core import ForecastBundle
        y = jnp.asarray(yt, dtype=jnp.float64).reshape(self.q)
        obs = np.isfinite(np.asarray(y))
        if not obs.all() and self.missing == "raise":
            raise ValueError(
                f"yt has {int((~obs).sum())} non-finite entries at step "
                f"{self._t}. Build the model with missing='conditional_mean' "
                "(or 'forecast') to stream data with gaps; see fwd_filter.")
        m, n, scale = self._carry
        Ft_v = self._step_design(x)
        A, Q = self._step_gain(Ft_v)

        Ft = Ft_v.reshape(1, self.p)                     # (1, p)
        a = self.G @ m                                   # (p, q)
        f = (Ft @ a).reshape(self.q)                     # (q,)
        if not obs.any():
            return self._fwd_filter_empty(a, f, Q, Ft_v)
        if obs.all():
            error = y.reshape(1, self.q) - Ft @ a        # (1, q)
            m_new = a + A @ error
            scale_new = (error ** 2 / Q + scale * n) / (n + 1)
            expected = None
        else:
            error, expected = self._fill_missing(y, f, Q, scale, obs)
            m_new = a + A @ error
            # E[e_j^2 | e_o] / Q on the diagonal: e_j^2 / Q itself for an
            # observed series, so those entries update exactly as above.
            scale_new = ((jnp.diagonal(expected).reshape(1, self.q)
                          + scale * n) / (n + 1))

        # The predictive belongs to D_{t-1}, so the PRIOR scale is used -- the
        # one in the carry above, not scale_new. With learning on that is the
        # prior discount-Wishart scale, which self.sigma_scale_now still holds:
        # it is advanced below, after this line.
        prior = (scale if self.delta_sigma is None
                 else jnp.diagonal(self.sigma_scale_now).reshape(1, self.q))
        var = (Q.reshape(()) * prior).reshape(self.q)
        self._carry = (m_new, n + 1, scale_new)
        if self.delta_sigma is not None:
            if expected is None:
                self.sigma_scale_now, self.sigma_dof_now = wishart_step(
                    self.sigma_scale_now, self.sigma_dof_now,
                    error.reshape(self.q), Q.reshape(()), self.delta_sigma)
            else:
                self.sigma_scale_now, self.sigma_dof_now = wishart_step_expected(
                    self.sigma_scale_now, self.sigma_dof_now, expected,
                    self.delta_sigma)
        self._advance_cov(Ft_v)
        # The filled value stands in for a gap, so lags built from the stream
        # (forecast_sample's seed) have a number to use.
        self._y_seen.append(f + error.reshape(self.q))
        self._note_missing(obs)
        self._t += 1
        return ForecastBundle(f, var)

    def _fill_missing(self, y, f, Q, scale, obs):
        """``(error, E[e e' | e_o] / Q)`` for a partly observed step.

        ``error`` is ``(1, q)``: the observed errors, and ``e_hat_m`` in the
        missing slots, so ``f + error`` is the filled observation.
        """
        o, mi = np.flatnonzero(obs), np.flatnonzero(~obs)
        Sig = (self.sigma_scale_now if self.delta_sigma is not None
               else jnp.diag(scale.reshape(self.q)))
        e_o = (y - f)[o]
        S_mo, S_oo, S_mm = Sig[np.ix_(mi, o)], Sig[np.ix_(o, o)], Sig[np.ix_(mi, mi)]
        if self.missing == "conditional_mean":
            # K = Sigma_mo Sigma_oo^-1, via a solve against the symmetric S_oo.
            K = jnp.linalg.solve(S_oo, S_mo.T).T                 # (|m|, |o|)
            e_m = K @ e_o
            cond = S_mm - K @ S_mo.T                             # Sigma_m|o
        else:                                                    # "forecast"
            e_m = jnp.zeros(mi.size)
            cond = S_mm
        e = jnp.zeros(self.q).at[o].set(e_o).at[mi].set(e_m)
        Qs = Q.reshape(())
        expected = jnp.outer(e, e) / Qs
        expected = expected.at[np.ix_(mi, mi)].add(0.5 * (cond + cond.T))
        if not self._warned_fill:
            import warnings
            warnings.warn(
                "mv_dlm.fwd_filter filled a partly missing observation. The "
                "state means are exact given Sigma, but the shared covariance "
                "contracts as if the gap had been observed, so the filled "
                "series are somewhat overconfident afterwards -- more so for "
                "long gaps. See missing_summary().", UserWarning, stacklevel=3)
            self._warned_fill = True
        return e.reshape(1, self.q), expected

    def _fwd_filter_empty(self, a, f, Q, Ft_v):
        """A step on which no series is observed: the exact update."""
        from DLMAX.dlm_core import ForecastBundle
        m, n, scale = self._carry
        prior = (scale if self.delta_sigma is None
                 else jnp.diagonal(self.sigma_scale_now).reshape(1, self.q))
        var = (Q.reshape(()) * prior).reshape(self.q)
        self._carry = (a, n, scale)                  # mean evolves, nothing learnt
        self._advance_cov(Ft_v, observed=False)      # C_t = R_t
        self._y_seen.append(f)
        self._note_missing(np.zeros(self.q, dtype=bool))
        self._t += 1
        return ForecastBundle(f, var)

    def _note_missing(self, obs):
        miss = ~obs
        self._n_cells_missing += int(miss.sum())
        if miss.all():
            self._n_steps_empty += 1
        elif miss.any():
            self._n_steps_partial += 1
        self._gap_run = np.where(miss, self._gap_run + 1, 0)
        self._gap_max = np.maximum(self._gap_max, self._gap_run)

    def missing_summary(self):
        """How much of the stream :meth:`fwd_filter` had to fill or skip.

        ``share_missing`` over every (step, series) cell; ``steps_partial``,
        handled by filling; ``steps_empty``, handled exactly; and
        ``longest_gap``, per series, in steps. The longest gaps are where the
        filled series' covariance is most overconfident.
        """
        cells = self._t * self.q
        return {
            "share_missing": self._n_cells_missing / cells if cells else 0.0,
            "steps_partial": self._n_steps_partial,
            "steps_empty": self._n_steps_empty,
            "longest_gap": self._gap_max.copy(),
        }

    def predictive(self, x=None):
        """This member's one-step predictive as ``(loc, scale, chol_sigma)``.

        The pieces :class:`DLMAX.dlm_core.MVForecastBundle` wants, for the
        observation this model has NOT yet absorbed -- so call it BEFORE
        :meth:`fwd_filter` for that step. ``loc`` is identical to the ``loc``
        that ``fwd_filter`` then returns; ``test_predictive_agrees_with_fwd_filter``
        pins that rather than leaving two expressions to drift.

        ``chol_sigma`` is the lower Cholesky of the member's ``Sigma``:

        * with ``delta_sigma`` set, of the learned discount-Wishart
          ``sigma_scale_now`` -- the full ``q x q`` estimate;
        * without it, of ``diag(scale)`` -- the per-series variances are all
          this model tracks, so the factor is diagonal and a joint score over
          these members degenerates exactly to the independent per-series one.
          That is the honest degeneracy, not a silent approximation.

        The predictive belongs to ``D_{t-1}``, so this is the PRIOR scale,
        matching ``fwd_filter``'s own convention. ``x`` is as for
        :meth:`fwd_filter`. Like it, this has no horizon.
        """
        m, _n, scale = self._carry
        Ft_v = self._step_design(x)
        _A, Q = self._step_gain(Ft_v)
        Ft = Ft_v.reshape(1, self.p)
        loc = (Ft @ (self.G @ m)).reshape(self.q)
        Q = Q.reshape(())
        if self.delta_sigma is None:
            chol = jnp.diag(jnp.sqrt(scale.reshape(self.q)))
        else:
            chol = jnp.linalg.cholesky(self.sigma_scale_now)
        return loc, Q, chol

    def _streamed_state(self):
        """``(m_t, C_t)`` after the observations :meth:`fwd_filter` absorbed."""
        return self._carry[0], self._C_now

    def _origin_state(self):
        """``(m, C)`` a forecast starts from when no ``state`` is given.

        The streamed state once :meth:`fwd_filter` has run, since that is the
        model's current position. Otherwise the end of :meth:`scan_filter`
        over the data, with ``C`` taken at the SAME step as ``m``. A supplied
        path may be longer than the data (reuse across a rolling origin), and
        its last ``C`` then belongs to a step the filter never reached.
        """
        if self._t > 0:
            return self._streamed_state()
        if self._filtered is None:
            self.scan_filter()
        m = self._filtered[1]
        return m[-1], self.cov.C[m.shape[0] - 1]

    def scan_filter(self, ys=None, m0=None, V0=None):
        """Advance over the whole series in one compiled scan.

        The SCAN face. Returns ``(a, m, n, scale)`` stacked over time -- the
        per-series mean recursion against the shared ``A``/``Q``. The covariance
        path is NOT recomputed: it does not depend on the data.
        """
        Y = self.data if ys is None else jnp.asarray(ys)
        m0 = self.m0 if m0 is None else jnp.asarray(m0)
        V0 = self.V0 if V0 is None else jnp.atleast_2d(V0)

        def step(state, xs):
            m, n, scale = state
            y, A, Q, Ft = xs
            Ft = Ft.reshape(1, self.p)
            a = self.G @ m
            error = y - Ft @ a
            m = a + A @ error
            scale = (error ** 2 / Q + scale * n) / (n + 1)
            return (m, n + 1, scale), (a, m, n + 1, scale, error)

        T = Y.shape[0]
        _, out = scan(step, (m0, 1, V0),
                      (Y, self.cov.A[:T], self.cov.Q[:T], self._Ft[:T]))
        self._filtered = out[:4]
        if self.delta_sigma is not None:
            # A second pass over the errors the scan already produced, rather
            # than carrying a (q, q) accumulator through it. The cost is one
            # (T, q) array; the gain is that the recursion stays in one tested
            # place instead of being inlined here as well.
            self.sigma_scale, self.sigma_dof = wishart_scan(
                self.S0, self.n0, out[4].reshape(T, self.q),
                self.cov.Q[:T].reshape(T), self.delta_sigma)
            # `scale` has ONE meaning -- the model's estimate of diag(Sigma) --
            # and delta_sigma chooses how it is estimated. Returning the
            # undiscounted diagonal alongside a discounted sigma_scale would
            # hand the caller two different answers to the same question.
            # At delta_sigma = 1 this substitution is bitwise a no-op.
            a_, m_, n_, _ = self._filtered
            self._filtered = (a_, m_, n_,
                              jnp.diagonal(self.sigma_scale, axis1=1,
                                           axis2=2).reshape(T, 1, self.q))
        return self._filtered

    # -- retrospective -----------------------------------------------------

    def backward_sample(self, sigma_tril, key=None, ys=None, m0=None, V0=None,
                        reuse_filtered=False):
        """One FFBS draw of the state path, coupled across series by ``Sigma``.

        ``sigma_tril`` is ``chol(Sigma)`` ``(q, q)`` -- the only place ``Sigma``
        enters. It reaches :func:`DLMAX.smoother.ffbs` as ``right_factor``, so
        the draw is matrix-normal with ``sqrtH`` on the left (state, scale-free)
        and ``Sigma^(1/2)`` on the right (series).

        The covariance path is passed with a singleton series axis, which
        ``ffbs`` broadcasts: ``C*`` is common to every series, so a per-series
        copy is pure redundancy.
        """
        from DLMAX.smoother import ffbs
        if key is None:
            raise ValueError("backward_sample needs a PRNG key")
        if reuse_filtered and self._filtered is not None:
            a, m, n, scale = self._filtered
        else:
            a, m, n, scale = self.scan_filter(ys=ys, m0=m0, V0=V0)

        states = ffbs(
            key, {"m": m.swapaxes(1, 2)}, self.G, jnp.diag(self.disc_mtx),
            n_draws=1, right_factor=jnp.asarray(sigma_tril),
            smoothed={"S": self.cov.S[:, jnp.newaxis],
                      "B": self.cov.B[:, jnp.newaxis],
                      "sqrtH": self.cov.sqrtH[:-1][:, jnp.newaxis]},
        )[0]                                              # (T, q, p)
        # states is (T, q, p); the observation-scale path is F_t' theta_t, so
        # the design must be the one in force at t, not the structural F.
        ts = jnp.einsum("tp,tqp->tq", self._Ft[:states.shape[0]], states)
        return (a, m, n, scale), ts

    def smoothed_means(self):
        """``s_t = m_t + B_t (s_{t+1} - a_{t+1})``, the retrospective means."""
        if self._filtered is None:
            self.scan_filter()
        _, m, _, _ = self._filtered
        a_next = self.G @ m[:-1]

        def back(s_next, xs):
            m_t, B_t, a_t1 = xs
            return (m_t + B_t @ (s_next - a_t1),) * 2

        _, s_hist = scan(back, m[-1], (m[:-1], self.cov.B, a_next),
                         reverse=True)
        return jnp.concatenate([s_hist, m[-1][jnp.newaxis]], 0)

    # -- forecasting -------------------------------------------------------

    def _forecast_arrays(self, h, state=None, X_future=None):
        """``(a, R, f, var)`` over the horizon. ``var`` is ``F' R_h F``, the
        STATE component only -- see :meth:`forecast` on the two conventions."""
        if state is None:
            state = self._origin_state()
        m, C = state
        if self.X is None and X_future is not None:
            raise ValueError(
                "X_future was supplied but this model has no regressor tail "
                "(it was built without X), so there is nothing to put it in.")
        if self.X is not None and X_future is None:
            raise ValueError(
                "this model has a regressor tail and forecast() does not know "
                "its future values. Silently reusing the structural F would "
                "return finite, plausible numbers computed from the wrong "
                "design -- the same inconsistency that made the filter wrong "
                "before F_t was wired in. Supply X_future (h, k) for KNOWN "
                "regressors, or use forecast_sample() for a VAR, which "
                "rebuilds the design from its own draws.")

        # W is frozen at the origin (W&H p.199): the h-step projection uses one
        # fixed evolution covariance rather than re-deriving it each step. Note
        # it never consults self.cov beyond the origin C_T, which is why a
        # future design needs no extension of the covariance path.
        W = ((1.0 - self.disc_mtx) / self.disc_mtx) * (self.G @ C @ self.G.T)

        if self.X is None:
            # Left EXACTLY as it was. This path is compared bitwise against the
            # frozen oracle, so it keeps scanning a dummy and closing over Ft
            # rather than being unified with the branch below: the two are
            # mathematically identical but need not FUSE identically.
            Ft = self.F.T

            def step(carry, _):
                m, C = carry
                a = self.G @ m
                R = self.G @ C @ self.G.T + W
                return (a, R), (a, R, Ft @ a, Ft @ R @ self.F)

            _, out = scan(step, (m, C), jnp.ones(h))
            return out

        k = int(self.X.shape[1])
        Xf = jnp.asarray(X_future, dtype=jnp.float64)
        if Xf.ndim != 2 or Xf.shape != (h, k):
            raise ValueError(
                f"X_future must be ({h}, {k}) to match the horizon and the "
                f"regressor tail; got {Xf.shape}")
        # design_path again, so the projection and the filter cannot disagree
        # about what F_t means.
        Fh = design_path(self.F, h, self.p, Xf)

        def step_x(carry, Fj):
            m, C = carry
            Fj = Fj.reshape(1, self.p)
            a = self.G @ m
            R = self.G @ C @ self.G.T + W
            return (a, R), (a, R, Fj @ a, Fj @ R @ Fj.T)

        _, out = scan(step_x, (m, C), Fh)
        return out

    def forecast(self, h, state=None, X_future=None):
        """``h``-step predictive from the held state.

        Returns
        -------
        ForecastBundle
            ``loc`` ``(h, q)`` and ``var`` ``(h, q)``, **scale-free**: the
            predictive is ``N(loc, var_h Sigma)``.

        Parameters
        ----------
        X_future : array ``(h, k)``, optional
            Future values of the regressor tail, for a model built with ``X``.
            Required for such a model and refused for one without: the
            projection needs ``F_{t+j} = [F_structural ; x_{t+j}]`` and cannot
            invent it. A VAR's future design is endogenous, so there is nothing
            to supply -- use :meth:`forecast_sample`, which rebuilds the design
            from its own draws.

            A tail carrying BOTH lags and exogenous regressors is not supported
            here: part of its future design is known and part is not, so it
            needs a per-column split of the tail that is not currently
            declared anywhere.

        Notes
        -----
        ``var`` here INCLUDES the observation term, ``1 + F' R_h F``, so it is
        the same quantity :meth:`fwd_filter` returns at ``h = 1``. The legacy
        :func:`dlm_forecast` shim returns ``F' R_h F`` WITHOUT it, because its
        callers add the observation half themselves. The two conventions are
        deliberate and the difference is exactly ``1``; this one is the
        predictive, that one is the state component.
        """
        from DLMAX.dlm_core import ForecastBundle
        _a, _R, f, var = self._forecast_arrays(h, state, X_future)
        loc = jnp.asarray(f).reshape(h, self.q)
        v = (1.0 + jnp.asarray(var).reshape(h, 1))
        return ForecastBundle(loc, jnp.broadcast_to(v, (h, self.q)))

    def forecast_sample(self, h, sigma_tril, key, n_lags, n_draws=1,
                        seed_lags=None, state=None, return_means=False, W=None,
                        return_stationary=False, stationarity_eps=AR_STATIONARITY_EPS):
        """Simulate the VAR forward from the held state. ``(n_draws, h, q)``.

        The counterpart of :meth:`backward_sample`, which samples the past.

        Why simulation, and not iterated expectations
        ---------------------------------------------
        **The Kronecker structure does not survive multi-step forecasting.**
        For a VAR(1) with ``Theta`` known,

            Var(y_{t+2} | y_t, Theta) = Sigma + Theta' Sigma Theta

        which is not a scalar multiple of ``Sigma`` unless
        ``Theta' Sigma Theta`` happens to be proportional to it. So the
        predictive is ``Q_1 Sigma`` at one step and is **not** ``(x) Sigma``
        from two steps on.

        ``uv_dlm``'s ``iterated_obs_forecast`` returns a SCALAR ``q_h`` per
        series, and can, because its series are independent and each carries
        its own lags. The VAR analogue cannot: the whole point is that the
        series are coupled. Carrying the exact ``q x q`` predictive analytically
        means the coefficient-uncertainty term generalises to a matrix
        quadratic; simulating carries it for free, by drawing ``Theta``.

        A version that kept the scalar ``q_h (x) Sigma`` form would run
        cleanly, return entirely plausible numbers, and understate forecast
        uncertainty.

        The recursion
        -------------
        ::

            Sigma, Theta_T ~ posterior           Theta_T ~ N(m_T, C_T (x) Sigma)
            for k = 1..h:
                Theta_{t+k} ~ N(G Theta_{t+k-1}, W (x) Sigma)
                y_{t+k}     ~ N(Theta'_{t+k} F_{t+k}, Sigma)
                y_{t+k} shifts into F_{t+k+1}

        No backward pass is involved: FFBS produces the HISTORICAL state path,
        which forecasting never touches. Drawing ``Theta_T`` rather than fixing
        it at ``m_T`` is what makes the forecast origin resampled across draws,
        which the migration plan noted it never was.

        Two conventions, stated rather than implied:

        * ``W`` is frozen at the origin, ``((1-Delta)/Delta) (G C_T G')``. Once
          ``Theta`` is drawn rather than tracked there is no ``C_{t+k}`` to
          derive it from; this is the W&H p.199 convention and what
          :meth:`forecast` already does. A caller whose evolution is not a
          discount -- a ``W`` that is specified directly, as in
          ``R_t = G C_{t-1} G' + W`` -- passes it as ``W``, and it is likewise
          held fixed over the horizon.
        * The observation variance is ``Sigma`` exactly. The ``Q_t`` inflation
          exists to carry uncertainty in ``Theta``; simulation carries it by
          drawing, so applying both would double-count.

        Parameters
        ----------
        h : int
        sigma_tril : array ``(q, q)``
            ``chol(Sigma)``. The only place ``Sigma`` enters.
        key : PRNGKey
        n_lags : int
            Lag order. The design tail must be ``n_lags * q`` wide, since a
            VAR's design carries every series' lags -- that is what makes the
            design common across equations, and the collapse valid.
        n_draws : int
        seed_lags : array ``(n_lags, q)``, optional
            Most-recent-first, so row 0 is ``y_T``. Defaults to the tail of the
            streamed observations once :meth:`fwd_filter` has run, else of the
            data. This is DLMAX's ``format_seed_lag_yts`` convention: the first
            forecast horizon's lag is ``y_T``.
        state : ``(m_T, C_T)``, optional
        return_means : bool
            Also return each path's CONDITIONAL mean at every step,
            ``Theta'_{t+k} F_{t+k}`` -- the mean of ``y_{t+k}`` given that
            path's coefficients and its own earlier draws, before the
            observation noise is added.
        W : array ``(p, p)``, optional
            The scale-free evolution covariance, ``Theta_{t+k} ~ N(G
            Theta_{t+k-1}, W (x) Sigma)``, used at every step in place of the
            discount-derived ``((1-Delta)/Delta) (G C_T G')``. Must be
            symmetric positive semi-definite; it is rooted with the same
            eigen-decomposition as the default.
        return_stationary : bool
            Also return, per path, whether its VAR was stationary at EVERY
            simulated step: the companion spectral radius of each step's
            ``Theta`` (bounded above by :func:`_spectral_radius_bound`) below
            ``1 - stationarity_eps``. The draws and means are unchanged by
            asking. The caller rejects the flagged paths.
        stationarity_eps : float
            Margin inside the unit circle; the univariate AR guard's
            ``AR_STATIONARITY_EPS`` by default.

        Why a flag
        ----------
        Coefficients drawn from ``C (x) Sigma`` -- with ``Sigma`` itself drawn,
        and heavy-tailed -- are occasionally explosive, and an explosive path
        iterated eight steps reaches thousands of standard deviations; a
        handful make the mean of the draws meaningless. Keeping only paths that
        are stationary throughout gives the predictive under the posterior
        truncated to the stationary region, the standard treatment. Rejection
        depends on each path's coefficients alone, never its outcomes, so a
        surviving path's ``y_{t+k}`` is still exactly ``N(mean_i, Sigma_i)``
        and the mixture density over survivors stays exact. The flag is
        returned rather than acted on here: rejecting inside a compiled scan
        would need a retry loop, and oversampling then subsampling outside it
        does not.

        Returns
        -------
        ``draws`` ``(n_draws, h, q)``; with ``return_means``, also ``means``
        ``(n_draws, h, q)``; with ``return_stationary``, also a boolean
        ``(n_draws,)``. Returned as a tuple in that order whenever more than
        the draws are asked for.

        Why the means
        -------------
        Given its path, ``y_{t+k}`` is exactly ``N(mean_i, Sigma_i)``, so the
        predictive DENSITY is the mixture ``(1/N) sum_i N(y; mean_i, Sigma_i)``
        (with ``Sigma_i = L L'`` for this call's ``sigma_tril``). Evaluating
        that is the proper log score. Any density built from the draws alone
        -- a moment-matched Gaussian, a kernel estimate -- has nothing to say
        beyond the last draw, and those tails are where forecasts are told
        apart: a 2020Q2-sized outcome lies outside thousands of draws, yet
        every mixture component still gives it a finite, model-based density.
        The draws returned are unchanged by asking for the means.
        """
        from DLMAX.smoother import _sym_sqrt

        L = jnp.asarray(sigma_tril)
        k = int(n_lags) * self.q
        p_struct = self.p - k
        if p_struct < 0:
            raise ValueError(
                f"n_lags={n_lags} over {self.q} series needs a {k}-wide design "
                f"tail, but the state is only {self.p} wide. A VAR's design "
                "carries every series' lags, so the tail is n_lags * q.")

        if state is None:
            state = self._origin_state()
        m_T, C_T = state
        if W is None:
            W = ((1.0 - self.disc_mtx) / self.disc_mtx) * (self.G @ C_T @ self.G.T)
        else:
            W = jnp.asarray(W, dtype=jnp.float64)
            if W.shape != (self.p, self.p):
                raise ValueError(
                    f"W must be ({self.p}, {self.p}), the state's evolution "
                    f"covariance; got {W.shape}. One W serves the whole horizon.")
        rootC = _sym_sqrt(jnp.asarray(C_T)[jnp.newaxis])[0][0]
        rootW = _sym_sqrt(jnp.asarray(W)[jnp.newaxis])[0][0]

        if seed_lags is None:
            # The tail of whatever the origin state was filtered on: the
            # streamed observations once fwd_filter has run, else the data.
            if self._t > 0:
                if len(self._y_seen) < int(n_lags):
                    raise ValueError(
                        f"only {len(self._y_seen)} observations have been "
                        f"streamed, fewer than n_lags={n_lags}; pass seed_lags")
                seed_lags = jnp.stack(self._y_seen[-int(n_lags):])[::-1]
            else:
                seed_lags = self.data[-int(n_lags):][::-1]  # most-recent-first
        seed = jnp.asarray(seed_lags).reshape(int(n_lags), self.q)

        F_struct = self.F.reshape(self.p)[:p_struct]
        def stationary(th):
            return _is_stationary(th, p_struct, int(n_lags), self.q,
                                  stationarity_eps)

        def one_draw(key_d):
            k0, k_path = random.split(key_d)
            theta = _matrix_normal(k0, m_T, rootC, L)

            def step(carry, key_t):
                theta, lags = carry
                k_th, k_obs = random.split(key_t)
                theta = _matrix_normal(k_th, self.G @ theta, rootW, L)
                # The design at t+k: structural part, then the lag block,
                # most-recent-first and flattened series-within-lag.
                F_t = jnp.concatenate([F_struct, lags.reshape(-1)])
                mean = theta.T @ F_t                        # (q,)
                y = mean + L @ random.normal(k_obs, (self.q,), dtype=mean.dtype)
                # y_{t+k} becomes lag 1 for the next step; the oldest drops.
                lags = jnp.concatenate([y[jnp.newaxis], lags[:-1]], axis=0)
                ok = stationary(theta) if return_stationary else True
                return (theta, lags), (y, mean, ok)

            _, (ys, means, oks) = scan(step, (theta, seed), random.split(k_path, h))
            return ys, means, jnp.all(oks)                  # (h, q), (h, q), ()

        ys, means, ok = vmap(one_draw)(random.split(key, n_draws))
        out = (ys,) + ((means,) if return_means else ()) + ((ok,) if return_stationary else ())
        return out if len(out) > 1 else ys                  # (n_draws, h, q)

    def params(self):
        """The flat, all-array parameter dict the functional shims consume.

        Every value is an array because ``csrec`` jits its Gibbs kernel and
        passes this straight in, so the dict is traced; key PRESENCE is static
        pytree structure, which is why the backend marker is a key whose value
        is merely a flag.
        """
        out = {"m0": self.m0, "F": self.F, "G": self.G,
               "C": self.cov.C, "R": self.cov.R, "Q": self.cov.Q,
               "A": self.cov.A, "S": self.cov.S, "s": self.smoothed_means(),
               "H": self.cov.H, "sqrtH": self.cov.sqrtH, "B": self.cov.B,
               "delta_M": self.disc_mtx, "V0": self.V0,
               "_mvdlm": jnp.asarray(1.0)}
        if self.sigma_scale is not None:
            # Added only when learning is on: key presence is static pytree
            # structure, so an unconditional key would retrace csrec's kernel.
            out["sigma_scale"] = self.sigma_scale
            out["sigma_dof"] = self.sigma_dof
        return out


# ---------------------------------------------------------------------------
# Functional API
# ---------------------------------------------------------------------------
# Pure functions of arrays, taking the ``params`` dict rather than a model
# object. That is not stylistic: a caller jits a kernel and passes the dict
# straight in, so the whole thing is traced and every value must be an array.
# Key PRESENCE is static pytree structure, which is why the backend marker is a
# key whose value is merely a flag.


def dlm_params(Y, m0, C0, F, G, V0, disc_mtx=None, shapes=None, delta=None,
               cov_path=None, disc_rates=None):
    """Build a model and return its parameter dict.

    Exactly one of ``disc_mtx``, ``disc_rates`` or ``(shapes, delta)`` is
    needed. ``disc_rates`` is the preferred form: it is what DLMAX's components
    emit, and it lets a caller set a single state's rate -- a damped trend's
    growth slot, say -- without hand-building a congruence matrix. Taking the
    vector as canonical is what lets the ``Component`` API drive this model.

    **Variance learning is not reachable from here**, deliberately. ``Sigma``
    learning is a property of the model object (``mv_dlm(delta_sigma=)``); this
    functional path exists so a caller can jit a kernel around the parameter
    dict, and the callers that do so supply their own ``Sigma``. Adding it here
    would change the pytree those kernels are traced against for no gain.
    """
    if disc_mtx is None:
        if disc_rates is None:
            if shapes is None or delta is None:
                raise ValueError(
                    "specify disc_mtx, disc_rates, or both shapes and delta")
            disc_rates = _rates_from_shapes(shapes, delta)
        disc_mtx = congruence(disc_rates)
    return mv_dlm(data=Y, F=F, G=G, m0=m0, C0=C0, V0=V0, disc_mtx=disc_mtx,
                  cov_path=cov_path).params()


def dlm_forward(Y, params, m0=None, v0=None):
    """The per-series filtering recursion against the cached scale-free path.

    Returns ``(a, m, n, scale)`` stacked over ``t``: prior mean, posterior
    mean, degrees of freedom, and the running observation-variance estimate.

    Split out from :func:`dlm_back_sample` because callers want only this --
    a one-step forecast ``F'a`` needs no backward draw, and obtaining it by
    running one and discarding the result is pure waste.

    Cheap because ``A`` and ``Q`` never depend on ``Y``: this is a scan over
    cached arrays.
    """
    G, Ft = params["G"], params["F"].T
    m0 = params["m0"] if m0 is None else m0
    V0 = params["V0"] if v0 is None else jnp.atleast_2d(v0)

    def fwd(state, xs):
        m, n, scale = state
        y, A, Q = xs
        a = G @ m
        error = y - Ft @ a
        m = a + A @ error
        scale = (error ** 2 / Q + scale * n) / (n + 1)
        return (m, n + 1, scale), (a, m, n + 1, scale)

    _, out = scan(fwd, (m0, 1, V0), (Y, params["A"], params["Q"]))
    return out


def dlm_back_sample(Y, key, sigma_tril, params, m0=None, v0=None, exog=None):
    """Filter forward, then draw the state trajectory with
    :func:`DLMAX.smoother.ffbs`.

    ``sigma_tril`` is ``chol(Sigma)``. It reaches ``ffbs`` as ``right_factor``,
    so the draw is matrix-normal with ``sqrtH`` on the left (state, scale-free)
    and ``Sigma^(1/2)`` on the right (series) -- the series couple there and
    nowhere else.

    ``smoothed`` carries the SHARED path, ``B``/``sqrtH``/``S`` with a series
    axis of 1, which ``ffbs`` broadcasts over the ``q`` series. That is the
    whole point of the Quintana/West form: ``C*`` is common to every series, so
    a per-series copy would be tens of megabytes of duplicated gains.

    Takes a PRNG key rather than pre-drawn normals, because ``ffbs`` owns its
    own draws.
    """
    from DLMAX.smoother import ffbs
    if exog is not None:
        # Refused on identity, not on value. Inspecting the array with
        # bool(jnp.any(...)) raises TracerBoolConversionError under jit -- which
        # surfaces as a confusing trace error rather than this message -- and
        # letting an all-zero design through would make the contract "exog == 0"
        # rather than "no exog", which is not a contract anyone could rely on.
        raise NotImplementedError(
            "exogenous regressors are not supported by mvdlm yet. The model "
            "requires a design COMMON to all series, which is what makes the "
            "Kronecker collapse valid; a per-series design would break it.")

    a, m, n, scale = dlm_forward(Y, params, m0, v0)

    # ffbs wants means as (T, q, p); the forward scan stacks them (T, p, q).
    traj = {"m": m.swapaxes(1, 2)}
    # sqrtH is cached over the full horizon (H_full appends C[-1]); ffbs's scan
    # covers the T-1 transitions and takes the terminal draw from S[-1].
    smoothed = {"S": params["S"][:, jnp.newaxis],
                "B": params["B"][:, jnp.newaxis],
                "sqrtH": params["sqrtH"][:-1][:, jnp.newaxis]}

    states = ffbs(key, traj, params["G"], jnp.diag(params["delta_M"]),
                  n_draws=1, right_factor=jnp.asarray(sigma_tril),
                  smoothed=smoothed)[0]                       # (T, q, p)
    return (a, m, n, scale), (params["F"].T @ states.swapaxes(1, 2)).squeeze(1)


def dlm_forecast(args, h):
    """``h``-step projection from the smoothed terminal state. Pure arrays.

    W&H p.199: ``W`` is fixed from the forecast origin and held over the
    horizon rather than re-derived at each step.

    Returns ``(a, R, f, var)``. **``var`` is the STATE component only**,
    ``F' R_h F``, with no observation term -- deliberately, because callers add
    the observation half themselves and adding it here would double-count.
    :meth:`mv_dlm.forecast` returns the other convention, ``1 + F' R_h F``,
    which is the predictive. The difference is exactly one, in either direction
    invisible in the output, so the two are kept apart and both are tested.
    """
    G, F, delta = args["G"], args["F"], args["delta_M"]
    m, C = args["s"][-1], args["S"][-1]
    W = ((1.0 - delta) / delta) * (G @ C @ G.T)

    def step(carry, _):
        m, C = carry
        a = G @ m
        R = G @ C @ G.T + W
        return (a, R), (a, R, F.T @ a, F.T @ R @ F)

    _, out = scan(step, (m, C), jnp.ones(h))
    return out


__all__ = ["mv_dlm", "var_design", "CovariancePath", "dlm_params", "dlm_forward",
           "dlm_back_sample", "dlm_forecast", "congruence",
           "component_discount_matrix", "seasonal_prior"]


def mv_forecast_bundle(models):
    """Stack several :class:`mv_dlm` members into an ``MVForecastBundle``.

    The bridge between this model and
    :func:`DLMAX.dlm_core.MVLogScore`: the members compete, the joint
    cross-series density scores them, and the existing two-level Allocator
    turns that into weights. Each member supplies its OWN ``Sigma_m`` -- a
    fast-discount member tracks harder, leaves smaller residuals and learns a
    tighter one, and ``log|Sigma_m|`` is what charges it for that.

    Every member must be at the same step and carry the same ``q``; a member
    one step ahead of the others would be scored against an observation it has
    already seen, which is not something to discover from a shape error later.
    """
    models = list(models)
    if not models:
        raise ValueError("mv_forecast_bundle needs at least one member")
    q = {m.q for m in models}
    if len(q) != 1:
        raise ValueError(f"members disagree on the number of series: {sorted(q)}")
    steps = {int(m._t) for m in models}
    if len(steps) != 1:
        raise ValueError(
            f"members are at different steps ({sorted(steps)}); they would be "
            "scored against different observations")
    loc, scale, chol = zip(*(m.predictive() for m in models))
    return MVForecastBundle(loc=jnp.stack(loc), scale=jnp.stack(scale),
                            chol_sigma=jnp.stack(chol))


def _spectral_radius_bound(A, squarings=12):
    """An upper bound on the spectral radius of ``A``, by repeated squaring.

    ``rho(A) <= ||A^m||^(1/m)`` for any norm, and the bound tightens to
    ``rho`` as ``m`` grows (Gelfand). With ``m = 2^squarings`` it needs only
    ``squarings`` matrix products; each iterate is renormalised and the scale
    kept in logs, so ``A^4096`` neither overflows nor underflows. Measured on
    random VAR companions it overstates ``rho`` by at most 0.034% at n = 12
    and 0.06% at n = 100 with the default 12.
    """
    tiny = jnp.finfo(A.dtype).tiny
    M, logs = A, jnp.zeros((), A.dtype)
    for _ in range(int(squarings)):
        nrm = jnp.maximum(jnp.linalg.norm(M), tiny)
        M = M / nrm
        logs = 2.0 * (logs + jnp.log(nrm))
        M = M @ M
    nrm = jnp.maximum(jnp.linalg.norm(M), tiny)
    return jnp.exp((jnp.log(nrm) + logs) / (2.0 ** int(squarings)))


def _is_stationary(theta, p_struct, n_lags, q, eps=AR_STATIONARITY_EPS):
    """Is a VAR coefficient draw stationary, with margin ``eps``?

    ``theta`` is ``(p, q)``: ``p_struct`` structural rows (the intercept), then
    the lag block, lag-major as :func:`var_design` lays it out, so equation
    ``i``'s coefficient on lag ``r`` of series ``j`` is
    ``theta[p_struct + (r-1) q + j, i]`` and ``B_r = theta[block r].T``. True
    when the companion's spectral radius, bounded above by
    :func:`_spectral_radius_bound`, is below ``1 - eps``.

    A bound rather than the exact radius because this runs per draw per
    simulated step: an eigendecomposition is O(n^3) per call, CPU-only in JAX,
    and ~14 us even at n = 12 -- untenable for a 25-variable VAR (n = 100).
    The bound is matrix products only and overstates the radius by at most
    ~0.06% at n = 100, so a draw within that sliver of ``1 - eps`` is counted
    explosive and no explosive draw is missed.
    """
    L = int(n_lags)
    B = jnp.swapaxes(theta[p_struct:].reshape(L, q, q), 1, 2)   # B[r] = (q, q)
    top = jnp.concatenate(list(B), axis=1)                      # (q, L q)
    comp = jnp.concatenate(
        [top, jnp.eye((L - 1) * q, L * q, dtype=theta.dtype)], axis=0)
    return _spectral_radius_bound(comp) < 1.0 - eps


def _matrix_normal(key, mean, root_left, root_right):
    """One draw from ``N(mean, (LL') (x) (RR'))`` for a ``(p, q)`` mean.

    ``Theta = mean + L Z R'`` with ``Z`` standard normal: the left root shapes
    the state dimension, the right root the series dimension, and the Kronecker
    structure is exactly that separability.

    ``root_left`` comes from :func:`DLMAX.smoother._sym_sqrt` rather than a
    Cholesky because the covariances here are routinely SINGULAR -- a seasonal
    dummy prior is rank-deficient by construction -- and ``cholesky`` returns
    NaN on those while the symmetric square root does not.
    """
    z = random.normal(key, mean.shape, dtype=mean.dtype)
    return mean + root_left @ z @ root_right.T
