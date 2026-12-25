"""The VAR design, and the guards that keep the filter and the forecast on it.

Three things, all about one fact: a VAR's design carries every series' lags,
and there are two places that must agree on how they are laid out -- the ``X``
the filter is built with, and the lag block :meth:`mv_dlm.forecast_sample`
rebuilds from its own draws.

:func:`var_design`
    ``(Y, n_lags) -> (Y_trim, X)``. Row ``i`` of ``X`` is the design for row
    ``i`` of ``Y_trim``, laid out LAG-MAJOR and MOST-RECENT-FIRST::

        Y_trim[i] = Y[i + L]
        X[i]      = [Y[i+L-1] (q values) , Y[i+L-2] (q values) , ... , Y[i] (q values)]

    which is exactly ``forecast_sample``'s ``lags.reshape(-1)`` with row 0 the
    most recent. The first ``L`` observations have no complete lag window and
    are dropped rather than padded: a zero-padded pre-sample is data the model
    never saw, fed to it as if it had.

    Why a helper at all: a SERIES-major ``X`` (series 1's lags, then series
    2's) filters without complaint and is exactly as good a regression. Only the
    forecast disagrees with it, by a finite, plausible amount -- measured at 0.2
    on a VAR(2) at h=1. With ``n_lags = 1`` the two layouts coincide, which is
    why every earlier test missed it; the tests here use ``n_lags >= 2``.

The exact posterior
    With every discount at 1 the model is conjugate Bayesian multivariate
    regression, so the filtered state is available in closed form::

        m_t = (C0^-1 + Z_t'Z_t)^-1 (C0^-1 m0 + Z_t'Y_t)
        C_t = (C0^-1 + Z_t'Z_t)^-1

    with ``Z_t`` the design rows up to ``t``. That pins the whole mean
    recursion to machine precision, cross-lags included, rather than recovering
    one own-lag coefficient to a tolerance.

A supplied covariance path must match the design
    ``mv_dlm(cov_path=..., X=...)`` previously took the path on trust. A path
    built for a different design -- or with a regressor tail for a model that
    has none, or vice versa -- recreates the defect 501418f fixed: gain from one
    design, innovation from another. The path carries ``R`` and ``Q``, and
    ``Q_t = 1 + F_t' R_t F_t`` must hold for the model's OWN ``F_t``, so the
    constructor can check it cheaply and refuse, naming ``cov_path``.
"""
import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from jax import random

from DLMAX import mvdlm
from DLMAX.mvdlm import (mv_dlm, congruence, var_design,
                         _build_covariance_path)

Q_SERIES = 3


def _simulate_var2(T=300, seed=0):
    """A VAR(2) with an intercept and genuine cross-lag structure, so a layout
    error cannot hide behind a diagonal or symmetric coefficient matrix."""
    B1 = np.array([[0.5, 0.2, 0.0], [0.0, 0.4, 0.1], [0.1, 0.0, 0.3]])
    B2 = np.array([[0.1, 0.0, -0.2], [0.2, 0.1, 0.0], [0.0, -0.1, 0.2]])
    c = np.array([0.3, -0.1, 0.2])
    rng = np.random.default_rng(seed)
    Y = np.zeros((T, Q_SERIES))
    for t in range(2, T):
        Y[t] = c + B1 @ Y[t - 1] + B2 @ Y[t - 2] + rng.normal(0, 1, Q_SERIES)
    return Y


def _var_model(Y, n_lags, C0=None, m0=None, **kw):
    """Intercept plus lag tail, all discounts 1: the conjugate case."""
    Yt, X = var_design(Y, n_lags)
    q = Y.shape[1]
    P = 1 + n_lags * q
    F = jnp.concatenate([jnp.ones((1, 1)), jnp.zeros((n_lags * q, 1))])
    C0 = jnp.eye(P) * 10.0 if C0 is None else jnp.asarray(C0)
    m0 = jnp.zeros((P, q)) if m0 is None else jnp.asarray(m0)
    m = mv_dlm(data=Yt, F=F, G=jnp.eye(P), m0=m0, C0=C0,
               V0=jnp.ones((1, q)), disc_mtx=congruence(jnp.ones(P)), X=X,
               **kw)
    return m, np.asarray(Yt), np.asarray(X), F, C0


# -- var_design -------------------------------------------------------------

def test_layout_is_lag_major_most_recent_first():
    """Written out by hand, entry by entry, on values that encode (t, j) --
    so a transposed or reversed block cannot coincide with the right one."""
    T, q, L = 7, 2, 3
    Y = np.array([[10.0 * t + j for j in range(q)] for t in range(T)])
    Yt, X = var_design(Y, L)
    Yt, X = np.asarray(Yt), np.asarray(X)
    assert Yt.shape == (T - L, q)
    assert X.shape == (T - L, L * q)
    for i in range(T - L):
        np.testing.assert_array_equal(Yt[i], Y[i + L])
        want = np.concatenate([Y[i + L - 1 - j] for j in range(L)])
        np.testing.assert_array_equal(X[i], want)
    # and concretely, the first row: y_2, y_1, y_0 for the target y_3
    np.testing.assert_array_equal(X[0], [20.0, 21.0, 10.0, 11.0, 0.0, 1.0])


def test_outputs_are_float64():
    Yt, X = var_design(np.arange(20).reshape(10, 2), 2)
    assert jnp.asarray(Yt).dtype == jnp.float64
    assert jnp.asarray(X).dtype == jnp.float64


@pytest.mark.parametrize("bad", [0, -1, 10, 12])
def test_refuses_a_lag_order_the_data_cannot_support(bad):
    """n_lags must be at least 1 and leave at least one row to fit."""
    with pytest.raises(ValueError, match="n_lags"):
        var_design(np.zeros((10, 2)), bad)


def test_refuses_a_one_dimensional_panel():
    """A single series must still be passed as (T, 1): silently treating a
    length-T vector as T series would build a nonsense design."""
    with pytest.raises(ValueError):
        var_design(np.zeros(10), 2)


def test_is_exported():
    assert "var_design" in mvdlm.__all__


# -- the exact posterior ----------------------------------------------------

def _exact_posterior(Z, Y, C0, m0):
    C0inv = np.linalg.inv(C0)
    C = np.linalg.inv(C0inv + Z.T @ Z)
    return C @ (C0inv @ m0 + Z.T @ Y), C


def test_filter_is_the_exact_conjugate_posterior():
    """Every discount at 1 makes the model conjugate regression, so the
    filtered mean is known in closed form at EVERY step -- cross-lags, both
    lags, and an informative non-zero prior mean included. A Minnesota-shaped
    C0 makes the prior matter, so a filter that ignored it would fail."""
    Y = _simulate_var2()
    L, q = 2, Q_SERIES
    P = 1 + L * q
    C0 = np.diag(np.concatenate([[100.0], np.full(q, 0.1), np.full(q, 0.025)]))
    m0 = np.random.default_rng(4).normal(0, 0.3, (P, q))
    m, Yt, X, _F, _C0 = _var_model(Y, L, C0=C0, m0=m0)
    _a, mm, _n, _s = m.scan_filter()
    mm = np.asarray(mm)
    Z = np.column_stack([np.ones(len(X)), X])
    for t in (0, 5, 100, len(Yt) - 1):
        m_exact, C_exact = _exact_posterior(Z[: t + 1], Yt[: t + 1], C0, m0)
        np.testing.assert_allclose(mm[t], m_exact, rtol=0, atol=1e-10,
                                   err_msg=f"m_t at t={t}")
        np.testing.assert_allclose(np.asarray(m.cov.C[t]), C_exact,
                                   rtol=0, atol=1e-10, err_msg=f"C_t at t={t}")


# -- forecast_sample agrees with the design ---------------------------------

@pytest.mark.parametrize("L", [2, 3])
def test_forecast_sample_continues_the_design_it_was_fitted_on(L):
    """THE layout gate. With C_T = 0 and a vanishing Sigma the simulation is
    deterministic, so its first two steps are known exactly: iterate the fitted
    VAR by hand, building each future design with var_design itself.

    A series-major X would pass the exact-posterior test -- it is just as good
    a regression -- and only the forecast would disagree with it. That is why
    this test exists, and why it uses n_lags >= 2, where the layouts differ.
    """
    Y = _simulate_var2()
    m, Yt, _X, _F, _C0 = _var_model(Y, L)
    m.scan_filter()
    m_T = np.asarray(m._filtered[1][-1])
    P = m_T.shape[0]
    tiny = jnp.eye(Q_SERIES) * 1e-10
    d = np.asarray(m.forecast_sample(
        h=2, sigma_tril=tiny, key=random.PRNGKey(0), n_lags=L, n_draws=3,
        state=(jnp.asarray(m_T), jnp.zeros((P, P)))))

    path = np.vstack([Y, np.zeros((1, Q_SERIES))])
    want = []
    for _ in range(2):
        _Yt, Xe = var_design(path, L)
        x_next = np.concatenate([[1.0], np.asarray(Xe)[-1]])
        y_next = x_next @ m_T
        want.append(y_next)
        path = np.vstack([path[:-1], y_next, np.zeros((1, Q_SERIES))])
    np.testing.assert_allclose(d.mean(axis=0), np.array(want),
                               rtol=0, atol=1e-7)


# -- a supplied covariance path must match the design -----------------------

def _pieces(T=60, L=2, seed=1):
    Y = _simulate_var2(T + L, seed=seed)
    Yt, X = var_design(Y, L)
    q = Q_SERIES
    P = 1 + L * q
    F = jnp.concatenate([jnp.ones((1, 1)), jnp.zeros((L * q, 1))])
    d = congruence(jnp.concatenate([jnp.array([0.99]), jnp.full(L * q, 0.995)]))
    kw = dict(F=F, G=jnp.eye(P), m0=jnp.zeros((P, q)), C0=jnp.eye(P) * 0.5,
              V0=jnp.ones((1, q)), disc_mtx=d)
    return np.asarray(Yt), np.asarray(X), kw


def test_a_matching_path_is_accepted_and_changes_nothing():
    """Supplying the path the constructor would have built must give BITWISE
    the same filter: the check reads the path, it does not alter it."""
    Yt, X, kw = _pieces()
    T = len(Yt)
    path = _build_covariance_path(T, kw["F"], kw["G"], kw["C0"],
                                  kw["disc_mtx"], X=X)
    a = mv_dlm(data=Yt, X=X, **kw)
    b = mv_dlm(data=Yt, X=X, cov_path=path, **kw)
    for u, v in zip(a.scan_filter(), b.scan_filter()):
        np.testing.assert_array_equal(np.asarray(u), np.asarray(v))


def test_a_longer_matching_path_is_accepted():
    """Reuse across a rolling origin is the path's purpose: one built over more
    steps than the data, whose leading rows match, must still be taken."""
    Yt, X, kw = _pieces()
    T = len(Yt)
    long_X = np.vstack([X, np.random.default_rng(9).normal(size=(5, X.shape[1]))])
    path = _build_covariance_path(T + 5, kw["F"], kw["G"], kw["C0"],
                                  kw["disc_mtx"], X=long_X)
    m = mv_dlm(data=Yt, X=X, cov_path=path, **kw)
    m.scan_filter()


def test_a_path_built_for_another_design_is_refused():
    Yt, X, kw = _pieces()
    T = len(Yt)
    other = X + np.random.default_rng(2).normal(0, 1, X.shape)
    path = _build_covariance_path(T, kw["F"], kw["G"], kw["C0"],
                                  kw["disc_mtx"], X=other)
    with pytest.raises(ValueError, match="cov_path"):
        mv_dlm(data=Yt, X=X, cov_path=path, **kw)


def test_a_path_with_a_tail_is_refused_for_a_model_without_one():
    Yt, X, kw = _pieces()
    T = len(Yt)
    path = _build_covariance_path(T, kw["F"], kw["G"], kw["C0"],
                                  kw["disc_mtx"], X=X)
    with pytest.raises(ValueError, match="cov_path"):
        mv_dlm(data=Yt, cov_path=path, **kw)


def test_a_path_without_a_tail_is_refused_for_a_model_with_one():
    """The original defect's own shape: an X-less path under an X-aware model."""
    Yt, X, kw = _pieces()
    T = len(Yt)
    path = _build_covariance_path(T, kw["F"], kw["G"], kw["C0"],
                                  kw["disc_mtx"])
    with pytest.raises(ValueError, match="cov_path"):
        mv_dlm(data=Yt, X=X, cov_path=path, **kw)


def test_a_constant_design_path_is_still_accepted():
    """The existing no-tail use -- BayesFR's -- must be untouched."""
    Yt, _X, kw = _pieces()
    T = len(Yt)
    path = _build_covariance_path(T, kw["F"], kw["G"], kw["C0"],
                                  kw["disc_mtx"])
    a = mv_dlm(data=Yt, **kw)
    b = mv_dlm(data=Yt, cov_path=path, **kw)
    for u, v in zip(a.scan_filter(), b.scan_filter()):
        np.testing.assert_array_equal(np.asarray(u), np.asarray(v))


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q", "-p", "no:randomly", "--tb=short"]))
