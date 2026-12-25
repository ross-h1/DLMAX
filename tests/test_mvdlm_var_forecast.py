"""Forecasting a VAR under the matrix-normal DLM, by simulation.

Why not iterated expectations
-----------------------------
**The Kronecker structure does not survive multi-step forecasting.** For a
VAR(1) with ``Theta`` known,

    Var(y_{t+2} | y_t, Theta) = Sigma + B Sigma B'      B = Theta_lag'

which is not a scalar multiple of ``Sigma``. So the predictive is ``Q_1 Sigma``
at one step and is **not** ``(x) Sigma`` from two steps on.

``uv_dlm``'s ``iterated_obs_forecast`` returns a SCALAR ``q_h`` per series, and
legitimately can: its series are independent and each carries its own lags. A
VAR's whole point is that they are coupled, so the analogue would have to carry
a full ``q x q`` predictive, and the coefficient-uncertainty term that
``_regressor_var_prop`` handles as ``(phi^2 + Var phi) * v`` would become a
matrix quadratic. Simulation carries all of that for free, by drawing
``Theta`` rather than propagating its moments.

``test_h2_is_not_proportional_to_Sigma`` measures how badly a scalar-``q_h``
implementation would be wrong, and the answer is: not subtly.

The gates
---------
1. **h=1 against closed form.** One step is the only place the two routes
   overlap: marginalising the draw over ``Theta_{t+1} ~ N(a, R (x) Sigma)``
   gives exactly ``N(F'a, (1 + F'RF) Sigma)``. So the simulation must converge
   to the analytic answer there, and does.

2. **h=2 with Theta FIXED.** Setting ``C_T = 0`` makes ``W = 0`` and the draw
   deterministic in ``Theta``, so the two-step answer is exactly
   ``Sigma + B Sigma B'`` with no approximation. This is the gate that catches
   a scalar-``q_h`` regression.

3. **Feedback alignment.** ``y_{t+k}`` must enter ``F_{t+k+1}``. Without it the
   simulation silently becomes a random walk about the last observed lags.

Tolerances here are Monte Carlo, not numerical: a sample covariance from N
draws converges as 1/sqrt(N), so these compare to a few percent with a fixed
seed rather than to machine precision. That is the honest bar for a simulation
and it is stated so nobody later tightens it and wonders why it flakes.
"""
import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from jax import random

from DLMAX.mvdlm import mv_dlm, congruence, _build_covariance_path

Q, T, N_LAGS = 3, 30, 1
P_STRUCT = 1
P = P_STRUCT + N_LAGS * Q
SIGMA = np.array([[1.0, 0.4, 0.2], [0.4, 1.5, 0.3], [0.2, 0.3, 0.8]])


@pytest.fixture(scope="module")
def var_model():
    """A VAR(1) with an intercept: design ``[1 ; y_{t-1}]``, common to every
    equation -- which is what makes the collapse valid."""
    rng = np.random.default_rng(1)
    Y = np.cumsum(rng.normal(0, 1, (T, Q)), axis=0) + 20.0
    X = np.vstack([np.zeros((1, Q)), Y[:-1]])          # the lag-1 design
    F = jnp.concatenate([jnp.ones((1, 1)), jnp.zeros((Q, 1))])
    G = jnp.eye(P)
    C0 = jnp.eye(P) * 0.1
    delta = congruence(jnp.concatenate([jnp.array([0.99]), jnp.full(Q, 0.995)]))
    # X goes to the CONSTRUCTOR. Assigning an X-aware covariance path onto a
    # model whose mean recursion still used the structural F was the original
    # defect: the gain A_t assumed F_t while the innovation did not, so the
    # tail states were driven by an error that did not belong to them. The
    # fixture built the model that way and these tests still passed, because
    # they assert properties of the SIMULATION and are conditional on whatever
    # Theta is -- so none of them could see it.
    m = mv_dlm(data=Y, F=F, G=G, m0=jnp.zeros((P, Q)), C0=C0,
               V0=jnp.ones((1, Q)), disc_mtx=delta, X=X)
    m.scan_filter()
    return m, np.asarray(Y), np.asarray(delta), np.asarray(G)


@pytest.fixture(scope="module")
def chol_sigma():
    return jnp.asarray(np.linalg.cholesky(SIGMA))


def test_the_filter_actually_fits_the_lag_coefficients():
    """The regression test the fixture could not provide before.

    Data generated with a KNOWN lag coefficient, so the filtered tail states
    have something to recover. Without F_t in the mean recursion the tail is
    either frozen at zero (no X in the covariance path) or driven to nonsense
    by a mismatched innovation (X in the path only) -- this pins that it now
    tracks the truth.
    """
    T_, q_, phi, c = 400, 2, 0.6, 4.0
    rng = np.random.default_rng(0)
    Y = np.zeros((T_, q_))
    Y[0] = c / (1 - phi)
    for t in range(1, T_):
        Y[t] = c + phi * Y[t - 1] + rng.normal(0, 0.2, q_)
    X = np.vstack([np.zeros((1, q_)), Y[:-1]])
    p_ = 1 + q_
    F = jnp.concatenate([jnp.ones((1, 1)), jnp.zeros((q_, 1))])
    d = congruence(jnp.concatenate([jnp.array([0.999]), jnp.full(q_, 0.999)]))
    m = mv_dlm(data=Y, F=F, G=jnp.eye(p_), m0=jnp.zeros((p_, q_)),
               C0=jnp.eye(p_) * 0.1, V0=jnp.ones((1, q_)), disc_mtx=d, X=X)
    _a, mm, _n, _s = m.scan_filter()
    own = np.asarray(mm)[-1][1:, :].diagonal()       # each series' own lag
    assert np.abs(own - phi).max() < 0.15, (
        f"fitted own-lag coefficients {own.round(3)} do not recover {phi}")


def test_forecast_projects_with_known_future_regressors():
    """The case that IS supported: genuinely exogenous regressors whose future
    values the caller knows. The projection uses F_{t+j} = [F_struct ; x_{t+j}]
    and so must respond to what those values are.

    A constant future design is compared against folding that constant into F
    and projecting the structural way -- two routes to one model, by different
    code paths, exactly the oracle used for the covariance path.
    """
    T_, q_, h_ = 30, 2, 5
    rng = np.random.default_rng(3)
    Y = np.cumsum(rng.normal(0, 1, (T_, q_)), axis=0) + 10.0
    X = rng.normal(size=(T_, q_))
    p_ = 1 + q_
    F = jnp.concatenate([jnp.ones((1, 1)), jnp.zeros((q_, 1))])
    d = congruence(jnp.concatenate([jnp.array([0.99]), jnp.full(q_, 0.995)]))
    kw = dict(data=Y, G=jnp.eye(p_), m0=jnp.zeros((p_, q_)),
              C0=jnp.eye(p_) * 0.1, V0=jnp.ones((1, q_)), disc_mtx=d)
    m = mv_dlm(F=F, X=X, **kw)
    m.scan_filter()

    # a DIFFERENT future design must give a different forecast
    Xa = np.tile(np.array([0.5, -0.2]), (h_, 1))
    Xb = np.tile(np.array([2.0, 1.5]), (h_, 1))
    fa = np.asarray(m.forecast(h=h_, X_future=Xa).loc)
    fb = np.asarray(m.forecast(h=h_, X_future=Xb).loc)
    assert not np.allclose(fa, fb), "the future design is not reaching the projection"

    # and a CONSTANT future design equals folding that constant into F
    state = (m._filtered[1][-1], m.cov.C[-1])
    folded = mv_dlm(F=jnp.concatenate([jnp.ones((1, 1)),
                                       jnp.asarray(Xa[0]).reshape(q_, 1)]), **kw)
    ref = np.asarray(folded.forecast(h=h_, state=state).loc)
    np.testing.assert_allclose(fa, ref, rtol=1e-12, atol=1e-12)


def test_forecast_refuses_a_mismatched_future_design():
    T_, q_ = 20, 2
    rng = np.random.default_rng(6)
    Y = np.cumsum(rng.normal(0, 1, (T_, q_)), axis=0) + 10.0
    X = rng.normal(size=(T_, q_))
    p_ = 1 + q_
    F = jnp.concatenate([jnp.ones((1, 1)), jnp.zeros((q_, 1))])
    d = congruence(jnp.concatenate([jnp.array([0.99]), jnp.full(q_, 0.995)]))
    m = mv_dlm(data=Y, F=F, G=jnp.eye(p_), m0=jnp.zeros((p_, q_)),
               C0=jnp.eye(p_) * 0.1, V0=jnp.ones((1, q_)), disc_mtx=d, X=X)
    m.scan_filter()
    with pytest.raises(ValueError, match="X_future must be"):
        m.forecast(h=4, X_future=np.zeros((3, q_)))        # wrong horizon
    with pytest.raises(ValueError, match="X_future must be"):
        m.forecast(h=4, X_future=np.zeros((4, q_ + 1)))    # wrong width


def test_forecast_refuses_a_future_design_it_has_nowhere_to_put():
    """A model with no tail cannot use X_future; silently ignoring it would
    leave the caller believing their regressors were applied."""
    T_, q_ = 20, 2
    rng = np.random.default_rng(8)
    Y = np.cumsum(rng.normal(0, 1, (T_, q_)), axis=0) + 10.0
    F = jnp.ones((1, 1))
    m = mv_dlm(data=Y, F=F, G=jnp.eye(1), m0=jnp.zeros((1, q_)),
               C0=jnp.eye(1) * 0.1, V0=jnp.ones((1, q_)),
               disc_mtx=jnp.ones((1, 1)))
    m.scan_filter()
    with pytest.raises(ValueError, match="nothing to put it in"):
        m.forecast(h=3, X_future=np.zeros((3, 2)))


def test_forecast_refuses_a_model_with_unknown_future_regressors():
    """``forecast`` projects with a fixed design. With a regressor tail it does
    not know the future design, and quietly reusing the structural F would give
    finite, plausible numbers from the wrong model -- the same class of silent
    error. Simulation (``forecast_sample``) is the supported route."""
    T_, q_ = 30, 2
    rng = np.random.default_rng(2)
    Y = np.cumsum(rng.normal(0, 1, (T_, q_)), axis=0) + 10.0
    X = np.vstack([np.zeros((1, q_)), Y[:-1]])
    p_ = 1 + q_
    F = jnp.concatenate([jnp.ones((1, 1)), jnp.zeros((q_, 1))])
    d = congruence(jnp.concatenate([jnp.array([0.99]), jnp.full(q_, 0.995)]))
    m = mv_dlm(data=Y, F=F, G=jnp.eye(p_), m0=jnp.zeros((p_, q_)),
               C0=jnp.eye(p_) * 0.1, V0=jnp.ones((1, q_)), disc_mtx=d, X=X)
    m.scan_filter()
    with pytest.raises(ValueError, match="forecast_sample"):
        m.forecast(h=3)


def test_shape_and_determinism(var_model, chol_sigma):
    m, _Y, _d, _G = var_model
    kw = dict(h=4, sigma_tril=chol_sigma, n_lags=N_LAGS, n_draws=7)
    a = np.asarray(m.forecast_sample(key=random.PRNGKey(0), **kw))
    b = np.asarray(m.forecast_sample(key=random.PRNGKey(0), **kw))
    c = np.asarray(m.forecast_sample(key=random.PRNGKey(1), **kw))
    assert a.shape == (7, 4, Q)
    np.testing.assert_array_equal(a, b)          # same key, same draws
    assert not np.allclose(a, c)                 # different key, different draws
    assert np.all(np.isfinite(a))


def test_h1_converges_to_the_closed_form_predictive(var_model, chol_sigma):
    """The one place simulation and closed form overlap, so the only place the
    simulation can be checked against an exact answer with Theta random."""
    m, Y, delta, G = var_model
    N = 60_000
    d = np.asarray(m.forecast_sample(h=1, sigma_tril=chol_sigma,
                                     key=random.PRNGKey(0), n_lags=N_LAGS,
                                     n_draws=N))
    C_T = np.asarray(m.cov.C[-1])
    R1 = (G @ C_T @ G.T) / delta
    F1 = np.concatenate([np.asarray(m.F).reshape(P)[:P_STRUCT], Y[-1]])
    Q1 = 1.0 + F1 @ R1 @ F1
    want = Q1 * SIGMA
    got = np.cov(d[:, 0, :].T)
    assert np.abs(got - want).max() / np.abs(want).max() < 0.05


def test_h2_with_fixed_theta_matches_Sigma_plus_B_Sigma_Bt(var_model,
                                                           chol_sigma):
    """THE gate. With ``C_T = 0`` the draw is deterministic in Theta, so the
    two-step covariance is exactly ``Sigma + B Sigma B'`` -- no approximation,
    nothing to hide behind."""
    m, _Y, _d, _G = var_model
    m_T = m._filtered[1][-1]
    state = (m_T, jnp.zeros((P, P)))
    N = 80_000
    d = np.asarray(m.forecast_sample(h=2, sigma_tril=chol_sigma,
                                     key=random.PRNGKey(7), n_lags=N_LAGS,
                                     n_draws=N, state=state))
    B = np.asarray(m_T)[P_STRUCT:, :].T
    for step, want in ((0, SIGMA), (1, SIGMA + B @ SIGMA @ B.T)):
        got = np.cov(d[:, step, :].T)
        rel = np.abs(got - want).max() / np.abs(want).max()
        assert rel < 0.05, f"h={step+1}: {rel:.2%}"


def test_h2_is_not_proportional_to_Sigma(var_model, chol_sigma):
    """The property that rules out the cheap implementation.

    A scalar-``q_h`` model returns ``q_h Sigma``, which would run cleanly and
    look reasonable. Here the entrywise ratio of the true two-step covariance
    to Sigma spans a factor of several, so the cheap form is not a mild
    approximation -- it is a different answer.
    """
    m, _Y, _d, _G = var_model
    # A CONSTRUCTED lag block, not the fitted one. The fixture's data is a
    # random walk, so a correctly fitted VAR has B ~ I -- and then
    # Sigma + B Sigma B' ~ 2 Sigma really IS proportional to Sigma, so the
    # property this test exists to demonstrate does not hold there. It needs a
    # B that is not near-scalar, and saying so explicitly is better than
    # depending on whatever the filter happens to have fitted.
    #
    # (This test previously used the fitted state and passed only because the
    # filter was wrong: with F_t missing from the mean recursion the tail
    # coefficients were driven by a mismatched innovation to large anisotropic
    # values, which supplied the spread by accident.)
    theta = jnp.asarray(np.vstack([
        np.zeros((P_STRUCT, Q)),
        np.diag([0.2, 0.9, 0.5])[:Q, :Q],
    ]))
    d = np.asarray(m.forecast_sample(h=2, sigma_tril=chol_sigma,
                                     key=random.PRNGKey(7), n_lags=N_LAGS,
                                     n_draws=80_000,
                                     state=(theta, jnp.zeros((P, P)))))
    got2 = np.cov(d[:, 1, :].T)
    ratio = got2 / SIGMA
    assert ratio.max() / ratio.min() > 1.5, (
        "the two-step covariance is proportional to Sigma, which would mean "
        "the Kronecker structure survived -- it must not")
    # and quantify what the cheap form would cost
    scalar_qh = (np.trace(got2) / np.trace(SIGMA)) * SIGMA
    assert np.abs(got2 - scalar_qh).max() / np.abs(got2).max() > 0.1


def test_the_simulation_feeds_its_own_draws_forward(var_model, chol_sigma):
    """``y_{t+k}`` must enter ``F_{t+k+1}``. Without the feedback the process
    stays anchored to the last observed lags and the predictive variance stops
    growing -- finite, smooth, and wrong."""
    m, _Y, _d, _G = var_model
    d = np.asarray(m.forecast_sample(h=5, sigma_tril=chol_sigma,
                                     key=random.PRNGKey(3), n_lags=N_LAGS,
                                     n_draws=20_000))
    v = [np.cov(d[:, k, :].T).trace() for k in range(5)]
    assert v[-1] > v[0] * 1.5, (
        f"predictive variance barely grew over the horizon ({v}); the draws "
        "are probably not being fed back into the design")


def test_seed_lags_are_most_recent_first(var_model, chol_sigma):
    """Row 0 is ``y_T``, matching DLMAX's format_seed_lag_yts convention. A
    reversed seed is a plausible-looking wrong answer, so the default is
    compared against the explicit form."""
    m, Y, _d, _G = var_model
    kw = dict(h=2, sigma_tril=chol_sigma, key=random.PRNGKey(5),
              n_lags=N_LAGS, n_draws=64)
    default = np.asarray(m.forecast_sample(**kw))
    explicit = np.asarray(m.forecast_sample(seed_lags=Y[-N_LAGS:][::-1], **kw))
    np.testing.assert_allclose(default, explicit, rtol=0, atol=0)


def test_asking_for_means_leaves_the_draws_bitwise_unchanged(var_model, chol_sigma):
    m, _Y, _d, _G = var_model
    kw = dict(h=4, sigma_tril=chol_sigma, key=random.PRNGKey(11),
              n_lags=N_LAGS, n_draws=64)
    plain = np.asarray(m.forecast_sample(**kw))
    draws, means = m.forecast_sample(return_means=True, **kw)
    np.testing.assert_array_equal(np.asarray(draws), plain)
    assert np.asarray(means).shape == plain.shape


def test_draws_are_means_plus_observation_noise(var_model, chol_sigma):
    """draw - mean is exactly the observation noise L eps: N(0, Sigma) at every
    step, whatever the coefficient uncertainty."""
    m, _Y, _d, _G = var_model
    draws, means = m.forecast_sample(h=3, sigma_tril=chol_sigma,
                                     key=random.PRNGKey(12), n_lags=N_LAGS,
                                     n_draws=60_000, return_means=True)
    e = np.asarray(draws) - np.asarray(means)
    for k in range(3):
        assert np.abs(e[:, k].mean(axis=0)).max() < 0.03
        rel = np.abs(np.cov(e[:, k].T) - SIGMA).max() / np.abs(SIGMA).max()
        assert rel < 0.03, f"step {k + 1}: {rel:.2%}"


def test_each_mean_is_built_from_the_previous_DRAW(var_model, chol_sigma):
    """The alignment gate. With C_T = 0 the coefficients are fixed at m_T, so
    the step-2 mean must be exactly m_T' [F_struct ; y_{T+1}] with y_{T+1} the
    path's own step-1 DRAW. Building it from the step-1 mean instead would
    return a smooth, plausible and wrong density."""
    m, Y, _d, _G = var_model
    m_T = np.asarray(m._filtered[1][-1])
    draws, means = m.forecast_sample(
        h=2, sigma_tril=chol_sigma, key=random.PRNGKey(13), n_lags=N_LAGS,
        n_draws=50, state=(jnp.asarray(m_T), jnp.zeros((P, P))),
        return_means=True)
    draws, means = np.asarray(draws), np.asarray(means)
    F_struct = np.asarray(m.F).reshape(P)[:P_STRUCT]
    first = np.concatenate([F_struct, Y[-1]]) @ m_T
    np.testing.assert_allclose(means[:, 0], np.broadcast_to(first, (50, Q)),
                               rtol=0, atol=1e-12)
    F2 = np.column_stack([np.broadcast_to(F_struct, (50, P_STRUCT)), draws[:, 0]])
    np.testing.assert_allclose(means[:, 1], F2 @ m_T, rtol=0, atol=1e-12)


def test_the_mixture_density_is_the_h1_predictive(var_model, chol_sigma):
    """What the means are for. The mixture (1/N) sum_i N(y; mean_i, Sigma)
    must reproduce the closed-form h=1 predictive N(F'a, Q_1 Sigma) -- in the
    TAIL too, 3.5 predictive sd out, where the draws themselves are sparse."""
    from scipy.stats import norm
    m, Y, delta, G = var_model
    N = 40_000
    _draws, means = m.forecast_sample(h=1, sigma_tril=chol_sigma,
                                      key=random.PRNGKey(14), n_lags=N_LAGS,
                                      n_draws=N, return_means=True)
    mu = np.asarray(means)[:, 0]                              # (N, q)
    m_T = np.asarray(m._filtered[1][-1])
    C_T = np.asarray(m.cov.C[-1])
    F1 = np.concatenate([np.asarray(m.F).reshape(P)[:P_STRUCT], Y[-1]])
    f = F1 @ (G @ m_T)
    Q1 = 1.0 + F1 @ ((G @ C_T @ G.T) / delta) @ F1
    for j in range(Q):
        sd_obs = np.sqrt(SIGMA[j, j])
        sd_pred = np.sqrt(Q1 * SIGMA[j, j])
        for c in (0.0, 1.0, 3.5):
            y = f[j] + c * sd_pred
            comp = norm.logpdf(y, mu[:, j], sd_obs)
            mix = np.logaddexp.reduce(comp) - np.log(N)
            want = norm.logpdf(y, f[j], sd_pred)
            assert abs(mix - want) < 0.02, (j, c, mix, want)


def test_passing_the_default_W_explicitly_changes_nothing(var_model, chol_sigma):
    """W= is an override, not a second code path: handing over the very W the
    discount would have built must give bitwise the same draws."""
    m, _Y, delta, G = var_model
    C_T = np.asarray(m.cov.C[-1])
    W = ((1.0 - delta) / delta) * (G @ C_T @ G.T)
    kw = dict(h=4, sigma_tril=chol_sigma, key=random.PRNGKey(21),
              n_lags=N_LAGS, n_draws=64)
    np.testing.assert_array_equal(np.asarray(m.forecast_sample(**kw)),
                                  np.asarray(m.forecast_sample(W=jnp.asarray(W), **kw)))


def test_an_explicit_W_sets_the_one_step_predictive(var_model, chol_sigma):
    """With an explicit W the h=1 predictive is N(F'G m_T, (1 + F'(G C_T G'
    + W) F) Sigma). A W unrelated to the discount -- here (1 - d) K for a
    fixed K -- must be what the simulation uses, checked through the mixture
    density against that closed form."""
    from scipy.stats import norm
    m, Y, _delta, G = var_model
    K = np.diag(np.linspace(0.5, 2.0, P))
    W = 0.02 * K
    N = 40_000
    _d, means = m.forecast_sample(h=1, sigma_tril=chol_sigma, key=random.PRNGKey(22),
                                  n_lags=N_LAGS, n_draws=N, W=jnp.asarray(W),
                                  return_means=True)
    mu = np.asarray(means)[:, 0]
    m_T, C_T = np.asarray(m._filtered[1][-1]), np.asarray(m.cov.C[-1])
    F1 = np.concatenate([np.asarray(m.F).reshape(P)[:P_STRUCT], Y[-1]])
    f = F1 @ (G @ m_T)
    Q1 = 1.0 + F1 @ (G @ C_T @ G.T + W) @ F1
    W_disc = ((1.0 - np.asarray(_delta)) / np.asarray(_delta)) * (G @ C_T @ G.T)
    Q1_disc = 1.0 + F1 @ (G @ C_T @ G.T + W_disc) @ F1
    for j in range(Q):
        for c in (0.0, 3.0):
            y = f[j] + c * np.sqrt(Q1 * SIGMA[j, j])
            comp = norm.pdf(y, mu[:, j], np.sqrt(SIGMA[j, j]))
            mix = np.log(comp.mean())
            # The mixture's own Monte Carlo error, in log units (delta method):
            # the tolerance is earned from the draws, not guessed.
            se = comp.std() / (np.sqrt(N) * comp.mean())
            assert abs(mix - norm.logpdf(y, f[j], np.sqrt(Q1 * SIGMA[j, j]))) < 4 * se, (j, c, se)
            # and the discount's W would have been told apart, by a wide margin
            wrong = norm.logpdf(y, f[j], np.sqrt(Q1_disc * SIGMA[j, j]))
            assert abs(mix - wrong) > 8 * se, (j, c, mix, wrong, se)


def test_a_zero_W_holds_theta_at_its_draw(var_model, chol_sigma):
    """W = 0 and C_T = 0: no evolution and no origin uncertainty, so the
    two-step covariance is exactly Sigma + B Sigma B' -- whatever the discount
    would have said."""
    m, _Y, _d, _G = var_model
    theta = jnp.asarray(np.vstack([np.zeros((P_STRUCT, Q)), np.diag([0.2, 0.9, 0.5])]))
    d = np.asarray(m.forecast_sample(h=2, sigma_tril=chol_sigma, key=random.PRNGKey(23),
                                     n_lags=N_LAGS, n_draws=80_000, W=jnp.zeros((P, P)),
                                     state=(theta, jnp.zeros((P, P)))))
    B = np.asarray(theta)[P_STRUCT:].T
    got = np.cov(d[:, 1].T)
    want = SIGMA + B @ SIGMA @ B.T
    assert np.abs(got - want).max() / np.abs(want).max() < 0.05


def test_a_W_of_the_wrong_shape_is_refused(var_model, chol_sigma):
    m, _Y, _d, _G = var_model
    with pytest.raises(ValueError, match="W must be"):
        m.forecast_sample(h=2, sigma_tril=chol_sigma, key=random.PRNGKey(0),
                          n_lags=N_LAGS, n_draws=2, W=jnp.eye(P + 1))


def _explosive_theta(q=3, L=2, rho=1.2, seed=0):
    """An intercept row plus a lag block whose companion radius is exactly rho."""
    rng = np.random.default_rng(seed)
    blocks = rng.normal(0, 0.3, (L, q, q))                # [r, j, i]
    theta = np.vstack([rng.normal(0, 1, (1, q)), blocks.reshape(L * q, q)])
    r0, _ = _companion_radius(theta, 1, L, q)
    # rescale roots to exactly rho using the same identity the function relies on
    c = rho / r0
    theta[1:] = (blocks * (c ** np.arange(1, L + 1))[:, None, None]).reshape(L * q, q)
    return theta


def _companion_radius(theta, p_struct, L, q):
    B = np.swapaxes(np.asarray(theta)[p_struct:].reshape(L, q, q), 1, 2)
    comp = np.zeros((L * q, L * q))
    comp[:q] = np.concatenate(list(B), axis=1)
    comp[q:, :-q] = np.eye((L - 1) * q)
    return np.abs(np.linalg.eigvals(comp)).max(), np.sort_complex(np.linalg.eigvals(comp))


@pytest.mark.parametrize("rho, want", [(1.2, False), (1.0, False), (0.9995, False),
                                       (0.99, True), (0.8, True)])
def test_is_stationary_uses_the_margin(rho, want):
    """0.9995 is inside the unit circle but within eps = 1e-3 of it: counted
    explosive, like the univariate guard. 0.99 must pass -- the bound's
    tightness is what keeps near-unit-root draws."""
    from DLMAX.mvdlm import _is_stationary
    theta = _explosive_theta(3, 2, rho=rho)
    assert bool(_is_stationary(jnp.asarray(theta), 1, 2, 3)) is want


@pytest.mark.parametrize("n_series, L", [(3, 4), (25, 4)])
def test_the_spectral_radius_bound_is_an_upper_bound_and_tight(n_series, L):
    """Never below rho -- a missed explosive draw is the failure that matters
    -- and within 0.1% above it, at the small VAR's size and KK's large one."""
    from DLMAX.mvdlm import _spectral_radius_bound
    rng = np.random.default_rng(5)
    n = n_series * L
    for _ in range(40):
        comp = np.zeros((n, n))
        comp[:n_series] = rng.normal(0, 1.1 / np.sqrt(n), (n_series, n))
        comp[n_series:, :-n_series] = np.eye(n - n_series)
        rho = np.abs(np.linalg.eigvals(comp)).max()
        b = float(_spectral_radius_bound(jnp.asarray(comp)))
        assert rho * (1 - 1e-12) <= b <= rho * 1.001, (rho, b)


def test_asking_for_the_flag_leaves_draws_and_means_bitwise_unchanged(var_model, chol_sigma):
    m, _Y, _d, _G = var_model
    kw = dict(h=4, sigma_tril=chol_sigma, key=random.PRNGKey(31),
              n_lags=N_LAGS, n_draws=64)
    d0, m0 = m.forecast_sample(return_means=True, **kw)
    d1, m1, ok = m.forecast_sample(return_means=True, return_stationary=True, **kw)
    np.testing.assert_array_equal(np.asarray(d0), np.asarray(d1))
    np.testing.assert_array_equal(np.asarray(m0), np.asarray(m1))
    d2, ok2 = m.forecast_sample(return_stationary=True, **kw)
    np.testing.assert_array_equal(np.asarray(d0), np.asarray(d2))
    assert np.asarray(ok).shape == (64,) and np.asarray(ok).dtype == bool
    np.testing.assert_array_equal(np.asarray(ok), np.asarray(ok2))


def test_a_fixed_explosive_theta_is_flagged_and_a_stable_one_is_not(var_model, chol_sigma):
    """With C_T = 0 and W = 0 every path carries the same Theta, so the flag
    must be all False for a radius-1.2 VAR and all True for a stable one."""
    m, _Y, _d, _G = var_model
    base = dict(h=5, sigma_tril=chol_sigma, key=random.PRNGKey(33), n_lags=N_LAGS,
                n_draws=50, W=jnp.zeros((P, P)), return_stationary=True)
    bad = _explosive_theta(Q, N_LAGS, rho=1.2, seed=3)
    good = np.vstack([np.zeros((P_STRUCT, Q)), np.diag([0.2, 0.5, -0.3])])
    _, ok_bad = m.forecast_sample(state=(jnp.asarray(bad), jnp.zeros((P, P))), **base)
    _, ok_good = m.forecast_sample(state=(jnp.asarray(good), jnp.zeros((P, P))), **base)
    assert not np.asarray(ok_bad).any()
    assert np.asarray(ok_good).all()


def test_rejecting_flagged_paths_removes_the_ones_that_explode(var_model, chol_sigma):
    """The fixture's data are random walks, so its fitted VAR sits near a unit
    root and coefficient draws straddle it: a real mix of flags. Over 40 steps
    the flagged paths are the ones that run away."""
    m, _Y, _d, _G = var_model
    d, ok = m.forecast_sample(h=40, sigma_tril=chol_sigma, key=random.PRNGKey(34),
                              n_lags=N_LAGS, n_draws=2000, return_stationary=True)
    d, ok = np.asarray(d), np.asarray(ok)
    assert 0.05 < ok.mean() < 0.95, ok.mean()
    spread = lambda x: np.abs(x[:, -1] - np.median(x[:, -1], axis=0)).max()
    assert spread(d[~ok]) > 3 * spread(d[ok])


def test_a_tail_too_wide_for_the_state_is_refused(var_model, chol_sigma):
    """A VAR's design carries EVERY series' lags, so the tail is n_lags * q.
    Asking for more lags than the state can hold is a modelling error, not a
    shape to be broadcast around."""
    m, _Y, _d, _G = var_model
    with pytest.raises(ValueError, match="n_lags"):
        m.forecast_sample(h=2, sigma_tril=chol_sigma, key=random.PRNGKey(0),
                          n_lags=5, n_draws=2)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q", "-p", "no:randomly", "--tb=short"]))
