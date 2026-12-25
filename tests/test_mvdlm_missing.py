"""``mv_dlm.fwd_filter`` with missing data, opt-in.

Default behaviour is unchanged in spirit and stricter in fact: a non-finite
``yt`` is refused (it used to propagate NaN silently), and ``scan_filter`` and
the constructor's ``data`` refuse it as before. With
``missing="conditional_mean"`` (or ``"forecast"``):

* a step with NO series observed is the exact update -- means evolve, the
  shared covariance takes ``C_t = R_t``, nothing is learnt;
* a partly observed step fills the gap with ``E[y_m | y_o]`` and learns the
  scale and ``Sigma`` from the expected sufficient statistic.

What is pinned:

* complete data is bitwise unaffected by opting in;
* an empty step leaves the means at ``a_t`` and inflates ``C`` to ``R_t``, and
  matches ``uv_dlm``'s own missing-observation handling;
* a missing series uncorrelated with the rest keeps its scale exactly, the
  ``(n + 1) / n`` rule;
* the fill is the conditional mean: with a known, correlated ``Sigma`` the
  filled value is ``f_m + Sigma_mo Sigma_oo^-1 (y_o - f_o)``;
* learning ``Sigma`` with scattered gaps stays positive definite and tracks
  the truth, where skipping incomplete steps would barely learn at all.
"""
import os
import warnings

import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from DLMAX.mvdlm import mv_dlm

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


@pytest.fixture(scope="module", params=["M4", "M12"])
def oracle(request):
    return np.load(os.path.join(FIXTURES, f"oracle_qw_{request.param}.npz"))


def _model(o, Y=None, **kw):
    Y = np.asarray(o["in_Y"]) if Y is None else Y
    return mv_dlm(data=Y, F=o["in_F"], G=o["in_G"], m0=o["in_m0"],
                  C0=o["in_C0"], V0=o["in_V0"], disc_mtx=o["in_delta_M"], **kw)


def _local_level(q, T=0, **kw):
    return mv_dlm(data=np.zeros((T, q)), F=np.ones((1, 1)), G=np.eye(1),
                  m0=np.zeros((1, q)), C0=np.eye(1), V0=np.ones((1, q)),
                  disc_mtx=np.full((1, 1), 0.95), **kw)


# --------------------------------------------------------------------------
# the default refuses, and opting in costs nothing on complete data
# --------------------------------------------------------------------------

def test_a_gap_is_refused_by_default(oracle):
    m = _model(oracle)
    y = np.array(oracle["in_Y"][0], copy=True)
    y[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        m.fwd_filter(y)


def test_an_unknown_mode_is_refused(oracle):
    with pytest.raises(ValueError, match="missing must be one of"):
        _model(oracle, missing="impute")


@pytest.mark.parametrize("mode", ["conditional_mean", "forecast"])
def test_opting_in_is_bitwise_free_on_complete_data(oracle, mode):
    a, b = _model(oracle), _model(oracle, missing=mode)
    for y in oracle["in_Y"]:
        fa, fb = a.fwd_filter(y), b.fwd_filter(y)
        np.testing.assert_array_equal(np.asarray(fa.loc), np.asarray(fb.loc))
        np.testing.assert_array_equal(np.asarray(fa.var), np.asarray(fb.var))
    for x, z in zip(a._carry, b._carry):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(z))


# --------------------------------------------------------------------------
# no series observed: the exact update
# --------------------------------------------------------------------------

def test_an_empty_step_evolves_the_mean_and_inflates_C(oracle):
    Y = np.asarray(oracle["in_Y"])
    m = _model(oracle, missing="conditional_mean")
    for y in Y[:10]:
        m.fwd_filter(y)
    m_prev, n_prev, s_prev = m._carry
    C_prev = np.asarray(m._C_now)
    m.fwd_filter(np.full(Y.shape[1], np.nan))
    G, D = np.asarray(oracle["in_G"]), np.asarray(oracle["in_delta_M"])
    np.testing.assert_allclose(np.asarray(m._carry[0]), G @ np.asarray(m_prev),
                               rtol=1e-13, atol=1e-13)
    assert m._carry[1] == n_prev
    np.testing.assert_array_equal(np.asarray(m._carry[2]), np.asarray(s_prev))
    R = (G @ C_prev @ G.T) / D
    np.testing.assert_allclose(np.asarray(m._C_now), R, rtol=1e-10, atol=1e-12)


def test_an_empty_step_matches_uv_dlm_on_a_single_series():
    """q = 1: no cross-series structure is involved, so the matrix-normal model
    must agree with uv_dlm's own missing-observation branch, gap included."""
    from DLMAX.dlm_core import uv_dlm
    from DLMAX.ffs import devices
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(size=60))
    y[[10, 11, 12, 30]] = np.nan
    mv = _local_level(1, missing="conditional_mean")
    uv = uv_dlm(series_ids=[0], F=jnp.ones(1), G=jnp.eye(1), m0=jnp.zeros((1, 1)),
                C0=jnp.eye(1)[None], V0=jnp.ones(1), nu0=jnp.ones(1),
                disc_rates_norm=jnp.ones(1), disc_rates_damped=jnp.full(1, 0.95),
                variance_disc=1.0, variance_power=1.0,
                device=devices.host_device, adapt=None, n_regressors=0)
    for t in range(len(y)):
        a = np.asarray(mv.fwd_filter(np.array([y[t]])).loc)
        b = np.asarray(uv.fwd_filter(jnp.array([y[t]])).loc)
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12, err_msg=f"t={t}")


def test_after_an_empty_step_the_cached_path_is_not_read(oracle):
    Y = np.asarray(oracle["in_Y"])
    m = _model(oracle, missing="conditional_mean")
    m.cov                                          # build the cache
    m.fwd_filter(np.full(Y.shape[1], np.nan))
    assert m._off_path and not m._cached()
    m.fwd_filter(Y[1])
    assert not np.allclose(np.asarray(m._C_now), np.asarray(m.cov.C[1]))


# --------------------------------------------------------------------------
# partly observed: the fill and the expected statistic
# --------------------------------------------------------------------------

def test_an_uncorrelated_missing_series_keeps_its_scale():
    """Sigma diagonal (no learning), series 1 missing: its scale is unchanged
    while n counts the step -- the (n + 1) / n rule. Observed series update as
    if the step were complete."""
    rng = np.random.default_rng(1)
    Y = rng.normal(size=(30, 3)) * np.array([1.0, 3.0, 0.5])
    a = _local_level(3, missing="conditional_mean")
    b = _local_level(3, missing="conditional_mean")
    for y in Y[:20]:
        a.fwd_filter(y); b.fwd_filter(y)
    y = Y[20].copy()
    a.fwd_filter(y)
    s_before = np.asarray(b._carry[2]).copy()
    y[1] = np.nan
    with pytest.warns(UserWarning, match="overconfident"):
        b.fwd_filter(y)
    s_after = np.asarray(b._carry[2])
    np.testing.assert_allclose(s_after[0, 1], s_before[0, 1], rtol=1e-14)
    np.testing.assert_allclose(s_after[0, [0, 2]], np.asarray(a._carry[2])[0, [0, 2]],
                               rtol=1e-14)
    assert b._carry[1] == a._carry[1]


def test_the_fill_is_the_conditional_mean_under_a_correlated_sigma():
    q = 3
    Sig = np.array([[1.0, 0.8, 0.3], [0.8, 1.0, 0.5], [0.3, 0.5, 1.0]])
    m = _local_level(q, missing="conditional_mean", delta_sigma=1.0,
                     n0=1e6, S0=Sig)               # Sigma effectively known
    rng = np.random.default_rng(2)
    L = np.linalg.cholesky(Sig)
    for _ in range(5):
        m.fwd_filter(L @ rng.normal(size=q))
    loc_before = np.asarray(m.predictive()[0])
    Sig_now = np.asarray(m.sigma_scale_now)
    y = np.array([1.5, np.nan, -0.4])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m.fwd_filter(y)
    o, mi = [0, 2], [1]
    want = loc_before[mi] + Sig_now[np.ix_(mi, o)] @ np.linalg.solve(
        Sig_now[np.ix_(o, o)], y[o] - loc_before[o])
    np.testing.assert_allclose(np.asarray(m._y_seen[-1])[mi], want, rtol=1e-12)


def test_forecast_mode_fills_with_the_forecast():
    q = 3
    Sig = np.array([[1.0, 0.8, 0.3], [0.8, 1.0, 0.5], [0.3, 0.5, 1.0]])
    m = _local_level(q, missing="forecast", delta_sigma=1.0, n0=1e6, S0=Sig)
    m.fwd_filter(np.array([0.2, 0.1, -0.3]))
    f = np.asarray(m.predictive()[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m.fwd_filter(np.array([1.5, np.nan, -0.4]))
    np.testing.assert_allclose(np.asarray(m._y_seen[-1])[1], f[1], rtol=1e-14)


def test_learning_sigma_with_scattered_gaps_stays_pd_and_tracks_the_truth():
    q, T = 6, 1500
    rng = np.random.default_rng(3)
    A = rng.normal(size=(q, q))
    true = A @ A.T + 0.3 * np.eye(q)
    d = np.sqrt(np.diag(true)); true = true / np.outer(d, d)
    L = np.linalg.cholesky(true)
    E = (L @ rng.normal(size=(q, T))).T
    Y = 5.0 + E                                   # level + correlated noise
    gaps = rng.random((T, q)) < 0.2               # 20% scattered, 26% complete steps
    Yg = np.where(gaps, np.nan, Y)
    m = _local_level(q, missing="conditional_mean", delta_sigma=0.995)
    min_eig = np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for y in Yg:
            m.fwd_filter(y)
            min_eig = min(min_eig, np.linalg.eigvalsh(np.asarray(m.sigma_scale_now)).min())
    S = np.asarray(m.sigma_scale_now)
    corr = S / np.sqrt(np.outer(np.diag(S), np.diag(S)))
    assert min_eig > 0
    assert np.max(np.abs(corr - true)) < 0.15, np.max(np.abs(corr - true))
    summary = m.missing_summary()
    assert 0.15 < summary["share_missing"] < 0.25
    assert summary["steps_partial"] > 0 and summary["longest_gap"].shape == (q,)


def test_scan_filter_still_refuses_gaps_in_the_held_data(oracle):
    Y = np.array(oracle["in_Y"], copy=True)
    Y[3, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        _model(oracle, Y, missing="conditional_mean")
