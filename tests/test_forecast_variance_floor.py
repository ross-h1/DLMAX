"""The h-step predictive variance cannot fall below the observation variance.

``dlm_uv_fcast_H`` returns ``q = s + F'RH F``. The state term is a quadratic
form in a covariance, so it is non-negative for any PSD ``RH`` and ``q >= s``
holds analytically. Numerically it did not: running the filter near marginal
stability -- a high discount floor over a long horizon -- leaves ``RH`` large
and ill-conditioned, and rounding can drive the term negative.

The consequence was silent rather than loud. A negative ``q`` reached
``np.sqrt`` in the Vincent SD combine, emitted *invalid value encountered in
sqrt*, went NaN, and was dropped by the ``np.isfinite`` guard there -- so that
worker simply lost its DMA weight for the cell, with nothing in the output to
say so. Observed on the ENTSO-E exhibit (hourly, h=168, annual Fourier, discounts
floored at 0.99); never on M4 or M5, which run nowhere near that operating point.

The clamp is on the state TERM, not on ``q``: it restores the analytic bound
instead of imposing an arbitrary epsilon, and it must not rescue a component
that has genuinely diverged.
"""
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from DLMAX.dlm_core import dlm_uv_fcast_H

K, H = 3, 4


def _fcast(C, s=1.0):
    """``q`` for a k-state random walk from origin covariance ``C``."""
    GH = jnp.stack([jnp.eye(K)] * H)
    DH = {"GH": GH, "FH": jnp.tile(jnp.ones(K), (H, 1))}
    state = {"m": jnp.ones(K), "C": jnp.asarray(C),
             "nu": jnp.asarray(10.0), "s": jnp.asarray(s)}
    out = dlm_uv_fcast_H(jnp.full(K, 0.01), jnp.asarray(0.99),
                         jnp.asarray(1.0), jnp.asarray(0.0), state, DH)
    return np.asarray(out["q"]), np.asarray(out["s"])


def test_psd_covariance_is_untouched():
    """The clamp is a no-op on sound arithmetic — the normal case must not move."""
    q, s = _fcast(np.eye(K) * 2.0)
    assert (q > 0).all()
    # q = s + a strictly positive state term, so it must exceed s and grow with h
    assert (q > s).all()
    assert (np.diff(q) > 0).all()


def test_indefinite_covariance_floors_at_the_observation_variance():
    """An indefinite ``RH`` yields ``q == s`` rather than a negative variance."""
    C = np.eye(K) * 1e-12
    C[0, 0] = -5.0                      # forces F'RH F < 0
    q, s = _fcast(C, s=1.0)
    assert np.isfinite(q).all(), "a rounding artefact must not produce NaN"
    assert (q > 0).all()
    np.testing.assert_allclose(q, s, rtol=1e-12)


def test_genuine_divergence_is_still_reported():
    """inf/NaN must pass through: the clamp fixes rounding, not divergence.

    If it rescued these too, a diverged worker would silently rejoin the DMA
    average with a plausible-looking variance — worse than the bug it fixes.
    """
    # np.full, not np.eye * inf: the latter puts 0 * inf = NaN off-diagonal and
    # emits a numpy warning of the test's own making.
    q_inf, _ = _fcast(np.full((K, K), np.inf))
    assert not np.isfinite(q_inf).any()
    q_nan, _ = _fcast(np.full((K, K), np.nan))
    assert np.isnan(q_nan).all()


def test_floor_holds_across_observation_scales():
    """``q >= s`` for any positive observation variance, not just s = 1."""
    C = np.eye(K) * 1e-12
    C[0, 0] = -50.0
    for s0 in (0.01, 1.0, 1000.0):
        q, s = _fcast(C, s=s0)
        assert np.isfinite(q).all()
        assert (q >= s * (1 - 1e-12)).all()


# --- the iterated (AR) forecast: same clamp, same reasons ---------------------
#
# ``iterated_obs_forecast`` re-does the observation step for an AR tail and forms
# its own ``gradF' R_j gradF``. Until 2026-12 that term was NOT clamped, so the
# 0.2.0 fix above never reached AR / differenced-AR blocks: the M5 diff-AR roll
# emitted *invalid value in sqrt* at 45 origins and dropped those components.

from DLMAX.dlm_core import iterated_obs_forecast

KA, HA = 2, 5        # level + one AR coefficient


def _iter_fcast(C, s=1.0):
    """``q_h`` of a level + AR(1) model from a constant state covariance ``C``."""
    aH = jnp.tile(jnp.array([0.5, 1.0]), (HA, 1))
    RH = jnp.stack([jnp.asarray(C)] * HA)
    F = jnp.array([1.0, 0.0])            # tail slot overwritten with the lag
    f, q = iterated_obs_forecast(aH, RH, jnp.asarray(s), jnp.asarray(0.99),
                                 jnp.asarray(1.0), jnp.zeros(KA), F, 1,
                                 jnp.array([2.0]))
    return np.asarray(f), np.asarray(q)


def test_iterated_psd_covariance_is_untouched():
    f, q = _iter_fcast(np.eye(KA) * 0.3)
    assert (q > 1.0).all()
    assert (np.diff(q) > 0).all()        # AR(1) at phi=1 accumulates


def test_iterated_indefinite_covariance_keeps_q_at_least_s():
    C = np.eye(KA) * 1e-12
    C[0, 0] = -5.0                       # forces gradF' R gradF < 0
    f, q = _iter_fcast(C, s=1.0)
    assert np.isfinite(q).all()
    np.testing.assert_allclose(q[0], 1.0, rtol=1e-12)   # first step: q = s exactly
    assert (q >= 1.0 * (1 - 1e-12)).all()


def test_iterated_genuine_divergence_is_still_reported():
    _f, q_inf = _iter_fcast(np.full((KA, KA), np.inf))
    assert not np.isfinite(q_inf).any()
    _f, q_nan = _iter_fcast(np.full((KA, KA), np.nan))
    assert np.isnan(q_nan).all()
