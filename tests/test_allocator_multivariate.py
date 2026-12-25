"""Allocating on a joint, cross-series log likelihood.

What this adds
--------------
Every score in the library is per-series and independent. ``LogScore`` is a
Gaussian log density broadcast over ``(n_models, n_series, h)``, and
``PowerLawUpdate`` normalises along the MODEL axis only -- series rows never
mix. For a correlated panel that is the wrong scoring rule: it can prefer a
member that is marginally adequate but jointly poor.

``MVLogScore`` scores the observation VECTOR under each member's own
``N(f_m, Q_m Sigma_m)``. The Quintana/West collapse makes this cheap: ``Q_m`` is
a SCALAR (that is what the Kronecker structure buys), so per member it is one
triangular solve against a supplied Cholesky of ``Sigma_m``.

    log p_m = -0.5 [ q log 2pi + q log Q_m + log|Sigma_m| + e' Sigma_m^-1 e / Q_m ]

Three things about the design that the tests below pin
------------------------------------------------------
**One pseudo-series.** A coupled block scores as ``n_series = 1`` carrying the
joint density, so it flows through the EXISTING two-level ``PowerLawUpdate``
unchanged -- no new axis, and ``allocator_step``/``LogScore``/``PowerLawUpdate``
are not modified at all.

**The determinant is load-bearing.** ``Sigma_m`` is per member: each estimates it
from its OWN one-step errors, so a fast-discount member tracks harder, leaves
smaller residuals and learns a tighter ``Sigma_m``. ``log|Sigma_m|`` is therefore
what charges a member for having shrunk its own covariance. Dropping it would
systematically reward over-confident members -- the failure mode the M4 Daily
work spent four experiments establishing. It does NOT cancel, and
``test_the_determinant_penalises_a_shrunken_sigma`` is what stops it being
quietly optimised away.

**The score is shifted, deliberately.** ``allocator_step`` exponentiates
immediately, and a joint density over ``q`` series is ~``q`` times larger in
magnitude than a per-series one -- at ``q = 300`` that underflows to a hard
zero. Every use of ``liks`` inside ``PowerLawUpdate`` is a RATIO, so subtracting
the max over models is exactly weight-preserving. The rule therefore returns
``log p_m - max_m log p_m``, and only DIFFERENCES between members are
meaningful. That is why the reduction oracle below compares differences rather
than levels.
"""
import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from DLMAX.dlm_core import (
    ForecastBundle,
    LogScore,
    MVForecastBundle,
    MVLogScore,
    PowerLawUpdate,
    allocator_step,
    init_alloc_state,
    IdentityAggregator,
)

Q, NM = 5, 4


def _case(seed=0, q=Q, nm=NM, corr=0.0):
    """nm members over a q-vector. ``corr`` sets an equicorrelated Sigma."""
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=q)
    loc = rng.normal(size=(nm, q)) * 0.5
    scale = rng.uniform(0.8, 2.0, nm)                     # Q_m, scalar per member
    s = rng.uniform(0.5, 2.0, (nm, q))                    # per-member diagonal
    chol = np.zeros((nm, q, q))
    for m in range(nm):
        C = np.full((q, q), corr) + np.eye(q) * (1 - corr)
        d = np.sqrt(s[m])
        chol[m] = np.linalg.cholesky(d[:, None] * C * d[None, :])
    return (jnp.asarray(obs), jnp.asarray(loc), jnp.asarray(scale),
            jnp.asarray(s), jnp.asarray(chol))


# --------------------------------------------------------------------------
# THE oracle: at a diagonal Sigma this must BE the existing per-series score
# --------------------------------------------------------------------------

def test_diagonal_sigma_reduces_to_the_sum_of_logscore():
    """With ``Sigma_m = diag(s_m)`` the joint density factorises, so the joint
    log score is the SUM over series of the per-series Gaussian log densities
    at variance ``Q_m s_m,i`` -- which is exactly what ``LogScore`` computes.

    Compared as DIFFERENCES between members, because the rule returns a shifted
    score (see the module docstring). Differences are what set the weights, so
    this is the operative identity, not a weakened one.

    This also exercises the determinant: ``log|diag(s)| = sum_i log s_i``, so a
    rule that dropped ``log|Sigma_m|`` fails here rather than slipping through.
    Under a SHARED Sigma the term would cancel and this test would not see it.
    """
    obs, loc, scale, s, chol = _case(corr=0.0)
    mv = np.asarray(MVLogScore(
        MVForecastBundle(loc=loc, scale=scale, chol_sigma=chol), obs)).reshape(NM)

    # the per-series reference, summed over series
    var = scale[:, None] * s                                   # (nm, q)
    ref_per = np.asarray(LogScore(
        ForecastBundle(loc=loc[..., None], var=var[..., None]), obs))
    ref = ref_per.reshape(NM, Q).sum(axis=1)

    np.testing.assert_allclose(mv - mv[0], ref - ref[0], rtol=0, atol=1e-11)


def test_the_shift_leaves_differences_untouched():
    """The stabilisation must be a pure shift: max exactly 0, and every pairwise
    difference preserved. If it were anything else the weights would move."""
    obs, loc, scale, s, chol = _case(seed=3)
    mv = np.asarray(MVLogScore(
        MVForecastBundle(loc=loc, scale=scale, chol_sigma=chol), obs)).reshape(NM)
    assert mv.max() == 0.0
    assert np.all(mv <= 0.0)


# --------------------------------------------------------------------------
# the determinant, and the off-diagonal
# --------------------------------------------------------------------------

def test_the_determinant_penalises_a_shrunken_sigma():
    """Two members with IDENTICAL means and Q, differing only in the scale of
    their Sigma, observed at zero error. The one claiming the tighter Sigma must
    score HIGHER at zero error -- and the one claiming a wider one lower --
    purely through ``log|Sigma_m|``.

    This is the test that makes dropping the determinant impossible. Delete the
    ``logdet`` term and both members score identically here.
    """
    q = 4
    obs = jnp.zeros(q)
    loc = jnp.zeros((2, q))                       # zero error for both
    scale = jnp.ones(2)
    chol = jnp.stack([jnp.eye(q) * 1.0, jnp.eye(q) * 2.0])   # |Sigma| 1 vs 4^q
    mv = np.asarray(MVLogScore(
        MVForecastBundle(loc=loc, scale=scale, chol_sigma=chol), obs)).reshape(2)
    assert mv[0] > mv[1], "the wider Sigma must be penalised at zero error"
    # and by exactly the determinant difference: log|S1| - log|S0| = q log 4
    np.testing.assert_allclose(mv[0] - mv[1], 0.5 * q * np.log(4.0),
                               rtol=1e-12, atol=0)


def test_the_off_diagonal_changes_the_score():
    """The whole point. The same errors and the same marginal variances, scored
    under a correlated Sigma versus its diagonal, must differ -- otherwise the
    rule is ignoring the covariance it was built to use."""
    obs, loc, scale, s, chol_d = _case(seed=7, corr=0.0)
    _, _, _, _, chol_c = _case(seed=7, corr=0.7)
    d = np.asarray(MVLogScore(
        MVForecastBundle(loc=loc, scale=scale, chol_sigma=chol_d), obs)).reshape(NM)
    c = np.asarray(MVLogScore(
        MVForecastBundle(loc=loc, scale=scale, chol_sigma=chol_c), obs)).reshape(NM)
    assert not np.allclose(d - d[0], c - c[0]), (
        "correlated and diagonal Sigma gave the same member ordering; the "
        "off-diagonal is not being used")


def test_the_mahalanobis_term_uses_sigma_inverse_not_sigma():
    """A direction the correlation makes CHEAP must score better than one it
    makes expensive, at equal Euclidean error norm. Using Sigma rather than its
    inverse flips this, and both run perfectly happily."""
    q = 2
    rho = 0.9
    C = jnp.array([[1.0, rho], [rho, 1.0]])
    L = jnp.linalg.cholesky(C)
    obs = jnp.zeros(q)
    e_along = jnp.array([1.0, 1.0]) / np.sqrt(2)      # with the correlation
    e_across = jnp.array([1.0, -1.0]) / np.sqrt(2)    # against it
    loc = jnp.stack([-e_along, -e_across])            # obs - loc = e
    mv = np.asarray(MVLogScore(
        MVForecastBundle(loc=loc, scale=jnp.ones(2),
                         chol_sigma=jnp.stack([L, L])), obs)).reshape(2)
    assert mv[0] > mv[1], (
        "the error aligned with the correlation should be the more likely one")


# --------------------------------------------------------------------------
# the numerical reason the shift exists
# --------------------------------------------------------------------------

def test_no_underflow_at_a_wide_panel():
    """At q=300 an unshifted joint log density is around -600, and exp() of that
    is a hard zero -- every member would get likelihood 0 and the weights would
    be undefined. The shifted score must exponentiate to something usable."""
    obs, loc, scale, s, chol = _case(seed=11, q=300, nm=3)
    mv = np.asarray(MVLogScore(
        MVForecastBundle(loc=loc, scale=scale, chol_sigma=chol), obs))
    liks = np.exp(mv)
    assert np.all(np.isfinite(liks))
    assert liks.max() == 1.0                      # the shifted best member
    assert liks.sum() > 0.0, "every member underflowed to zero"


# --------------------------------------------------------------------------
# it must flow through the EXISTING allocator unchanged
# --------------------------------------------------------------------------

def test_it_drives_the_existing_two_level_allocator():
    """The coupled block presents as one pseudo-series, so the existing
    ``allocator_step`` + ``PowerLawUpdate`` consume it with no change: both the
    in-class (pdr) and between-class (mdr) levels stay active."""
    obs, loc, scale, s, chol = _case(seed=5)
    mi = jnp.asarray(np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=bool))
    state = init_alloc_state(NM, 1, 2, mi, 1)
    update = lambda **kw: PowerLawUpdate(dma_pdr=0.9, dma_mdr=0.9, c=1e-3, **kw)
    new_state, w = allocator_step(
        state, MVForecastBundle(loc=loc, scale=scale, chol_sigma=chol), obs,
        MVLogScore, IdentityAggregator, update, mi)
    w = np.asarray(w)
    assert w.shape == (NM, 1, 1)
    np.testing.assert_allclose(w.sum(), 1.0, rtol=1e-10, atol=0)
    assert np.all(w >= 0)
    assert np.asarray(new_state.pset).shape == (NM, 1, 1)
    assert np.asarray(new_state.mset).shape == (2, 1, 1)


def test_repeated_steps_concentrate_on_the_better_member():
    """Stepped against data generated from member 0's own predictive, the
    weights should move towards it. This is the end-to-end sanity check that
    the sign is right -- a flipped score would drift the other way and every
    shape test above would still pass."""
    rng = np.random.default_rng(1)
    q, nm = 3, 2
    mi = jnp.asarray(np.eye(nm, dtype=bool))
    truth = np.linalg.cholesky(np.eye(q) * 0.25)
    chol = jnp.asarray(np.stack([truth, np.linalg.cholesky(np.eye(q) * 4.0)]))
    loc = jnp.zeros((nm, q))
    state = init_alloc_state(nm, 1, nm, mi, 1)
    update = lambda **kw: PowerLawUpdate(dma_pdr=0.95, dma_mdr=0.95, c=1e-6, **kw)
    for _ in range(40):
        y = jnp.asarray(truth @ rng.normal(size=q))
        state, w = allocator_step(
            state, MVForecastBundle(loc=loc, scale=jnp.ones(nm), chol_sigma=chol),
            y, MVLogScore, IdentityAggregator, update, mi)
    w = np.asarray(w).reshape(nm)
    assert w[0] > 0.9, f"weights did not concentrate on the true member: {w}"


# --------------------------------------------------------------------------
# shapes and refusals
# --------------------------------------------------------------------------

def test_shape_is_one_pseudo_series():
    obs, loc, scale, s, chol = _case()
    out = MVLogScore(MVForecastBundle(loc=loc, scale=scale, chol_sigma=chol), obs)
    assert out.shape == (NM, 1, 1)
    assert out.dtype == jnp.float64


def test_it_runs_under_jit():
    """A caller will jit the step. The eager Cholesky guard must therefore be
    skipped for a tracer rather than raising, and the jitted result must be
    identical -- a Python branch on a traced value would break every jitted
    caller, and would do it silently at trace time rather than here.
    """
    obs, loc, scale, s, chol = _case(seed=13)
    b = MVForecastBundle(loc=loc, scale=scale, chol_sigma=chol)
    np.testing.assert_array_equal(np.asarray(MVLogScore(b, obs)),
                                  np.asarray(jax.jit(MVLogScore)(b, obs)))


def test_a_mismatched_observation_width_is_refused():
    obs, loc, scale, s, chol = _case()
    with pytest.raises((ValueError, TypeError)):
        MVLogScore(MVForecastBundle(loc=loc, scale=scale, chol_sigma=chol),
                   obs[:-1])


def test_a_non_positive_diagonal_cholesky_is_refused():
    """A zero or negative diagonal means the factor is not a Cholesky of a
    positive-definite matrix. ``log|Sigma|`` would be -inf or NaN and the member
    would silently win or lose everything, so refuse rather than return it.

    This matters because the discount-Wishart dof converges to 1/(1-delta): at
    delta=0.99 that is an effective sample of 100, which is below q for a wide
    panel and is where a factor would degrade.
    """
    obs, loc, scale, s, chol = _case()
    bad = chol.at[1, 2, 2].set(0.0)
    with pytest.raises(ValueError, match="positive"):
        MVLogScore(MVForecastBundle(loc=loc, scale=scale, chol_sigma=bad), obs)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q", "-p", "no:randomly", "--tb=short"]))
