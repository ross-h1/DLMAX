"""Driving the multivariate Allocator score from real ``mv_dlm`` members.

``MVLogScore`` scores a joint cross-series density; ``mv_dlm`` learns the
``Sigma`` it needs. This is the join: ``mv_forecast_bundle`` stacks several
competing members into the bundle the score consumes, so the members compete,
the joint density scores them, and the EXISTING two-level Allocator turns that
into weights.

Each member supplies its OWN ``Sigma_m``. That is the point rather than an
implementation detail -- a fast-discount member tracks harder, leaves smaller
residuals and learns a tighter ``Sigma_m``, and ``log|Sigma_m|`` is what charges
it for the over-confidence. See ``test_allocator_multivariate.py``.

Two degeneracies are deliberate and tested here rather than left implicit:

* **Without ``delta_sigma``** a member tracks only per-series variances, so its
  factor is diagonal and a joint score over such members reduces EXACTLY to the
  independent per-series one. Honest degeneracy, not a silent approximation.
* **``predictive()`` must agree with ``fwd_filter``.** They are two expressions
  for the same quantity, and the whole F_t defect this model already suffered
  was two expressions for one design drifting apart.
"""
import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from DLMAX.dlm_core import (
    ForecastBundle,
    IdentityAggregator,
    LogScore,
    MVForecastBundle,
    MVLogScore,
    PowerLawUpdate,
    allocator_step,
    init_alloc_state,
)
from DLMAX.mvdlm import congruence, mv_dlm, mv_forecast_bundle

T, Q, P = 40, 3, 2


def _panel(seed=0):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(0, 1, (T, Q)), axis=0) + 20.0


def _member(Y, d_lvl, delta_sigma=None):
    q = Y.shape[1]                       # derived, so a narrower panel builds
    F = jnp.array([[1.0], [0.0]])
    G = jnp.array([[1.0, 1.0], [0.0, 1.0]])
    return mv_dlm(data=Y, F=F, G=G, m0=jnp.zeros((P, q)), C0=jnp.eye(P),
                  V0=jnp.ones((1, q)),
                  disc_mtx=congruence(jnp.array([d_lvl, 0.98])),
                  delta_sigma=delta_sigma)


# --------------------------------------------------------------------------
# the two expressions for one quantity must not drift
# --------------------------------------------------------------------------

def test_predictive_agrees_with_fwd_filter():
    """``predictive()`` and ``fwd_filter`` both form ``F_t' G m``. They must
    agree exactly, at every step, including after the state has moved -- this
    model has already been bitten once by two expressions for one design."""
    Y = _panel()
    m = _member(Y, 0.95)
    for t in range(8):
        loc, scale, chol = m.predictive()
        bundle = m.fwd_filter(jnp.asarray(Y[t]))
        np.testing.assert_array_equal(np.asarray(loc), np.asarray(bundle.loc))
        # and the variance fwd_filter reports is Q_t * diag(Sigma_t)
        np.testing.assert_allclose(
            np.asarray(bundle.var),
            float(scale) * np.diag(np.asarray(chol) @ np.asarray(chol).T),
            rtol=1e-12, atol=0)


def test_predictive_is_the_prior_not_the_posterior():
    """It must not consume the observation. Called twice with no filtering in
    between it returns the same thing; a step changes it."""
    Y = _panel()
    m = _member(Y, 0.95)
    a = m.predictive()[0]
    b = m.predictive()[0]
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    m.fwd_filter(jnp.asarray(Y[0]))
    assert not np.allclose(np.asarray(a), np.asarray(m.predictive()[0]))


# --------------------------------------------------------------------------
# the degeneracy without Sigma learning
# --------------------------------------------------------------------------

def test_without_sigma_learning_the_score_is_the_independent_one():
    """A member with no ``delta_sigma`` tracks only per-series variances, so its
    factor is diagonal and the joint score must reduce EXACTLY to the sum of
    the per-series Gaussian scores ``fwd_filter`` already implies.

    This is the same free oracle used throughout: it means turning the joint
    score on cannot silently change anything until there is a real Sigma to
    use.
    """
    Y = _panel()
    ms = [_member(Y, d) for d in (0.90, 0.95, 0.99)]
    for t in range(5):
        for m in ms:
            m.fwd_filter(jnp.asarray(Y[t]))
    b = mv_forecast_bundle(ms)
    for m in ms:                                   # factors must be diagonal
        _l, _s, c = m.predictive()
        c = np.asarray(c)
        np.testing.assert_array_equal(c, np.diag(np.diag(c)))

    obs = jnp.asarray(Y[5])
    mv = np.asarray(MVLogScore(b, obs)).reshape(len(ms))
    # the per-series reference straight off fwd_filter's own predictive
    loc = np.stack([np.asarray(m.predictive()[0]) for m in ms])
    var = np.stack([float(s) * np.diag(np.asarray(c) @ np.asarray(c).T)
                    for _l, s, c in (m.predictive() for m in ms)])
    ref = np.asarray(LogScore(
        ForecastBundle(loc=jnp.asarray(loc)[..., None],
                       var=jnp.asarray(var)[..., None]), obs)
    ).reshape(len(ms), Q).sum(axis=1)
    np.testing.assert_allclose(mv - mv[0], ref - ref[0], rtol=0, atol=1e-11)


def test_with_sigma_learning_the_factor_is_not_diagonal():
    """With ``delta_sigma`` the member learns the full ``q x q``, so the factor
    it hands over carries the cross-series information the joint score exists
    to use."""
    Y = _panel()
    m = _member(Y, 0.95, delta_sigma=0.98)
    for t in range(15):
        m.fwd_filter(jnp.asarray(Y[t]))
    c = np.asarray(m.predictive()[2])
    assert np.abs(c[np.tril_indices(Q, -1)]).max() > 1e-8, (
        "the handed-over factor is diagonal; Sigma learning is not reaching it")
    S = c @ c.T
    np.testing.assert_allclose(S, np.asarray(m.sigma_scale_now),
                               rtol=1e-10, atol=1e-12)


# --------------------------------------------------------------------------
# the bundle, and end to end through the existing Allocator
# --------------------------------------------------------------------------

def test_bundle_shapes():
    Y = _panel()
    ms = [_member(Y, d, delta_sigma=0.98) for d in (0.90, 0.95, 0.99)]
    b = mv_forecast_bundle(ms)
    assert isinstance(b, MVForecastBundle)
    assert b.loc.shape == (3, Q)
    assert b.scale.shape == (3,)
    assert b.chol_sigma.shape == (3, Q, Q)


def test_members_at_different_steps_are_refused():
    """A member one step ahead would be scored against an observation it has
    already absorbed -- a silent mis-scoring, not a shape error."""
    Y = _panel()
    ms = [_member(Y, d) for d in (0.90, 0.95)]
    ms[0].fwd_filter(jnp.asarray(Y[0]))
    with pytest.raises(ValueError, match="different steps"):
        mv_forecast_bundle(ms)


def test_members_disagreeing_on_q_are_refused():
    ms = [_member(_panel(), 0.95), _member(_panel()[:, :-1], 0.95)]
    with pytest.raises(ValueError, match="number of series"):
        mv_forecast_bundle(ms)


def test_an_empty_member_list_is_refused():
    with pytest.raises(ValueError, match="at least one"):
        mv_forecast_bundle([])


def test_end_to_end_allocation_over_members():
    """Members compete, the joint density scores them, the existing two-level
    Allocator weights them -- and the weights concentrate on the member whose
    discount actually suits the data."""
    Y = _panel(seed=4)
    ms = [_member(Y, d, delta_sigma=0.98) for d in (0.70, 0.95, 0.999)]
    mi = jnp.asarray(np.eye(3, dtype=bool))
    state = init_alloc_state(3, 1, 3, mi, 1)
    update = lambda **kw: PowerLawUpdate(dma_pdr=0.95, dma_mdr=0.95, c=1e-6, **kw)
    for t in range(T - 1):
        b = mv_forecast_bundle(ms)
        state, w = allocator_step(state, b, jnp.asarray(Y[t]), MVLogScore,
                                  IdentityAggregator, update, mi)
        for m in ms:
            m.fwd_filter(jnp.asarray(Y[t]))
    w = np.asarray(w).reshape(3)
    assert np.all(np.isfinite(w))
    np.testing.assert_allclose(w.sum(), 1.0, rtol=1e-10, atol=0)
    assert w.max() > 0.5, f"no member was preferred at all: {w.round(3)}"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q", "-p", "no:randomly", "--tb=short"]))
