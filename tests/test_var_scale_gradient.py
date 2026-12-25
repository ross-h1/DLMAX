"""``var_scale_fn``'s VALUE is constant at ``var_power = 1``; its gradient was NaN.

The function is ``max(|f|**(2*(1-var_power)), floor)``. At ``var_power = 1`` the
exponent is 0, so it returns 1 for every ``f`` and the forward pass is beyond
suspicion. JAX nonetheless differentiates ``|f|**0`` as ``0 * |f|**-1 * sign(f)``,
which is **NaN at f == 0**.

That NaN is invisible where it happens. It enters the RTRL sensitivity on the
step where ``f == 0``, rides along while ``warmup`` pins the discount, and first
appears as a NaN *discount* at the first post-warmup step -- so the symptom is
hundreds of steps away from the cause, and the one-step trace looks healthy until
it doesn't. Reached whenever ``f = m0 @ F`` is exactly 0, which a component with a
prior mean of exactly zero does while a regression tail is still zero-filled.

Two things are asserted, and the first matters as much as the second: the fix
changed **no value**, so it cannot have moved a published number.
"""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from DLMAX.dlm_core import var_scale_fn

# The pre-fix definition, verbatim. Kept as the value oracle rather than a
# hard-coded table: the claim is "identical to what it was", not "equal to these
# numbers", and only the original expression can carry that.
def _reference(f, var_power, var_floor=1e-12):
    return jnp.maximum(jnp.abs(f) ** (2 * (1 - var_power)), var_floor)


FS = [0.0, -0.0, 1e-300, 1e-12, 0.5, 1.0, -3.7, 1234.5, 1e12,
      np.inf, -np.inf, np.nan]
VPS = [-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]


@pytest.mark.parametrize("var_power", VPS)
def test_values_are_bitwise_unchanged(var_power):
    """Scalar and array, including the signed zeros, the infinities and NaN."""
    for f in FS:
        a = np.asarray(_reference(jnp.asarray(f), var_power))
        b = np.asarray(var_scale_fn(jnp.asarray(f), var_power))
        assert np.array_equal(a, b, equal_nan=True), (f, var_power, a, b)
    F = jnp.asarray(FS, dtype=float)
    np.testing.assert_array_equal(np.asarray(var_scale_fn(F, var_power)),
                                  np.asarray(_reference(F, var_power)))


def test_values_are_unchanged_under_vmap_over_var_power():
    """The grid vmaps ``var_power`` over its family axis, so ``var_power`` arrives
    as a TRACER -- the fix cannot be a Python branch on its value."""
    F = jnp.asarray(FS, dtype=float)
    got = jax.vmap(lambda vp: var_scale_fn(F, vp))(jnp.asarray(VPS))
    want = jnp.stack([_reference(F, vp) for vp in VPS])
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_gradient_is_finite_at_zero_in_the_additive_case():
    """The defect. ``var_power = 1``, ``f = 0`` -- the value is 1 either way, but
    the gradient used to be NaN."""
    g = jax.grad(lambda x: var_scale_fn(x, 1.0))(jnp.asarray(0.0))
    assert np.isfinite(g), g
    assert float(g) == 0.0, g
    # and the pre-fix expression really was NaN there, so this is not vacuous
    assert np.isnan(float(jax.grad(lambda x: _reference(x, 1.0))(jnp.asarray(0.0))))


@pytest.mark.parametrize("var_power", [0.0, 0.25, 1.5])
@pytest.mark.parametrize("f", [0.0, 2.0, -2.0])
def test_gradients_elsewhere_are_unchanged(var_power, f):
    a = jax.grad(lambda x: _reference(x, var_power))(jnp.asarray(f))
    b = jax.grad(lambda x: var_scale_fn(x, var_power))(jnp.asarray(f))
    assert np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True), (a, b)


def test_a_zero_prior_mean_no_longer_nans_an_rtrl_grid_cell():
    """End to end, at the level the defect actually bit: a cell whose constant has
    a prior mean of exactly 0 and whose AR lags are zero-filled at t=0, so
    ``f_0 = m0 @ F`` is exactly 0. Pre-fix the discount went NaN at the first
    post-warmup step and every step after it."""
    from DLMAX.ffs.dlm_builder import AR, LocalLevel
    from DLMAX.ffs.discount_grid import (_grid_model, grid_init, lag_design,
                                         run_cell)

    order, warmup, h = 4, 5, 3
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(1.0, 1.0, 40)) + 500.0

    lvl = LocalLevel("const", disc_rate=0.95,
                     m0=np.zeros((1, 1)),          # EXACTLY zero -> f_0 == 0
                     C0=np.full((1, 1, 1), 100.0))
    ar = AR("ar", order=order, disc_rate=0.99)
    comps = (lvl, ar)
    model = _grid_model(list(comps), 1.0)          # var_power = 1 -> exponent 0
    st0 = grid_init(comps, y, warmup, var_power=1.0)
    assert float(st0["m"][0]) == 0.0
    xs = np.asarray(lag_design(jnp.asarray(y)[:, None], order))[:, 0, :]
    assert xs[0].tolist() == [0.0] * order         # zero-filled first row
    cut = np.zeros(len(y), bool)
    cut[-1] = True

    res = run_cell(model, st0, jnp.asarray(y), warmup=warmup, h=h,
                   cutoffs=jnp.asarray(cut), xs=xs, seed_lags=xs,
                   disc_prior=(3.0, 1.0, 5.0, 1.0))
    assert np.all(np.isfinite(np.asarray(res["theta_traj"]))), "discount went NaN"
    assert np.all(np.isfinite(np.asarray(res["f"]))), "one-step mean went NaN"
    assert np.all(np.isfinite(np.asarray(res["state"]["m"]))), "state went NaN"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q", "-p", "no:randomly", "--tb=short"]))
