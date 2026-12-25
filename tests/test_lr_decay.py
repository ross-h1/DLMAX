"""Contract for the RTRL step-size schedule ``lr_decay`` / ``lr_floor``.

WHY IT EXISTS. On M4 Hourly exactly one cell of 48 diverges under the published
spec (series T36, family ``T.95S-A``, the slow wingman): the predictive mean goes
sign-alternating and geometric from ~t=513, the variance follows it faithfully
(|z| stays under 14 throughout, so ``q`` is a SYMPTOM), and a DMA weight of 6e-4 is
not small enough to stop a variance of 3e30 dominating the mixture. The cell is
STABLE at every fixed θ, so the instability belongs to the learner, not the filter
— a feedback loop (θ → filter → gradient → θ) whose gain is the Adam step. A
constant step also cannot converge; it fluctuates around the optimum indefinitely,
whereas ``1/t`` satisfies Robbins–Monro. ``lr_floor`` keeps late-life tracking,
since pure ``1/t`` cannot follow genuine late change.

The schedule is ``lr_t = max(lr / (1 + tb/lr_decay), lr_floor)`` on ``tb``, Adam's
own ``act``-gated counter of POST-WARMUP learning steps.

What is pinned here:

1. ``lr_decay=None`` (the default) is BITWISE identical to omitting the argument —
   every published M4/M5/ENTSO-E number is on that path, so a future refactor must
   not start applying the schedule by default.
2. ``lr_floor >= lr`` makes the schedule a no-op and is BITWISE identical to the
   constant rate. This checks the arithmetic rather than just the guard: the
   schedule really does reduce to ``lr`` when the floor binds everywhere.
3. A large ``lr_decay`` converges back toward the constant-rate answer, and a small
   one moves it materially — so 1 and 2 are not passing vacuously.
4. ``GridBlock.build`` forwards both parameters into the streaming static.
"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from DLMAX.ffs.discount_grid import build_grid, grid_init, run_cell


def _cell(period=12, n_comps=None):
    grid = build_grid(period, var_powers=None, n_comps=n_comps)
    name, model, comps = grid[2]          # a seasonal family (trend + Fourier)
    return name, model, comps


def _series(n=160, period=12, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return (100.0 + 0.4 * t + 8.0 * np.sin(2 * np.pi * t / period)
            + rng.normal(0, 2.0, n))


def _run(model, comps, y, warmup, **kw):
    st0 = grid_init(comps, y, warmup, var_power=model.var_power)
    return run_cell(model, st0, jnp.asarray(y), offset=1.0, warmup=warmup,
                    additive_logscore=True, disc_prior=(3.0, 1.0, 5.0, 1.0),
                    seasonal_prior=4.0, clip=(0.5, 0.9999), **kw)


def _theta(out):
    return np.asarray(out["theta_traj"])


WARM = 12


@pytest.fixture(scope="module")
def cell():
    _n, model, comps = _cell()
    return model, comps, _series()


def test_default_is_bitwise_identical_to_omitting_it(cell):
    """The published path. ``lr_decay=None`` must not perturb anything."""
    model, comps, y = cell
    a = _run(model, comps, y, WARM)                       # argument absent
    b = _run(model, comps, y, WARM, lr_decay=None, lr_floor=0.0)
    for k in ("theta_traj", "q", "f", "ell_ls", "c_traj"):
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k


def test_floor_above_rate_reduces_to_the_constant_rate(cell):
    """``max(decayed, floor)`` with ``floor >= lr`` is ``lr`` at every step.

    Exercises the schedule ARITHMETIC, not merely the ``is not None`` guard.
    """
    model, comps, y = cell
    a = _run(model, comps, y, WARM)
    b = _run(model, comps, y, WARM, lr_level=0.05, lr_worker=0.05,
             lr_decay=25.0, lr_floor=0.05)
    for k in ("theta_traj", "q", "f"):
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k


def test_large_decay_approaches_constant_and_small_decay_does_not(cell):
    """Non-vacuity: the schedule has to actually bite for small ``lr_decay``."""
    model, comps, y = cell
    const = _theta(_run(model, comps, y, WARM))
    far = _theta(_run(model, comps, y, WARM, lr_decay=1e9))
    near = _theta(_run(model, comps, y, WARM, lr_decay=5.0))
    d_far = float(np.abs(far - const).max())
    d_near = float(np.abs(near - const).max())
    assert d_far < 1e-6, f"lr_decay=1e9 should ~recover the constant rate, got {d_far}"
    assert d_near > 1e-3, f"lr_decay=5 should move theta materially, got {d_near}"


def test_schedule_slows_theta_travel(cell):
    """A decaying step must reduce how far the learner drags the discounts."""
    model, comps, y = cell
    const = _theta(_run(model, comps, y, WARM))
    sched = _theta(_run(model, comps, y, WARM, lr_decay=20.0))
    trav = lambda th: np.abs(np.diff(th[WARM:], axis=0)).sum()
    assert trav(sched) < trav(const)


def test_grid_block_forwards_the_schedule():
    from DLMAX.ffs.grid_block import GridBlock
    blk = GridBlock.build(period=12, warmup=WARM, var_powers=None,
                          lr_decay=200.0, lr_floor=0.01)
    S = blk._ensure_static()
    assert S["lr_decay"] == 200.0
    assert S["lr_floor"] == 0.01
    default = GridBlock.build(period=12, warmup=WARM, var_powers=None)._ensure_static()
    assert default["lr_decay"] is None
    assert default["lr_floor"] == 0.0
