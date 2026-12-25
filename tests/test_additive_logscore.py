"""``additive_logscore`` must route the discount objective PER FAMILY, and survive
a save/reopen. Neither was tested.

The flag decides what the wing's discount blocks are learned on
(``ffs/discount_grid.py:621-625``):

* off -- every family's discount blocks learn on the frozen-variance quasi-score
  ``0.5 e^2 / sg(Q)``; only ``beta`` learns on the log score;
* on  -- families with ``var_power == 1`` (additive) learn theirs on the Student-t
  LOG SCORE instead; ``var_power != 1`` (multiplicative) keep the quasi-score,
  because the log score failed for them in the original RTRL work.

Why this file exists. The flag shipped defaulting to ``False`` for one recorded
reason -- "Default False = byte-identical" -- and the only existing coverage
(``test_wing_default.py``) asserts that default rather than the behaviour, so
nothing anywhere holds the ROUTING to account. That matters because the intended
method (and the paper's) is quasi-score only where necessary, so turning the flag
on is a correctness fix, and a correctness fix needs a test that would notice if
the flag silently did nothing.

The oracle is exact and needs no reference numbers: flipping the flag must change
an ADDITIVE family's trajectory and must leave a MULTIPLICATIVE family's
BITWISE identical. A flag that did nothing, or that applied to everything, fails
one of those two.
"""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from DLMAX.ffs.discount_grid import (WING_DISC_PRIOR, build_grid, grid_init,
                                     run_cell)
from DLMAX.ffs_core import AutoFFSUniverse

T, PERIOD, WARMUP, H = 60, 4, 6, 4


def _series(seed=0):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(0.5, 1.0, T)) + 100.0


def _cell(var_power_wanted, additive_logscore, y):
    """Run one family of the classic {A, M} taxonomy at the given var_power."""
    grid = build_grid(PERIOD, var_powers=None)          # the {A, M} pair
    picked = [(n, m, c) for n, m, c in grid
              if float(m.var_power) == var_power_wanted]
    assert picked, f"no family with var_power={var_power_wanted}"
    name, model, comps = picked[0]
    st0 = grid_init(comps, y, WARMUP, var_power=model.var_power)
    cut = np.zeros(T, bool)
    cut[-1] = True
    res = run_cell(model, st0, jnp.asarray(y), warmup=WARMUP, h=H,
                   cutoffs=jnp.asarray(cut), disc_prior=WING_DISC_PRIOR,
                   additive_logscore=additive_logscore)
    return {k: np.asarray(res[k]) for k in ("theta_traj", "c_traj", "loc_h", "q_h")}


@pytest.mark.parametrize("var_power,should_change", [(1.0, True), (0.0, False)])
def test_the_flag_routes_by_var_power(var_power, should_change):
    """Additive families must MOVE when the flag flips; multiplicative families
    must be bitwise unchanged. Together these pin the routing: a no-op flag fails
    the first, a flag applied to everything fails the second."""
    y = _series()
    off = _cell(var_power, False, y)
    on = _cell(var_power, True, y)
    same = all(np.array_equal(off[k], on[k], equal_nan=True) for k in off)
    if should_change:
        assert not same, (
            "additive family (var_power=1) is unchanged by additive_logscore: "
            "the flag is not reaching the discount objective")
        # and specifically the learned discount path, not just the forecast
        assert not np.array_equal(off["theta_traj"], on["theta_traj"])
    else:
        assert same, (
            "multiplicative family (var_power=0) CHANGED under additive_logscore: "
            "the log score is documented as having failed for multiplicative, so "
            "it must not be routed there")
    assert np.all(np.isfinite(on["theta_traj"])), "log-score objective went non-finite"
    assert np.all(np.isfinite(on["loc_h"])) and np.all(on["q_h"] >= 0)


def test_flag_off_is_the_published_behaviour():
    """Belt and braces on the reproduction contract: with the flag off, BOTH error
    laws are on the quasi-score, so neither family may differ from a run that
    never mentions the flag."""
    y = _series(1)
    for vp in (1.0, 0.0):
        a = _cell(vp, False, y)
        grid = build_grid(PERIOD, var_powers=None)
        name, model, comps = [(n, m, c) for n, m, c in grid
                              if float(m.var_power) == vp][0]
        st0 = grid_init(comps, y, WARMUP, var_power=model.var_power)
        cut = np.zeros(T, bool); cut[-1] = True
        res = run_cell(model, st0, jnp.asarray(y), warmup=WARMUP, h=H,
                       cutoffs=jnp.asarray(cut), disc_prior=WING_DISC_PRIOR)
        for k in a:
            np.testing.assert_array_equal(a[k], np.asarray(res[k]))


def test_the_flag_survives_a_save_and_reopen(tmp_path):
    """A long roll reopens the universe between origins. If the flag did not
    round-trip, the roll would silently revert to the quasi-score partway through
    -- the same failure shape as the nu0 launcher bug."""
    path = str(tmp_path / "u")
    AutoFFSUniverse.create(path, season_length=PERIOD, grid_period=PERIOD,
                           grid_warmup=WARMUP, grid_additive_logscore=True)
    back = AutoFFSUniverse.open(path)
    assert back.grid_additive_logscore is True, (
        "additive_logscore did not survive save/open: a reopened roll would "
        "silently revert to the quasi-score")


def test_an_old_universe_without_the_key_defaults_to_off(tmp_path):
    """Backward compatibility: a universe saved before the flag existed must
    reopen as False, so archived runs stay reproducible."""
    import h5py
    path = str(tmp_path / "u")
    AutoFFSUniverse.create(path, season_length=PERIOD, grid_period=PERIOD,
                           grid_warmup=WARMUP, grid_additive_logscore=True)
    uni = AutoFFSUniverse.open(path)
    with h5py.File(uni._config_path(), "a") as f:
        grp = f["config"] if "config" in f else f
        assert "grid_additive_logscore" in grp, "the key was never written"
        del grp["grid_additive_logscore"]
    back = AutoFFSUniverse.open(path)
    assert back.grid_additive_logscore is False


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q", "-p", "no:randomly", "--tb=short"]))
