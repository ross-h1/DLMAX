"""The grid's read-only state accessor and its pure forecast.

``GridBlock.origin_state()`` returns every worker's forecast-origin state, and
``forecast_from_state`` is the per-worker forecast as a pure function of it.
The grid's own forecast IS ``forecast_from_state(origin_state(...))``, so
recomputing from the accessor reproduces it by construction. These tests pin:

* per-worker reproduction across the tail kinds: structural, seasonal
  (additive and multiplicative), exogenous, stochastic exogenous and AR;
* the acceptance case: a fitted universe REOPENED FROM DISK, whose
  ``forecast()`` loc and sd are rebuilt from the accessor and the DMA rule;
* the use it exists for: ``vmap`` over regressor scenarios equals one known-X
  forecast per scenario;
* that reading the state changes nothing.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from DLMAX.ffs.discount_grid import _grid_model, forecast_from_state
from DLMAX.ffs.dlm_builder import AR, DLM, Fourier, LocalTrend, Regressors
from DLMAX.ffs.grid_block import GridBlock
from DLMAX.ffs_core import AutoFFSUniverse

T, Q, H = 90, 3, 8
RTOL = 1e-12        # vmapped vs the grid's own fused vmap: rounding, if anything


def _fam(name, comps, vp):
    return (name, _grid_model(comps, vp), tuple(comps))


def _comps(seasonal=False, reg=None, mult=False):
    d = DLM(n_series=1)
    d.add_component(LocalTrend(name="trend", disc_rate=0.95, damping=0.95))
    if seasonal:
        d.add_component(Fourier(name="s", period=12, n_comps=2, disc_rate=0.99,
                                multiplicative=mult))
    if reg == "exog":
        d.add_component(Regressors(name="reg", n_regs=2, disc_rate=0.999))
    if reg == "ar":
        d.add_component(AR(name="ar", order=2, disc_rate=0.99))
    d.set_error(disc_rate=0.99, power=0.0 if mult else 1.0)
    return list(d.components)


def _data(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    Y = np.column_stack([50 + 0.2 * t + 3 * np.sin(2 * np.pi * t / 12)
                         + rng.normal(0, 1, T) for _ in range(Q)])
    X = rng.normal(size=(T, Q, 2))
    Xf = rng.normal(size=(Q, H, 2))
    Vf = np.abs(rng.normal(size=(Q, H, 2)))
    return Y, X, Xf, Vf


def _case(name):
    Y, X, Xf, Vf = _data()
    if name == "default_wing":
        return GridBlock.build(12, warmup=12), Y, None, {}
    if name == "seasonal_mult":
        blk = GridBlock([_fam("a", _comps(True), 1.0),
                         _fam("m", _comps(True, mult=True), 0.0)],
                        period=12, warmup=12)
        return blk, Y + 100, None, {}
    if name in ("exog", "exog_var"):
        blk = GridBlock([_fam("x", _comps(False, "exog"), 1.0)], period=None,
                        warmup=12)
        kw = {"exog_future": Xf}
        if name == "exog_var":
            kw["exog_future_var"] = Vf
        return blk, Y + X @ np.array([2.0, -1.0]), X, kw
    if name == "ar":
        blk = GridBlock([_fam("r", _comps(False, "ar"), 1.0)], period=None,
                        warmup=12)
        return blk, Y, None, {}
    raise KeyError(name)


def _recompute(acc, h, xh=None, seed_lags=None, xh_var=None):
    """What a caller does with the accessor: vmap the pure forecast over
    workers, then series. ``xh`` etc. are per series, shared by its workers."""
    kw = dict(n_regs=acc["n_regs"], reg_offset=acc["reg_offset"])

    def one(st, x, sl, v):
        return forecast_from_state(st, h, x, sl, v, **kw)

    ax = lambda a: None if a is None else 0
    over_workers = jax.vmap(one, in_axes=(0, None, None, None))
    over_series = jax.vmap(over_workers,
                           in_axes=(0, ax(xh), ax(seed_lags), ax(xh_var)))
    return over_series(acc["state"], xh, seed_lags, xh_var)   # (q, M, h) ...


CASES = ["default_wing", "seasonal_mult", "exog", "exog_var", "ar"]


@pytest.mark.parametrize("name", CASES)
def test_the_accessor_reproduces_every_worker(name):
    blk, Y, X, kw = _case(name)
    blk.scan_filter(Y, regressors=X)
    _loc, _sd, comp = blk.forecast(H, **kw)
    acc = blk.origin_state()
    sl = blk.seed_lags if name == "ar" else None
    f, q, nu = _recompute(acc, H, kw.get("exog_future"), sl,
                          kw.get("exog_future_var"))
    np.testing.assert_allclose(np.asarray(f), np.asarray(comp["LOCc"]),
                               rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(np.asarray(q), np.asarray(comp["QHc"]),
                               rtol=RTOL, atol=0)
    np.testing.assert_allclose(np.asarray(nu), np.asarray(comp["NUc"]),
                               rtol=RTOL, atol=0)
    np.testing.assert_array_equal(np.asarray(acc["Wc"]), np.asarray(comp["Wc"]))


def test_the_accessor_layout_and_scale_convention():
    blk, Y, _X, _kw = _case("seasonal_mult")
    blk.scan_filter(Y)
    acc = blk.origin_state()
    st = acc["state"]
    q, M = acc["Wc"].shape
    assert (q, M) == (Q, 6)
    K = st["m"].shape[-1]
    assert st["C"].shape == (q, M, K, K) and st["disc"].shape == (q, M, K)
    assert st["F"].shape == (q, M, K) and st["G"].shape == (q, M, K, K)
    # The discount is the EFFECTIVE one: in (0, 1], with the damped growth slot
    # carrying delta^2-scaled values below its block's raw rate.
    d = np.asarray(st["disc"])
    assert np.all((d > 0) & (d <= 1))
    # C is on the observation scale and positive semi-definite.
    assert np.min(np.linalg.eigvalsh(np.asarray(st["C"]))) > -1e-10


def test_reading_the_state_changes_nothing():
    blk, Y, X, kw = _case("exog")
    blk.scan_filter(Y, regressors=X)
    before = blk.forecast(H, **kw)
    blk.origin_state()
    after = blk.forecast(H, **kw)
    for a, b in zip(before[:2], after[:2]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_origin_state_before_filtering_is_refused():
    blk, _Y, _X, _kw = _case("default_wing")
    with pytest.raises(RuntimeError, match="before scan_filter"):
        blk.origin_state()


# --------------------------------------------------------------------------
# the use it exists for: many regressor scenarios against one filter state
# --------------------------------------------------------------------------

def test_vmap_over_scenarios_equals_one_forecast_per_scenario():
    """The caller-side use: S regressor scenarios through one state.
    Each scenario's per-worker forecast must equal GridBlock.forecast with that
    scenario as its known future design."""
    blk, Y, X, _kw = _case("exog")
    blk.scan_filter(Y, regressors=X)
    acc = blk.origin_state()
    rng = np.random.default_rng(7)
    S = 5
    scen = rng.normal(size=(S, Q, H, 2))                      # (S, q, h, n_regs)
    f_s = jax.vmap(lambda x: _recompute(acc, H, x)[0])(jnp.asarray(scen))
    for s in range(S):
        _l, _sd, comp = blk.forecast(H, exog_future=scen[s])
        np.testing.assert_allclose(np.asarray(f_s[s]), np.asarray(comp["LOCc"]),
                                   rtol=RTOL, atol=1e-12)


# --------------------------------------------------------------------------
# the acceptance case: a universe reopened from disk
# --------------------------------------------------------------------------

BASE, BETA, N_DAYS, UH, WARMUP = 10.0, 5.0, 120, 14, 14


def exog_blocks(init_data, h, ctx):
    grid = []
    for vp in (1.0, 0.25):
        d = DLM(n_series=1)
        d.add_component(LocalTrend(name="trend", disc_rate=0.95, damping=0.9))
        d.add_component(Regressors(name="reg", n_regs=1, disc_rate=0.999))
        d.set_error(disc_rate=0.99, power=vp)
        comps = list(d.components)
        grid.append((f"vp{vp}", _grid_model(comps, vp), tuple(comps)))
    return [GridBlock(grid, period=None, warmup=ctx["warmup"])]


def _x_of(ds):
    return (pd.DatetimeIndex(np.asarray(ds)).weekday < 2).astype(float)


def exog_provider(srs_ids, ds):
    x = _x_of(ds)
    return np.broadcast_to(x[:, None, None], (len(x), len(srs_ids), 1)).copy()


def test_a_reopened_universe_is_reproduced_from_its_state(tmp_path):
    from scipy.stats import t as t_dist
    path = str(tmp_path / "uni")
    dates = pd.date_range("2021-01-01", periods=N_DAYS, freq="D")
    rng = np.random.default_rng(0)
    df = pd.concat(
        [pd.DataFrame({"unique_id": f"s{i}", "ds": dates,
                       "y": BASE + BETA * _x_of(dates) + rng.normal(0, 0.4, N_DAYS)})
         for i in range(4)], ignore_index=True)
    uni = AutoFFSUniverse.create(path, season_length=None, warmup=WARMUP,
                                 max_batch_size=10, block_builder=exog_blocks,
                                 exog_provider=exog_provider)
    uni.fit(df, freq="D", h_template=UH)
    reopened = AutoFFSUniverse.open(path, block_builder=exog_blocks,
                                    exog_provider=exog_provider)
    fc = reopened.forecast(h=UH)
    acc = reopened.origin_state()
    assert sorted(acc["unique_id"]) == [f"s{i}" for i in range(4)]

    fut = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=UH, freq="D")
    xh = np.swapaxes(exog_provider(acc["unique_id"], fut), 0, 1)   # (q, h, 1)
    f, q, nu = (np.asarray(a) for a in _recompute(acc, UH, jnp.asarray(xh)))
    w = acc["Wc"]
    loc = (w[:, :, None] * f).sum(1)                                # (q, h)
    nu_b = nu[:, :, None]
    comp_sd = np.where(nu_b > 2, np.sqrt(q * nu_b / np.maximum(nu_b - 2, 1e-12)),
                       np.sqrt(q) * t_dist.ppf(0.975, nu_b) / 1.959963984540054)
    sd = (w[:, :, None] * comp_sd).sum(1)

    for j, uid in enumerate(acc["unique_id"]):
        rows = fc[fc["unique_id"] == uid].sort_values("ds")
        np.testing.assert_allclose(rows["AutoFFS"].to_numpy(), loc[j],
                                   rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(rows["AutoFFS-sd"].to_numpy(), sd[j],
                                   rtol=1e-10, atol=1e-10)


def test_origin_state_needs_a_grid_universe(tmp_path):
    uni = AutoFFSUniverse.create(str(tmp_path / "u"), season_length=None,
                                 grid_period=None)
    with pytest.raises(ValueError, match="legacy multi-model path"):
        uni.origin_state()
