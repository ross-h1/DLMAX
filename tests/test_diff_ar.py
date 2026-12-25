"""The differenced-AR block (DLMAX.ffs.diff_ar) and its place in the default wing.

* the block's families are what they claim (one coefficient, phi pinned at 1);
* ``AR(lags=...)`` -- a sparse lag set -- is the dense AR with the other lags
  pinned at zero, in the design, the iterated forecast and the filtered output;
* ``lag_fill="ffill"`` is causal, continuous across chunks, and survives leading NaN;
* ``grid_init`` starts a multiplicative twin at the level, not the drift;
* the default AutoFFS / AutoFFSUniverse are [wing, diff-AR per lag], ``diff_ar=False`` is the
  single-block wing bit for bit, and a single-block universe reopens single-block.
"""
import numpy as np
import pandas as pd
import pytest

from DLMAX import AutoFFS, AutoFFSUniverse
from DLMAX.dlm_core import iterated_obs_forecast
from DLMAX.ffs import diff_ar as da
from DLMAX.ffs.dlm_builder import AR
from DLMAX.ffs.discount_grid import (WING_DISC_PRIOR, WING_SEASONAL_PRIOR, _grid_model,
                                     grid_init, lag_design)
from DLMAX.ffs.grid_block import GridBlock, _ffill_lag_source

PERIOD, WARMUP, H = 4, 8, 4


def _panel(n=6, T=60, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    cols = {}
    for i in range(n):
        walk = 100 + np.cumsum(rng.normal(0.5, 1.0, T))
        cols[f"s{i}"] = walk + 2 * np.sin(2 * np.pi * t / PERIOD + i)
    return pd.DataFrame(cols, index=pd.RangeIndex(T))


def _long(wide):
    return (wide.reset_index().melt(id_vars="index", var_name="unique_id",
                                    value_name="y")
            .rename(columns={"index": "ds"}).dropna(subset=["y"]))


# --- the families --------------------------------------------------------------
def test_default_lags():
    assert da.default_lags(None) == [1]
    assert da.default_lags(1) == [1]
    assert da.default_lags(7) == [1, 7]


def test_families_one_per_error_law_and_two_states_wide():
    assert [n for n, _m, _c in da.diff_ar_grid(1)] == ["L1", "L1-v0"]
    g = da.diff_ar_grid(7, var_powers=[1.0, 0.25])
    assert [n for n, _m, _c in g] == ["L7", "L7-v0.25"]
    for _n, m, _c in g:                       # drift + one coefficient, on lag 7
        assert m.F.shape[0] == 2 and m.n_regs == 1 and m.ar_lags == (7,)
    _n, m1, _c = da.diff_ar_grid(1)[0]
    assert m1.ar_lags is None and m1.n_regs == 1     # lag 1 IS the dense AR(1)


def test_lag_ar_prior_pins_phi():
    ar = da.LagAR("ar", 3)
    assert ar.n_regs == 1 and ar.lags == (3,)

    class Ctx:
        n_series = 2
    m0, C0 = ar.elicit_prior(Ctx())
    np.testing.assert_array_equal(np.asarray(m0), [[1.0], [1.0]])
    np.testing.assert_allclose(np.asarray(C0), da.PHI_SD ** 2)


def test_build_diff_ar_fixes_the_model_constants():
    b = GridBlock.build_diff_ar(4, warmup=WARMUP)
    assert b.period is None and b.lag_fill == "ffill"
    assert b.clip == {"level": da.DRIFT_CLIP, "regression": da.AR_CLIP}
    assert b.regression_prior == da.REGRESSION_PRIOR
    assert b.n_regs == 1 and b.ar_lags == (4,) and b.lag_depth == 4
    assert b.is_autoregressive and b.nm == 6
    with pytest.raises(ValueError, match="diff_ar_blocks"):
        GridBlock.build_diff_ar([1, 4], warmup=WARMUP)
    assert [blk.lag_depth for blk in da.diff_ar_blocks([4, 1], warmup=WARMUP)] == [1, 4]


# --- AR(lags=...) ------------------------------------------------------------------
def test_contiguous_lags_are_the_dense_ar():
    a, b = AR("ar", lags=[3, 1, 2]), AR("ar", order=3)
    assert a.lags is None and a.n_regs == b.n_regs == 3

    class Ctx:
        n_series = 2
    for x, y in zip(a.elicit_prior(Ctx()), b.elicit_prior(Ctx())):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    with pytest.raises(ValueError):
        AR("ar", order=4, lags=[2, 5])


def test_sparse_lags_refused_on_the_multi_model_engine():
    from DLMAX.ffs.dlm_builder import DLM, LocalLevel
    dlm = DLM(family="Gaussian", n_series=2)
    dlm.add_component(LocalLevel("level", disc_rate=0.95))
    dlm.add_component(AR("ar", lags=[2, 5]))
    dlm.set_error(disc_rate=1.0, power=1)
    with pytest.raises(NotImplementedError, match="grid engine only"):
        dlm.compile(_panel(2, 30))


def test_iterated_forecast_sparse_equals_dense_with_zero_lags():
    """lag_idx is the dense recursion with the missing coefficients at exactly 0."""
    rng = np.random.default_rng(1)
    h, k_s = 9, 2                                    # 2 structural states
    seed = rng.normal(100, 5, 5)                     # depth 5, most-recent-first
    a_s = rng.normal(0, 1, (h, k_s))
    phi = np.array([0.6, 0.3])                       # on lags 2 and 5
    R_s = np.stack([np.eye(k_s) * 0.1] * h)
    var_phi = np.array([1e-3, 2e-3])
    F_s = np.array([1.0, 0.0])

    def run(n_reg, a_tail, r_tail, lag_idx):
        aH = np.concatenate([a_s, np.broadcast_to(a_tail, (h, n_reg))], axis=1)
        RH = np.zeros((h, k_s + n_reg, k_s + n_reg))
        RH[:, :k_s, :k_s] = R_s
        RH[:, k_s:, k_s:] = np.diag(r_tail)
        F = np.concatenate([F_s, np.zeros(n_reg)])
        return iterated_obs_forecast(jnp_(aH), jnp_(RH), 2.0, 1.0, 1.0,
                                     np.zeros(k_s + n_reg), jnp_(F), n_reg,
                                     jnp_(seed), lag_idx=lag_idx)

    f_s, q_s = run(2, phi, var_phi, (1, 4))
    dense_phi = np.zeros(5); dense_phi[[1, 4]] = phi
    dense_r = np.zeros(5); dense_r[[1, 4]] = var_phi
    f_d, q_d = run(5, dense_phi, dense_r, None)
    np.testing.assert_allclose(np.asarray(f_s), np.asarray(f_d), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(q_s), np.asarray(q_d), rtol=1e-14)


def jnp_(x):
    import jax.numpy as jnp
    return jnp.asarray(x, dtype=float)


class _DenseLagAR(AR):
    """The FIRST diff-AR build: AR(order=L) with phi on lag L and every other lag
    pinned at N(0, 1e-8^2). Kept here as the reference the sparse tail replaces."""

    def __init__(self, name, lag):
        super().__init__(name, order=lag, disc_rate=0.999, period=None, anchor=1.0)
        self.L = lag

    def elicit_prior(self, ctx):
        n, p = ctx.n_series, self.n_regs
        m0 = np.zeros((n, p)); m0[:, self.L - 1] = 1.0
        C0 = np.broadcast_to(np.eye(p) * da.PHI_SD ** 2, (n, p, p))
        return jnp_(m0), jnp_(C0)

    diffuse_prior = elicit_prior


def _dense_block(L):
    grid = [(f"L{L}" + ("" if vp == 1.0 else f"-v{vp:g}"),
             _grid_model([c := da.DiffLevel("level", 0.95, L), a := _DenseLagAR("ar", L)], vp),
             (c, a)) for vp in (1.0, 0.0)]
    return GridBlock(grid, period=None, warmup=WARMUP,
                     regression_prior=da.REGRESSION_PRIOR,
                     clip={"level": da.DRIFT_CLIP, "regression": da.AR_CLIP},
                     lag_fill="ffill")


def test_sparse_block_matches_the_dense_pinned_block():
    """Dropping the zero-pinned coefficients moves the forecast only at the level
    of their 1e-16 prior variance."""
    y = _panel(4, 50).to_numpy()
    for L in (1, PERIOD):
        new = GridBlock.build_diff_ar(L, warmup=WARMUP)
        old = _dense_block(L)
        assert old.n_regs == L and new.n_regs == 1
        new.scan_filter(y); old.scan_filter(y)
        ln, sn, _ = new.forecast(H)
        lo, so, _ = old.forecast(H)
        # measured 2026-11-30: lag 1 identical, lag 4 3e-14 (loc) / 5e-13 (sd)
        np.testing.assert_allclose(np.asarray(ln), np.asarray(lo), rtol=1e-12)
        np.testing.assert_allclose(np.asarray(sn), np.asarray(so), rtol=1e-11)


# --- lag_fill --------------------------------------------------------------------
def test_ffill_lag_source():
    a = np.array([[np.nan, 1.0, np.nan],
                  [2.0, np.nan, np.nan],
                  [np.nan, 3.0, np.nan],
                  [4.0, np.nan, np.nan]])
    out = _ffill_lag_source(a)
    np.testing.assert_array_equal(out[:, 0], [2, 2, 2, 4])     # lead = first obs
    np.testing.assert_array_equal(out[:, 1], [1, 1, 3, 3])     # carried forward
    assert np.isnan(out[:, 2]).all()                            # never observed
    clean = np.arange(12.0).reshape(4, 3)
    np.testing.assert_array_equal(_ffill_lag_source(clean), clean)


def test_ffill_design_backfills_presample_with_y0():
    """On clean data the ffill design is lag_design with the pre-sample rows = y_0,
    i.e. the FFS prototype's patched lag_design, exactly."""
    y = _panel(3, 20).to_numpy()
    b = GridBlock.build_diff_ar(4, warmup=WARMUP)
    xs, _xh, sl = b._rolling_designs(y, H)
    hist = np.broadcast_to(y[:1], (4, y.shape[1]))
    ref = lag_design(y[:-H], 4, history=hist)[..., [3]]          # lag 4 only
    np.testing.assert_array_equal(np.asarray(xs), np.transpose(np.asarray(ref), (1, 0, 2)))
    ref_sl = lag_design(y[:-H + 1], 4, history=hist)[1:]
    np.testing.assert_array_equal(np.asarray(sl), np.transpose(np.asarray(ref_sl), (1, 0, 2)))


def test_ffill_streaming_is_continuous_across_chunks():
    y = _panel(3, 40).to_numpy().copy()
    y[:5, 1] = np.nan                                  # a late launcher
    one = GridBlock.build_diff_ar(4, warmup=WARMUP)
    two = GridBlock.build_diff_ar(4, warmup=WARMUP)
    one.scan_filter(y)
    two.scan_filter(y[:17]).scan_filter(y[17:])
    np.testing.assert_array_equal(one._lags, two._lags)
    l1, s1, _ = one.forecast(H)
    l2, s2, _ = two.forecast(H)
    np.testing.assert_allclose(np.asarray(l1), np.asarray(l2), rtol=1e-12, atol=0)
    assert np.isfinite(np.asarray(l1)).all() and np.isfinite(np.asarray(s1)).all()


def test_zero_fill_is_still_the_default():
    b = GridBlock.build(PERIOD, warmup=WARMUP)
    assert b.lag_fill is None
    with pytest.raises(ValueError):
        GridBlock(b._grid, period=PERIOD, warmup=WARMUP, lag_fill="bfill")


# --- grid_init ---------------------------------------------------------------------
def test_grid_init_multiplicative_twin_starts_at_the_level():
    y = _panel(1, 30).to_numpy()[:, 0]
    (_n, _ma, comps_a), (_n2, _mm, comps_m) = da.diff_ar_grid(1)
    add = grid_init(comps_a, y, WARMUP, var_power=1.0)
    mul = grid_init(comps_m, y, WARMUP, var_power=0.0)
    drift0 = float(np.asarray(add["m"])[0])
    level0 = drift0 + y[0] * 1.0                       # phi0 = 1 on lag 1
    # var_scale(f, 0) = f^2: the M twin's s0 is V0 / level0^2, not V0 / drift0^2
    np.testing.assert_allclose(float(mul["s"]) * level0 ** 2, float(add["s"]), rtol=1e-12)


def test_grid_init_untouched_without_diff_lag():
    from DLMAX.ffs.discount_grid import build_grid
    y = _panel(1, 30).to_numpy()[:, 0]
    _n, _m, comps = build_grid(PERIOD)[0]
    a = grid_init(comps, y, WARMUP, var_power=0.0)
    assert not any(hasattr(c, "diff_lag") for c in comps)
    assert np.isfinite(float(a["s"]))


# --- the default wing --------------------------------------------------------------
def _cv(model, df):
    return model.cross_validation(df, h=H, n_windows=1)


def test_default_wing_is_wing_plus_diff_ar():
    df = _long(_panel())
    got = _cv(AutoFFS(season_length=PERIOD, warmup=WARMUP), df)
    wing = GridBlock.build(period=PERIOD, warmup=WARMUP, disc_prior=WING_DISC_PRIOR,
                           seasonal_prior=WING_SEASONAL_PRIOR)
    diff = da.diff_ar_blocks([1, PERIOD], warmup=WARMUP, disc_prior=WING_DISC_PRIOR,
                             seasonal_prior=WING_SEASONAL_PRIOR)
    ref = _cv(AutoFFS(blocks=[wing] + diff, learn_dma=True), df)
    np.testing.assert_array_equal(got["AutoFFS"].to_numpy(), ref["AutoFFS"].to_numpy())
    np.testing.assert_array_equal(got["AutoFFS-sd"].to_numpy(),
                                  ref["AutoFFS-sd"].to_numpy())


def test_diff_ar_off_is_the_single_block_wing():
    df = _long(_panel())
    got = _cv(AutoFFS(season_length=PERIOD, warmup=WARMUP, diff_ar=False), df)
    wing = GridBlock.build(period=PERIOD, warmup=WARMUP, disc_prior=WING_DISC_PRIOR,
                           seasonal_prior=WING_SEASONAL_PRIOR)
    ref = _cv(AutoFFS(blocks=[wing], learn_dma=True), df)
    np.testing.assert_array_equal(got["AutoFFS"].to_numpy(), ref["AutoFFS"].to_numpy())


def test_diff_ar_with_blocks_is_an_error():
    wing = GridBlock.build(period=PERIOD, warmup=WARMUP)
    with pytest.raises(ValueError):
        AutoFFS(blocks=[wing], diff_ar=True)


def test_universe_default_is_two_blocks_and_round_trips(tmp_path):
    df = _long(_panel())
    uni = AutoFFSUniverse.create(str(tmp_path / "u"), season_length=PERIOD,
                                 warmup=WARMUP)
    assert uni._multiblock and uni.diff_ar
    kinds = [sp[13] if len(sp) > 13 else "grid" for sp in uni._block_specs]
    assert kinds == ["grid", "diff_ar", "diff_ar"]
    assert [tuple(sp[14]) for sp in uni._block_specs[1:]] == [(1,), (PERIOD,)]
    assert uni._union_learn_dma == uni.grid_learn_dma
    uni.fit(df.assign(ds=df["ds"].astype(int)), freq=1, h_template=H)
    f1 = uni.forecast(h=H)
    again = AutoFFSUniverse.open(str(tmp_path / "u"))
    assert again._multiblock and again.diff_ar
    f2 = again.forecast(h=H)
    np.testing.assert_array_equal(f1["AutoFFS"].to_numpy(), f2["AutoFFS"].to_numpy())


def test_single_block_universe_reopens_single_block(tmp_path):
    df = _long(_panel())
    uni = AutoFFSUniverse.create(str(tmp_path / "u"), season_length=PERIOD,
                                 warmup=WARMUP, diff_ar=False)
    assert not uni._multiblock
    uni.fit(df.assign(ds=df["ds"].astype(int)), freq=1, h_template=H)
    f1 = uni.forecast(h=H)
    again = AutoFFSUniverse.open(str(tmp_path / "u"))
    assert not again._multiblock and not again.diff_ar
    np.testing.assert_array_equal(f1["AutoFFS"].to_numpy(),
                                  again.forecast(h=H)["AutoFFS"].to_numpy())


def _phi_after(ys):
    """Per-worker (mean, variance) of phi after a fresh lag-1 block filters ``ys``."""
    import jax.numpy as jnp
    blk = GridBlock.build_diff_ar(1, warmup=WARMUP)
    blk.scan_filter(np.asarray(ys, float)[:, None])
    st = blk._carry[0][0]
    m = np.asarray(st["m"])[:, 0]                          # (fam, wing, 2)
    Z = np.asarray(st["Z"])[:, 0]
    C = np.asarray(jnp.einsum("...ji,...jk->...ik", Z, Z))
    return m[..., 1], C[..., 1, 1]


def test_phi_stays_pinned_through_a_late_launchers_leading_nan():
    """A late launcher (leading NaN, the M5 add path) keeps phi pinned at 1.

    The discount logits started at logit(0.95) unclipped, and only a learning step
    clipped them -- none runs on a warmup or missing step -- so phi was discounted
    at 0.95 (box [0.999, 0.99999]) through the NaN prefix: after ~800 missing days
    its 1e-16 pin was O(0.05), phi drifted to ~0, and one large observation drove it
    above 1 (M5 forecasts of 1e12 within days of a series' launch)."""
    rng = np.random.default_rng(0)
    window = 10 + rng.poisson(1.0, 3 * WARMUP).astype(float)
    m_clean, v_clean = _phi_after(window)
    m_late, v_late = _phi_after(np.concatenate([np.full(800, np.nan), window]))
    np.testing.assert_allclose(m_late, 1.0, atol=1e-6)
    np.testing.assert_allclose(m_clean, 1.0, atol=1e-6)
    # 800 steps at the box floor 0.999 can at most grow it ~(1/0.999)^800 ~ 2.2x
    assert (v_late < 10 * v_clean).all() and (v_late < 1e-14).all()


def test_initial_discounts_start_inside_the_ar_box():
    """The AR column's starting logit is inside its box, before any learning step."""
    from DLMAX.ffs.discount_grid import _logit
    blk = GridBlock.build_diff_ar(1, warmup=WARMUP)
    blk.scan_filter(np.full((WARMUP, 1), 10.0))          # warmup only: no learning step
    wth = np.asarray(blk._carry[0][5])                    # (fam, q, wing, P)
    ar_col = wth[..., 1]
    assert (ar_col >= _logit(da.AR_CLIP[0]) - 1e-12).all()
