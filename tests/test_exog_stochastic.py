"""Stochastic exogenous regressors through the universes.

The kernels could always widen the predictive for a regressor that is itself a
forecast -- ``multi_model_dlm.forecast_exog(future_var=)`` and
``uv_dlm.forecast(regressors_var=)``, via the shared ``_regressor_var_prop``
term ``sum_k (E[phi_k]^2 + Var(phi_k)) Var(x_k)``. No orchestrator passed a
variance, so through a universe every regressor was treated as known, and the
intervals were too narrow whenever the future design was a forecast.

``exog_var_provider`` is the variance companion to ``exog_provider``, with the
same ``(srs_ids, ds) -> (T, n_series, n_reg)`` signature, used at forecast
time. The properties pinned here:

* a zero variance is the known-X forecast, **bitwise**, on both paths;
* a positive variance leaves the mean alone and widens the spread at every
  horizon;
* the added variance is linear in the supplied one, which is the shape of the
  ``_regressor_var_prop`` term (a wrong wiring -- variance added to the mean,
  squared, or applied to the structural slots -- breaks one of these).
"""

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import pandas as pd
import pytest

from DLMAX.ffs.discount_grid import _grid_model
from DLMAX.ffs.dlm_builder import DLM, LocalTrend, Regressors
from DLMAX.ffs.grid_block import GridBlock
from DLMAX.ffs_core import AutoFFSUniverse

BASE, BETA, N_DAYS, H, WARMUP = 10.0, 5.0, 120, 14, 14


# --- module-level builders/providers: persisted by NAME, re-supplied on open() ---
def grid_blocks(init_data, h, ctx):
    grid = []
    for vp in (1.0, 0.25):
        d = DLM(n_series=1)
        d.add_component(LocalTrend(name="trend", disc_rate=0.95, damping=0.9))
        d.add_component(Regressors(name="reg", n_regs=1, disc_rate=0.999))
        d.set_error(disc_rate=0.99, power=vp)
        comps = list(d.components)
        grid.append((f"vp{vp}", _grid_model(comps, vp), tuple(comps)))
    return [GridBlock(grid, period=None, warmup=ctx["warmup"])]


def legacy_builder(init_data, h, ctx):
    n = init_data.shape[1]
    dlm = DLM(family="Gaussian", n_series=n)
    dlm.add_component(LocalTrend(name="trend", disc_rate=0.95, damping=0.9))
    dlm.add_component(
        Regressors(name="reg", n_regs=1, disc_rate=0.999, damping=1.0, x_scale=0.5))
    dlm.set_error(disc_rate=1.0, power=[1.0, 0.5], nu0=1)
    models, desc = dlm.compile_universe(init_data, h=h,
                                        warmup_steps=ctx.warmup_steps)
    desc = desc.copy()
    desc["Class"] = ["v" + str(p) for p in desc["error.power"]]
    return models, desc.set_index("key")


def _x_of(ds):
    return (pd.DatetimeIndex(np.asarray(ds)).weekday < 2).astype(float)


def exog_provider(srs_ids, ds):
    x = _x_of(ds)
    return np.broadcast_to(x[:, None, None], (len(x), len(srs_ids), 1)).copy()


def _const_var(v):
    def provider(srs_ids, ds):
        return np.full((len(ds), len(srs_ids), 1), float(v))
    provider.__name__ = f"var_{v}"
    return provider


var_zero, var_one, var_two = _const_var(0.0), _const_var(1.0), _const_var(2.0)


def var_negative(srs_ids, ds):
    return np.full((len(ds), len(srs_ids), 1), -1.0)


def _df(n_series=4):
    dates = pd.date_range("2021-01-01", periods=N_DAYS, freq="D")
    rng = np.random.default_rng(0)
    x = _x_of(dates)
    return pd.concat(
        [pd.DataFrame({"unique_id": f"s{i}", "ds": dates,
                       "y": BASE + BETA * x + rng.normal(0, 0.4, N_DAYS)})
         for i in range(n_series)], ignore_index=True)


def _uni(path, mode, var_provider=None):
    if mode == "grid":
        kw = dict(block_builder=grid_blocks, warmup=WARMUP)
    else:
        kw = dict(grid_period=None, universe_builder=legacy_builder,
                  warmup_steps=WARMUP)
    uni = AutoFFSUniverse.create(path, season_length=None, max_batch_size=10,
                                 exog_provider=exog_provider,
                                 exog_var_provider=var_provider, **kw)
    uni.fit(_df(), freq="D", h_template=H) if mode == "grid" else uni.fit(_df(), freq="D")
    return uni


def _fc(uni):
    return uni.forecast(h=H).sort_values(["unique_id", "ds"]).reset_index(drop=True)


MODES = ["grid", "legacy"]


@pytest.mark.parametrize("mode", MODES)
def test_zero_variance_is_the_known_x_forecast_bitwise(tmp_path, mode):
    known = _fc(_uni(str(tmp_path / "a"), mode))
    zero = _fc(_uni(str(tmp_path / "b"), mode, var_zero))
    np.testing.assert_array_equal(zero["AutoFFS"], known["AutoFFS"])
    np.testing.assert_array_equal(zero["AutoFFS-sd"], known["AutoFFS-sd"])


@pytest.mark.parametrize("mode", MODES)
def test_a_stochastic_regressor_widens_the_spread_not_the_mean(tmp_path, mode):
    known = _fc(_uni(str(tmp_path / "a"), mode))
    noisy = _fc(_uni(str(tmp_path / "b"), mode, var_one))
    np.testing.assert_allclose(noisy["AutoFFS"], known["AutoFFS"],
                               rtol=1e-12, atol=1e-12)
    assert np.all(noisy["AutoFFS-sd"].to_numpy() > known["AutoFFS-sd"].to_numpy())


def test_the_added_variance_is_linear_in_the_supplied_one():
    """At the block, per worker: q(v=2) - q(0) == 2 (q(v=1) - q(0)), and >= 0.
    Checked on the raw per-worker variances, before the DMA combine (whose
    quantile matching is not linear)."""
    q = 4
    dates = pd.date_range("2021-01-01", periods=N_DAYS, freq="D")
    df = _df(q)
    arr = np.column_stack([df[df.unique_id == f"s{i}"]["y"].to_numpy()
                           for i in range(q)])
    blk = grid_blocks(None, H, {"warmup": WARMUP})[0]
    blk.scan_filter(arr, regressors=exog_provider(range(q), dates))  # (T, q, 1)
    fut = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=H, freq="D")
    xh = exog_provider(range(q), fut).swapaxes(0, 1)            # (q, h, 1)
    qh = {}
    for v in (0.0, 1.0, 2.0):
        _l, _s, comp = blk.forecast(H, exog_future=xh,
                                    exog_future_var=np.full_like(xh, v))
        qh[v] = np.asarray(comp["QHc"])
    d1, d2 = qh[1.0] - qh[0.0], qh[2.0] - qh[0.0]
    assert np.all(d1 > 0)
    np.testing.assert_allclose(d2, 2.0 * d1, rtol=1e-10)
    _l, _s, comp_known = blk.forecast(H, exog_future=xh)
    np.testing.assert_array_equal(np.asarray(comp_known["QHc"]), qh[0.0])


def test_the_variance_provider_survives_reopen(tmp_path):
    path = str(tmp_path / "uni")
    before = _fc(_uni(path, "grid", var_one))
    reopened = AutoFFSUniverse.open(path, block_builder=grid_blocks,
                                    exog_provider=exog_provider,
                                    exog_var_provider=var_one)
    np.testing.assert_array_equal(_fc(reopened)["AutoFFS-sd"], before["AutoFFS-sd"])


# --- refusals ----------------------------------------------------------------

def test_a_variance_provider_needs_an_exog_provider(tmp_path):
    with pytest.raises(ValueError, match="needs an exog_provider"):
        AutoFFSUniverse.create(str(tmp_path / "u"), season_length=None,
                               block_builder=grid_blocks, exog_var_provider=var_one)


def test_a_negative_variance_is_refused(tmp_path):
    uni = _uni(str(tmp_path / "u"), "grid", var_negative)
    with pytest.raises(ValueError, match="negative or non-finite"):
        uni.forecast(h=H)


def test_grid_block_refuses_a_variance_with_nowhere_to_go():
    q = 2
    dates = pd.date_range("2021-01-01", periods=N_DAYS, freq="D")
    arr = _df(q)["y"].to_numpy().reshape(q, N_DAYS).T
    blk = grid_blocks(None, H, {"warmup": WARMUP})[0]
    blk.scan_filter(arr, regressors=exog_provider(range(q), dates))
    xh = np.zeros((q, H, 1))
    with pytest.raises(ValueError, match="needs exog_future"):
        blk.forecast(H, exog_future_var=np.ones((q, H, 1)))
    with pytest.raises(ValueError, match="match exog_future"):
        blk.forecast(H, exog_future=xh, exog_future_var=np.ones((q, H - 1, 1)))
