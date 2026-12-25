"""ComponentBlock — a block built from the component DSL (block refactor).

Closes the "same face at every level" loop: components -> DLM -> block ->
AutoFFS(blocks=[...]), with no universe_builder plumbing. A swept spec is the
block's DMA'd model set; a scalar spec is a single-model block; and a DSL block
composes with the standard StaticBlock in one list.
"""

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import pandas as pd

from DLMAX.ffs_core import AutoFFS
from DLMAX.ffs.component_block import ComponentBlock
from DLMAX.ffs.static_block import StaticBlock
from DLMAX.ffs.dlm_builder import DLM, LocalTrend


def _wide(n=3, L=30, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(L)
    return pd.DataFrame(
        {f"s{i}": 100.0 + 2 * t + rng.normal(0, 1, L) for i in range(n)},
        index=np.arange(L),
    )


def test_component_block_sweep_runs():
    wide = _wide()
    dlm = (DLM(family="Gaussian")
           .add_component(LocalTrend(name="trend", disc_rate=[0.9, 0.95, 0.99]))
           .set_error())
    cv = AutoFFS(blocks=[ComponentBlock(dlm, warmup=4)]).cross_validation(
        wide, h=4, n_windows=1, freq=1)
    assert {"unique_id", "ds", "AutoFFS", "AutoFFS-sd"} <= set(cv.columns)
    assert len(cv) == 3 * 4
    assert np.all(np.isfinite(cv["AutoFFS"].values))
    assert np.all(np.isfinite(cv["AutoFFS-sd"].values))


def test_component_block_single_model_runs():
    wide = _wide(seed=1)
    dlm = (DLM(family="Gaussian")
           .add_component(LocalTrend(name="trend", disc_rate=0.95))
           .set_error())
    cv = AutoFFS(blocks=[ComponentBlock(dlm, warmup=4)]).cross_validation(
        wide, h=4, n_windows=1, freq=1)
    assert np.all(np.isfinite(cv["AutoFFS"].values))


def test_component_block_composes_with_static_grid():
    wide = _wide(seed=2)
    dlm = (DLM(family="Gaussian")
           .add_component(LocalTrend(name="trend", disc_rate=[0.9, 0.99]))
           .set_error())
    cv = AutoFFS(blocks=[
        ComponentBlock(dlm, warmup=4),
        StaticBlock(season_length=None, n_seas_comps=None, warmup=4),
    ]).cross_validation(wide, h=4, n_windows=1, freq=1)
    assert np.all(np.isfinite(cv["AutoFFS"].values))
    assert len(cv) == 3 * 4


# --------------------------------------------------------------------------
# an AR component through the block
# --------------------------------------------------------------------------
# A DSL AR component used to vanish from this block's forecasts. The streaming
# face never handed the tail its lags, so it filtered against a zero design and
# contributed nothing, and forecast() took the plain path that holds the design
# fixed. CV refused the model outright, asking for include_ar=True, which this
# block gave no way to pass.

from DLMAX.ffs.dlm_builder import AR, LocalLevel   # noqa: E402

AR_T, AR_Q, AR_H, AR_WARM = 120, 3, 6, 10
CV_STREAM_RTOL = 1e-11     # the static-block streaming tests' tolerance


def _ar_arr(seed=0, phi=0.8):
    rng = np.random.default_rng(seed)
    Y = np.zeros((AR_T, AR_Q))
    e = rng.normal(size=(AR_T, AR_Q))
    for t in range(1, AR_T):
        Y[t] = phi * Y[t - 1] + e[t]
    return Y + 50.0


def _ar_dlm(with_ar=True, order=2):
    d = DLM(family="Gaussian").add_component(LocalLevel(name="lvl", disc_rate=0.99))
    if with_ar:
        d = d.add_component(AR(name="ar", order=order, disc_rate=[0.99, 0.999]))
    return d.set_error()


def test_ar_component_block_cross_validates():
    arr = _ar_arr()
    wide = pd.DataFrame({f"s{j}": arr[:, j] for j in range(AR_Q)},
                        index=np.arange(AR_T))
    cv = AutoFFS(blocks=[ComponentBlock(_ar_dlm(), warmup=AR_WARM)]).cross_validation(
        wide, h=AR_H, n_windows=2, freq=1)
    assert np.all(np.isfinite(cv["AutoFFS"].values))
    assert np.all(np.isfinite(cv["AutoFFS-sd"].values))


def test_ar_terms_reach_the_streamed_forecast():
    """With the tail dropped, the AR model's forecast equalled the level-only
    model's to the last digit."""
    arr = _ar_arr()
    wide = pd.DataFrame({f"s{j}": arr[:, j] for j in range(AR_Q)},
                        index=np.arange(AR_T))
    fc = {}
    for with_ar in (False, True):
        out = AutoFFS(blocks=[ComponentBlock(_ar_dlm(with_ar), warmup=AR_WARM)]
                      ).fit(wide).forecast(AR_H)
        fc[with_ar] = out["AutoFFS"].values
    assert not np.allclose(fc[True], fc[False], rtol=1e-6, atol=1e-6)


def test_ar_streaming_matches_cv_given_the_same_prior_window():
    """The load-bearing test, as for the static block: hand the stream CV's
    prior window and the per-model h-step predictive must agree, which pins the
    lag feed in the filter AND the iterated forecast's seed."""
    arr = _ar_arr(seed=1)
    srs = [f"s{j}" for j in range(AR_Q)]
    cut = AR_T - AR_H - 1

    cv = ComponentBlock(_ar_dlm(), warmup=AR_WARM).forecast_rolling(
        srs, arr, np.array([cut], dtype=np.int32), AR_H,
        warmup_steps=AR_WARM, capture_trace=True)
    f_cv, q_cv = np.asarray(cv.f_h)[0], np.asarray(cv.q_h)[0]     # (M, q, h)

    blk = ComponentBlock(_ar_dlm(), warmup=AR_WARM)
    blk.h_template = AR_H
    blk._ensure_stream(arr[:cut + 1], init_window=arr)
    for i in range(cut + 1):
        blk.fwd_filter(arr[i])
    _loc, _sd, comp = blk.forecast(AR_H)
    f_st = np.moveaxis(np.asarray(comp["LOCc"]), 0, 1)
    q_st = np.moveaxis(np.asarray(comp["QHc"]), 0, 1)

    np.testing.assert_allclose(f_st, f_cv, rtol=CV_STREAM_RTOL, atol=0)
    np.testing.assert_allclose(q_st, q_cv, rtol=CV_STREAM_RTOL, atol=0)


def test_component_block_derives_include_ar():
    assert ComponentBlock(_ar_dlm()).include_ar is True
    assert ComponentBlock(_ar_dlm(with_ar=False)).include_ar is False
