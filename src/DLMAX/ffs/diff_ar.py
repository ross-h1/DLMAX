"""Differenced-AR families: a local level on the lag-L differences, with the AR
coefficient on lag L pinned at 1.

The model, for each lag ``L`` in the block,

    y_t = c_t + phi * y_{t-L} + eps_t,        phi ~ N(1, PHI_SD^2),  PHI_SD = 1e-8,

where ``c_t`` is a local level on the scale of the lag-``L`` differences. With
``phi`` pinned at 1 this is exactly a local level on ``y_t - y_{t-L}``: lag 1 is a
random walk with a time-varying drift (ETS(A,A,N) at alpha = 1), lag ``m`` the
seasonal random walk with a drift on the seasonal differences. They cover the
alpha ~ 1 series a smoothing grid fits badly, and they join the wing as their own
:class:`~DLMAX.ffs.grid_block.GridBlock` per lag under the union DMA.

Why it is built the way it is (FFS ``scripts/m4_ar_diff``, 2026-11-26/28; the
one-block-per-lag layout 2026-11-30):

* **One block per lag, one coefficient per family.** ``phi`` is
  ``AR(lags=[L])`` -- a single coefficient on ``y_{t-L}`` over an ``L``-deep lag
  history -- so every family is 2 states wide (drift + ``phi``). Families in a
  block share one lag design, so lags ``[1, m]`` are two blocks, both under the
  union DMA. (The first version put every lag in one block over a shared
  ``AR(m)`` tail with the other lags pinned at 0: the same model to ~1e-16 of
  prior variance, at ``m + 1`` states per family -- +50% on the M5 roll.)
* **``phi`` has prior sd 1e-8.** At 1e-4 / 1e-5 a long series moves it and the
  "random walk" acquires a trend. It cannot be exactly fixed -- the QR filter's
  RTRL autodiff needs a non-zero covariance root.
* **The AR discount is boxed at [0.999, 0.99999]**, so the coefficient stays put;
  every AR experiment that let it drift went explosive.
* **The drift's discount is boxed at [0.9, 0.9999].** At the wing's yearly level
  floor (0.2) the drift chases the last change.
* **Pre-sample lags are the first observation, not 0** (``lag_fill="ffill"`` on
  the block), so at t = 0 the model reads ``y_0 = c + y_0`` and the drift starts
  near zero rather than at ``y_0``. Missing values in the lag source are carried
  forward from the last observation, so a late launcher's first lags are its own
  first value and never NaN.
* **A multiplicative-error twin starts its obs scale at the level.** The static
  ``F`` has the AR tail at zero, so ``grid_init``'s ``m0 . F`` is the drift alone;
  for a family marked ``diff_lag`` with ``var_power != 1`` it rescales by the
  level ``drift0 + y_0 * sum(phi0)`` instead (otherwise the twin starts ~580x too
  wide on a yearly series).
"""
from __future__ import annotations

import jax.numpy as jnp

from DLMAX.ffs.dlm_builder import AR, LocalLevel

# --- the published spec -----------------------------------------------------
PHI_SD = 1e-8                    # prior sd of phi and of every switched-off lag
AR_CLIP = (0.999, 0.99999)       # the AR coefficient's discount box: fixed
DRIFT_CLIP = (0.9, 0.9999)       # the drift's discount box
REGRESSION_PRIOR = 5.0           # N(5, 1) discount prior on the AR block
VAR_FLOOR = 1e-6


def default_lags(period) -> list[int]:
    """Lag 1, plus the seasonal period when there is one (``[1]`` otherwise)."""
    p = None if period is None else int(period)
    return [1] if p is None or p <= 1 else [1, p]


class DiffLevel(LocalLevel):
    """Local level on the lag-``L`` differences (the drift under ``phi = 1``).

    Diffuse prior from the warm-up window, scaled as for first differences:
    ``m0 = L * mean(dy)``, ``C0 = 10 * L * var(dy)``.
    """

    def __init__(self, name, disc_rate, lag):
        super().__init__(name, disc_rate=disc_rate)
        self.diff_lag = int(lag)

    def diffuse_prior(self, ctx):
        d = jnp.diff(jnp.asarray(ctx.init_data.values), axis=0)
        L = self.diff_lag
        m0 = (L * jnp.nanmean(d, axis=0))[:, None]
        C0 = (10.0 * L * jnp.maximum(jnp.nanvar(d, axis=0), VAR_FLOOR))[:, None, None]
        return m0, C0

    elicit_prior = diffuse_prior


class LagAR(AR):
    """One AR coefficient, on lag ``lag``, with prior ``N(1, sigma^2)``: with the
    default ``sigma``, ``phi`` pinned at 1. ``AR(lags=[lag])`` underneath, so
    the state is one coefficient whatever the lag."""

    def __init__(self, name, lag, sigma=PHI_SD, disc_rate=0.999):
        super().__init__(name, lags=[int(lag)], disc_rate=disc_rate,
                         minnesota_lambda=0.2, period=None, anchor=1.0)
        self.lag, self.sigma = int(lag), float(sigma)

    def elicit_prior(self, ctx):
        n = ctx.n_series
        return jnp.ones((n, 1)), jnp.full((n, 1, 1), self.sigma ** 2)

    def diffuse_prior(self, ctx):
        return self.elicit_prior(ctx)


def _lags(lags) -> list[int]:
    out = sorted({int(L) for L in lags})
    if not out or out[0] < 1:
        raise ValueError(f"diff-AR lags must be positive integers, got {out}")
    return out


def diff_ar_grid(lag, var_powers=None):
    """``[(name, GridModel, comps)]`` for ONE lag: one family per error law.

    ``var_powers`` follows :func:`~DLMAX.ffs.discount_grid.build_grid`: ``None``
    for the wing's additive / multiplicative pair ``(1, 0)``, or a list such as
    ``[1.0, 0.25]`` (M5). Names are ``L<lag>`` plus ``-v<p>`` off the additive law.
    """
    from DLMAX.ffs.discount_grid import _grid_model

    (L,) = _lags([lag])
    vps = (1.0, 0.0) if var_powers is None else tuple(float(v) for v in var_powers)
    out = []
    for vp in vps:
        comps = (DiffLevel("level", 0.95, L), LagAR("ar", L))
        m = _grid_model(list(comps), vp)
        out.append((f"L{L}" + ("" if vp == 1.0 else f"-v{vp:g}"), m, comps))
    return out


def diff_ar_blocks(lags, **kw):
    """One :meth:`GridBlock.build_diff_ar <DLMAX.ffs.grid_block.GridBlock.build_diff_ar>`
    block per lag, ascending; ``kw`` goes to each (``warmup`` is required)."""
    from DLMAX.ffs.grid_block import GridBlock
    return [GridBlock.build_diff_ar(L, **kw) for L in _lags(lags)]
