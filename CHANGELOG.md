# Changelog

Notable changes to DLMAX (published on PyPI as `awen-dlmax`).

Every release carries a **Numerical behaviour** section. SemVer describes the
API and says nothing about the change that actually costs you: a release can
keep every signature identical and still move every number. Anything that can
change a forecast is recorded there, with the affected path named.

## 0.4.0

### Added

- **The differenced-AR blocks are part of the default wing.** `AutoFFS` and
  `AutoFFSUniverse` now run the wing plus one differenced-AR block per lag under
  the union DMA instead of the wing alone. Each block
  (`GridBlock.build_diff_ar(lag)`; `DLMAX.ffs.diff_ar.diff_ar_blocks(lags)` for
  the list) has one family per error law: a local level on the lag-`L`
  differences plus a single AR coefficient on lag `L` pinned at 1 (prior sd
  1e-8), so every family is 2 states wide whatever the lag.
  Lag 1 is a random walk with drift, i.e. ETS(A,A,N) at alpha = 1; lag `m` a
  seasonal random walk with drift. Default lags are `[1, season_length]`
  (`diff_ar_lags=` overrides); the error laws, warmup, DMA rates and discount
  priors are the wing's. Its own constants: drift discount box `[0.9, 0.9999]`,
  AR discount box `[0.999, 0.99999]`, AR discount prior N(5, 1).

  On the full M4 panels (FFS `scripts/m4_ar_diff`) the pair beats the wing alone
  on MASE, log score, MSIS and sMAPE for yearly, quarterly, weekly and daily, is
  level on monthly, and loses on hourly (where the new families win weight on
  their one-step record and extrapolate poorly over the day).

  Two supporting pieces, both scoped to the new block:
  `GridBlock(lag_fill="ffill")` fills an AR tail's pre-sample lags with the
  first observation and carries missing values forward (the default `None` keeps
  zero-fill), and `grid_init` starts a `diff_lag` family's non-additive twin at
  the level rather than the drift.

- **`AR(lags=[...])`: an AR tail on a sparse lag set** (grid engine). `AR("ar",
  lags=[7])` is one coefficient on `y_{t-7}`; the state carries `len(lags)`
  coefficients over a `max(lags)`-deep lag history, so a seasonal lag costs one
  state rather than `period`. `order=p` is unchanged (`lags=[1..p]` normalises to
  it, bit for bit). The lag design, the trailing-observation buffer, the
  streaming one-step row and the iterated multi-step forecast all honour it
  (`GridModel.ar_lags`, `GridBlock.ar_lags` / `lag_depth`,
  `iterated_obs_forecast(lag_idx=)`); the iterated forecast equals the dense one
  with the missing coefficients at zero to 1e-14. The `DLM.compile` / multi-model engine
  (StaticBlock, ComponentBlock, AutoFFSLegacy) refuses
  a sparse lag set (`NotImplementedError`) rather than fill the gaps. `seed_lags`
  for a sparse tail is the full `(q, max(lags))` history.

- **A joint, cross-series log likelihood for the Allocator.** Every score in
  the library is per-series and independent: `LogScore` is a Gaussian density
  broadcast over `(n_models, n_series, h)` and `PowerLawUpdate` normalises along
  the model axis only, so series rows never mix. For a correlated panel that is
  the wrong scoring rule — it can prefer a member that is marginally adequate
  but jointly poor.

  `MVLogScore` + `MVForecastBundle` (`dlm_core`) score the observation *vector*
  under each member's own `N(f_m, Q_m Σ_m)`. The Quintana/West collapse makes
  it cheap: `Q_m` is a **scalar**, so it is one triangular solve per member
  against a supplied Cholesky.

  The change is **purely additive** — `allocator_step`, `LogScore`,
  `PowerLawUpdate` and `Allocator` are untouched. That works because a coupled
  block presents as **one pseudo-series**: `PowerLawUpdate` takes
  `(n_srs, n_models)`, so `n_srs = 1` carrying the joint density flows through
  the existing two-level DMA with both `pdr` and `mdr` still active.

  Two points that are not incidental. `Σ` is **per member**, because each
  estimates it from its own one-step errors — a fast-discount member tracks
  harder, leaves smaller residuals and learns a tighter `Σ_m` — so `log|Σ_m|`
  is the term that charges a member for its own over-confidence and must not be
  dropped. And the score is **shifted** by the max over members: a joint density
  over `q` series is ~`q` times larger in magnitude than a per-series one and
  would underflow to a hard zero at `q ≈ 300` when `allocator_step`
  exponentiates it. The shift is exactly weight-preserving, since every use of
  the likelihoods inside `PowerLawUpdate` is a ratio.

  At a diagonal `Σ` it reduces exactly to the sum over series of `LogScore`.

- **`mv_dlm` drives it.** `predictive()` returns `(loc, scale, chol_sigma)` for
  the observation not yet absorbed, and `mv_forecast_bundle(models)` stacks
  competing members. Without `delta_sigma` a member's factor is diagonal and the
  joint score degenerates exactly to the independent one — so turning it on
  changes nothing until there is a real `Σ` to use. Members at different steps
  are refused: one a step ahead would be scored against an observation it had
  already absorbed, which is a silent mis-scoring rather than a shape error.

- **`mv_dlm(..., X=)` and `forecast(..., X_future=)`.** The model now takes the
  per-step design directly, and `forecast` projects with known future
  regressors. A model with a tail and no `X_future` raises and points at
  `forecast_sample`; supplying `X_future` to a model with no tail also raises,
  since ignoring it would leave the caller believing their regressors had been
  applied. A tail carrying **both** lags and exogenous regressors is still
  unsupported — its future design is part known and part endogenous, needing a
  per-column split the tail does not declare.

- **`var_design(Y, n_lags)` builds a VAR's targets and lag design.** It returns
  `(Y[L:], X)` with `X` **lag-major and most-recent-first**,
  `[y_{t-1} ; y_{t-2} ; … ; y_{t-L}]`, which is exactly the block
  `forecast_sample` rebuilds from its own draws. The two must agree, and nothing
  made them: a series-major `X` is just as good a regression, so the filter takes
  it without complaint, and only the forecast then disagrees with the fit. It
  is off by 0.2 at h=1 on a VAR(2). With one lag the two layouts coincide,
  which is why no test saw it. The first `L` rows are dropped, not
  zero-padded, because a padded pre-sample is data the model never saw.

  `tests/test_mvdlm_var_design.py` pins the layout entry by entry, and checks
  that `forecast_sample` continues the fitted design exactly at 2 and 3 lags.
  It also checks that the filter matches the **closed-form conjugate
  posterior**. With every discount at 1 the model is conjugate regression, so
  `m_t` and `C_t` are known exactly. They agree to 1e-10 at every step
  checked, with cross-lags and an informative prior. This is much stricter
  than recovering one own-lag coefficient to a tolerance.

- **`forecast_sample(..., return_means=True)` returns each path's
  conditional means** alongside its draws, `Theta'_{t+k} F_{t+k}` at every
  step. Given its path, `y_{t+k}` is exactly `N(mean_i, Sigma)`, so the
  predictive density is the mixture `(1/N) sum_i N(y; mean_i, Sigma)`, which
  is the proper log score. A density built from the draws alone cannot see
  past the last draw. On a VAR backtest, 2020Q2 lay beyond all 2,000 draws:
  a kernel estimate scored it at 691 nats and a moment-matched Gaussian at
  73, while every mixture component still gives it a finite, model-based
  density. The tests check four things. The draws are bitwise unchanged,
  here and against 0.4.0-dev's previous output. Draw minus mean is
  `N(0, Sigma)`. Each mean is built from the previous step's draw, not its
  mean, checked exactly. And the mixture reproduces the closed-form h=1
  predictive, 3.5 predictive sd into the tail included.

- **`forecast_sample(..., W=...)` takes an explicit evolution covariance.**
  The default builds `W = ((1-Delta)/Delta) (G C_T G')` from the discounts,
  and a model whose evolution is not a discount had no way to say so. One
  example is a model that specifies its evolution covariance directly,
  `R_t = G C_{t-1} G' + W`. A supplied `(p, p)` `W` is held fixed over the
  horizon, like the default (W&H's convention), and rooted the same way.
  Passing the discount's own `W` gives bitwise the same draws. An unrelated
  `W` sets the h=1 predictive to `N(F'G m_T, (1 + F'(G C_T G' + W) F) Sigma)`,
  checked through the mixture density to within its own Monte Carlo error,
  and the check fails if the discount's `W` were used instead.

- **`forecast_sample(..., return_stationary=True)` flags explosive paths.**
  Coefficients drawn from `C (x) Sigma`, with `Sigma` itself drawn and
  heavy-tailed, are occasionally explosive. On a VAR backtest a few such
  paths reached 10,000 standard deviations by h=8, which made the mean of the
  draws meaningless. The option returns one boolean per path: True when the
  `Theta` used at every simulated step has companion spectral radius below
  `1 - eps` (`eps` = `AR_STATIONARITY_EPS`). The caller rejects the rest, so
  the predictive is the posterior truncated to the stationary region.
  Rejection depends on the coefficients only, never the outcomes, so a
  surviving path's `y` is still exactly `N(mean_i, Sigma_i)` and the mixture
  density over survivors stays exact. The flag is returned rather than acted
  on because rejecting inside a compiled scan needs a retry loop, and
  oversampling then subsampling outside it does not.

  The radius comes from a new `_spectral_radius_bound`: repeated squaring,
  `rho <= ||A^m||^(1/m)` with `m = 2^12`, using matrix products only. It
  overstates `rho` by at most ~0.06% at n = 100 (0.034% at n = 12), so no
  explosive draw is missed. An exact eigendecomposition per draw per step
  (O(n^3), CPU-only in JAX) would be untenable for a 25-variable VAR.

  Draws and means are bitwise unchanged by asking for the flag. Tests cover:
  the margin (0.9995 flagged, 0.99 kept); the bound as a true upper bound
  within 0.1% at n = 12 and n = 100; a fixed explosive `Theta` flagged on
  every path and a stable one on none; and on random-walk data, a mix of flags
  in which the flagged paths are the ones that run away.

- **An optional decaying RTRL step size, `lr_decay` / `lr_floor` (default OFF).**
  The wing's discount learner takes an Adam step of fixed size in LOGIT space —
  Adam normalises the gradient away, so the step is ~`lr` per step regardless of
  curvature — and `lr_level`/`lr_worker` were a single scalar for every wingman,
  every discount block and every dataset. A constant step also cannot converge:
  it fluctuates around the optimum indefinitely, where `1/t` satisfies
  Robbins-Monro. `lr_decay` gives
  `lr_t = max(lr / (1 + tb/lr_decay), lr_floor)` on `tb`, Adam's own `act`-gated
  count of POST-WARMUP learning steps, applied to both the centre and per-worker
  updates. `lr_floor` exists because pure `1/t` cannot track genuine late change.

  Added as a DIAGNOSTIC, and it earned that: it located a real learner
  instability. On M4 Hourly exactly one cell of 48 diverges under the published
  spec (T36, family `T.95S-A`, slow wingman) — the predictive MEAN goes
  sign-alternating and geometric from ~t=513 while `|z|` stays under 14, so the
  variance is a symptom, and a DMA weight of 6e-4 does not stop a variance of
  3e30 dominating the mixture. The cell is STABLE at every fixed theta, so the
  instability is the learner's feedback loop (theta -> filter -> gradient ->
  theta), not the filter. `lr_decay=200` holds the period-24 seasonal discount at
  0.93 where the constant rate drags it to 0.56, and returns max `q` to 2.25e8 —
  the value the fifteen healthy families carry.

  **Not recommended as a fix, which is why it is off by default.** On the full
  M4H panel it removes that divergence but BREAKS a previously good series
  (T207, MASE 0.52 -> 632): the wing initialises every discount at
  `logit(0.95)` and the wingmen sit at +-1 logit, so reaching a fast discount
  needs the CENTRE to travel ~2.9 logit units, which a decaying step never
  completes. Over-adaptation and under-adaptation traded, not cured. Neutral at
  M4Q (MASE 1.1930 vs 1.1929) and M4M (0.9249 vs 0.9239), where the schedule
  barely engages. The M4H fix of record remains the discount floor `clip=0.99`.

  `lr_decay=None` is the default and the path every published run takes;
  `lr_floor >= lr` reduces the schedule to the constant rate. Both are pinned
  bitwise by `tests/test_lr_decay.py`. Threaded through `_wing_step`,
  `run_cell`, `grid_stream_static`, `run_grid_rolling_batch` (the
  cross-validation path) and `GridBlock` — the rate was previously reachable
  only from the streaming API, so no caller could set it on a CV run at all.

- **`mv_dlm.fwd_filter` has no horizon, and the covariance path is built
  only when needed.** The constructor used to build a `CovariancePath` for
  exactly `len(data)` steps, and `fwd_filter` refused to go past it. That is a
  fixed horizon, which is not how the rest of DLMAX streams, and on a long
  panel the build itself was the bottleneck.

  The streaming face now carries the shared scale-free covariance itself. It
  reads $A_t$, $Q_t$ and $C_t$ from a cached path while one covers the step.
  Past the path, or with no path, it advances one step of the same QR kernel
  the path is built from (`_SharedCovEngine`), so the streaming and batch faces
  share one recursion. The path is built lazily by the `cov` property, which
  only the retrospective face needs (`scan_filter`, `backward_sample`,
  `smoothed_means`, `params`). A model that only streams never builds one, and
  `data` may be an empty `(0, q)` array.

  With a regressor tail, `fwd_filter(yt, x=)` takes each step's regressors
  beyond the `X` given at construction. It is refused at a step `X` already
  covers, and for a model with no tail. Before this, stepping past `X` read
  past the end of the design, which JAX clamps silently. Once `fwd_filter` has
  run, `forecast` and `forecast_sample` start from the streamed state, and
  `forecast_sample` seeds its lags from the streamed observations.

- **`_build_covariance_path` scans the kernel instead of looping over it.**
  The loop called `uv_dlm`'s vmapped QR step eagerly, op by op, at about 6 ms
  a step: 17 s at $T = 3000$. Scanned, the same build costs about 2 s,
  essentially all compilation, at any length. It is still
  `dlm_uv_fwd_qr_step`, fed exactly what `uv_dlm.fwd_filter` feeds it, so the
  path still inherits the library's QR roots and Joseph-form update. See
  *Numerical behaviour*.

- **Stochastic exogenous regressors through the universes:
  `exog_var_provider`.** The kernels could always widen the predictive for a
  regressor that is itself a forecast (`forecast_exog(future_var=)`,
  `uv_dlm.forecast(regressors_var=)`), but no orchestrator passed a variance.
  So through a universe every regressor was treated as known, and intervals
  were too narrow whenever the future design was a forecast.

  `AutoFFSUniverse(exog_var_provider=...)` is the variance companion to
  `exog_provider`, with the same `(srs_ids, ds) -> (T, n_series, n_reg)`
  signature. It is called at forecast time, and like `exog_provider` it is
  re-supplied to `open()`. It reaches both the legacy multi path
  (`forecast_exog`) and the grid path, where `GridBlock.forecast` and the
  grid's `forecast_origin` gain `exog_future_var` and add the same
  `_regressor_var_prop` term. A zero variance gives the known-$X$ forecast
  **bitwise**. A positive one leaves the mean unchanged and widens the spread
  at every horizon. Cross-validation is unchanged: a backtest uses the
  realised future regressors.

- **`mv_dlm.fwd_filter` can stream data with gaps, opt-in:
  `mv_dlm(..., missing="conditional_mean")`** (or `"forecast"`). The default
  stays strict. `scan_filter` and the constructor's `data` still refuse
  non-finite values, so the batch face and the Gibbs use are untouched.
  - A step with **no** series observed is the exact update. The means evolve
    without updating, the shared covariance takes $C_t = R_t$ (the kernel's
    own missing-observation branch), and nothing is learnt. On one series it
    matches `uv_dlm` through gaps.
  - A **partly** observed step fills the gap with
    $E[y_m \mid y_o] = f_m + \Sigma_{mo}\Sigma_{oo}^{-1}(y_o - f_o)$ under
    the current $\Sigma$ estimate. This gives the exact posterior state mean
    given $\Sigma$, and lets the missing series borrow strength from the
    observed ones. `"forecast"` fills with $f_m$ instead. The two coincide
    while $\Sigma$ is diagonal.
  - The scale and a learned $\Sigma$ update from the **expected** sufficient
    statistic $E[e e' \mid e_o]/Q$ (new `wishart_step_expected`) rather than
    skipping incomplete steps. Skipping would barely learn on a wide panel with
    scattered gaps. A missing series uncorrelated with the rest keeps its
    variance estimate (the $(n+1)/n$ rule), and the estimate stays positive
    definite. Holding a missing series' correlations fixed instead can go
    indefinite.
  - **The approximation, stated:** one shared covariance cannot contract for
    the observed series and not for the missing ones. So after a partial fill
    the filled series are somewhat overconfident, more so for long gaps. The
    first partial fill warns, and `missing_summary()` reports the share
    filled and the longest gap per series.

- **The grid's forecast-origin state is readable, and its per-worker forecast
  is a public pure function.** `GridBlock.origin_state()`, and `AutoFFSUniverse.origin_state()`
  for a universe on disk, return each worker's $m_T$, $C_T$ (on the
  observation scale), $s$ and $\nu$, together with:
  - the **effective** discount, built exactly as the forecast builds it
    (wingman $\theta$, then `adapt_guard`, then `damped`);
  - $\beta$, `F`, `G`, `mc` and `var_power`;
  - the DMA weights `Wc` and the tail geometry, plus an AR tail's
    `seed_lags` at universe level.

  `discount_grid.forecast_from_state` is `forecast_origin` split into a pure
  function of that state. The grid's own forecast now calls it, so
  reproducing `forecast` from the accessor holds by construction. That is the
  seam for what `forecast` does not return: `jax.vmap` it over regressor
  scenarios, or sample paths from the state. The split is **bitwise neutral**
  for every existing forecast. Recomputing per worker from the accessor
  matches `q` and `nu` bitwise and `loc` to within one ulp, since the
  caller's vmap nests in a different order. Single-block grid universes only,
  so a default universe needs `diff_ar=False`.

### Removed

- **`AutoFFS.predict(h)`; use `forecast(h)`.** Deprecated since 0.2.0, and
  announced for removal in this version. `forecast` takes the same arguments
  and returns the same frame. The name now raises `AttributeError` rather than
  being deleted, because `StaticFFS` has a `predict` of its own that reads state
  `AutoFFS` never fills. `StaticFFS.predict` is unchanged.

### Fixed

- **An AR forecast's variance could go negative.** 0.2.0 floored the state term
  of the h-step variance at zero in `dlm_uv_fcast_H`, but
  `iterated_obs_forecast`, the route every autoregressive tail takes, formed the
  same term unfloored. A negative variance was dropped silently when the workers
  were combined, so that worker lost its weight for that horizon with no signal.
  Now floored the same way; NaN and inf still pass through.

- **A discount could start outside its own family's bounds.** Every discount
  started at 0.95 and was only brought inside its family's bounds by a learning
  step, which does not run on a warmup or missing observation. A family bounded
  above 0.95 was therefore over-discounted through a run of leading missing
  values. Starting values are now clipped into the bounds. The bounds of the
  0.3.0 default models contain 0.95, so their forecasts do not move.

- **`LocalTrend(multiplicative=True)` was accepted and did nothing; it now
  raises `NotImplementedError`.** The flag marked the trend slot
  multiplicative in the observation function. But the trend's `F` entry is 0,
  and it reaches $y$ only through `G` (level $+= \phi \cdot$ trend), so $f$
  and its gradient were unchanged. A damped trend fitted to genuinely
  multiplicative data gave bitwise-identical one-step and $h$-step forecasts
  with the flag on or off. It still set `mult_comps`, which marks the model
  approximate to the smoother, for no effect. A real multiplicative trend
  makes the evolution nonlinear and needs a state-dependent `G` linearised
  in the time update, which is not implemented. `False`, and a list of
  `False`, are accepted as before. No universe, factory or script in DLMAX or
  FFS set the flag, so no published number moves.

- **An AR component disappeared from `ComponentBlock` forecasts.** Through
  `AutoFFS(blocks=[ComponentBlock(dlm)])` with an `AR` component, `fit`
  followed by `forecast` gave the **same** forecast as the model without the
  component, to the last digit. The static block's streaming face never handed
  the AR tail its lags, so it filtered against a zero design. Its `forecast`
  then took the plain path, which holds the design fixed, instead of the
  iterated one, whose future lags are themselves forecasts.
  `cross_validation` refused the model outright, asking for
  `include_ar=True`, which `ComponentBlock` gave no way to pass.

  `ComponentBlock` now derives `include_ar` from its own components. The
  static block's streaming face feeds an AR tail its own lags (zero before the
  sample starts, `format_lags`' convention) and forecasts it with
  `forecast_iterated`, which also applies the AR stationarity guard. Given the
  same prior window, streaming and CV agree to `rtol=1e-11`. A static block
  carrying an **exogenous** tail now refuses to stream rather than filter
  against a zero design.

- **A `cov_path` longer than the data forecast from the wrong step.** Reusing
  a path built for more steps than the data is the documented rolling-origin
  saving. But `forecast` and `forecast_sample` took the origin's covariance
  from `cov.C[-1]`, a step the filter never reached, so the projected
  variance came from the wrong $C$. They now take $C$ at the last filtered
  step.

- **A NaN passed to `mv_dlm.fwd_filter` propagated silently.** The
  constructor refused non-finite `data`, but nothing checked `fwd_filter`'s
  `yt`. It is now refused unless `missing=` opts in (see *Added*).

- **`var_scale_fn` had a NaN *gradient* where its value is constant, and the
  NaN was silent.** `var_scale_fn(f, var_power)` returns
  `max(|f|**(2*(1-var_power)), 1e-12)`. At `var_power = 1` — the additive case,
  which is most of the library's use — the exponent is 0, so the function is
  identically 1 and the forward pass is fine. But JAX differentiates `|f|**0` as
  `0 * |f|**-1 * sign(f)`, which is **NaN at `f == 0`**.

  Nothing catches it at the point of failure. The NaN enters the RTRL
  sensitivity `S = ∂state/∂θ` on the step where `f == 0`, is carried silently
  while `warmup` holds the discount fixed, and first shows up as a NaN discount
  at the **first post-warmup step** — after which every subsequent step, and so
  the whole series, is NaN. The one-step trace looks healthy right up to the
  point it isn't, and the symptom (a NaN discount) is nowhere near the cause (a
  zero predictive mean, possibly hundreds of steps earlier).

  Reached whenever `f = m0 @ F` is **exactly** 0 — a component given a prior mean
  of exactly zero while a regression tail's design is still zero-filled over its
  first `order` steps. A drift constant under a random-walk AR prior
  (`m0 = (1 - anchor) * mu` at `anchor = 1`) does precisely this. On M4 Annual it
  collapsed the predictive sd to exactly 0 on 41.6% of 23,000 series.

  Fixed by removing `f` from the expression where the exponent is zero (the base
  becomes a constant), so the derivative is 0 rather than NaN. Screening the
  *result* with `jnp.where` would not have worked: a NaN propagates through the
  untaken branch of a gradient.

  **Values are bitwise unchanged** — verified over `var_power ∈ {-0.5, 0, 0.25,
  0.5, 0.75, 1, 1.5}` against `f ∈ {±0.0, 1e-300, 1e-12, ±small, ±large, ±inf,
  nan}`, scalar and array, and through `vmap` over `var_power` (the grid
  vmaps it, so the fix has to be traceable rather than a Python branch). The
  published M4 Annual wing reproduces bitwise on 200 series, `loc` and `sd`
  both. Gradients are unchanged everywhere except at the defect itself.

  Still a genuine limit rather than a bug, and left alone: the derivative is
  really infinite at `f == 0` for an exponent in `(0, 1)`, i.e. `var_power`
  strictly between 0.5 and 1. Flooring the base there would change values.

- **`grid_additive_logscore=True` did nothing on any `block_builder` path,
  and said otherwise.** A `block_builder` builds its blocks itself, and the
  context it receives (`_block_ctx`) carried `pdr` and `mdr` but not
  `additive_logscore`. So the blocks it returned took `GridBlock`'s default
  (`False`), while the universe reported the value it had been given. With the
  flag set, a run looked like the corrected objective and was the uncorrected
  one. Found on M5, whose producer of record builds its blocks through a
  builder. Caught before any compute was spent, but present since the flag
  shipped in 0.3.0.

  `_block_ctx` now carries `additive_logscore` alongside `pdr` and `mdr`. A
  builder can still ignore it, but it can no longer be unable to see it.
  Builders read it with `.get(..., False)`, so one written against the older
  context behaves exactly as before.

  The routing the flag controls is now pinned by
  `tests/test_additive_logscore.py`. On, additive families
  (`var_power == 1`) learn their mean blocks on the Student-t log score. Off,
  every family takes the quasi-score. Multiplicative families are **bitwise
  identical** either way. Flag-off equals no flag, and universes written before
  the flag existed open as `False`.

  **Numbers move only for a `block_builder` run with the flag on,** which now
  gets the objective it asked for. Any such run under 0.3.0 was in fact a
  flag-off run and should be relabelled or re-run. Runs without a builder, or
  with the flag off, are unchanged.

- **A supplied `cov_path` was taken on trust.** `mv_dlm(cov_path=..., X=...)`
  never checked that the path had been built for the model's own design. A
  path from another design, or with a regressor tail the model lacks, or
  without one it has, recreates the defect below: the gain from one design and
  the innovation from another. The constructor now recomputes
  `Q_t = 1 + F_t' R_t F_t` from the path's own `R` and the model's `F_t`, and
  refuses on a mismatch. Only the leading `T` steps are compared, so a longer
  path reused across a rolling origin is still accepted. A matching path
  gives **bitwise** the same filter as before.

- **`mvdlm`'s time-varying design never reached the mean recursion.** 0.3.0
  shipped `_build_covariance_path(..., X=)`, but `mv_dlm` stored only a fixed
  `F`, called the path builder without `X`, and used `self.F` everywhere the
  mean was formed — `fwd_filter`, `scan_filter` and `backward_sample`'s
  observation mapping.

  **This is worse than the feature being absent: supplying a regressor design
  made the fit worse, not better.** The gain `A_t` is built from `F_t`, so it
  drove the tail states, while the innovation was computed against the
  structural design — driving those states with an error that did not belong to
  them. Gain assuming one design and innovation using another is not an
  approximation; it is a different filter. On a VAR(1) with a true lag of 0.5:

  | | one-step RMSE | fitted tail coefficients |
  |---|---|---|
  | no `X` | 3.76 | `[0, 0, 0]` — frozen |
  | `X` in the covariance path only | **8.46** | `[−1.48, 3.19, 2.21]` |
  | `F_t` wired through | **1.78** | `[0.32, 0.26, 0.30]` |

  There is now **one definition** of the design — `design_path(F, T, p, X)`,
  which is `uv_dlm`'s own convention (a `regressors` argument fills the *last*
  `n_regressors` slots) — used by both the covariance path and the model, so
  the two cannot drift apart. The covariance path itself is **bitwise
  unchanged**; the constant-design reduction gate still passes.

### Numerical behaviour

- **Every default `AutoFFS` / `AutoFFSUniverse` forecast changes**: the default
  is now the wing plus the differenced-AR blocks (see Added). The first build of
  this (one block over an `AR(max lag)` tail with the other lags pinned at
  N(0, 1e-16)) never shipped; the per-lag single-coefficient blocks reproduce it
  to ~1e-13 at 2 states per family instead of `max lag + 1` (the first build
  cost +50% runtime on the M5 roll). `diff_ar=False` restores the single-block
  wing bit for bit. A caller-supplied `blocks=` list, `grid_blocks=` or
  `block_builder` is untouched. A universe persisted single-block reopens
  single-block. On the two-block path `fit(head) + update(tail)` agrees with
  `fit(all)` to ~1e-15 relative rather than bitwise (the union replays the update
  row by row where the fit scans).

- **`mvdlm`'s covariance path moves at the level of one ulp.** Scanning the
  QR kernel instead of calling it eagerly compiles the same operations, and
  compiling them is not bitwise-neutral. Against the eager loop, every
  `CovariancePath` field moves by about $10^{-16}$ to $10^{-14}$ in absolute
  terms, and everything downstream (`scan_filter`, `backward_sample`,
  `params`) moves with it. `uv_dlm`, the grid and every FFS path are
  untouched.
- **`mv_dlm.fwd_filter` without a cached path agrees with the batch face to
  `rtol=1e-12`, not bitwise.** It forms $A_t$ and $Q_t$ per step instead of
  reading them from a path, which was always the case for the step face
  against the scan face. With a cached path it reads the path, as before.
- **`mv_dlm.forecast()` after streaming starts from the streamed state.**
  Before, it filtered the held `data` and forecast from its end, ignoring
  what `fwd_filter` had absorbed.
- **An AR component through `ComponentBlock` now contributes.** Its fit and
  forecasts change from the level-only numbers they silently were. No other
  block or path moves.
- **An AR forecast whose variance used to come out negative changes**: that
  worker now keeps its weight in the combination. Forecasts whose variances were
  all positive are unaffected.

### Corrections to 0.3.0's notes

- **"A time-varying design, so known regressors and a VAR both work" was
  wrong.** The machinery existed in the covariance path and was never wired
  into the model, so a 0.3.0 caller passing a regressor design got a filter
  whose gain and innovation disagreed — see *Fixed* above. `forecast_sample`
  was unaffected, because it rebuilds the design from its own draws, which is
  exactly why the inconsistency stayed invisible. Anyone using 0.3.0's
  `mvdlm` **with** regressors should re-run; a purely structural model is
  unaffected.

## 0.3.0

### Added

- **`fwd_filter(yt)` accepts a labelled observation** on `AutoFFS` and
  `AutoFFSUniverse` — a `pd.Series` keyed by series id, or the one-row frame
  `df.iloc[[t]]`. `df.iloc[t]` is already a Series indexed by the ids and
  *named* by the timestamp, so stepping a frame now carries identification and
  calendar without being asked for them separately:

  ```python
  for t in range(n):
      bundle = model.fwd_filter(wide.iloc[t])   # ids and dates come along
  ```

  Three things follow.

  **Matching is by label.** The observation is reordered onto the fitted ids
  under the same two-sided check `update(df_new)` enforces: every fitted series
  must appear, no unfitted one may. Column order can no longer silently
  mis-assign — the failure the positional form cannot see. An array is still
  taken in fitted (or manifest) order and costs no alignment, so it remains the
  fast path for a per-step loop.

  **Self-initialisation adopts the labels.** The warmup buffer previously named
  series `s0`… and counted the calendar from 0, because it had been handed a
  bare array; given labels it uses them, and infers `freq` from the buffered
  timestamps. This is the only route for a **ragged panel**, where `fit` is not
  available at all: `fit` requires one shared calendar and an observation for
  every series in the window, which a warmup-length slice of a ragged frame does
  not give. Passing the frame to `fit` first remains the way to name a balanced
  panel.

  **Below three timestamps the integer calendar is kept.** One gap does not
  identify a calendar frequency — 91 days is `QS-DEC`, or `QE`, or nothing — so
  a short warmup adopts the ids and declines to guess the dates.

- **`warmup_steps` is now honoured by the engines, not merely stamped on them.**
  `dlm_builder` had written `result.warmup_steps` onto every compiled model
  since April and nothing in `dlm_core` ever read it. Now:

  - `uv_dlm` takes `warmup_steps` as a constructor argument and counts its own
    observations, so `fwd_filter` applies the window without being told. It had
    no warmup mechanism at all before — the gap 0.2.0's `warmup_flag` note
    described for `multi_model_dlm`, which that release closed only for `multi`.
  - `fwd_filter(..., warmup_flag=)` on both classes defaults to `None`, meaning
    "use my own window"; an explicit `0.0`/`1.0` still forces the step. Explicit
    wins, which is why every existing caller is unaffected.
  - `multi_model_dlm` **inherits** `warmup_steps` from the `uv_dlm` instances it
    packs, taking the max when they disagree, and persists it with its counter.
  - `multi_model_dlm.scan_filter` honours warmup for the first time. It had no
    such parameter, so every step took the default of `0.0` — while
    `fwd_filter`'s docstring asserted the scan had "always applied this per
    step". That was true of `ffs_core`'s scan builders and false of the method
    below it. It is now true of both.
  - `DEFAULT_LEARNER_WARMUP` (6) is named in `dlm_builder`. A `Wing`/`Adapt`
    model compiled without an explicit `warmup_steps` previously carried 0 on
    the model and 6 on its overlay simultaneously; one number now reaches both.
  - The RTRL overlays share the model's counter instead of keeping private ones.

- **The Quintana/West matrix-normal DLM is now part of the library**, as
  `DLMAX.mvdlm`. It had lived in a research project since August; the
  scaffolding was already here (`smoother.py` was written to serve "a `uv_dlm`
  and, in future, a matrix-normal (Quintana/West) multivariate DLM", and
  `ffbs`'s `right_factor` is the `Sigma` hook), so this connects the two ends.

  The model is `y_t' = F_t'Theta_t + nu_t`, `Theta_t = G Theta_{t-1} + Omega_t`
  with `Omega_t ~ N(0, W_t (x) Sigma)`. The `(x) Sigma` structure is what it
  buys: `C_t`, `R_t`, `Q_t` and `A_t` are common to every series **and free of
  the data**, so the whole covariance path is built once, for any number of
  series, and reused across a rolling origin. The price is that the design must
  be common to all series — which is the Zellner SUR condition, and is exactly
  what a VAR gives you.

  - **It speaks the library's vocabulary.** `fwd_filter(yt)` for one step,
    `scan_filter()` for many, `forecast(h)` returning a `ForecastBundle` —
    the same three names the engines and the FFS blocks use for the same three
    things. The functional shims (`dlm_params`, `dlm_forward`,
    `dlm_back_sample`, `dlm_forecast`) keep their exact signatures and return
    shapes, including `dlm_forecast`'s `var` being the state term with no
    observation half.

  - **A time-varying design**, so known regressors and a VAR both work:
    `_build_covariance_path(..., X=)` drives the last `k` slots of `F_t` per
    step. `X=None` reproduces the constant-`F` path bitwise, and a *constant*
    `X` reproduces folding that `x` into `F` — two routes to one model, checked
    against each other. What does not survive is reuse across origins: the path
    becomes a function of the regressor window, so it must be keyed on it.

  - **`forecast_sample(h, ...)` forecasts a VAR by simulation**, because the
    Kronecker structure does not survive iteration. For a VAR(1) with `Theta`
    known, `Var(y_{t+2} | y_t, Theta) = Sigma + B Sigma B'`, which is not a
    multiple of `Sigma` — so the predictive is `Q_1 Sigma` at one step and is
    not `(x) Sigma` from two steps on. `uv_dlm`'s `iterated_obs_forecast`
    returns a scalar `q_h` per series and legitimately can, its series being
    independent; a VAR's whole point is that they are not. Drawing `Theta`
    rather than propagating its moments carries the coefficient uncertainty
    for free. The in-sample phase stays closed form, and no backward smoothing
    is involved.

  - **`Sigma` is learned, by discount Wishart** — `n_t = d n_{t-1} + 1`,
    `S_t = d S_{t-1} + e_t e_t'/Q_t` — in a new `DLMAX.wishart`. This
    generalises a line the model already had, which tracked the `q` diagonal
    variances with no discount and no cross terms. Two notes:

    **It is opt-in** (`mv_dlm(..., delta_sigma=)`, default `None`). The full
    path is `(T, q, q)`; at `q = 304` over 131 periods that is ~97 MB per run,
    to hold something a caller supplying its own `Sigma` never reads. With the
    default the model runs the diagonal recursion it always ran, bit for bit,
    and `params()` gains no keys — key presence is static pytree structure, so
    an unconditional key would retrace a jitted caller's kernel.

    **The recursion carries `S_t / n_t`, not `S_t`.** Algebraically identical;
    numerically not. In that form it reproduces the existing scalar recursion
    *exactly*, so the two paths are pinned to each other bitwise rather than to
    a tolerance. Carrying `S` agrees only to 3.4e-16 — machine precision, but
    enough slack to hide a discount attached to the wrong term.

    The learned `Sigma` is surfaced whole as `sigma_scale`/`sigma_dof` and
    through `params()`, and **it feeds the one-step predictive**: choosing a
    variance discount and then reporting intervals computed from an
    undiscounted estimate would be half a feature. `scale` keeps one meaning —
    the model's estimate of `diag(Sigma)` — and `delta_sigma` chooses how it is
    estimated. At `delta_sigma = 1` that substitution is bitwise a no-op on
    both the predictive and the filtered path, and the parameter defaults to
    `None`, so nothing moves unless a discount is actually chosen.

  - **Reached as `DLMAX.mvdlm`, not through the top-level namespace.** It is
    deliberately absent from `__all__` and from the docs reference: the
    migration plan's gate for promoting it was "once the API has settled
    against real use", and it has had none outside the project it came from.
    Importing the submodule works and is supported; what is withheld is the
    implication of stability that exporting it alongside `uv_dlm` would carry.
    The same applies to `DLMAX.wishart`.

### Fixed

- **`import tqdm` in `ffs_core` broke a clean install of 0.2.0.** `tqdm` was
  never a declared dependency — it arrived through `numpyro` until that was
  removed — so `pip install awen-dlmax==0.2.0; import DLMAX` raised
  `ModuleNotFoundError`. Every environment we develop in happened to have it.
  Removed rather than declared: it appeared at one line, in a reference
  implementation with no callers.
- **The smoother no longer smooths a warmup window silently.** `smooth()` and
  `backward_sample()` pass `applied_disc`, a time-constant vector, so against a
  trajectory covering a warmup window the backward recursion rebuilt `R_t` with
  forgetting inflation those steps never had. It now reports as approximate;
  `backward_sample` raises unless `allow_approximate=True`. The error is
  confined to the window — everything from step `N` on is exact.

### Numerical behaviour

- **The warmup work moves no existing caller.** Every FFS entry point passes
  `warmup_flag` explicitly, so the new self-counting path is unreachable from
  them; `_multi_fwd_filter_step` is byte-identical; and the grid engine imports
  only free functions from `dlm_core`, never the classes, so `AutoFFS(blocks=
  [GridBlock])` and grid-mode `AutoFFSUniverse` — the M4 and M5 producers —
  cannot see any of it. Verified bitwise on the published M4 call path. What
  does change is a bare caller stepping a model compiled with `warmup_steps>0`,
  which is the case that was wrong.
- **Labels identify; they do not compute.** The array, `Series` and one-row
  `DataFrame` faces are **bitwise identical** at every step and in the resulting
  forecast. `fwd_filter` returns plain arrays in its `ForecastBundle` whatever
  goes in, so there is one return type and no per-step pandas construction.
- **`mvdlm` adopts the library's square-root convention, and only `sqrtH`
  moves.** The research implementation took an SVD and *reflected* an
  indefinite `H`; `smoother.py`'s `_sym_sqrt` clips and reports `psd_clip`. The
  library now has one convention, which is a deliberate divergence from the
  frozen oracle rather than a fix: `H` is positive semi-definite throughout
  (minimum eigenvalue `+2.7e-17` across 1728 matrices), so reflect and clip
  agree on the matrix and differ only in the root they choose. 30 of the 32
  oracle fields are bitwise unchanged; `sqrtH` and the sampled state path move,
  and 400k draws through either root recover `H` to within Monte Carlo error.
  Anything consuming `sqrtH` as *a* root is unaffected; anything that pinned
  its sign pattern is not.

### Corrections to 0.2.0's notes

- **A warmup step zeroes `W`, and does nothing else to the filter.** 0.2.0's
  `warmup_flag` note said the scan "zeroes the former and holds the latter" of
  the discount matrix and the observational variance. Only the first clause is
  right. `s`/`nu` update normally on a warmup step — they are gated by
  `ignore_obs` (a NaN observation) and by nothing else. The quantity actually
  held is the monitor's signed-error EWMA `dlm_state["S"]`
  (`_multi_fwd_filter_step`), and only on an adaptive (`tau`) universe. The
  grid engine documented this correctly throughout (`_filter_step`: "β not
  forced"); the multi engine's docstrings did not. **No behaviour changed — the
  code always did this; the description of it was wrong.**

## 0.2.0

### Breaking

- **`forecast(h)` now means the same thing on every class**: project the state
  currently held, `h` steps ahead. That was already true of `uv_dlm`,
  `multi_model_dlm`, the blocks and `AutoFFSUniverse`; `AutoFFS` is now
  consistent with them.
- **`AutoFFS.forecast(df, h)` — the one-shot fit-and-predict — is removed.**
  The name could not carry two meanings. Use `fit(df).forecast(h)`:

  ```python
  # 0.1.0
  AutoFFS(season_length=12).forecast(df, h=24, level=[80, 95])
  # 0.2.0
  AutoFFS(season_length=12).fit(df).forecast(h=24, level=[80, 95])
  ```

  `AutoFFS.forecast(df)` raises a `TypeError` naming the replacement. Note
  `forecast(df, h=...)` instead raises Python's "multiple values for argument
  'h'", because `df` binds to the `h` parameter before any check can run.
  `StaticFFS.forecast(df, h)` is unchanged — the legacy class keeps the
  statsforecast-style one-shot.

### Deprecated

- **`AutoFFS.predict(h)`** is an alias of `forecast(h)` and warns. Removed in
  0.3.0.

### Added

- **`fwd_filter(yt)` on `AutoFFS` and `AutoFFSUniverse`** — advance exactly one
  observation and return the one-step-ahead predictive, pairing with `update`
  the way `fwd_filter`/`scan_filter` pair on the engines. `update` computes that
  predictive on every step (it drives the DMA weights) and discards it.
  `return_trace=True` also yields the per-worker `(F, Q)` — the quantity CV
  accumulates as `f1_full`/`q1_full`.

  **No `fit()` call is required.** `uv_dlm.fwd_filter` steps from construction
  because it is handed `m0`/`C0`; `AutoFFS` derives its prior from data, so it
  buffers the opening observations and elicits the prior once there are enough —
  the same computation `fit` runs over those rows, and bitwise identical to
  `fit(window)` then stepping. Those steps return **NaN**: no prior exists yet,
  so there is no predictive, and NaN says so rather than a plausible number. With
  several blocks it buffers to the longest `warmup`, since prior elicitation,
  per-block learning suppression and the union DMA's warmup gate are each keyed
  on a block's own count.
- **`AutoFFSUniverse.fwd_filter(..., persist=True)` and `flush()`.** `update`
  persists on every call, and an M5-sized batch runs to hundreds of MB, so a
  per-step save costs seconds against a filter step of milliseconds.
  `persist=False` defers the write to `flush()`; it is also how you dry-run a
  universe, since a carry that is never flushed leaves no trace.
- **`StaticBlock` streams**: `scan_filter` / `fwd_filter` / `forecast`, so
  `AutoFFS(blocks=[StaticBlock(...)])` fits, steps and forecasts exactly as a
  grid block does. It previously raised on all three — it was built as the CV
  seam, and streaming a static universe existed only behind
  `AutoFFSUniverse(grid_period=None)`, which made the block constructible but
  unusable (the `Block` protocol checks names, not behaviour) and forced anyone
  wanting a streamed static universe onto the disk-backed orchestrator for a
  *block* capability rather than for persistence.

  It delegates to the packed `multi_model_dlm` it already wraps, built through
  the same `_build_multi_and_dma` the CV path uses, so the two are one universe
  rather than two definitions free to drift. `h_template` (default 18) caps the
  streaming horizon: the packed universe precomputes its h-step template when
  built, unlike the grid which builds `GH` per call. Persistence stays
  unimplemented — a *persistent* static universe is still
  `AutoFFSUniverse(grid_period=None)`.
- **`multi_model_dlm.fwd_filter(..., warmup_flag=0.0)`.** The scan path has
  always applied a per-step warmup flag; the step face could not, so a caller
  driving the filter one observation at a time filtered the warmup window
  untreated and could not reproduce the scan over it.
- **`DLM.design(init_data, warmup_steps=None)` returns the model DEFINITION**
  without constructing a filter: `F`, `G`, `regression_G`, the per-state
  discounts, `mult_comps`, `monitor_inject`, and the elicited `m0`/`C0`/`V0`/`nu0`,
  as a frozen `DlmDesign`. `compile()` is now exactly `design()` plus
  `uv_dlm(...)`, so the two cannot drift.

  For callers that run their own filter. `disc_norm` and `disc_damped` come back
  SEPARATELY rather than pre-multiplied, because a damped trend puts
  `disc * phi**2` on the growth slot and a caller may need to override that —
  composing them is the caller's business, and doing it by mutating a built
  `uv_dlm` is worse. `DlmDesign.applied_disc` gives the product when that is what
  is wanted.

  The motivating case is a Quintana/West multivariate DLM built on DLMAX's
  components: it needs the structure and the discounts, supplies its own priors
  (a `C0` shared across series and scale-free, a `V0` that is a prior scale
  rather than an observation variance), and must not inherit filter runtime
  (`device`, `adapt`, `n_pad`, `monitor`, variance discounting) it would only
  have to override.

- **`ffbs(smoothed=...)` accepts a SHARED covariance path.** If the smoothed
  path's series axis is length 1 while `traj["m"]` carries `q` series, the
  gains broadcast across all of them. This is the Quintana/West case the
  `right_factor` argument already anticipates: `C*` is common to every series,
  so a per-series copy is pure redundancy — at `T=95, q=304, p=14` it is 90 MB
  of duplicated `B`/`sqrtH`, and 304 identical matmuls where one would do.
  Pass `right_factor` explicitly when using this; the default
  `L = diag(sqrt(s_T))` is built from `smoothed["scale"]` and cannot be formed
  from a one-series path.

### Packaging

- **`numpyro` and `matplotlib` are no longer dependencies.** Neither was
  imported anywhere in the package — `numpyro` appeared nowhere in the
  repository except the dependency list itself. Between them they took a clean
  install from 10 packages to 21, pulling in `contourpy`, `pillow`, `fonttools`,
  `kiwisolver`, `cycler`, `pyparsing` (matplotlib's rendering stack) and
  `multipledispatch`, `tqdm` (numpyro's). 0.1.0 shipped the same list.

  `matplotlib` moves to the `dev` extra, which is what the `docs/tutorials`
  notebooks need it for. If you relied on DLMAX to install either package
  transitively, declare it yourself.

  Cannot change a forecast: nothing in any code path imported them.

- **The `dev` extra is removed; development tooling is a `[dependency-groups]`
  entry.** `dev` was defined twice with different contents — as a published
  extra (`pytest>=7.0`, xarray, ruff, jupyter) and as a PEP 735 group
  (`pytest>=9.0.3`). `uv sync` installs the group, `uv sync --extra dev` the
  extra, so the command the README documented and the default one built
  different environments; `ruff` sat in the extra and was therefore never
  actually installed. The group is now the single definition, which also keeps
  dev tooling out of published metadata — `pip install awen-dlmax[dev]` should
  not exist, because `ruff` is not a feature of DLMAX.

  The `gpu` and `xarray` extras are unaffected. If you installed `[dev]`, use
  `uv sync` (or `--group dev`) from a clone instead.

### Fixed

- **Negative h-step predictive variance** reaching the Vincent SD combine.
  `dlm_uv_fcast_H` returns `q = s + F'RH F`; the state term is a quadratic form
  in a covariance, so `q >= s` holds analytically, but rounding could drive it
  negative when `RH` is large and ill-conditioned. It then hit `np.sqrt`, went
  NaN, and was silently dropped by the `isfinite` guard downstream — costing
  that worker its DMA weight for the cell with nothing in the output to say so.
  The state term is now clamped at zero, restoring the analytic bound. inf and
  NaN still propagate, so a genuinely diverged component is not rescued.

### Unchanged, deliberately

- **`rts_smooth` and `ffbs` remain PROVISIONAL.** 0.2.0 adds a capability to
  `ffbs` (the shared covariance path), which could be read as the signature
  firming up. It is not: both stay explicitly carved out of the stability
  guarantee the rest of `__all__` carries, and their signatures may still change.
  Prefer the `uv_dlm` methods where they suffice.

### Numerical behaviour

- **The `forecast`/`predict` work changes nothing.** `AutoFFS.forecast(h)`
  returns exactly what `0.1.0`'s `predict(h)` returned, and `fwd_filter`
  surfaces a quantity that was already computed.
- **`warmup_flag` defaults to `0.0`, so no existing caller moves** — but it does
  change results for anyone who was stepping `multi_model_dlm.fwd_filter`
  manually across a warmup window, which was previously filtered with the
  discount matrix live and the observational variance updating, where the scan
  zeroes the former and holds the latter. That path now matches the scan.
- **`StaticBlock` streaming and its CV path differ only in prior elicitation.**
  `_build_multi_and_dma` elicits the diffuse prior from the whole array it is
  given, which under CV is the entire batch; a stream cannot do that without
  look-ahead, so it elicits from `ys[:warmup]` as `GridBlock` does — which is
  also what makes step-equals-scan hold. Given the SAME window the two agree to
  **4.4e-16** on the per-model h-step location. Per step the faces are bitwise
  identical (`m`, `s`, `nu`, `Z`). The CV path itself is untouched.
- **`DLM.design()` is a pure extraction; `compile()` is unchanged.** Verified
  bit-identical across six configurations (level-only, trend+Fourier,
  trend+Fourier+AR, each with and without `warmup_steps`, so both the
  `elicit_prior` and `diffuse_prior` paths): every one of `F`, `G`, `m0`, `C0`,
  `V0`, `nu`, `disc_rates`, `disc_rates_damped`, `mult_comps`, `regression_G`
  and `monitor_inject` matches the pre-change output exactly, and `design()`
  agrees with what `compile()` consumed. Full suite: 390 passed.

- **The `ffbs` shared-path change moves nothing for existing callers.** Two
  `einsum("qij,qj->qi", ...)` became broadcasting `matmul`s, which is the same
  operation when the leading axes already match. Verified bit-identical
  (`max|diff| 0.000e+00`) on both the default-`L` and `chol(Sigma)` paths at a
  fixed key, and a broadcast shared path is bit-identical to explicitly tiling
  that path to `q` copies.
- **The variance clamp changes results only where they were already broken.**
  It is a no-op wherever `F'RH F >= 0`, which is everywhere the filter is
  well-conditioned: the M4 and M5 paths never trigger it (zero occurrences
  across two 30-origin M5 rolls), and the full suite — including the
  bit-exactness contracts — is unchanged. It DOES move results for
  configurations run near marginal stability: an hourly panel with an annual
  Fourier and discounts floored at 0.99 saw the warning 3–5 times per run, and
  those cells now keep a worker that was previously dropped.
- Step-vs-scan equivalence, for reference: the multi-block path is **bitwise**
  (both faces share `_multiblock_step`), while the single-block path differs by
  about one ulp (2.2e-16 measured) because `update` runs the block's
  `scan_filter` there and `lax.scan` reduces in a different order from a single
  step call. Tests assert `rtol=1e-12`.

## 0.1.0

First public release. Wing-grid `AutoFFS` / `AutoFFSUniverse`, the block API,
and the `uv_dlm` / `multi_model_dlm` engines.

### Numerical behaviour

- Baseline. Note that results for models run near marginal stability (a high
  discount floor over a long filter, as in an hourly panel with an annual
  Fourier) are sensitive to thread count as well as to library version: such a
  configuration reproduces bitwise only on matching hardware and threading.
