"""``mv_dlm``'s streaming face has no horizon, and its path is built lazily.

The shared covariance is carried by ``fwd_filter`` itself: read from the cached
path while one covers the step, and advanced by one step of the same QR kernel
the path is built from otherwise. So a stream can start with no data at all,
run past ``len(data)``, and pick up after a cached path ends, and in each case
it must agree with the batch face run over the same observations.

Not bitwise, by the same reasoning as ``test_fwd_filter_reproduces_scan_filter``:
a single jitted step and a fused scan need not reduce in the same order. The
tolerance is the one that test uses.
"""
import os

import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from DLMAX.mvdlm import mv_dlm, _build_covariance_path

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
RTOL = 1e-12


@pytest.fixture(scope="module", params=["M4", "M12"])
def oracle(request):
    return np.load(os.path.join(FIXTURES, f"oracle_qw_{request.param}.npz"))


def _model(o, Y, **kw):
    return mv_dlm(data=Y, F=o["in_F"], G=o["in_G"], m0=o["in_m0"],
                  C0=o["in_C0"], V0=o["in_V0"], disc_mtx=o["in_delta_M"], **kw)


def _longer(o, extra=30, seed=0):
    """The oracle's data plus ``extra`` steps of the same scale."""
    Y = np.asarray(o["in_Y"])
    rng = np.random.default_rng(seed)
    tail = Y[-1] + np.cumsum(rng.normal(scale=Y.std(0), size=(extra, Y.shape[1])),
                             axis=0)
    return np.concatenate([Y, tail], axis=0)


def _stream(m, Y):
    return np.array([np.asarray(m.fwd_filter(y).loc) for y in Y])


def _batch_locs(o, Y):
    """One-step locs from the batch face over the whole of ``Y``."""
    a, _m, _n, _s = _model(o, Y).scan_filter()
    return np.einsum("p,tpq->tq", np.asarray(o["in_F"]).reshape(-1),
                     np.asarray(a))


# --------------------------------------------------------------------------
# no horizon
# --------------------------------------------------------------------------

def test_a_stream_continues_past_the_data(oracle):
    """Held data of length T, streamed for T + 30 steps, against the batch face
    built over all T + 30."""
    Y = _longer(oracle)
    T = oracle["in_Y"].shape[0]
    m = _model(oracle, Y[:T])
    np.testing.assert_allclose(_stream(m, Y), _batch_locs(oracle, Y),
                               rtol=RTOL, atol=1e-10)
    assert m._t == Y.shape[0]


def test_a_stream_resumes_where_a_cached_path_ends(oracle):
    """The path for the first T steps is built first, so the stream reads A, Q
    and C from it, then carries on from its last C with the kernel."""
    Y = _longer(oracle)
    T = oracle["in_Y"].shape[0]
    m = _model(oracle, Y[:T])
    m.cov                                            # force the cache
    np.testing.assert_allclose(_stream(m, Y), _batch_locs(oracle, Y),
                               rtol=RTOL, atol=1e-10)


def test_a_streaming_only_model_needs_no_data_and_builds_no_path(oracle):
    Y = np.asarray(oracle["in_Y"])
    m = _model(oracle, np.zeros((0, Y.shape[1])))
    got = _stream(m, Y)
    assert m._cov is None, "streaming must not build the covariance path"
    np.testing.assert_allclose(got, _batch_locs(oracle, Y),
                               rtol=RTOL, atol=1e-10)


def test_the_streamed_covariance_matches_the_path(oracle):
    """C_t carried by the stream against the batch path at every step."""
    Y = np.asarray(oracle["in_Y"])
    m = _model(oracle, np.zeros((0, Y.shape[1])))
    Cs = []
    for y in Y:
        m.fwd_filter(y)
        Cs.append(np.asarray(m._C_now))
    path = _model(oracle, Y).cov
    np.testing.assert_allclose(np.array(Cs), np.asarray(path.C),
                               rtol=1e-10, atol=1e-13)


# --------------------------------------------------------------------------
# forecasting from where the stream is
# --------------------------------------------------------------------------

def test_forecast_after_streaming_starts_from_the_streamed_state(oracle):
    """Streaming the first T0 observations and forecasting must equal a model
    HOLDING those T0 observations and forecasting -- not one that ignores the
    stream and forecasts from the end of its data."""
    Y = np.asarray(oracle["in_Y"])
    T0 = Y.shape[0] - 20
    streamed = _model(oracle, Y)                     # holds all of Y ...
    for y in Y[:T0]:                                 # ... but streams only T0
        streamed.fwd_filter(y)
    held = _model(oracle, Y[:T0])
    held.scan_filter()
    a, b = streamed.forecast(8), held.forecast(8)
    np.testing.assert_allclose(np.asarray(a.loc), np.asarray(b.loc),
                               rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.asarray(a.var), np.asarray(b.var),
                               rtol=1e-10)


def test_a_longer_supplied_path_forecasts_from_the_right_step(oracle):
    """Reusing a path built for more steps than the data is the documented
    rolling-origin saving. The forecast origin's C must be the one at the end
    of the DATA; the path's last C belongs to a step never filtered. This used
    to read cov.C[-1]."""
    Y = np.asarray(oracle["in_Y"])
    T0 = Y.shape[0] - 20
    full = _model(oracle, Y).cov
    reused = _model(oracle, Y[:T0], cov_path=full)
    reused.scan_filter()
    own = _model(oracle, Y[:T0])
    own.scan_filter()
    _m, C = reused._origin_state()
    np.testing.assert_array_equal(np.asarray(C), np.asarray(full.C[T0 - 1]))
    np.testing.assert_allclose(np.asarray(reused.forecast(8).var),
                               np.asarray(own.forecast(8).var), rtol=1e-12)


# --------------------------------------------------------------------------
# a regressor tail beyond X
# --------------------------------------------------------------------------

def _reg_model(Y, X):
    p_struct, k = 2, X.shape[1]
    p = p_struct + k
    F = np.zeros(p); F[0] = 1.0
    G = np.eye(p); G[0, 1] = 1.0
    return mv_dlm(data=Y, F=F.reshape(p, 1), G=G,
                  m0=np.zeros((p, Y.shape[1])), C0=np.eye(p),
                  V0=np.ones((1, Y.shape[1])),
                  disc_mtx=np.full((p, p), 0.97), X=X)


def test_a_stream_with_regressors_takes_x_beyond_X():
    rng = np.random.default_rng(3)
    T, T0, q, k = 80, 50, 3, 2
    X = rng.normal(size=(T, k))
    Y = np.cumsum(rng.normal(size=(T, q)), axis=0) + X @ rng.normal(size=(k, q))
    m = _reg_model(Y[:T0], X[:T0])
    got = []
    for t in range(T):
        got.append(np.asarray(m.fwd_filter(Y[t], x=None if t < T0 else X[t]).loc))
    held = _reg_model(Y, X)
    a, _m, _n, _s = held.scan_filter()
    want = np.einsum("tp,tpq->tq", np.asarray(held._Ft), np.asarray(a))
    np.testing.assert_allclose(np.array(got), want, rtol=RTOL, atol=1e-10)


def test_x_is_required_beyond_X_and_refused_inside_it():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(10, 2))
    Y = rng.normal(size=(10, 3))
    m = _reg_model(Y, X)
    with pytest.raises(ValueError, match="covered by the X"):
        m.fwd_filter(Y[0], x=X[0])
    for t in range(10):
        m.fwd_filter(Y[t])
    with pytest.raises(ValueError, match="must be passed as x"):
        m.fwd_filter(Y[0])
    with pytest.raises(ValueError, match=r"x must be \(2,\)"):
        m.fwd_filter(Y[0], x=np.ones(3))


def test_x_is_refused_for_a_model_with_no_tail(oracle):
    m = _model(oracle, np.asarray(oracle["in_Y"]))
    with pytest.raises(ValueError, match="no regressor tail"):
        m.fwd_filter(oracle["in_Y"][0], x=np.ones(1))


# --------------------------------------------------------------------------
# the scanned builder
# --------------------------------------------------------------------------

@pytest.mark.parametrize("field", ["C", "R", "Q", "A", "B", "S", "H"])
def test_the_scanned_path_matches_the_oracle_to_float_noise(oracle, field):
    """The builder scans uv_dlm's QR kernel instead of calling it eagerly from
    a Python loop. Compiling it moves the path by about one ulp, so this is a
    tolerance; ``test_mvdlm_covariance_path`` holds the bitwise gates."""
    got = _build_covariance_path(
        T=oracle["in_Y"].shape[0], F=oracle["in_F"], G=oracle["in_G"],
        C0=oracle["in_C0"], delta_M=oracle["in_delta_M"])
    want = oracle[f"params_{field}"]
    scale = np.max(np.abs(want))
    np.testing.assert_allclose(np.asarray(getattr(got, field)), want,
                               rtol=0, atol=1e-12 * scale)
