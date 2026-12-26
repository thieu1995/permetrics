"""Known waveform errors, projection geometry, delay signs and reference spectra."""

import numpy as np
import pytest
from scipy import signal

from permetrics import SignalMetric


def test_energy_errors_and_decibels():
    x = np.array([3, 0, 0, 4], dtype=np.uint8)
    m = SignalMetric(x, [3, 1, 0, 4])
    assert m.MAE() == m.MSE() == 0.25
    assert m.RMSE() == 0.5
    assert m.ESR() == pytest.approx(1 / 25)
    assert m.PRD() == 20
    assert m.PRDN() == pytest.approx(100 / np.sqrt(25 - 49 / 4))
    assert m.SNR() == pytest.approx(20 * np.log10(5))
    assert m.PSNR() == pytest.approx(20 * np.log10(8))
    assert m.PSNR(peak=1) == pytest.approx(20 * np.log10(2))
    assert m.NCC() == pytest.approx(5 / np.sqrt(26))
    assert SignalMetric([1, 0], [1, 1]).SNR() == 0


def test_projection_and_gain_distortion():
    x = np.array([1, -1, 0, 0])
    noise = np.array([0, 0, 1, -1])
    y = 2 * x + noise
    m = SignalMetric(x, y, baseline=x + noise)
    assert m.SISDR() == pytest.approx(10 * np.log10(4))
    assert m.SDSDR() == pytest.approx(10 * np.log10(2))
    assert m.SISDR(y_pred=-3 * y) == pytest.approx(m.SISDR())
    assert m.SISNR(x + 2, y - 10) == pytest.approx(m.SISDR())
    assert m.SNRI() == pytest.approx(-10 * np.log10(2))
    assert m.SISDRI() == pytest.approx(m.SISDR())
    assert m.SNRI(baseline=y) == 0
    assert m.SISDR(y_pred=-3 * x) == np.inf
    assert m.SISDR(y_pred=noise) == -np.inf
    assert m.SDSDR(y_pred=2 * x) == pytest.approx(10 * np.log10(4))


def test_delay_peak_sign_and_limit():
    x = [0, 1, 0, 0, 0, 0]
    y = [0, 0, 0, -2, 0, 0]
    m = SignalMetric(x, y)
    assert m.LAG() == 2
    assert m.LAG(y, x, sample_rate=4) == -0.5
    assert m.NCC() == 0
    assert m.PNCC() == 1
    assert m.PNCC(max_lag=1) == 0
    assert np.isnan(m.LAG(max_lag=1))
    assert m.NCC(x, -np.array(x)) == -1
    assert m.LAG(x, [1, 0, 1, 0, 0, 0]) == -1


def test_segmental_snr_clips_before_averaging():
    m = SignalMetric([1, 0, 1, 0, 0], [1, 0, 101, 0, 1000], frame_length=2, hop_length=2)
    assert m.SSNR() == 12.5
    assert m.SSNR(lower=-15, upper=15) == 0
    assert m.SSNR(y_pred=[0, 0, 0, 0, 1]) == 0


def test_spectral_magnitudes_gain_and_phase():
    x = np.array([1, 0, 0, 0, 1, 0, 0, 0])
    m = SignalMetric(x, -2 * x, frame_length=4, hop_length=4, window="boxcar")
    assert m.SC() == pytest.approx(1)
    assert m.LSD() == pytest.approx(20 * np.log10(2))
    assert m.LMD() == pytest.approx(np.log(2))
    assert m.LSD(y_pred=np.zeros(8), floor=0.1) == pytest.approx(20)
    assert m.SC(y_pred=-x) == 0
    assert m.MSC() == pytest.approx(1)


@pytest.mark.parametrize("length, hop, window", [(16, 8, "hann"), (35, 7, "hamming"), (32, 32, "boxcar")])
def test_scipy_welch_coherence_and_stft(length, hop, window):
    x, y = np.random.default_rng(38).normal(size=(2, 257))
    m = SignalMetric(x, y, frame_length=length, hop_length=hop, window=window)
    kwargs = dict(window=window, nperseg=length, noverlap=length - hop, detrend=False)
    _, coherence = signal.coherence(x, y, **kwargs)
    assert m.MSC() == pytest.approx(coherence.mean())
    ref, pred = [np.abs(signal.stft(a, boundary=None, padded=False, **kwargs)[2]) for a in (x, y)]
    assert m.SC() == pytest.approx(np.linalg.norm(pred - ref) / np.linalg.norm(ref))
    assert m.LSD() == pytest.approx(np.mean(np.sqrt(np.mean((20 * np.log10(pred / ref)) ** 2, axis=0))))


def test_silent_exact_and_undefined_scores():
    x = np.zeros(8)
    y = np.arange(8)
    m = SignalMetric(x, x, baseline=x)
    assert m.SNR() == m.PSNR() == np.inf
    assert m.PRD() == m.ESR() == m.SC() == 0
    assert m.PRD(y_pred=y) == m.SC(y_pred=y) == np.inf
    assert m.SNR(y_pred=y) == -np.inf
    assert m.NCC() == m.PNCC() == 0
    for name in ("SISDR", "SISNR", "SDSDR", "SNRI", "SISDRI", "LAG", "MSC"):
        assert np.isnan(getattr(m, name)())
    assert np.isnan(m.SISDR(y, x))
    assert np.isnan(m.SISNR(y, np.full_like(y, 3)))
    assert np.isnan(m.SISDRI(y, y, baseline=y))
    assert np.isnan(m.SNRI(y, y, baseline=y))
    assert m.PRDN(np.full(9, 0.3), np.ones(9)) == np.inf


def test_channel_layouts_and_weighted_reduction():
    x, y, z = np.random.default_rng(23).normal(size=(3, 64, 2))
    m = SignalMetric(x, y, baseline=z, sample_rate=2)
    transposed = SignalMetric(x.T, y.T, axis=-1, baseline=z.T, sample_rate=2)
    for name in m.SUPPORT:
        raw = getattr(m, name)()
        assert raw.shape == (2,)
        np.testing.assert_allclose(getattr(transposed, name)(), raw, atol=1e-12)
        assert getattr(m, name)(multi_output="uniform_average") == pytest.approx(raw.mean())
        assert getattr(m, name)(multi_output=[1, 3]) == pytest.approx((raw[0] + 3 * raw[1]) / 4)
    m = SignalMetric([[1, 0], [1, 0]], [[1, 1], [1, 1]])
    assert np.isnan(m.SNR(multi_output="uniform_average"))
    assert m.SNR(multi_output=[1, 0]) == np.inf


@pytest.mark.parametrize("metric, params", [
    ("SNR", {"y_true": []}), ("SNR", {"y_true": [1, np.inf]}), ("SNR", {"y_true": [1j, 0]}),
    ("SNR", {"y_pred": [1]}), ("SNR", {"multi_output": [0]}), ("PSNR", {"peak": 0}),
    ("SNRI", {}), ("SISDRI", {"baseline": [1]}), ("PNCC", {"max_lag": -1}), ("LAG", {"sample_rate": 0}),
    ("SSNR", {"lower": 1, "upper": -1}), ("SSNR", {"frame_length": True}), ("MSC", {"frame_length": 2}),
    ("LSD", {"floor": 0}), ("SC", {"frame_length": 3}), ("LMD", {"hop_length": 0}), ("SC", {"window": "bad"}),
])
def test_invalid_values(metric, params):
    with pytest.raises(ValueError):
        getattr(SignalMetric([1, 2], [2, 1]), metric)(**params)


def test_invalid_axis():
    with pytest.raises(ValueError):
        SignalMetric([1, 2], [2, 1], axis=1).SNR()
