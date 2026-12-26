"""Reference image scores, channel layouts and local window statistics."""

import numpy as np
import pytest

from permetrics import ImageQualityMetric


def test_unsigned_arithmetic_and_ranges():
    x = np.array([[0, 0], [255, 255]], dtype=np.uint8)
    m = ImageQualityMetric(x, 255 - x)
    assert m.MAE() == m.MAXE() == m.RMSE() == 255
    assert m.MSE() == 255 ** 2
    assert m.NAE() == 2
    assert m.NRMSE() == pytest.approx(np.sqrt(2))
    assert m.PSNR() == 0
    assert m.SNR() == pytest.approx(10 * np.log10(0.5))
    assert m.NCC() == pytest.approx(-1)
    assert m.UQI() == pytest.approx(-1)
    assert m.PSNR(data_range=510) == pytest.approx(20 * np.log10(2))


def test_zero_reference_and_constants():
    x, y = np.zeros((3, 3)), np.ones((3, 3))
    m = ImageQualityMetric(x, x)
    assert m.SSIM() == m.UQI() == m.NCC() == 1
    assert m.DSSIM() == m.SAM() == m.ERGAS() == m.NAE() == 0
    assert m.PSNR() == m.SNR() == np.inf
    assert m.NCC(y_pred=y) == 0
    assert m.NAE(y_pred=y) == m.NRMSE(y_pred=y) == m.ERGAS(y_pred=y) == np.inf
    assert m.SNR(y_pred=y) == -np.inf
    assert m.SSIM(y_pred=y) == pytest.approx(0.0001 / 1.0001)
    assert m.SAM(y_pred=y) == pytest.approx(np.pi / 2)


def test_different_constant_float_images():
    m = ImageQualityMetric(np.full((9, 9), 0.1), np.full((9, 9), 0.4))
    assert m.NCC() == 0
    assert m.UQI() == pytest.approx(2 * 0.1 * 0.4 / (0.1 ** 2 + 0.4 ** 2))


def test_single_window_formula():
    x = np.arange(9).reshape(3, 3) / 8
    m = ImageQualityMetric(x, 1 - x)
    for sample in (False, True):
        v = x.var(ddof=int(sample))
        expected = (0.03 ** 2 - 2 * v) / (0.03 ** 2 + 2 * v)
        assert m.SSIM(use_sample_covariance=sample) == pytest.approx(expected)
        assert m.DSSIM(use_sample_covariance=sample) == pytest.approx((1 - expected) / 2)


def test_channels_are_independent():
    rng = np.random.default_rng(14)
    x, y = rng.random((2, 15, 13, 3))
    m = ImageQualityMetric(x, y)
    first = ImageQualityMetric(x.transpose(2, 0, 1), y.transpose(2, 0, 1), channel_axis=0)
    for name in m.SUPPORT:
        assert getattr(m, name)() == pytest.approx(getattr(first, name)())
    expected = [m.SSIM(a, b, gaussian_weights=True) for a, b in zip(x.T, y.T)]
    assert m.SSIM(gaussian_weights=True) == pytest.approx(np.mean(expected))
    assert m.SAM([[[1, 0]]], [[[0, 1]]]) == pytest.approx(np.pi / 2)
    assert m.ERGAS(np.ones((4, 5)), np.zeros((4, 5)), ratio=2) == 50


@pytest.mark.parametrize("kwargs", [
    {"win_size": 2}, {"win_size": 7}, {"sigma": 0}, {"data_range": 0}, {"y_true": np.ones((4, 4)) * 3},
    {"y_true": np.ones((4, 4)) * np.nan}, {"y_pred": np.ones((5, 5))},
])
def test_bad_windows_or_images(kwargs):
    with pytest.raises(ValueError):
        ImageQualityMetric(np.ones((4, 4)), np.ones((4, 4))).SSIM(**kwargs)


def test_bad_axis_and_ratio():
    with pytest.raises(ValueError):
        ImageQualityMetric(np.ones((4, 4, 2)), np.ones((4, 4, 2)), channel_axis=3).MSE()
    with pytest.raises(ValueError):
        ImageQualityMetric([[1]], [[0]]).ERGAS(ratio=0)
