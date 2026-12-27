#!/usr/bin/env python
# Created by "Thieu" at 12:23, 19/05/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from scipy.special import rel_entr, xlogy


def divide(numerator, denominator):
    """Keep IEEE NaN and signed infinities for the caller's force_finite policy."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.divide(numerator, denominator)


def calculate_accuracy_index(y_true, y_pred, tolerance):
    """A zero prediction has no defined ratio and counts as a miss."""
    ratio = np.divide(y_true, y_pred, out=np.zeros_like(y_true, dtype=float), where=y_pred != 0)
    return np.mean((ratio >= 1 - tolerance) & (ratio <= 1 + tolerance), axis=0)


def calculate_squared_log_error(y_true, y_pred):
    """Compute element-wise squared log1p differences on the common domain."""
    valid = (y_true > -1) & (y_pred > -1)
    log_true = np.log1p(y_true, where=valid, out=np.full_like(y_true, np.nan, dtype=float))
    log_pred = np.log1p(y_pred, where=valid, out=np.full_like(y_pred, np.nan, dtype=float))
    return (log_true - log_pred) ** 2


def validate_quantile_level(alpha):
    """Return a float so quantile arithmetic also works for unsigned inputs."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.integer, np.floating)) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be a number in [0, 1].")
    return float(alpha)


def calculate_mean_pinball_loss(y_true, y_pred, alpha):
    """Asymmetric absolute loss for the alpha quantile, per output."""
    residual = y_true - y_pred
    return np.mean(np.where(residual >= 0, alpha * residual, (alpha - 1) * residual), axis=0)


def calculate_concordance_correlation_coefficient(y_true, y_pred):
    """Lin's coefficient using population variances and covariance."""
    # Shift first so constant decimal columns have exactly zero variance.
    centered_true = y_true - y_true[0]
    centered_pred = y_pred - y_pred[0]
    centered_true -= np.mean(centered_true, axis=0)
    centered_pred -= np.mean(centered_pred, axis=0)
    covariance = np.mean(centered_true * centered_pred, axis=0)
    mean_difference = np.mean(y_true - y_pred, axis=0)
    denominator = np.mean(centered_true ** 2 + centered_pred ** 2, axis=0) + mean_difference ** 2
    return divide(2 * covariance, denominator)


def calculate_explained_variance(y_true, y_pred):
    return 1 - divide(np.var(y_true - y_pred, axis=0), np.var(y_true, axis=0))


def calculate_nse(y_true, y_pred, adjustment=1.0):
    residuals = np.sum((y_true - y_pred) ** 2, axis=0)
    total = np.sum((y_true - np.mean(y_true, axis=0)) ** 2, axis=0)
    return 1 - divide(adjustment * residuals, total)


def calculate_wi(y_true, y_pred):
    m1 = np.mean(y_true, axis=0)
    denominator = np.sum((np.abs(y_pred - m1) + np.abs(y_true - m1)) ** 2, axis=0)
    return 1 - divide(np.sum((y_pred - y_true) ** 2, axis=0), denominator)


def _pearson_mean(values):
    """Use the exact value for constant columns so rounding cannot create variance."""
    constant = np.all(values == values[0], axis=0)
    return np.where(constant, values[0], np.mean(values, axis=0))


def calculate_pcc(y_true, y_pred):
    m1, m2 = _pearson_mean(y_true), _pearson_mean(y_pred)
    numerator = np.sum((y_true - m1) * (y_pred - m2), axis=0)
    denominator = np.sqrt(np.sum((y_true - m1) ** 2, axis=0)) * np.sqrt(np.sum((y_pred - m2) ** 2, axis=0))
    return divide(numerator, denominator)


def calculate_absolute_pcc(y_true, y_pred):
    m1, m2 = _pearson_mean(y_true), _pearson_mean(y_pred)
    numerator = np.sum(np.abs(y_true - m1) * np.abs(y_pred - m2), axis=0)
    denominator = np.sqrt(np.sum((y_true - m1) ** 2, axis=0)) * np.sqrt(np.sum((y_pred - m2) ** 2, axis=0))
    return divide(numerator, denominator)


def calculate_entropy(y_true, y_pred):
    """Cross entropy in bits, with zero contribution from zero probability mass."""
    invalid = (y_true < 0) | (y_pred < 0)
    terms = np.where(invalid, np.nan, xlogy(y_true, y_pred))
    return -np.sum(terms, axis=0) / np.log(2.0)


def calculate_kld(y_true, y_pred):
    """Relative entropy in bits, including 0 log(0/q) = 0 for q >= 0."""
    invalid = (y_true < 0) | (y_pred < 0)
    terms = np.where(invalid, np.nan, rel_entr(y_true, y_pred))
    return np.sum(terms, axis=0) / np.log(2.0)


def calculate_ec(y_true, y_pred):
    return calculate_nse(y_true, y_pred)


def calculate_mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2, axis=0)
