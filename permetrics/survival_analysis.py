"""Evaluate ranking and survival probabilities under right censoring."""

import numpy as np

from permetrics.evaluator import Evaluator
from permetrics.utils import survival_analysis_util as su


class SurvivalAnalysisMetric(Evaluator):
    """Right-censored, single-event survival analysis.

    Args:
        y_true: Observed follow-up times.
        y_pred: Risk scores, larger for earlier events. A matrix can supply
            time-specific AUC risk or serve as survival_probability for losses.
        event_observed: Binary indicators, one for observed events. Defaults to all events.
        times: Scalar evaluation horizon or increasing grid.
        survival_probabilities: Survival predictions of shape (subjects, horizons).
        train_time: Optional independent training follow-up for censoring weights.
        train_event: Training event indicators. Supply both training arguments or neither.
    """

    SUPPORT = {
        "CI": {"type": "max", "range": "[0, 1]", "best": "1"},
        "DXY": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "IPCW": {"type": "max", "range": "[0, 1]", "best": "1"},
        "NPLL": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "AUC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "IAUC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "BS": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "IBS": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "NBLL": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "INBLL": {"type": "min", "range": "[0, +inf)", "best": "0"},
    }

    def __init__(self, y_true=None, y_pred=None, event_observed=None, *, times=None, survival_probabilities=None, train_time=None, train_event=None):
        super().__init__(y_true, y_pred)
        self.event_observed = event_observed
        self.times = times
        self.survival_probabilities = survival_probabilities
        self.train_time = train_time
        self.train_event = train_event

    def _observations(self, y_true, event_observed):
        return su.observations(self.y_true if y_true is None else y_true, self.event_observed if event_observed is None else event_observed)

    def get_processed_data(self, y_true=None, y_pred=None, event_observed=None):
        """Return validated follow-up, event indicators and scalar risk scores."""
        time, event = self._observations(y_true, event_observed)
        risk = su.vector(self.y_pred if y_pred is None else y_pred, "Risk")
        if risk.shape != time.shape:
            raise ValueError("Provide one risk score per subject.")
        return time, event, risk

    def _censoring(self, time, event):
        if (self.train_time is None) != (self.train_event is None):
            raise ValueError("Provide both train_time and train_event.")
        if self.train_time is not None:
            time, event = su.observations(self.train_time, self.train_event)
        return su.kaplan_meier(time, event, reverse=True)

    def _auc(self, y_true, y_pred, event_observed, times, tied_tol, integrate):
        time, event = self._observations(y_true, event_observed)
        curve = self._censoring(time, event)
        grid = su.horizons(self.times if times is None else times)
        risk = np.asarray(self.y_pred if y_pred is None else y_pred)
        if risk.shape == time.shape:
            risk = np.broadcast_to(risk[:, None], (len(time), len(grid)))
        if risk.shape != (len(time), len(grid)) or risk.dtype.kind not in "iuf" or not np.isfinite(risk).all():
            raise ValueError("Supply finite risk scores per subject or per subject and time.")
        if not np.isfinite(tied_tol) or tied_tol < 0:
            raise ValueError("tied_tol must be finite and nonnegative.")
        scores = [su.auc(time, event, col, t, curve, tied_tol) for t, col in zip(grid, risk.astype(float).T)]
        if integrate:
            steps, survival = su.kaplan_meier(time, event)
            weights = -np.diff(survival[np.searchsorted(steps, grid, side="right")], prepend=1.0)
            return float(np.average(scores, weights=weights))
        return su.summarize(scores, grid, False)

    def _loss(self, y_true, y_pred, event_observed, times, log, integrate):
        time, event = self._observations(y_true, event_observed)
        curve = self._censoring(time, event)
        grid = su.horizons(self.times if times is None else times)
        if y_pred is None:
            y_pred = self.y_pred if self.survival_probabilities is None else self.survival_probabilities
        probs = np.asarray(y_pred)
        if len(grid) == 1 and probs.shape == time.shape:
            probs = probs[:, None]
        if probs.shape != (len(time), len(grid)) or probs.dtype.kind not in "iuf" or not np.all((0 <= probs) & (probs <= 1)):
            raise ValueError("Supply survival probabilities in [0, 1] per subject and time.")
        probs = probs.astype(float)
        if np.any(np.diff(probs, axis=1) > 0):
            raise ValueError("Survival probabilities must not increase over time.")
        scores = [su.probability_loss(time, event, col, t, curve, log) for t, col in zip(grid, probs.T)]
        return su.summarize(scores, grid, integrate)

    def concordance_index(self, y_true=None, y_pred=None, event_observed=None, *, tied_tol=1e-8):
        """Harrell concordance gives half credit to tied risk scores."""
        time, event, risk = self.get_processed_data(y_true, y_pred, event_observed)
        return su.concordance(time, event, risk, np.ones_like(time), tied_tol)

    def somers_d(self, y_true=None, y_pred=None, event_observed=None, *, tied_tol=1e-8):
        """Rescale Harrell concordance so chance ranking scores zero."""
        return 2 * self.CI(y_true, y_pred, event_observed, tied_tol=tied_tol) - 1

    def concordance_index_ipcw(self, y_true=None, y_pred=None, event_observed=None, *, tied_tol=1e-8, tau=None):
        """Uno concordance corrects for right censoring, optionally truncating event times at tau."""
        time, event, risk = self.get_processed_data(y_true, y_pred, event_observed)
        if tau is not None and (not np.isfinite(tau) or tau <= 0):
            raise ValueError("tau must be positive and finite.")
        use = event if tau is None else event & (time < tau)
        weights = np.zeros_like(time)
        weights[use] = su.inverse_weights(self._censoring(time, event), time[use]) ** 2
        return su.concordance(time, event, risk, weights, tied_tol)

    def negative_partial_log_likelihood(self, y_true=None, y_pred=None, event_observed=None):
        """Mean negative Cox partial log likelihood per event, with Breslow ties and log-risk scores."""
        time, event, risk = self.get_processed_data(y_true, y_pred, event_observed)
        if not event.any():
            raise ValueError("Cox partial likelihood requires an event.")
        order = np.argsort(time)
        log_sum = np.logaddexp.accumulate(risk[order][::-1])[::-1]
        starts = np.searchsorted(time[order], time[event])
        return float(np.mean(log_sum[starts] - risk[event]))

    def cumulative_dynamic_auc(self, y_true=None, y_pred=None, event_observed=None, *, times=None, tied_tol=1e-8):
        """Compare cumulative cases to dynamic controls using inverse censoring weights."""
        return self._auc(y_true, y_pred, event_observed, times, tied_tol, integrate=False)

    def integrated_auc(self, y_true=None, y_pred=None, event_observed=None, *, times=None, tied_tol=1e-8):
        """Average dynamic AUC using the drops in the evaluation Kaplan-Meier survival curve."""
        return self._auc(y_true, y_pred, event_observed, times, tied_tol, integrate=True)

    def brier_score(self, y_true=None, y_pred=None, event_observed=None, *, times=None):
        """Inverse-censoring weighted squared error of survival probabilities at each horizon."""
        return self._loss(y_true, y_pred, event_observed, times, log=False, integrate=False)

    def integrated_brier_score(self, y_true=None, y_pred=None, event_observed=None, *, times=None):
        """Trapezoidal average of the time-dependent Brier score over the supplied grid."""
        return self._loss(y_true, y_pred, event_observed, times, log=False, integrate=True)

    def negative_binomial_log_likelihood(self, y_true=None, y_pred=None, event_observed=None, *, times=None):
        """Inverse-censoring weighted negative binomial log likelihood at each horizon."""
        return self._loss(y_true, y_pred, event_observed, times, log=True, integrate=False)

    def integrated_negative_binomial_log_likelihood(self, y_true=None, y_pred=None, event_observed=None, *, times=None):
        """Trapezoidal average of the negative binomial log likelihood over the supplied grid."""
        return self._loss(y_true, y_pred, event_observed, times, log=True, integrate=True)

    CI = C_INDEX = harrell_c_index = concordance_index
    DXY = somers_d
    IPCW = uno_c_index = concordance_index_ipcw
    NPLL = negative_partial_log_likelihood
    AUC = time_dependent_auc = cumulative_dynamic_auc
    IAUC = integrated_auc
    BS = brier_score
    IBS = integrated_brier_score
    NBLL = negative_binomial_log_likelihood
    INBLL = integrated_negative_binomial_log_likelihood
