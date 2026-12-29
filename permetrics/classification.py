#!/usr/bin/env python
# Created by "Thieu" at 09:29, 23/09/2020 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from permetrics.evaluator import Evaluator
from permetrics.utils import data_util as du
from permetrics.utils import classifier_util as cu
import numpy as np


class ClassificationMetric(Evaluator):
    """
    A class for evaluating classification metrics.

    Parameters
    ----------
    y_true : tuple, list, np.ndarray, optional
        The ground truth values. Default is None.

    y_pred : tuple, list, np.ndarray, optional
        The predicted values. Default is None.

    labels : tuple, list, np.ndarray, optional
        List of labels to index the matrix. This may be used to reorder or select a subset of labels. Default is None.

    pos_label : int or str
        Positive label for binary classification.

    average : str or None, optional
        Determines the type of averaging performed on the data. Options are:
        - 'binary': Calculate for binary classification problem
        - 'micro': Calculate metrics globally by considering each element of the label indicator matrix as a label.
        - 'macro': Calculate metrics for each label and find their unweighted mean.
        - 'weighted': Calculate metrics for each label and find their average, weighted by support.
        - None: Scores for each class are returned.
        Default is "binary".

    Methods
    -------
    get_support(name=None, verbose=True)
        Retrieve the support information for a specific metric or all metrics.

    get_processed_data(y_true=None, y_pred=None)
        Process and format the input data for evaluation.

    get_processed_data2(y_true=None, y_pred=None)
        Process and format the input data for ROC and probability-based metrics.

    precision_score(...)
        Calculate the precision score.

    negative_predictive_value(...)
        Calculate the negative predictive value.

    specificity_score(...)
        Calculate the specificity score.

    recall_score(...)
        Calculate the recall score.

    f1_score(...)
        Calculate the F1 score.

    f2_score(...)
        Calculate the F2 score.

    fbeta_score(...)
        Calculate the F-beta score.

    matthews_correlation_coefficient(...)
        Calculate the Matthews correlation coefficient.

    hamming_loss(...)
        Calculate the hamming loss.

    lift_score(...)
        Calculate the lift score.

    cohen_kappa_score(...)
        Calculate the Cohen's kappa score.

    jaccard_similarity_index(...)
        Calculate the Jaccard similarity index.

    g_mean_score(...)
        Calculate the geometric mean score.

    accuracy_score(...)
        Calculate the accuracy score.

    balanced_accuracy_score(...)
        Average recall over the classes present in the ground truth.

    top_k_accuracy_score(...)
        Evaluate the rank of the correct class.

    average_precision_score(...)
        Summarize the precision-recall curve at distinct score thresholds.

    expected_calibration_error(...)
        Compute the weighted mean confidence gap across bins.

    maximum_calibration_error(...)
        Compute the largest confidence gap over occupied bins.

    confusion_matrix(...)
        Generate the confusion matrix.

    roc_auc_score(...)
        Calculate the ROC-AUC score.

    gini_index(...)
        Calculate the Gini index.

    brier_score_loss(...)
        Calculate the Brier score loss.

    crossentropy_loss(...)
        Calculate the cross-entropy loss.

    hinge_loss(...)
        Calculate the hinge loss.

    kullback_leibler_divergence_loss(...)
        Calculate the Kullback-Leibler divergence loss.
    """

    SUPPORT = {
        "AS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "BAS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "TKAS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "APS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "ECE": {"type": "min", "range": "[0, 1]", "best": "0"},
        "MCE": {"type": "min", "range": "[0, 1]", "best": "0"},
        "PS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "NPV": {"type": "max", "range": "[0, 1]", "best": "1"},
        "RS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "SS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "F1S": {"type": "max", "range": "[0, 1]", "best": "1"},
        "F2S": {"type": "max", "range": "[0, 1]", "best": "1"},
        "FBS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "MCC": {"type": "max", "range": "[-1, +1]", "best": "1"},
        "CKS": {"type": "max", "range": "[-1, +1]", "best": "1"},
        "JSI": {"type": "max", "range": "[0, 1]", "best": "1"},
        "JSS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "GMS": {"type": "max", "range": "[0, 1]", "best": "1"},
        "ROC-AUC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "ROC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "AUC": {"type": "max", "range": "[0, 1]", "best": "1"},
        "GINI": {"type": "max", "range": "[-1, 1]", "best": "1"},
        "LS": {"type": "max", "range": "[0, +inf)", "best": "unknown"},

        "CEL": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "HML": {"type": "min", "range": "[0, 1]", "best": "0"},
        "HGL": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "KLDL": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "BSL": {"type": "min", "range": "[0, 2]", "best": "0"}
    }

    def __init__(self, y_true=None, y_pred=None, **kwargs):
        super().__init__(y_true, y_pred, **kwargs)
        self.binary = True
        self.representor = "number"     # "number" or "string"
        self.le = None  # LabelEncoder

    @staticmethod
    def get_support(name=None, verbose=True):
        """
        Retrieve the support information for a specific metric or all metrics.

        Parameters
        ----------
        name : str, optional
            Name of the metric to retrieve. Use "all" to retrieve all metrics.
        verbose : bool, optional
            Whether to print the metric details.

        Returns
        -------
        dict
            Support information for the specified metric(s).
        """
        if name == "all":
            if verbose:
                for key, value in ClassificationMetric.SUPPORT.items():
                    print(f"Metric {key} : {value}")
            return ClassificationMetric.SUPPORT
        if name not in list(ClassificationMetric.SUPPORT.keys()):
            raise ValueError(f"ClassificationMetric doesn't support metric named: {name}")
        if verbose:
            print(f"Metric {name}: {ClassificationMetric.SUPPORT[name]}")
        return ClassificationMetric.SUPPORT[name]

    def get_processed_data(self, y_true=None, y_pred=None):
        """
        Process and format the input data for evaluation.

        Returns:
            y_true_final: y_true used in evaluation process.
            y_pred_final: y_pred used in evaluation process
            unique_classes: All unique classes from y_true and y_pred
            representor: the label is number or string
        """
        if (y_true is not None) and (y_pred is not None):
            return du.format_classification_data(y_true, y_pred)
        if (self.y_true is not None) and (self.y_pred is not None):
            return du.format_classification_data(self.y_true, self.y_pred)
        raise ValueError("y_true or y_pred is None. You need to pass y_true and y_pred to object creation or function called.")

    def get_processed_data2(self, y_true=None, y_pred=None):
        """
        Returns:
            y_true_final: y_true used in evaluation process.
            y_pred_final: y_pred used in evaluation process
            binary: is problem binary or multi-class classification
            representor: the label is number or string
        """
        if (y_true is not None) and (y_pred is not None):
            return du.format_y_score(y_true, y_pred)
        if (self.y_true is not None) and (self.y_pred is not None):
            return du.format_y_score(self.y_true, self.y_pred)
        raise ValueError("y_true or y_pred is None. You need to pass y_true and y_pred to object creation or function called.")

    def _get_micro_stats(self, matrix):
        """Helper calculates accurate global components for multi-class classification"""
        N = matrix.sum()
        K = matrix.shape[0]
        tp = np.trace(matrix)
        fp = fn = N - tp
        tn = N * K - (tp + fp + fn)
        return tp, fp, fn, tn

    def _aggregate(self, metric_key, y_true, y_pred, labels, pos_label, average, beta=1.0):
        """
        Aggregate metrics based on the specified averaging method.

        Parameters
        ----------
        metric_key : str
            Metric key to calculate.
        y_true : array-like
            Ground truth values.
        y_pred : array-like
            Predicted values.
        labels : list, optional
            List of labels to consider.
        pos_label : int or str
            Positive label for binary classification.
        average : str or None
            Averaging method ('binary', 'micro', 'macro', 'weighted', or None).
        beta : float, optional
            Weight of recall in the F-beta score.

        Returns
        -------
        float or dict
            Aggregated metric value(s).
        """
        y_true, y_pred, unique_classes, _ = self.get_processed_data(y_true, y_pred)

        # 1. Check binary classification problem
        if average == "binary":
            if len(unique_classes) > 2:
                raise ValueError(f"Target is multiclass ({len(unique_classes)} classes) but average='binary'. "
                                 "Please choose another average setting, one of [None, 'micro', 'macro', 'weighted'].")
            if len(unique_classes) > 1 and pos_label not in unique_classes:
                raise ValueError(f"pos_label={pos_label} is not a valid label. Unique labels are {unique_classes}")

        # 2. Calculate the original Confusion Matrix
        matrix, imap, imap_count = cu.calculate_confusion_matrix(y_true, y_pred, labels=None, normalize=None)

        # 3. Micro: Combining multi-class problems into original composite 2x2 matrices
        if average == "micro":
            tp, fp, fn, tn = self._get_micro_stats(matrix)
            m_micro = np.array([[tp, fn], [fp, tn]], dtype=float)
            res_micro = cu.calculate_single_label_metric(m_micro, {"_m": 0}, {"_m": tp + fn}, beta=beta)
            return float(res_micro["_m"][metric_key])

        # 4. Calculate all classes
        all_metrics = cu.calculate_single_label_metric(matrix, imap, imap_count, beta=beta)

        # 5. Binary (Returns the correct float of pos_label)
        if average == "binary":
            if pos_label in all_metrics:
                return float(all_metrics[pos_label][metric_key])
            # Only one label occurs across both arrays, so every sample is a true negative.
            return 1.0 if metric_key == "specificity" else 0.0

        target_labels = list(labels) if labels is not None else list(imap.keys())
        if not np.all(np.isin(target_labels, unique_classes)):
            raise ValueError("Specified labels do not exist in data.")

        # 6. None (Returns a dict based on the label)
        if average is None:
            return {lbl: all_metrics[lbl][metric_key] for lbl in target_labels if lbl in all_metrics}

        vals = np.array([all_metrics[lbl][metric_key] for lbl in target_labels if lbl in all_metrics], dtype=float)
        supps = np.array([all_metrics[lbl]["n_true"] for lbl in target_labels if lbl in all_metrics], dtype=float)

        if average == "macro":
            return float(np.mean(vals)) if len(vals) > 0 else 0.0
        if average == "weighted":
            total_s = np.sum(supps)
            return float(np.dot(vals, supps) / total_s) if total_s > 0 else 0.0

        raise ValueError(f"Unsupported average setting: {average}")

    def precision_score(self, y_true=None, y_pred=None, labels=None, pos_label=1, average="binary", **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth values.
        y_pred : array-like, optional
            Predicted values.
        labels : list, optional
            List of labels to include in the calculation.
        pos_label : int or str, optional
            The positive class label for binary classification.
        average : str, optional
            Averaging method ('binary', 'micro', 'macro', 'weighted', or None).

        Returns
        -------
        float or dict
            Precision score.
        """
        return self._aggregate("precision", y_true, y_pred, labels, pos_label, average)

    def negative_predictive_value(self, y_true=None, y_pred=None, labels=None, pos_label=1, average="binary", **kwargs):
        """
        Calculate the negative predictive value.

        Parameters
        ----------
        y_true : array-like, optional
            Ground truth values.
        y_pred : array-like, optional
            Predicted values.
        labels : list, optional
            List of labels to include in the calculation.
        pos_label : int or str, optional
            The positive class label for binary classification.
        average : str, optional
            Averaging method ('binary', 'micro', 'macro', 'weighted', or None).

        Returns
        -------
        float or dict
            Negative predictive value.
        """
        return self._aggregate("negative_predictive_value", y_true, y_pred, labels, pos_label, average)

    def specificity_score(self, y_true=None, y_pred=None, labels=None, pos_label=1, average="binary", **kwargs):
        """
        Calculate the specificity score.

        Parameters
        ----------
        y_true : array-like, optional
            Ground truth values.
        y_pred : array-like, optional
            Predicted values.
        labels : list, optional
            List of labels to include in the calculation.
        pos_label : int or str, optional
            The positive class label for binary classification.
        average : str, optional
            Averaging method ('binary', 'micro', 'macro', 'weighted', or None).

        Returns
        -------
        float or dict
            Specificity score.
        """
        return self._aggregate("specificity", y_true, y_pred, labels, pos_label, average)

    def recall_score(self, y_true=None, y_pred=None, labels=None, pos_label=1, average="binary", **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth values.
        y_pred : array-like, optional
            Predicted values.
        labels : list, optional
            List of labels to include in the calculation.
        pos_label : int or str, optional
            The positive class label for binary classification.
        average : str, optional
            Averaging method ('binary', 'micro', 'macro', 'weighted', or None).

        Returns
        -------
        float or dict
            Recall score.
        """
        return self._aggregate("recall", y_true, y_pred, labels, pos_label, average)

    def f1_score(self, y_true=None, y_pred=None, labels=None, pos_label=1, average="binary", **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth values.
        y_pred : array-like, optional
            Predicted values.
        labels : list, optional
            List of labels to include in the calculation.
        pos_label : int or str, optional
            The positive class label for binary classification.
        average : str, optional
            Averaging method ('binary', 'micro', 'macro', 'weighted', or None).

        Returns
        -------
        float or dict
            F1 score.
        """
        return self._aggregate("f1", y_true, y_pred, labels, pos_label, average)

    def f2_score(self, y_true=None, y_pred=None, labels=None, pos_label=1, average="binary", **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth values.
        y_pred : array-like, optional
            Predicted values.
        labels : list, optional
            List of labels to include in the calculation.
        pos_label : int or str, optional
            The positive class label for binary classification.
        average : str, optional
            Averaging method ('binary', 'micro', 'macro', 'weighted', or None).

        Returns
        -------
        float or dict
            F2 score.
        """
        return self._aggregate("f2", y_true, y_pred, labels, pos_label, average)

    def fbeta_score(self, y_true=None, y_pred=None, beta=1.0, labels=None, pos_label=1, average="binary", **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth values.
        y_pred : array-like, optional
            Predicted values.
        beta : float, optional
            Weight of recall in the F-beta score.
        labels : list, optional
            List of labels to include in the calculation.
        pos_label : int or str, optional
            The positive class label for binary classification.
        average : str, optional
            Averaging method ('binary', 'micro', 'macro', 'weighted', or None).

        Returns
        -------
        float or dict
            F-beta score.
        """
        return self._aggregate("fbeta", y_true, y_pred, labels, pos_label, average, beta=beta)

    def matthews_correlation_coefficient(self, y_true=None, y_pred=None, labels=None, pos_label=1, average="binary", **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth values.
        y_pred : array-like, optional
            Predicted values.
        labels : list, optional
            List of labels to include in the calculation.
        pos_label : int or str, optional
            The positive class label for binary classification.
        average : str, optional
            Averaging method ('binary', 'micro', 'macro', 'weighted', or None).

        Returns
        -------
        float or dict
            Matthews correlation coefficient.
        """
        return self._aggregate("mcc", y_true, y_pred, labels, pos_label, average)

    def hamming_loss(self, y_true=None, y_pred=None, labels=None, pos_label=1, average="binary", **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth values.
        y_pred : array-like, optional
            Predicted values.
        labels : list, optional
            List of labels to include in the calculation.
        pos_label : int or str, optional
            The positive class label for binary classification.
        average : str, optional
            Averaging method ('binary', 'micro', 'macro', 'weighted', or None).

        Returns
        -------
        float or dict
            Hamming loss.
        """
        return self._aggregate("hamming_loss", y_true, y_pred, labels, pos_label, average)

    def lift_score(self, y_true=None, y_pred=None, labels=None, pos_label=1, average="binary", **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth values.
        y_pred : array-like, optional
            Predicted values.
        labels : list, optional
            List of labels to include in the calculation.
        pos_label : int or str, optional
            The positive class label for binary classification.
        average : str, optional
            Averaging method ('binary', 'micro', 'macro', 'weighted', or None).

        Returns
        -------
        float or dict
            Lift score.
        """
        return self._aggregate("lift_score", y_true, y_pred, labels, pos_label, average)

    def cohen_kappa_score(self, y_true=None, y_pred=None, labels=None, pos_label=1, average="binary", **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth values.
        y_pred : array-like, optional
            Predicted values.
        labels : list, optional
            List of labels to include in the calculation.
        pos_label : int or str, optional
            The positive class label for binary classification.
        average : str, optional
            Averaging method ('binary', 'micro', 'macro', 'weighted', or None).

        Returns
        -------
        float or dict
            Cohen's kappa score.
        """
        return self._aggregate("kappa_score", y_true, y_pred, labels, pos_label, average)

    def jaccard_similarity_index(self, y_true=None, y_pred=None, labels=None, pos_label=1, average="binary", **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth values.
        y_pred : array-like, optional
            Predicted values.
        labels : list, optional
            List of labels to include in the calculation.
        pos_label : int or str, optional
            The positive class label for binary classification.
        average : str, optional
            Averaging method ('binary', 'micro', 'macro', 'weighted', or None).

        Returns
        -------
        float or dict
            Jaccard similarity index.
        """
        return self._aggregate("jaccard_score", y_true, y_pred, labels, pos_label, average)

    def g_mean_score(self, y_true=None, y_pred=None, labels=None, pos_label=1, average="binary", **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth values.
        y_pred : array-like, optional
            Predicted values.
        labels : list, optional
            List of labels to include in the calculation.
        pos_label : int or str, optional
            The positive class label for binary classification.
        average : str, optional
            Averaging method ('binary', 'micro', 'macro', 'weighted', or None).

        Returns
        -------
        float or dict
            Geometric mean (G-mean) score.
        """
        return self._aggregate("g_mean", y_true, y_pred, labels, pos_label, average)

    def accuracy_score(self, y_true=None, y_pred=None, normalize=True, sample_weight=None, **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth (correct) target values.
        y_pred : array-like, optional
            Estimated target values.
        normalize : bool, optional
            If True, return the fraction of correctly classified samples (float).
            If False, return the number of correctly classified samples (int).
        sample_weight : array-like, optional
            Sample weights.

        Returns
        -------
        float or int
            Accuracy score.
        """
        y_true, y_pred, _, _ = self.get_processed_data(y_true, y_pred)
        return cu.calculate_accuracy_score(y_true, y_pred, normalize=normalize, sample_weight=sample_weight)

    def balanced_accuracy_score(self, y_true=None, y_pred=None, adjusted=False, **kwargs):
        """Average recall across classes with positive ground-truth support.

        Set adjusted=True to map chance performance to zero. This requires
        at least two true classes and can give negative scores.
        """
        y_true, y_pred, _, _ = self.get_processed_data(y_true, y_pred)
        return cu.calculate_balanced_accuracy_score(y_true, y_pred, adjusted)

    def _get_class_scores(self, y_true, y_pred, labels):
        """Resolve score inputs without turning integer scores into hard labels."""
        yt = self.y_true if y_true is None else y_true
        yp = self.y_pred if y_pred is None else y_pred
        if yt is None or yp is None:
            raise ValueError("Both y_true and y_pred are required.")
        return du.format_classification_scores(yt, yp, labels)

    def top_k_accuracy_score(self, y_true=None, y_pred=None, k=2, labels=None, normalize=True, **kwargs):
        """Return the fraction of samples with the correct label in the top k.

        Pass a score matrix in the order given by labels (sorted classes by
        default), or a vector of binary probabilities or decision scores.
        Set normalize=False to return the number of hits.
        """
        target, scores, _ = self._get_class_scores(y_true, y_pred, labels)
        return cu.calculate_top_k_accuracy_score(target, scores, k, normalize)

    def average_precision_score(self, y_true=None, y_pred=None, average="macro", pos_label=None, labels=None, **kwargs):
        """Compute non-interpolated average precision from predicted scores.

        Binary vectors score pos_label (the second class by default). For a
        matrix, labels gives the column order. Multiclass averages can be
        macro, weighted, micro, or None for a dictionary keyed by class.
        """
        target, scores, classes = self._get_class_scores(y_true, y_pred, labels)
        if average not in (None, "binary", "macro", "weighted", "micro"):
            raise ValueError("Unsupported average setting for average precision.")
        if len(classes) == 2:
            if pos_label is not None and pos_label not in classes:
                raise ValueError("pos_label must be one of the class labels.")
            index = 1 if pos_label is None else classes.index(pos_label)
            positive_scores = scores if scores.ndim == 1 else scores[:, index]
            return cu.calculate_average_precision_score(target == index, positive_scores)
        if average == "binary" or pos_label is not None:
            raise ValueError("Binary averaging and pos_label require two classes.")
        if average == "micro":
            indicators = target[:, None] == np.arange(len(classes))
            return cu.calculate_average_precision_score(indicators.ravel(), scores.ravel())
        values = [cu.calculate_average_precision_score(target == i, scores[:, i]) for i in range(len(classes))]
        if average is None:
            return dict(zip(classes, values))
        weights = np.bincount(target, minlength=len(classes)) if average == "weighted" else None
        return float(np.average(values, weights=weights))

    def expected_calibration_error(self, y_true=None, y_pred=None, n_bins=15, labels=None, **kwargs):
        """Return the sample-weighted mean absolute confidence gap across bins.

        Supply probabilities for the second binary class or a probability
        matrix in the order given by labels. Equal-width bins are right-closed.
        """
        target, probabilities, _ = self._get_class_scores(y_true, y_pred, labels)
        return cu.calculate_calibration_error(target, probabilities, n_bins)

    def maximum_calibration_error(self, y_true=None, y_pred=None, n_bins=15, labels=None, **kwargs):
        """Return the largest absolute accuracy-confidence gap in any occupied bin.

        Inputs and bin boundaries follow expected_calibration_error.
        """
        target, probabilities, _ = self._get_class_scores(y_true, y_pred, labels)
        return cu.calculate_calibration_error(target, probabilities, n_bins, maximum=True)

    def confusion_matrix(self, y_true=None, y_pred=None, labels=None, normalize=None, **kwargs):
        """
        Compute the confusion matrix for classification tasks.

        Args:
            y_true (array-like): Ground truth (correct) labels.
            y_pred (array-like): Predicted labels.
            labels (list, optional): Subset of labels to include in the matrix. Default is None.
            normalize (str, optional): Normalization method. One of {"true", "pred", "all"}.
                - "true": Normalize rows (true labels).
                - "pred": Normalize columns (predicted labels).
                - "all": Normalize the entire matrix.
                Default is None (no normalization).

        Returns:
            tuple:
                - matrix (ndarray): Confusion matrix (normalized if specified).
                - imap (dict): Mapping of labels to matrix indices.
                - imap_count (dict): Count of true labels for each class.

        Raises:
            ValueError: If specified labels do not exist in `y_true` or `y_pred`.
        """
        y_true, y_pred, _, _ = self.get_processed_data(y_true, y_pred)
        return cu.calculate_confusion_matrix(y_true, y_pred, labels, normalize)

    def roc_auc_score(self, y_true=None, y_pred=None, average="macro", **kwargs):
        """
        Compute the Area Under the Receiver Operating Characteristic Curve (ROC AUC).

        Parameters
        ----------
        y_true : array-like, optional
            Ground truth (correct) target values.
        y_pred : array-like, optional
            Estimated probabilities or decision function.
        average : str, optional
            Averaging method ('macro', 'weighted', or None).

        Returns
        -------
        float or dict
            ROC AUC score.
        """
        y_true, y_score, binary, _ = self.get_processed_data2(y_true, y_pred)
        # 1. Only 1 class in y_true
        if len(np.unique(y_true)) == 1:
            raise ValueError("Only one class present in y_true. ROC AUC score is not defined in that case.")

        trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
        # 2. Binary cases
        if binary or len(np.unique(y_true)) == 2:
            if y_score.ndim == 2:
                if y_score.shape[1] == 2:
                    y_score = y_score[:, 1]  # Probability of the positive class
                elif y_score.shape[1] == 1:
                    y_score = y_score.ravel()
                else:
                    raise ValueError(f"Target is binary but y_score has {y_score.shape[1]} columns.")
            tpr, fpr, _ = cu.calculate_roc_curve(y_true, y_score)
            return float(trapz(tpr, fpr))

        # 3. Multiclass (One-vs-Rest)
        classes = np.unique(y_true).tolist()
        auc_list = [float(trapz(*cu.calculate_roc_curve(np.where(y_true == cls, 1, 0), y_score[:, i])[:2]))
                    for i, cls in enumerate(classes)]

        if average == "macro":
            return float(np.mean(auc_list))
        if average == "weighted":
            weights = cu.calculate_class_support(y_true)
            return float(np.dot(weights, auc_list) / np.sum(weights))
        return dict(zip(classes, auc_list))

    def gini_index(self, y_true=None, y_pred=None, **kwargs):
        """
        Compute the Gini index based on the ROC AUC score.

        Parameters
        ----------
        y_true : array-like, optional
            Ground truth (correct) target values.
        y_pred : array-like, optional
            Estimated probabilities or decision function.

        Returns
        -------
        float or dict
            Gini index.
        """
        auc_val = self.roc_auc_score(y_true, y_pred, **kwargs)
        return {k: 2 * v - 1.0 for k, v in auc_val.items()} if isinstance(auc_val, dict) else float(2 * auc_val - 1.0)

    def _probability_targets(self, y_true, y_pred):
        """Keep probability targets intact and align hard labels with the score columns."""
        target = self.y_true if y_true is None else y_true
        prediction = self.y_pred if y_pred is None else y_pred
        if target is None or prediction is None:
            raise ValueError("Both y_true and y_pred are required for probability losses.")
        target = np.asarray(target)
        scores = np.asarray(prediction)
        if scores.ndim == 2 and scores.shape[1] == 1:
            scores = scores.ravel()
        if target.ndim == 2 and target.shape[1] > 1:
            if scores.ndim == 1 and target.shape[1] == 2:
                scores = np.column_stack((1.0 - scores.astype(float), scores))
            if target.shape != scores.shape or not len(target):
                raise ValueError("Probability targets and scores must have matching shapes.")
            target = target.astype(float)
            if np.any(target < 0) or not np.allclose(target.sum(axis=1), 1.0):
                raise ValueError("Target probabilities must be nonnegative and sum to one per row.")
            if not np.isfinite(scores).all():
                raise ValueError("Predicted probabilities must be finite.")
            return target, scores.astype(float)

        categorical = scores.dtype.kind in "US" or (scores.dtype.kind in "iu" and (len(np.unique(target)) > 2 or not np.isin(scores, [0, 1]).all()))
        if scores.ndim == 1 and categorical:
            # Preserve the hard-label shorthand for categorical predictions.
            labels, scores, _, _ = du.format_y_score(target, scores)
            if len(labels) != len(scores):
                raise ValueError("y_true and y_pred must have the same number of samples.")
        else:
            labels, scores, _ = du.format_classification_scores(target, scores)
            if scores.ndim == 1:
                scores = np.column_stack((1.0 - scores.astype(float), scores))
        return np.eye(scores.shape[1])[labels], scores.astype(float)

    def brier_score_loss(self, y_true=None, y_pred=None, **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth (correct) target values.
        y_pred : array-like, optional
            Predicted probabilities.

        Returns
        -------
        float
            Brier score loss. Binary problems use the positive-class error.
            For three or more classes the squared errors are summed per row.
        """
        target, scores = self._probability_targets(y_true, y_pred)
        if scores.shape[1] == 2:
            return float(np.mean((target[:, 1] - scores[:, 1]) ** 2))
        return float(np.mean(np.sum((target - scores) ** 2, axis=1)))

    def crossentropy_loss(self, y_true=None, y_pred=None, **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth (correct) target values.
        y_pred : array-like, optional
            Predicted probabilities.

        Returns
        -------
        float
            Cross-entropy loss.
        """
        y_t, y_pred = self._probability_targets(y_true, y_pred)
        y_p = np.clip(y_pred, self.EPSILON, 1.0)
        return float(-np.mean(np.sum(y_t * np.log(y_p), axis=1)))

    def hinge_loss(self, y_true=None, y_pred=None, **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth (correct) target values.
        y_pred : array-like, optional
            Predicted scores. A vector for a binary problem holds signed distances from
            the decision boundary, positive for the second class. A matrix has one column per class.

        Returns
        -------
        float
            Hinge loss.
        """
        scores = np.asarray(self.y_pred if y_true is None or y_pred is None else y_pred)
        y_true, y_pred, binary, _ = self.get_processed_data2(y_true, y_pred)
        if binary and scores.ndim == 1 and scores.dtype.kind == "f":
            # Measure the signed distance against a zero score, not its probability complement.
            y_pred = np.column_stack((np.zeros(len(scores)), scores))
        y_true_oh = np.eye(y_pred.shape[1] if y_pred.ndim > 1 else 2)[y_true.astype(int)]
        best_other = np.max(np.where(y_true_oh == 1, -np.inf, y_pred), axis=1)
        return float(np.mean(np.maximum(0.0, best_other - np.sum(y_true_oh * y_pred, axis=1) + 1.0)))

    def kullback_leibler_divergence_loss(self, y_true=None, y_pred=None, **kwargs):
        """
        Parameters
        ----------
        y_true : array-like, optional
            Ground truth (correct) target values.
        y_pred : array-like, optional
            Predicted probabilities.

        Returns
        -------
        float
            Kullback-Leibler divergence loss.
        """
        y_t, y_pred = self._probability_targets(y_true, y_pred)
        y_p = np.clip(y_pred, self.EPSILON, 1.0)
        # 3. Technique to eliminate the "0 * -inf = nan" trap:
        # Where y_t == 0, force the ratio y_t / y_p = 1.0 -> log(1.0) = 0 -> 0 * 0 = 0
        ratio = np.where(y_t > 0, y_t / y_p, 1.0)
        return float(np.mean(np.sum(y_t * np.log(ratio), axis=1)))

    CM = confusion_matrix
    PS = precision_score
    NPV = negative_predictive_value
    RS = recall_score
    AS = accuracy_score
    BAS = balanced_accuracy_score
    TKAS = top_k_accuracy_score
    APS = average_precision_score
    ECE = expected_calibration_error
    MCE = maximum_calibration_error
    F1S = f1_score
    F2S = f2_score
    FBS = fbeta_score
    SS = specificity_score
    MCC = matthews_correlation_coefficient
    CKS = cohen_kappa_score
    ROC = AUC = RAS = roc_auc_score
    JSI = jaccard_similarity_coefficient = JSS = jaccard_similarity_score = JSC = jaccard_similarity_index
    GMS = g_mean_score
    GINI = gini_index
    LS = lift_score

    HML = hamming_loss
    HGL = hinge_loss
    KLDL = kullback_leibler_divergence_loss
    BSL = brier_score_loss
    CEL = crossentropy_loss


# The historical registry key contains a hyphen and is used by name-based dispatch.
setattr(ClassificationMetric, "ROC-AUC", ClassificationMetric.roc_auc_score)
