#!/usr/bin/env python
# Created by "Thieu" at 11:23, 16/03/2020 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%
#
# ## 1. Import packages, classes
# ## 2. Create object
# ## 3. From object calls function and use
#
# import numpy as np
# from permetrics import RegressionMetric, ClassificationMetric, ClusteringMetric
#
# ##### Regression performance
# y_true = np.array([3, -0.5, 2, 7, 5, 6])
# y_pred = np.array([2.5, 0.0, 2, 8, 5, 6])
#
# evaluator = RegressionMetric(y_true, y_pred)
#
# ## Get the result of any function you want to
# rmse = evaluator.RMSE()
# mse = evaluator.MSE()
# mae = evaluator.MAE()
# print(f"RMSE: {rmse}, MSE: {mse}, MAE: {mae}")
#
#
# ##### Classification performance
# y_true = ["cat", "ant", "cat", "cat", "ant", "bird", "bird", "bird"]
# y_pred = ["ant", "ant", "cat", "cat", "ant", "cat", "bird", "ant"]
#
# evaluator = ClassificationMetric(y_true, y_pred)
#
# ## Get the result of any function you want to
# print(evaluator.f1_score())
# print(evaluator.F1S(average="micro"))
# print(evaluator.F1S(average="macro"))
# print(evaluator.F1S(average="weighted"))
#
#
# ##### Clustering performance
# X = np.random.uniform(-1, 10, size=(300, 5))
# y_true = np.random.randint(0, 4, size=300)
# y_pred = np.random.randint(0, 4, size=300)
#
# external_evaluator = ClusteringMetric(y_true=y_true, y_pred=y_pred)
# print(external_evaluator.mutual_info_score())
# print(external_evaluator.MIS())
#
# internal_evaluator = ClusteringMetric(y_pred=y_pred, X=X)
# print(internal_evaluator.banfeld_raftery_index())
# print(internal_evaluator.BRI())


__version__ = "2.2.0"

from .evaluator import Evaluator
from .classification import ClassificationMetric
from .regression import RegressionMetric
from .clustering import ClusteringMetric
from .ranking import RankingMetric
from .multilabel import MultiLabelMetric
from .forecasting import ForecastingMetric
from .anomaly_detection import AnomalyDetectionMetric
from .dimensionality_reduction import DimensionalityReductionMetric
from .association_rule import AssociationRuleMetric
from .segmentation import SegmentationMetric
from .distribution import DistributionMetric
from .feature_selection import FeatureSelectionMetric
from .recommendation import RecommendationMetric
from .object_detection import ObjectDetectionMetric
from .survival_analysis import SurvivalAnalysisMetric
from .fairness import FairnessMetric
from .calibration import CalibrationMetric
from .image_quality import ImageQualityMetric
from .text_generation import TextGenerationMetric
from .signal import SignalMetric
from .reinforcement import ReinforcementMetric

__all__ = [
    "Evaluator", "ClassificationMetric", "RegressionMetric", "ClusteringMetric",
    "RankingMetric", "MultiLabelMetric", "ForecastingMetric", "AnomalyDetectionMetric",
    "DimensionalityReductionMetric", "AssociationRuleMetric", "SegmentationMetric",
    "DistributionMetric", "FeatureSelectionMetric", "RecommendationMetric",
    "ObjectDetectionMetric", "SurvivalAnalysisMetric", "FairnessMetric",
    "CalibrationMetric", "ImageQualityMetric", "TextGenerationMetric", "SignalMetric",
    "ReinforcementMetric",
    # Keep the submodules previously available through wildcard imports.
    "evaluator", "utils", "classification", "regression", "clustering", "ranking",
    "multilabel", "forecasting", "anomaly_detection", "dimensionality_reduction",
    "association_rule", "segmentation", "distribution", "feature_selection",
    "recommendation", "object_detection", "survival_analysis", "fairness",
    "calibration", "image_quality", "text_generation", "signal", "reinforcement",
]
