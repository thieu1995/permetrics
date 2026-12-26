Version Usage
=============

.. toctree::
   :maxdepth: 3


PerMetrics 2.2.0
----------------

The library runs on Python 3.8 and later. The following examples use
evaluators introduced in 2.2.0. Select a task from the sidebar for the input
format, worked examples and metric definitions.

.. code-block:: python

    from permetrics import MultiLabelMetric, RankingMetric

    print(RankingMetric([1, 0], [0.1, 0.9]).MRR())  # 0.5
    print(MultiLabelMetric([[1, 1]], [[0.8, 0.4]]).HML())  # 0.5

.. code-block:: python

    from permetrics import ForecastingMetric

    print(ForecastingMetric([2, 6], [3, 4], y_train=[0, 2, 4]).MASE())  # 0.75

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    print(AnomalyDetectionMetric([0, 1, 1], [0, 0, 1]).ER())  # 1.0

.. code-block:: python

    from permetrics import DimensionalityReductionMetric, AssociationRuleMetric, SegmentationMetric
    from permetrics import DistributionMetric, FeatureSelectionMetric

    print(DimensionalityReductionMetric([[0], [1], [3]], [[0], [2], [6]]).TW())  # 1.0
    print(round(AssociationRuleMetric.from_counts(3, 1, 2, 4).CONF(), 4))  # 0.75
    print(SegmentationMetric([[1, 1]], [[0, 1]]).IOU())  # 0.5
    print(DistributionMetric([1, 0], [0, 1]).TVD())  # 1.0
    print(FeatureSelectionMetric(y_pred=[[0, 1], [1, 0]]).KI())  # -1.0

.. code-block:: python

    from permetrics import RecommendationMetric, ObjectDetectionMetric, SurvivalAnalysisMetric
    from permetrics import FairnessMetric, CalibrationMetric, ImageQualityMetric, TextGenerationMetric

    print(RecommendationMetric(["a"], ["a", "b"]).P())  # 0.5
    print(ObjectDetectionMetric({"boxes": [[0, 0, 2, 2]]}, {"boxes": []}).MR())  # 1.0
    print(SurvivalAnalysisMetric([1, 2], [2, 1]).CI())  # 1.0
    print(FairnessMetric(y_pred=[0, 1], sensitive_features=["a", "b"]).DPD())  # 1.0
    print(CalibrationMetric([0, 1], [0.25, 0.75]).ECE())  # 0.25
    print(ImageQualityMetric([[0, 1]], [[0, 0]]).MAE())  # 0.5
    print(TextGenerationMetric("one bird", "one fish").WER())  # 0.5

.. code-block:: python

    from permetrics import SignalMetric, ReinforcementMetric

    print(SignalMetric([1, 0], [1, 1]).SNR())  # 0.0
    print(ReinforcementMetric([[1, 2], [4]], gamma=0.5).DR())  # 3.0


Permetrics version >= 1.4.0
---------------------------

.. code-block:: python

	from permetrics import RegressionMetric, ClassificationMetric, ClusteringMetric



Permetrics version >= 1.2.0
---------------------------

.. code-block:: python

	from numpy import array
	from permetrics.regression import RegressionMetric

	## For 1-D array
	y_true = array([3, -0.5, 2, 7])
	y_pred = array([2.5, 0.0, 2, 8])

	evaluator = RegressionMetric(y_true, y_pred)
	print(evaluator.RMSE())
	print(evaluator.MSE())

	## For > 1-D array
	y_true = array([[0.5, 1], [-1, 1], [7, -6]])
	y_pred = array([[0, 2], [-1, 2], [8, -5]])

	evaluator = RegressionMetric(y_true, y_pred)
	print(evaluator.RMSE(multi_output="raw_values"))
	print(evaluator.MAE(multi_output="raw_values"))

	# Discover the metrics available in the installed version.
	print(RegressionMetric.get_support("all", verbose=False))


Migrating from PerMetrics 1.1.3 and earlier
-------------------------------------------

Replace ``from permetrics.regression import Metrics`` with
``from permetrics import RegressionMetric`` and instantiate ``RegressionMetric``
as shown above. The `original examples for v1.1.3 <https://github.com/thieu1995/permetrics/tree/v1.1.3/examples/regression>`_
are available for comparison.


More Examples
-------------

You can find more complicated tests and scripts in the ``examples/`` folder of the repository.
