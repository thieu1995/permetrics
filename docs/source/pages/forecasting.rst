Forecasting Metrics
===================

Use ``ForecastingMetric`` to evaluate predictions made at a forecast origin
against the observations that followed. Choose the score according to
the information your model produces.

* For a **point forecast**, :doc:`forecasting/MAE` measures misses in the
  original units. :doc:`forecasting/MASE` and :doc:`forecasting/RMSSE` put
  errors from different series on comparable scales.
* To compare with an existing forecast, :doc:`forecasting/MSESS` measures
  improvement over that forecast. Zero means equal squared error.
* For **uncertainty**, start with :doc:`forecasting/IS` for one central
  interval, :doc:`forecasting/WIS` for several intervals plus a median,
  or :doc:`forecasting/CRPS` for a sample from the forecast distribution.
* For **joint outcomes**, :doc:`forecasting/ES` and :doc:`forecasting/VS`
  can distinguish forecasts with identical marginal distributions.

History and forecast horizon
----------------------------

Supply arrays in chronological order. Each of the H rows of ``y_true``
is a future step. Use shape ``(H,)`` for a single series or ``(H, S)`` for
S series. A one-step forecast for two series has shape ``(1, 2)``.
Point forecasts, benchmarks and interval bounds must match the targets.
All inputs must contain finite real values. Align timestamps and column
order before passing the arrays.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric(
        y_train=[4, 10, 6, 12, 8, 14], m=2,
        y_true=[10, 16], y_pred=[9, 15], y_benchmark=[8, 14],
    )
    print(metric.get_metrics_by_list_names(["MAE", "MASE", "RMSSE"]))  # {'MAE': 1.0, 'MASE': 0.5, 'RMSSE': 0.5}
    print(metric.get_metrics_by_dict({"MSESS": None, "MDA": None}))  # {'MSESS': 0.75, 'MDA': 1.0}
    print(round(metric.MAE(y_pred=[11, 12], horizon_weight=[3, 1]), 4))  # 1.75

For scaled errors, pass ``y_train`` with T earlier observations in the
same column order. Set the integer lag ``m`` to 1 for a naive forecast,
7 for a weekly cycle in daily data or 12 for a yearly cycle in monthly
data. The history must contain more than m observations. In the example
all lag-2 changes equal 2. A one-unit forecast error gives a MASE of 0.5.

At each backtest origin, recompute the scale from data available at that
origin :cite:`hyndman2006another`. The separate ``RegressionMetric.MASE``
API uses differences within the supplied target array. For out-of-sample
evaluation, ``ForecastingMetric.MASE`` requires the earlier history explicitly.

Weights and multiple series
---------------------------

``horizon_weight`` gives one nonnegative weight per step. The default
gives equal weight to all steps. Values are averaged over time before
taking roots or ratios. Training scales use all eligible historical pairs.

For per-series scores choose ``multi_output="raw_values"`` (the default)
to return the individual scores, ``"uniform_average"`` for their mean, or
a vector of relative series weights. A single series returns a float.
Weights must have positive total mass and are normalized automatically.
Zero-weight values do not contribute to the corresponding average.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([[2, 5]], [[3, 7]], y_train=[[1, 0], [2, 4]])
    print(metric.RMSSE().tolist())  # [1.0, 0.5]
    print(metric.RMSSE(multi_output="uniform_average"))  # 0.75
    print(round(metric.WRMSSE(series_weight=[3, 1]), 4))  # 0.875

Four methods return a single score for all columns. :doc:`forecasting/OWA`
computes ratios of panel means as in M4 :cite:`makridakis2020m4`. Supply
the reference forecast as ``y_benchmark``. :doc:`forecasting/WRMSSE` averages
series RMSSEs with ``series_weight``. For M5-style evaluation, prepare
the desired hierarchy and revenue weights, set ``m=1`` and enable
``trim_leading_zeros=True`` :cite:`makridakis2022m5`. The other two methods,
ES and VS, evaluate all series jointly.

Quantiles and intervals
-----------------------

For a single quantile use a point-shaped forecast and ``MPL(alpha=q)``.
For a grid, use ``(H, Q)`` or ``(H, S, Q)`` with one increasing level in
(0, 1) per last-axis entry. Forecast values may tie but must never decrease
as the level increases. WIS requires a median and symmetric pairs of levels.
For a central interval with coverage 0.8 the two levels are 0.1 and 0.9,
and the total tail probability is ``alpha=0.2`` :cite:`bracher2021interval`.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric(
        [2, 6], [[1, 3, 5], [2, 4, 5]], quantiles=[0.1, 0.5, 0.9],
        lower=[1, 2], upper=[5, 5],
    )
    print(metric.PICP())  # 0.5
    print(metric.IS(alpha=0.2))  # 8.5
    print(round(metric.WIS(), 4))  # 1.0667

One observation falls outside the interval. Report coverage together
with width or the interval score so a very wide interval gets no undue
credit. The default interval tail probability is 0.05.

Distributions and joint outcomes
--------------------------------

For M ensemble members use shape ``(H, M)`` or ``(H, S, M)``. At a given
step, member j must represent the same draw across every series for joint
scores. CRPS evaluates each series separately. Use ``fair=True`` for the
finite-ensemble correction with independent draws :cite:`ferro2014fair`.
A benchmark ensemble for CRPSS may have a different member count.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([[0, 0]], [[[0, 2], [0, 2]]])
    print(metric.CRPS().tolist())  # [0.5, 0.5]
    print(metric.VS())  # 0.0
    print(round(metric.VS(y_pred=[[[0, 2], [2, 0]]]), 4))  # 4.0

Reversing the second series' members changes the dependence between
series :cite:`scheuerer2015variogram`. For a Gaussian model, pass the
mean as ``y_pred`` and the standard deviation as ``sigma``, either a scalar
or an aligned array. :doc:`forecasting/GCRPS` permits zero spread.
:doc:`forecasting/NLL` requires strictly positive spread.
See :cite:`gneiting2007proper` for proper scoring rules.

Undefined ratios
----------------

A flat training series, a perfect benchmark or zero total demand can
make a denominator zero. Per-series scores replace nonfinite ratios
before averaging. The default ``finite_value`` is ``1e10`` for losses and
``-1e10`` for skill scores. OWA applies the fallback to the final score.
Use ``force_finite=False`` to inspect NaN or infinity, or pass your own
finite replacement. Missing inputs and incompatible shapes raise errors.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2], [1], y_train=[1, 1])
    print(metric.MASE(force_finite=False))  # inf
    print(metric.MASE(finite_value=99))  # 99.0

Metric reference
----------------

Each page gives the formula and a runnable example. In the formulas
:math:`A[g]` is the horizon mean :math:`\sum_h w_h g_h / \sum_h w_h`,
:math:`y_h` is the observation and :math:`f_h` the point forecast.
Use ``ForecastingMetric.get_support("all", verbose=False)`` for ranges
and optimization directions.

Point accuracy and direction
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`MAE <forecasting/MAE>`
     - Mean Absolute Error
     - Lower is better
   * - :doc:`RMSE <forecasting/RMSE>`
     - Root Mean Squared Error
     - Lower is better
   * - :doc:`WAPE <forecasting/WAPE>`
     - Weighted Absolute Percentage Error
     - Lower is better
   * - :doc:`SMAPE <forecasting/SMAPE>`
     - Symmetric Mean Absolute Percentage Error
     - Lower is better
   * - :doc:`MDA <forecasting/MDA>`
     - Mean Directional Accuracy
     - Higher is better

Seasonal scales
^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`MASE <forecasting/MASE>`
     - Mean Absolute Scaled Error
     - Lower is better
   * - :doc:`MSSE <forecasting/MSSE>`
     - Mean Squared Scaled Error
     - Lower is better
   * - :doc:`RMSSE <forecasting/RMSSE>`
     - Root Mean Squared Scaled Error
     - Lower is better
   * - :doc:`WRMSSE <forecasting/WRMSSE>`
     - Weighted Root Mean Squared Scaled Error
     - Lower is better

Benchmark comparisons
^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`RMAE <forecasting/RMAE>`
     - Relative Mean Absolute Error
     - Lower is better
   * - :doc:`RRMSE <forecasting/RRMSE>`
     - Relative Root Mean Squared Error
     - Lower is better
   * - :doc:`MSESS <forecasting/MSESS>`
     - Mean Squared Error Skill Score
     - Higher is better
   * - :doc:`OWA <forecasting/OWA>`
     - Overall Weighted Average
     - Lower is better

Quantile forecasts
^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`MPL <forecasting/MPL>`
     - Mean Pinball Loss
     - Lower is better
   * - :doc:`MQL <forecasting/MQL>`
     - Mean Quantile Loss
     - Lower is better
   * - :doc:`MWQL <forecasting/MWQL>`
     - Mean Weighted Quantile Loss
     - Lower is better
   * - :doc:`QCE <forecasting/QCE>`
     - Quantile Calibration Error
     - Lower is better
   * - :doc:`WIS <forecasting/WIS>`
     - Weighted Interval Score
     - Lower is better

Prediction intervals
^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`PICP <forecasting/PICP>`
     - Prediction Interval Coverage Probability
     - Target nominal coverage
   * - :doc:`MPIW <forecasting/MPIW>`
     - Mean Prediction Interval Width
     - Narrower at equal coverage
   * - :doc:`PINAW <forecasting/PINAW>`
     - Prediction Interval Normalized Average Width
     - Narrower at equal coverage
   * - :doc:`ACE <forecasting/ACE>`
     - Average Coverage Error
     - Target 0
   * - :doc:`IS <forecasting/IS>`
     - Interval Score
     - Lower is better
   * - :doc:`MSIS <forecasting/MSIS>`
     - Mean Scaled Interval Score
     - Lower is better

Distributions and joint forecasts
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`CRPS <forecasting/CRPS>`
     - Continuous Ranked Probability Score
     - Lower is better
   * - :doc:`CRPSS <forecasting/CRPSS>`
     - Continuous Ranked Probability Skill Score
     - Higher is better
   * - :doc:`GCRPS <forecasting/GCRPS>`
     - Gaussian Continuous Ranked Probability Score
     - Lower is better
   * - :doc:`NLL <forecasting/NLL>`
     - Gaussian Negative Log Likelihood
     - Lower is better
   * - :doc:`ES <forecasting/ES>`
     - Energy Score
     - Lower is better
   * - :doc:`VS <forecasting/VS>`
     - Variogram Score
     - Lower is better

.. toctree::
   :hidden:

   forecasting/MAE
   forecasting/RMSE
   forecasting/WAPE
   forecasting/SMAPE
   forecasting/MDA
   forecasting/MASE
   forecasting/MSSE
   forecasting/RMSSE
   forecasting/WRMSSE
   forecasting/RMAE
   forecasting/RRMSE
   forecasting/MSESS
   forecasting/OWA
   forecasting/MPL
   forecasting/MQL
   forecasting/MWQL
   forecasting/QCE
   forecasting/WIS
   forecasting/PICP
   forecasting/MPIW
   forecasting/PINAW
   forecasting/ACE
   forecasting/IS
   forecasting/MSIS
   forecasting/CRPS
   forecasting/CRPSS
   forecasting/GCRPS
   forecasting/NLL
   forecasting/ES
   forecasting/VS
