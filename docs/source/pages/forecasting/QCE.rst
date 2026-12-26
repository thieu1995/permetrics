QCE - Quantile Calibration Error
================================

Do observed frequencies match the advertised quantile levels?
Use ``quantile_calibration_error()`` or ``QCE()``.

.. math::

    \mathrm{QCE}=\frac{1}{Q}\sum_{j=1}^{Q}
    \left| A[\mathbf{1}\{y_h\leq f_{hj}\}]-q_j\right|

Observations on a quantile count towards coverage. The absolute gap is computed
separately for every level. The example has empirical frequencies 0, 0.5 and 0.5.
Check sharpness separately with :doc:`WIS`.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [[1, 3, 5], [2, 4, 5]], quantiles=[0.25, 0.5, 0.75])
    print(round(metric.QCE(), 4))  # 0.1667

See :doc:`../forecasting` for shapes, horizon averages and output options.
