MSESS - Mean Squared Error Skill Score
======================================

What fraction of benchmark squared error has been removed?
Use ``mean_squared_error_skill_score()`` or ``MSESS()``.

.. math::

    \mathrm{MSESS}=1-\frac{A[(y_h-f_h)^2]}{A[(y_h-b_h)^2]}

A positive value means the model improves on b. A negative value means it performs
worse. The example removes three quarters of the benchmark MSE.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [3, 4], y_benchmark=[4, 2])
    print(round(metric.MSESS(), 4))  # 0.75

See :doc:`../forecasting` for shapes, horizon averages and output options.
