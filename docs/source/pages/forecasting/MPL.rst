MPL - Mean Pinball Loss
=======================

How costly is an error at one predictive quantile?
Use ``mean_pinball_loss()`` or ``MPL()``.

.. math::

    L_q(e)=\max(qe,(q-1)e),\qquad \mathrm{MPL}=A[L_q(y_h-f_h)]

Pass q as ``alpha``. The median loss is half of :doc:`MAE`. At q = 0.25,
overprediction costs three times as much per unit as underprediction.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [3, 4])
    print(round(metric.MPL(alpha=0.25), 4))  # 0.625

See :doc:`../forecasting` for shapes, horizon averages and output options.
