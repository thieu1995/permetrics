MDA - Mean Directional Accuracy
===============================

Does the forecast predict the correct direction of change?
Use ``mean_directional_accuracy()`` or ``MDA()``.

.. math::

    \mathrm{MDA}=A[\mathbf{1}\{\mathrm{sign}(y_h-y_{h-1})=\mathrm{sign}(f_h-y_{h-1})\}]

Both changes use the previous actual observation. A tie matches only another tie. If
history is available, the final training observation anchors the first step.
Otherwise that step and its weight are skipped. The example correctly predicts a fall
followed by a rise.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [3, 4], y_train=[0, 2, 4])
    print(round(metric.MDA(), 4))  # 1.0

See :doc:`../forecasting` for shapes, horizon averages and output options.
