OWA - Overall Weighted Average
==============================

How does a panel of forecasts compare on both sMAPE and MASE?
Use ``overall_weighted_average()`` or ``OWA()``.

.. math::

    \mathrm{OWA}=\frac{1}{2}\left(
    \frac{\overline{\mathrm{sMAPE}}_f}{\overline{\mathrm{sMAPE}}_b}+
    \frac{\overline{\mathrm{MASE}}_f}{\overline{\mathrm{MASE}}_b}\right)

Each bar averages equally across series before the ratios are formed. For the M4
benchmark, supply the Naive2 forecasts as b :cite:`makridakis2020m4`. The method also
accepts a custom benchmark. The example combines ratios of 0.48 and 0.5.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], [3, 4], y_train=[0, 2, 4], y_benchmark=[4, 2])
    print(round(metric.OWA(), 4))  # 0.49

See :doc:`../forecasting` for shapes, horizon averages and output options.
