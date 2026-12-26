Forecasting Metrics
===================

Keep the history separate from the forecast horizon. A seasonal naive
forecast repeats the most recent cycle. In this example the new forecast
halves its mean absolute error.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric(
        y_train=[4, 10, 6, 12, 8, 14], m=2,
        y_true=[10, 16], y_pred=[9, 15], y_benchmark=[8, 14],
    )
    print(metric.mean_absolute_scaled_error())  # 0.5
    print(metric.get_metrics_by_list_names(["RMAE", "MSESS"]))  # {'RMAE': 0.5, 'MSESS': 0.75}

For a central 80% interval, pass the lower and upper bounds and set
``alpha=0.2``. The second observation exceeds its upper bound by one unit.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([2, 6], lower=[1, 2], upper=[5, 5])
    print(metric.PICP())  # 0.5
    print(metric.IS(alpha=0.2))  # 8.5

See :doc:`/pages/forecasting` for several series, quantiles and forecast distributions.
