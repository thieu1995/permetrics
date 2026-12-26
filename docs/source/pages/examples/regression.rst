Regression Metrics
==================

Single and multiple metrics
---------------------------

A thermometer recorded six temperatures. The model missed three readings
by 0.5, 0.5 and 1 degree. The mean absolute error divides their sum by all
six readings. The root mean squared error places more weight on the
largest miss and uses the same units as the thermometer.

.. code-block:: python

    from permetrics import RegressionMetric

    actual = [3, -0.5, 2, 7, 5, 6]
    forecast = [2.5, 0, 2, 8, 5, 6]

    # Pass arrays to the method for a single calculation.
    print(RegressionMetric().RMSE(actual, forecast))  # 0.5

    # Reuse an evaluator and retrieve a dictionary of results.
    station = RegressionMetric(actual, forecast)
    print(station.get_metrics_by_list_names(["MAE", "RMSE", "MSE"]))
    print(station.mean_absolute_error())  # 2 / 6 degrees

Multiple outputs
----------------

Rows now represent days and columns represent two stations. The first
station has an absolute error of one degree each day. The second has
three. If the first station covers three times as many households, a
weighted average gives it three quarters of the total influence.

.. code-block:: python

    from permetrics import RegressionMetric

    stations = RegressionMetric([[10, 20], [12, 21]], [[11, 17], [11, 24]])
    print(stations.MAE(multi_output="raw_values"))  # [1. 3.]
    print(stations.get_metrics_by_dict({
        "MAE": {"multi_output": [0.75, 0.25]},  # 1.5 degrees
        "RMSE": {"multi_output": "mean"},      # 2.0 degrees
    }))

See :doc:`/pages/regression` for the full list and normalization options.
