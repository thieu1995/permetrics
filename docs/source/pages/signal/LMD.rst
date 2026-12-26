LMD - Log magnitude distance
============================

Mean absolute difference between natural log magnitudes.
Use ``log_magnitude_distance()`` or ``LMD()``.

.. math::

    \frac{1}{MK}\sum_{m,k}|\ln \max(X_{mk},\epsilon)-\ln \max(Y_{mk},\epsilon)|

Four samples per frame and a hop of two produce three complete frames.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate, frame_length=4, hop_length=2)
    print(round(metric.LMD(), 5))  # 0.31193

See :doc:`../signal` for notation, input formats and edge cases.
