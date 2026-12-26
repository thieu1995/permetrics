Signal Metrics
==============

Measure reconstruction noise and the improvement over the original noisy input.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, -1, 0, 0]
    estimate = [1, -1, 0.5, -0.5]
    metric = SignalMetric(reference, estimate, baseline=[1, -1, 1, -1])
    print(round(metric.SNR(), 3))  # 6.021
    print(round(metric.SNRI(), 3))  # 6.021

See :doc:`/pages/signal` for input options, formulas and examples.
