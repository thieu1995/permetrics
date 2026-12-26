RMSE - Root mean squared error
==============================

Root mean squared waveform error.
Use ``root_mean_squared_error()`` or ``RMSE()``.

.. math::

    \|e\|_2/\sqrt{N}

The reference and reconstruction contain eight aligned samples.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate)
    print(round(metric.RMSE(), 5))  # 0.40774

See :doc:`../signal` for notation, input formats and edge cases.
