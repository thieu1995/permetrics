NCC - Normalized cross-correlation
==================================

Energy-normalized zero-lag cross-correlation without centering.
Use ``normalized_cross_correlation()`` or ``NCC()``.

.. math::

    R(0)=\frac{\langle y,x\rangle}{\|y\|_2\|x\|_2}

The estimated pulse arrives two samples later at a sample rate of 1 kHz.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [0, 1, 0, 0, 0, 0]
    estimate = [0, 0, 0, 0.8, 0.2, 0]
    metric = SignalMetric(reference, estimate, sample_rate=1000)
    print(round(metric.NCC(), 5))  # 0.0

See :doc:`../signal` for notation, input formats and edge cases.
