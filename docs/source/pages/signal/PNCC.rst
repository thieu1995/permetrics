PNCC - Peak normalized cross-correlation
========================================

Largest absolute normalized cross-correlation within the lag limit.
Use ``peak_normalized_cross_correlation()`` or ``PNCC()``.

.. math::

    \max_{|\ell|\le D}|R(\ell)|

The estimated pulse arrives two samples later at a sample rate of 1 kHz.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [0, 1, 0, 0, 0, 0]
    estimate = [0, 0, 0, 0.8, 0.2, 0]
    metric = SignalMetric(reference, estimate, sample_rate=1000)
    print(round(metric.PNCC(), 5))  # 0.97014

See :doc:`../signal` for notation, input formats and edge cases.
