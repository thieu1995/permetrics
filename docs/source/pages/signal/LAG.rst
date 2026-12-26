LAG - Time delay
================

Delay of the prediction relative to the reference in samples, or seconds given a sample rate.
Use ``time_delay()`` or ``LAG()``.

.. math::

    \frac{1}{f_s}\arg\max_{|\ell|\le D}|R(\ell)|

The estimated pulse arrives two samples later at a sample rate of 1 kHz.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [0, 1, 0, 0, 0, 0]
    estimate = [0, 0, 0, 0.8, 0.2, 0]
    metric = SignalMetric(reference, estimate, sample_rate=1000)
    print(round(metric.LAG(), 5))  # 0.002

See :doc:`../signal` for notation, input formats and edge cases.
