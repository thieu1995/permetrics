SDSDR - Scale-dependent signal-to-distortion ratio
==================================================

Scale-dependent signal-to-distortion ratio in dB using the unscaled error.
Use ``scale_dependent_signal_to_distortion_ratio()`` or ``SDSDR()``.

.. math::

    10\log_{10}\frac{\|\alpha x\|_2^2}{\|y-x\|_2^2}

The reference and reconstruction contain eight aligned samples.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate)
    print(round(metric.SDSDR(), 5))  # 9.19732

See :doc:`../signal` for notation, input formats and edge cases.
