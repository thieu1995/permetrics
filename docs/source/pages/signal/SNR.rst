SNR - Signal-to-noise ratio
===========================

Ratio of reference energy to reconstruction error energy in dB.
Use ``signal_to_noise_ratio()`` or ``SNR()``.

.. math::

    10\log_{10}\frac{\|x\|_2^2}{\|e\|_2^2}

The reference and reconstruction contain eight aligned samples.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate)
    print(round(metric.SNR(), 5))  # 10.80268

See :doc:`../signal` for notation, input formats and edge cases.
