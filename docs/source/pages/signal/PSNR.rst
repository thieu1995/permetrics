PSNR - Peak signal-to-noise ratio
=================================

Peak signal-to-noise ratio in dB using a supplied peak or the reference absolute peak.
Use ``peak_signal_to_noise_ratio()`` or ``PSNR()``.

.. math::

    10\log_{10}\frac{A^2}{MSE}

The reference and reconstruction contain eight aligned samples.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate)
    print(round(metric.PSNR(), 5))  # 13.81298

See :doc:`../signal` for notation, input formats and edge cases.
