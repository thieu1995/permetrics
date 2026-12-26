SSNR - Segmental signal-to-noise ratio
======================================

Mean frame SNR clipped to the interval from -10 to 35 dB by default.
Use ``segmental_signal_to_noise_ratio()`` or ``SSNR()``.

.. math::

    \frac{1}{M}\sum_{m=1}^M\operatorname{clip}(SNR(x_m,y_m),L,U)

Four samples per frame and a hop of two produce three complete frames.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate, frame_length=4, hop_length=2)
    print(round(metric.SSNR(), 5))  # 14.6007

See :doc:`../signal` for notation, input formats and edge cases.
