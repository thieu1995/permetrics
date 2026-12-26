SNRI - SNR improvement
======================

Change in SNR in dB relative to an aligned noisy baseline.
Use ``signal_to_noise_ratio_improvement()`` or ``SNRI()``.

.. math::

    SNR(x,y)-SNR(x,b)

The reconstruction halves the amplitude of the additive noise.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, -1, 0, 0]
    noisy = [1, -1, 2, -2]
    cleaned = [1, -1, 1, -1]
    metric = SignalMetric(reference, cleaned, baseline=noisy)
    print(round(metric.SNRI(), 5))  # 6.0206

See :doc:`../signal` for notation, input formats and edge cases.
