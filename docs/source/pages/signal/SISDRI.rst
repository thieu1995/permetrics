SISDRI - SI-SDR improvement
===========================

Change in SI-SDR in dB relative to an aligned noisy baseline.
Use ``scale_invariant_signal_to_distortion_ratio_improvement()`` or ``SISDRI()``.

.. math::

    SI\text{-}SDR(x,y)-SI\text{-}SDR(x,b)

The reconstruction halves the amplitude of the additive noise.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, -1, 0, 0]
    noisy = [1, -1, 2, -2]
    cleaned = [1, -1, 1, -1]
    metric = SignalMetric(reference, cleaned, baseline=noisy)
    print(round(metric.SISDRI(), 5))  # 6.0206

See :doc:`../signal` for notation, input formats and edge cases.
