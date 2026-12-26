SISNR - Scale-invariant signal-to-noise ratio
=============================================

Scale-invariant signal-to-noise ratio in dB after centering both waveforms.
Use ``scale_invariant_signal_to_noise_ratio()`` or ``SISNR()``.

.. math::

    SI\text{-}SDR(x-\bar x,y-\bar y)

The reference and reconstruction contain eight aligned samples.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate)
    print(round(metric.SISNR(), 5))  # 13.56084

See :doc:`../signal` for notation, input formats and edge cases.
