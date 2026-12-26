SISDR - Scale-invariant signal-to-distortion ratio
==================================================

Scale-invariant signal-to-distortion ratio in dB without mean removal.
Use ``scale_invariant_signal_to_distortion_ratio()`` or ``SISDR()``.

.. math::

    10\log_{10}\frac{\|\alpha x\|_2^2}{\|y-\alpha x\|_2^2}

The reference and reconstruction contain eight aligned samples.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate)
    print(round(metric.SISDR(), 5))  # 11.01886

See :doc:`../signal` for notation, input formats and edge cases.
