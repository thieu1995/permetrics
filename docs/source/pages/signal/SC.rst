SC - Spectral convergence
=========================

Relative Frobenius error of short-time Fourier magnitudes.
Use ``spectral_convergence()`` or ``SC()``.

.. math::

    \frac{\|Y-X\|_F}{\|X\|_F}

Four samples per frame and a hop of two produce three complete frames.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate, frame_length=4, hop_length=2)
    print(round(metric.SC(), 5))  # 0.22378

See :doc:`../signal` for notation, input formats and edge cases.
