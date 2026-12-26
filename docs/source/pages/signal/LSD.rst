LSD - Log-spectral distance
===========================

Mean per-frame root mean squared distance between log spectra in dB.
Use ``log_spectral_distance()`` or ``LSD()``.

.. math::

    \frac1M\sum_m\sqrt{\frac1K\sum_k(D_{mk}(X)-D_{mk}(Y))^2}

Four samples per frame and a hop of two produce three complete frames.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate, frame_length=4, hop_length=2)
    print(round(metric.LSD(), 5))  # 2.96176

See :doc:`../signal` for notation, input formats and edge cases.
