MSC - Magnitude-squared coherence
=================================

Mean magnitude-squared coherence across frequency bins powered by both signals.
Use ``magnitude_squared_coherence()`` or ``MSC()``.

.. math::

    \frac1{|B|}\sum_{k\in B}\frac{|\sum_m F_{mk}^*G_{mk}|^2}{\sum_m|F_{mk}|^2\sum_m|G_{mk}|^2}

Four samples per frame and a hop of two produce three complete frames.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate, frame_length=4, hop_length=2)
    print(round(metric.MSC(), 5))  # 0.9533

See :doc:`../signal` for notation, input formats and edge cases.
