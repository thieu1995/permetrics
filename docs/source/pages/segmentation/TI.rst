TI - Tversky Index
==================

Use alpha to penalize false positives and beta to penalize false negatives.
Use ``tversky_index()`` or ``TI()``.

.. math::

    \frac{TP}{TP+\alpha FP+\beta FN}

In this foreground mask there are two true positives, two false positives and one
false negative. For multiple classes see the averaging choices in the guide.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.TI(), 5))  # 0.57143

See :doc:`../segmentation` for notation, input formats and edge cases.
