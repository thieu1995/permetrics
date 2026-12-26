PS - Precision Score
====================

Fraction of predicted foreground pixels that lie in the reference mask.
Use ``precision_score()`` or ``PS()``.

.. math::

    \frac{TP}{TP+FP}

In this foreground mask there are two true positives, two false positives and one
false negative. For multiple classes see the averaging choices in the guide.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.PS(), 5))  # 0.5

See :doc:`../segmentation` for notation, input formats and edge cases.
