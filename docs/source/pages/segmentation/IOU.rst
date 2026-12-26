IOU - Intersection Over Union
=============================

Divide intersection size by union size, also known as the Jaccard index.
Use ``intersection_over_union()`` or ``IOU()``.

.. math::

    \frac{TP}{TP+FP+FN}

In this foreground mask there are two true positives, two false positives and one
false negative. For multiple classes see the averaging choices in the guide.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.IOU(), 5))  # 0.4

See :doc:`../segmentation` for notation, input formats and edge cases.
