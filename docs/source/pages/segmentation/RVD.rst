RVD - Relative Volume Difference
================================

Signed relative volume error, positive for oversegmentation.
Use ``relative_volume_difference()`` or ``RVD()``.

.. math::

    \frac{FP-FN}{TP+FN}

In this foreground mask there are two true positives, two false positives and one
false negative. For multiple classes see the averaging choices in the guide.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.RVD(), 5))  # 0.33333

See :doc:`../segmentation` for notation, input formats and edge cases.
