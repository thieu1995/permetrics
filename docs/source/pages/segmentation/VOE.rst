VOE - Volumetric Overlap Error
==============================

Fraction of the union outside the intersection.
Use ``volumetric_overlap_error()`` or ``VOE()``.

.. math::

    \frac{FP+FN}{TP+FP+FN}

In this foreground mask there are two true positives, two false positives and one
false negative. For multiple classes see the averaging choices in the guide.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.VOE(), 5))  # 0.6

See :doc:`../segmentation` for notation, input formats and edge cases.
