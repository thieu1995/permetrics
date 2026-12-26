VS - Volumetric Similarity
==========================

Compare mask volumes without considering their locations.
Use ``volumetric_similarity()`` or ``VS()``.

.. math::

    1-\frac{|FP-FN|}{2TP+FP+FN}

In this foreground mask there are two true positives, two false positives and one
false negative. For multiple classes see the averaging choices in the guide.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.VS(), 5))  # 0.85714

See :doc:`../segmentation` for notation, input formats and edge cases.
