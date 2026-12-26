Segmentation Metrics
====================

Evaluate integer label maps. Overlap scores focus on foreground by default. A probability map needs an explicit threshold.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1], [1, 0]], [[0.1, 0.8], [0.4, 0.2]], threshold=0.5)
    print(metric.IOU())  # 0.5
    print(metric.DICE(threshold=0.4))  # 1.0

See :doc:`/pages/segmentation` for input options, formulas and examples.
