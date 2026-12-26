Object Detection Metrics
========================

Compare continuous boxes with a single prediction covering half the target.

.. code-block:: python

    from permetrics import ObjectDetectionMetric

    metric = ObjectDetectionMetric({"boxes": [[0, 0, 2, 2]]}, {"boxes": [[0, 0, 2, 1]], "scores": [0.8]})
    print(metric.AP50())  # 1.0
    print(metric.AP75())  # 0.0

See :doc:`/pages/object_detection` for input options, formulas and examples.
