MAP - Mean average precision
============================

Average AP over IoU thresholds and annotated classes, with a default cap of 100 detections.
Use ``mean_average_precision()`` or ``MAP()``.

.. math::

    \frac{1}{|T|}\sum_{t\in T} AP(t)

Two predictions locate the same target. Only the highest-scoring one can match it.

.. code-block:: python

    from permetrics import ObjectDetectionMetric

    truth = {"boxes": [[0, 0, 4, 4], [6, 6, 8, 8]]}
    pred = {"boxes": [[0, 0, 4, 4], [0, 0, 4, 4], [6, 6, 8, 7]],
            "scores": [0.9, 0.8, 0.6]}
    metric = ObjectDetectionMetric(truth, pred)
    print(round(metric.MAP(), 5))  # 0.53795

See :doc:`../object_detection` for notation, input formats and edge cases.
