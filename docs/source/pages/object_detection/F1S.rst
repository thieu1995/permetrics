F1S - F1 score
==============

Balance missed objects and false detections.
Use ``f1_score()`` or ``F1S()``.

.. math::

    2TP/(2TP+FP+FN)

Two predictions locate the same target. Only the highest-scoring one can match it.

.. code-block:: python

    from permetrics import ObjectDetectionMetric

    truth = {"boxes": [[0, 0, 4, 4], [6, 6, 8, 8]]}
    pred = {"boxes": [[0, 0, 4, 4], [0, 0, 4, 4], [6, 6, 8, 7]],
            "scores": [0.9, 0.8, 0.6]}
    metric = ObjectDetectionMetric(truth, pred)
    print(round(metric.F1S(), 5))  # 0.8

See :doc:`../object_detection` for notation, input formats and edge cases.
