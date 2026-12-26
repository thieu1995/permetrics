FBS - F-beta score
==================

Emphasize missed objects with beta above one.
Use ``fbeta_score()`` or ``FBS()``.

.. math::

    (1+\beta^2)TP/((1+\beta^2)TP+FP+\beta^2FN)

Two predictions locate the same target. Only the highest-scoring one can match it.

.. code-block:: python

    from permetrics import ObjectDetectionMetric

    truth = {"boxes": [[0, 0, 4, 4], [6, 6, 8, 8]]}
    pred = {"boxes": [[0, 0, 4, 4], [0, 0, 4, 4], [6, 6, 8, 7]],
            "scores": [0.9, 0.8, 0.6]}
    metric = ObjectDetectionMetric(truth, pred)
    print(round(metric.FBS(), 5))  # 0.8

See :doc:`../object_detection` for notation, input formats and edge cases.
