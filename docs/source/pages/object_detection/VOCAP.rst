VOCAP - VOC all-points average precision
========================================

Integrate the precision envelope at every recall change, using the all-points VOC convention.
Use ``voc_average_precision()`` or ``VOCAP()``.

.. math::

    \sum_j (R_j-R_{j-1})\max_{i\ge j}P_i

Two predictions locate the same target. Only the highest-scoring one can match it.

.. code-block:: python

    from permetrics import ObjectDetectionMetric

    truth = {"boxes": [[0, 0, 4, 4], [6, 6, 8, 8]]}
    pred = {"boxes": [[0, 0, 4, 4], [0, 0, 4, 4], [6, 6, 8, 7]],
            "scores": [0.9, 0.8, 0.6]}
    metric = ObjectDetectionMetric(truth, pred)
    print(round(metric.VOCAP(), 5))  # 0.83333

See :doc:`../object_detection` for notation, input formats and edge cases.
