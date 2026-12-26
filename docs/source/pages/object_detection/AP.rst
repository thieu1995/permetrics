AP - Average precision
======================

Interpolated precision at 101 recall levels for one IoU threshold.
Use ``average_precision()`` or ``AP()``.

.. math::

    AP(t)=\frac{1}{101}\sum_{r=0,0.01,\dots,1} \max_{R_j\ge r}P_j

Two predictions locate the same target. Only the highest-scoring one can match it.

.. code-block:: python

    from permetrics import ObjectDetectionMetric

    truth = {"boxes": [[0, 0, 4, 4], [6, 6, 8, 8]]}
    pred = {"boxes": [[0, 0, 4, 4], [0, 0, 4, 4], [6, 6, 8, 7]],
            "scores": [0.9, 0.8, 0.6]}
    metric = ObjectDetectionMetric(truth, pred)
    print(round(metric.AP(), 5))  # 0.83498

See :doc:`../object_detection` for notation, input formats and edge cases.
