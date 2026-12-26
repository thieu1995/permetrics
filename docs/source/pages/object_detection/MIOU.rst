MIOU - Mean matched IoU
=======================

Mean overlap among matched pairs only, zero when there is no match.
Use ``mean_matched_iou()`` or ``MIOU()``.

.. math::

    \frac{1}{TP}\sum_{(p,t)\in M}\frac{|p\cap t|}{|p\cup t|}

Two predictions locate the same target. Only the highest-scoring one can match it.

.. code-block:: python

    from permetrics import ObjectDetectionMetric

    truth = {"boxes": [[0, 0, 4, 4], [6, 6, 8, 8]]}
    pred = {"boxes": [[0, 0, 4, 4], [0, 0, 4, 4], [6, 6, 8, 7]],
            "scores": [0.9, 0.8, 0.6]}
    metric = ObjectDetectionMetric(truth, pred)
    print(round(metric.MIOU(), 5))  # 0.75

See :doc:`../object_detection` for notation, input formats and edge cases.
