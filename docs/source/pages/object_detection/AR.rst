AR - Average recall
===================

Average final recall over IoU thresholds and annotated classes at a chosen detection cap.
Use ``average_recall()`` or ``AR()``.

.. math::

    \frac{1}{|T|}\sum_{t\in T} R_{\mathrm{last}}(t)

Two predictions locate the same target. Only the highest-scoring one can match it.

.. code-block:: python

    from permetrics import ObjectDetectionMetric

    truth = {"boxes": [[0, 0, 4, 4], [6, 6, 8, 8]]}
    pred = {"boxes": [[0, 0, 4, 4], [0, 0, 4, 4], [6, 6, 8, 7]],
            "scores": [0.9, 0.8, 0.6]}
    metric = ObjectDetectionMetric(truth, pred)
    print(round(metric.AR(), 5))  # 0.55

See :doc:`../object_detection` for notation, input formats and edge cases.
