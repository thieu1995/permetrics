AR1 - Average recall at one detection
=====================================

Average recall with one candidate per image and class.
Use ``average_recall_at_1()`` or ``AR1()``.

.. math::

    \mathrm{AR}(\mathrm{maxDets}=1)

Two predictions locate the same target. Only the highest-scoring one can match it.

.. code-block:: python

    from permetrics import ObjectDetectionMetric

    truth = {"boxes": [[0, 0, 4, 4], [6, 6, 8, 8]]}
    pred = {"boxes": [[0, 0, 4, 4], [0, 0, 4, 4], [6, 6, 8, 7]],
            "scores": [0.9, 0.8, 0.6]}
    metric = ObjectDetectionMetric(truth, pred)
    print(round(metric.AR1(), 5))  # 0.5

See :doc:`../object_detection` for notation, input formats and edge cases.
