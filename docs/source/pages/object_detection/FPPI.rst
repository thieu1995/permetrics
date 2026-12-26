FPPI - False positives per image
================================

Average number of unmatched detections per image.
Use ``false_positives_per_image()`` or ``FPPI()``.

.. math::

    FP/N_{\mathrm{images}}

Two predictions locate the same target. Only the highest-scoring one can match it.

.. code-block:: python

    from permetrics import ObjectDetectionMetric

    truth = {"boxes": [[0, 0, 4, 4], [6, 6, 8, 8]]}
    pred = {"boxes": [[0, 0, 4, 4], [0, 0, 4, 4], [6, 6, 8, 7]],
            "scores": [0.9, 0.8, 0.6]}
    metric = ObjectDetectionMetric(truth, pred)
    print(round(metric.FPPI(), 5))  # 1.0

See :doc:`../object_detection` for notation, input formats and edge cases.
