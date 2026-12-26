Object Detection Metrics
========================

Use ``ObjectDetectionMetric`` for ordinary axis-aligned bounding boxes
:cite:`padilla2021comparative`. For pixel masks, see :doc:`segmentation`.

Records and matching
--------------------

Pass a dictionary for one image or aligned lists of dictionaries. Each record has
``boxes`` of shape (objects, 4), optional integer or string ``labels`` (default class 0),
and, for predictions, finite ``scores``. Represent an empty image with ``{"boxes": []}``.
The continuous coordinate formats are ``xyxy`` (two corners), ``xywh`` (top left and
size) and ``cxcywh`` (center and size). Width and height must be positive.

``box_iou(a, b, box_format="xyxy")`` returns a pairwise overlap matrix. At each
threshold a detection claims the unused target with greatest qualifying overlap
in the same class and image. Equal confidence preserves input order. Matched pairs
form :math:`M`. Repeated detections are false positives. Crowd, ignored and difficult
annotations are rejected. There are no COCO area splits or mask evaluation.

Choosing an operating point
----------------------------

Point metrics use ``iou_threshold=0.5`` and an optional inclusive ``score_threshold``.
The default ``average="micro"`` pools TP, FP and FN including predicted-only classes.
Use ``"macro"`` to weight active classes equally or ``None`` for a dictionary.
Undefined point rates and empty aggregates return zero. MIOU covers matches only.

Curve metrics use all confidence levels in descending order, without the point
score threshold. AP, AP50 and AP75 use 101 recall levels with zero precision beyond
achieved recall. VOCAP uses the all-points precision envelope. MAP and AR use ten
IoU values from 0.50 to 0.95 by default. Override ``iou_thresholds`` for a custom
grid. Only classes with ground truth enter the macro average. Use ``average=None``
for class results. The default cap is 100 per image per class for all metrics.
Set ``max_detections=None`` on the evaluator to remove it. AR1 and AR10 fix this cap.

Worked example
--------------

Two predictions locate the same target. Only the highest-scoring one can match it.

.. code-block:: python

    from permetrics import ObjectDetectionMetric

    truth = {"boxes": [[0, 0, 4, 4], [6, 6, 8, 8]]}
    pred = {"boxes": [[0, 0, 4, 4], [0, 0, 4, 4], [6, 6, 8, 7]],
            "scores": [0.9, 0.8, 0.6]}
    metric = ObjectDetectionMetric(truth, pred)
    print(round(metric.AP50(), 5))  # 0.83498
    print(round(metric.AP75(), 5))  # 0.50495
    print(round(metric.MAP(), 5))  # 0.53795
    print(round(metric.AR1(), 5))  # 0.5

Metric reference
----------------

Use ``ObjectDetectionMetric.get_support("all", verbose=False)`` for ranges and names.

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`PS <object_detection/PS>`
     - Precision
     - Higher is better
   * - :doc:`RS <object_detection/RS>`
     - Recall
     - Higher is better
   * - :doc:`F1S <object_detection/F1S>`
     - F1 score
     - Higher is better
   * - :doc:`FBS <object_detection/FBS>`
     - F-beta score
     - Higher is better
   * - :doc:`MR <object_detection/MR>`
     - Miss rate
     - Lower is better
   * - :doc:`FPPI <object_detection/FPPI>`
     - False positives per image
     - Lower is better
   * - :doc:`MIOU <object_detection/MIOU>`
     - Mean matched IoU
     - Higher is better
   * - :doc:`AP <object_detection/AP>`
     - Average precision
     - Higher is better
   * - :doc:`AP50 <object_detection/AP50>`
     - AP at IoU 0.50
     - Higher is better
   * - :doc:`AP75 <object_detection/AP75>`
     - AP at IoU 0.75
     - Higher is better
   * - :doc:`VOCAP <object_detection/VOCAP>`
     - VOC all-points average precision
     - Higher is better
   * - :doc:`MAP <object_detection/MAP>`
     - Mean average precision
     - Higher is better
   * - :doc:`AR <object_detection/AR>`
     - Average recall
     - Higher is better
   * - :doc:`AR1 <object_detection/AR1>`
     - Average recall at one detection
     - Higher is better
   * - :doc:`AR10 <object_detection/AR10>`
     - Average recall at ten detections
     - Higher is better

.. toctree::
   :hidden:

   object_detection/PS
   object_detection/RS
   object_detection/F1S
   object_detection/FBS
   object_detection/MR
   object_detection/FPPI
   object_detection/MIOU
   object_detection/AP
   object_detection/AP50
   object_detection/AP75
   object_detection/VOCAP
   object_detection/MAP
   object_detection/AR
   object_detection/AR1
   object_detection/AR10
