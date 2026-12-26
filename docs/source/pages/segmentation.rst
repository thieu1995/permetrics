Segmentation Metrics
====================

Evaluate one semantic segmentation map or volume. Every dimension is
spatial. Evaluate separate images independently to avoid introducing
artificial neighbors across image boundaries.

Masks and classes
-----------------

Pass aligned integer label maps of at least two dimensions. For a binary
probability map set ``threshold`` in [0, 1]. Values equal to the threshold
are foreground. For multiclass probabilities, convert the class axis to
a label map before evaluation.

By default, the evaluated classes are the union of observed labels
excluding background 0. If only background occurs, use foreground label
1. Specify ``include_background=True`` to include 0 or use ``labels`` to
select exact class IDs, including absent classes. Sites with reference
label ``ignore_index`` are excluded. Pixel accuracy and frequency-weighted
IoU always include all valid classes.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric(
        [[0, 1, 1, 2], [0, 2, 2, 255]], [[0, 1, 2, 2], [0, 0, 2, 0]], ignore_index=255,
    )
    print(metric.IOU(average=None))  # {1: 0.5, 2: 0.5}
    print(metric.IOU())  # 0.5
    print(round(metric.PA(), 4))  # 0.7143

Overlap and averaging
---------------------

For each class treat its pixels as positive and all other valid pixels as
negative. TP, FP, FN and TN count these one-versus-rest decisions. Let
:math:`n_c` be the reference size of class c and N the valid pixel count.

* Use ``average=None`` for a dictionary keyed by class ID. The default
  ``"macro"`` gives every evaluated class equal weight.
* ``"weighted"`` uses reference sizes and falls back to equal weights
  when all selected classes are absent.
* ``"micro"`` pools counts before evaluating an overlap ratio. Boundary
  measures keep distances within each class and do not support pooling.

Undefined overlap ratios use ``zero_division`` (0 or 1, default 0).
Generalized Dice weights are inverse squared reference volumes by default.
Other ``weight_type`` choices are ``"simple"`` for inverse volume and
``"uniform"`` for unit weight. Absent classes receive the largest finite
weight, or one when all selected reference volumes are zero.

Distances and tolerances
------------------------

A volume match alone can conceal a shifted object :cite:`taha2015metrics`.
Surface scores use centers of boundary pixels or voxels with face
connectivity. Image edges border the exterior. Ignored neighbors do not
create a surface. If a nonempty mask has no observable edge, its valid
foreground sites stand in for the surface.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[1, 0], [0, 0]], [[0, 0], [1, 0]], spacing=(3, 1))
    print(metric.VS())  # 1.0
    print(metric.HD())  # 3.0
    print(metric.NSD(tolerance=1))  # 0.0
    print(metric.NSD(tolerance=3))  # 1.0

Set ``spacing`` to a positive scalar or one step per axis in array order.
Nearest-surface distances and the inclusive tolerance (default 1) use
these physical units. :math:`S_P` and :math:`S_T` denote the predicted
and true surfaces. :math:`D_{P\to T}` lists the nearest reference distance
for each predicted surface site. Pooling both directions concatenates the
two lists, preserving repeated distances. NSD counts sites equally.

Two empty surfaces have distance zero and boundary similarity one.
If just one is empty, the distance is infinite and similarity zero.

Metric reference
----------------

Use ``SegmentationMetric.get_support("all", verbose=False)`` for the
metric names and their ranges. Each link gives a formula and a runnable example.

Global pixel scores
^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`PA <segmentation/PA>`
     - Pixel Accuracy
     - Higher is better
   * - :doc:`FWIOU <segmentation/FWIOU>`
     - Frequency Weighted IoU
     - Higher is better

Class overlap and volumes
^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`DICE <segmentation/DICE>`
     - Dice Score
     - Higher is better
   * - :doc:`IOU <segmentation/IOU>`
     - Intersection Over Union
     - Higher is better
   * - :doc:`VOE <segmentation/VOE>`
     - Volumetric Overlap Error
     - Lower is better
   * - :doc:`PS <segmentation/PS>`
     - Precision Score
     - Higher is better
   * - :doc:`RS <segmentation/RS>`
     - Recall Score
     - Higher is better
   * - :doc:`SS <segmentation/SS>`
     - Specificity Score
     - Higher is better
   * - :doc:`FBS <segmentation/FBS>`
     - F-beta Score
     - Higher is better
   * - :doc:`TI <segmentation/TI>`
     - Tversky Index
     - Higher is better
   * - :doc:`VS <segmentation/VS>`
     - Volumetric Similarity
     - Higher is better
   * - :doc:`RVD <segmentation/RVD>`
     - Relative Volume Difference
     - Target zero
   * - :doc:`GDS <segmentation/GDS>`
     - Generalized Dice Score
     - Higher is better

Surface distances and similarities
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`HD <segmentation/HD>`
     - Hausdorff Distance
     - Lower is better
   * - :doc:`HD95 <segmentation/HD95>`
     - 95th Percentile Hausdorff Distance
     - Lower is better
   * - :doc:`ASD <segmentation/ASD>`
     - Average Surface Distance
     - Lower is better
   * - :doc:`ASSD <segmentation/ASSD>`
     - Average Symmetric Surface Distance
     - Lower is better
   * - :doc:`NSD <segmentation/NSD>`
     - Normalized Surface Dice
     - Higher is better
   * - :doc:`BF1 <segmentation/BF1>`
     - Boundary F1 Score
     - Higher is better

.. toctree::
   :hidden:

   segmentation/PA
   segmentation/FWIOU
   segmentation/DICE
   segmentation/IOU
   segmentation/VOE
   segmentation/PS
   segmentation/RS
   segmentation/SS
   segmentation/FBS
   segmentation/TI
   segmentation/VS
   segmentation/RVD
   segmentation/GDS
   segmentation/HD
   segmentation/HD95
   segmentation/ASD
   segmentation/ASSD
   segmentation/NSD
   segmentation/BF1
