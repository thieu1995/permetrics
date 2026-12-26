HD - Hausdorff Distance
=======================

Maximum nearest-surface distance in either direction.
Use ``hausdorff_distance()`` or ``HD()``.

.. math::

    \max(\max D_{P\to T},\max D_{T\to P})

Distances use the centers of face-connected surface sites. The example uses unit
spacing on both axes.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.HD(), 5))  # 1.0

See :doc:`../segmentation` for notation, input formats and edge cases.
