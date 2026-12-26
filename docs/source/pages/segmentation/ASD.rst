ASD - Average Surface Distance
==============================

Mean directed distance from predicted boundary pixels to the reference boundary.
Use ``average_surface_distance()`` or ``ASD()``.

.. math::

    \mathrm{mean}(D_{P\to T})

Distances use the centers of face-connected surface sites. The example uses unit
spacing on both axes.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.ASD(), 5))  # 0.5

See :doc:`../segmentation` for notation, input formats and edge cases.
