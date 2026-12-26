ASSD - Average Symmetric Surface Distance
=========================================

Mean of all distances after pooling both directions, weighted by boundary size.
Use ``average_symmetric_surface_distance()`` or ``ASSD()``.

.. math::

    \mathrm{mean}(D_{P\to T}\cup D_{T\to P})

Distances use the centers of face-connected surface sites. The example uses unit
spacing on both axes.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.ASSD(), 5))  # 0.42857

See :doc:`../segmentation` for notation, input formats and edge cases.
