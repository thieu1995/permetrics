NSD - Normalized Surface Dice
=============================

Fraction of boundary sites within tolerance in the two directions combined.
Use ``normalized_surface_dice()`` or ``NSD()``.

.. math::

    \frac{\sum_{d\in D_{P\to T}\cup D_{T\to P}}\mathbf1(d\le \tau)}{|S_P|+|S_T|}

Distances use the centers of face-connected surface sites. The example uses unit
spacing on both axes.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.NSD(), 5))  # 1.0

See :doc:`../segmentation` for notation, input formats and edge cases.
