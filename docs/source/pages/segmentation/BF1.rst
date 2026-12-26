BF1 - Boundary F1 Score
=======================

Harmonic mean of the two directional boundary hit fractions at a given tolerance.
Use ``boundary_f1_score()`` or ``BF1()``.

.. math::

    \frac{2P_\tau R_\tau}{P_\tau+R_\tau}

Distances use the centers of face-connected surface sites. The example uses unit
spacing on both axes.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.BF1(), 5))  # 1.0

See :doc:`../segmentation` for notation, input formats and edge cases.
