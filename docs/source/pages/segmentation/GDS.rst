GDS - Generalized Dice Score
============================

Combine classes using inverse squared reference volumes by default.
Use ``generalized_dice_score()`` or ``GDS()``.

.. math::

    \frac{2\sum_c w_c TP_c}{\sum_c w_c(2TP_c+FP_c+FN_c)}

In this foreground mask there are two true positives, two false positives and one
false negative. For multiple classes see the averaging choices in the guide.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.GDS(), 5))  # 0.57143

See :doc:`../segmentation` for notation, input formats and edge cases.
