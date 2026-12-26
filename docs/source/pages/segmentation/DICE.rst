DICE - Dice Score
=================

Measure overlap relative to the sum of true and predicted foreground volumes.
Use ``dice_score()`` or ``DICE()``.

.. math::

    \frac{2TP}{2TP+FP+FN}

In this foreground mask there are two true positives, two false positives and one
false negative. For multiple classes see the averaging choices in the guide.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.DICE(), 5))  # 0.57143

See :doc:`../segmentation` for notation, input formats and edge cases.
