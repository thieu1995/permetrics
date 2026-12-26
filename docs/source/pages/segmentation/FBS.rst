FBS - F-beta Score
==================

Weight recall more heavily when beta exceeds one.
Use ``fbeta_score()`` or ``FBS()``.

.. math::

    \frac{(1+\beta^2)TP}{(1+\beta^2)TP+FP+\beta^2 FN}

In this foreground mask there are two true positives, two false positives and one
false negative. For multiple classes see the averaging choices in the guide.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.FBS(), 5))  # 0.57143

See :doc:`../segmentation` for notation, input formats and edge cases.
