RS - Recall Score
=================

Fraction of reference foreground pixels recovered by the prediction.
Use ``recall_score()`` or ``RS()``.

.. math::

    \frac{TP}{TP+FN}

In this foreground mask there are two true positives, two false positives and one
false negative. For multiple classes see the averaging choices in the guide.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.RS(), 5))  # 0.66667

See :doc:`../segmentation` for notation, input formats and edge cases.
