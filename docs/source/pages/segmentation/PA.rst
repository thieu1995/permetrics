PA - Pixel Accuracy
===================

Fraction of correctly labeled valid pixels across all classes, including background.
Use ``pixel_accuracy()`` or ``PA()``.

.. math::

    \frac{\sum_i \mathbf1(y_i=\hat y_i)}{N}

Each pixel with a valid reference label counts once, including background.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.PA(), 5))  # 0.66667

See :doc:`../segmentation` for notation, input formats and edge cases.
