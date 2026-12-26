FWIOU - Frequency Weighted IoU
==============================

Weight IoU by true pixel frequency over all valid classes, including background.
Use ``frequency_weighted_iou()`` or ``FWIOU()``.

.. math::

    \sum_c (n_c/N)\,\mathrm{IoU}_c

Each pixel with a valid reference label counts once, including background.

.. code-block:: python

    from permetrics import SegmentationMetric

    metric = SegmentationMetric([[0, 1, 1], [0, 1, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 1], [0, 1, 0]])
    print(round(metric.FWIOU(), 5))  # 0.51429

See :doc:`../segmentation` for notation, input formats and edge cases.
