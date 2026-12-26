NCC - Normalized cross correlation
==================================

Zero-mean normalized cross-correlation over the flattened images.
Use ``normalized_cross_correlation()`` or ``NCC()``.

.. math::

    \frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\|x-\bar x\|_2\|y-\bar y\|_2}

Compare a reconstructed grayscale patch to the reference on a unit intensity scale.

.. code-block:: python

    from permetrics import ImageQualityMetric

    reference = [[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0]]
    reconstructed = [[0.2, 0.4, 0.5], [0.3, 0.6, 0.8], [0.5, 0.8, 0.9]]
    metric = ImageQualityMetric(reference, reconstructed, data_range=1)
    print(round(metric.NCC(), 5))  # 0.97659

See :doc:`../image_quality` for notation, input formats and edge cases.
