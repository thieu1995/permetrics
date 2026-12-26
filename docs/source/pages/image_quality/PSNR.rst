PSNR - Peak signal-to-noise ratio
=================================

Peak signal-to-noise ratio in decibels for the specified intensity range.
Use ``peak_signal_to_noise_ratio()`` or ``PSNR()``.

.. math::

    10\log_{10}\frac{L^2}{MSE}

Compare a reconstructed grayscale patch to the reference on a unit intensity scale.

.. code-block:: python

    from permetrics import ImageQualityMetric

    reference = [[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0]]
    reconstructed = [[0.2, 0.4, 0.5], [0.3, 0.6, 0.8], [0.5, 0.8, 0.9]]
    metric = ImageQualityMetric(reference, reconstructed, data_range=1)
    print(round(metric.PSNR(), 5))  # 23.52183

See :doc:`../image_quality` for notation, input formats and edge cases.
