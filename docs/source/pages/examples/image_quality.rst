Image Quality Metrics
=====================

Measure the effect of changing one pixel in a unit-scale image.

.. code-block:: python

    from permetrics import ImageQualityMetric

    metric = ImageQualityMetric([[0, 0], [1, 1]], [[0, 1], [1, 1]], data_range=1)
    print(metric.RMSE())  # 0.5
    print(round(metric.PSNR(), 3))  # 6.021

See :doc:`/pages/image_quality` for input options, formulas and examples.
