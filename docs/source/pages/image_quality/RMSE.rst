RMSE - Root mean squared error
==============================

Root mean squared pixel error in the original intensity units.
Use ``root_mean_squared_error()`` or ``RMSE()``.

.. math::

    \sqrt{MSE}

Compare a reconstructed grayscale patch to the reference on a unit intensity scale.

.. code-block:: python

    from permetrics import ImageQualityMetric

    reference = [[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0]]
    reconstructed = [[0.2, 0.4, 0.5], [0.3, 0.6, 0.8], [0.5, 0.8, 0.9]]
    metric = ImageQualityMetric(reference, reconstructed, data_range=1)
    print(round(metric.RMSE(), 5))  # 0.06667

See :doc:`../image_quality` for notation, input formats and edge cases.
