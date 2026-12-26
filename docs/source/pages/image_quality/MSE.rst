MSE - Mean squared error
========================

Mean squared pixel error across all channels.
Use ``mean_squared_error()`` or ``MSE()``.

.. math::

    \frac1N\sum_i (x_i-y_i)^2

Compare a reconstructed grayscale patch to the reference on a unit intensity scale.

.. code-block:: python

    from permetrics import ImageQualityMetric

    reference = [[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0]]
    reconstructed = [[0.2, 0.4, 0.5], [0.3, 0.6, 0.8], [0.5, 0.8, 0.9]]
    metric = ImageQualityMetric(reference, reconstructed, data_range=1)
    print(round(metric.MSE(), 5))  # 0.00444

See :doc:`../image_quality` for notation, input formats and edge cases.
