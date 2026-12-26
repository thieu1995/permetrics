NRMSE - Normalized root mean squared error
==========================================

Root mean squared error normalized by reference RMS intensity.
Use ``normalized_root_mean_squared_error()`` or ``NRMSE()``.

.. math::

    \frac{\|x-y\|_2}{\|x\|_2}

Compare a reconstructed grayscale patch to the reference on a unit intensity scale.

.. code-block:: python

    from permetrics import ImageQualityMetric

    reference = [[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0]]
    reconstructed = [[0.2, 0.4, 0.5], [0.3, 0.6, 0.8], [0.5, 0.8, 0.9]]
    metric = ImageQualityMetric(reference, reconstructed, data_range=1)
    print(round(metric.NRMSE(), 5))  # 0.1037

See :doc:`../image_quality` for notation, input formats and edge cases.
