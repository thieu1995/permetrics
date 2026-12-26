ERGAS - Relative global synthesis error
=======================================

Relative global synthesis error using the low-to-high pixel size ratio r.
Use ``relative_global_dimensionless_error()`` or ``ERGAS()``.

.. math::

    \frac{100}{r}\sqrt{\frac1C\sum_c \frac{MSE_c}{\mu_{x,c}^2}}

Compare a reconstructed grayscale patch to the reference on a unit intensity scale.

.. code-block:: python

    from permetrics import ImageQualityMetric

    reference = [[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0]]
    reconstructed = [[0.2, 0.4, 0.5], [0.3, 0.6, 0.8], [0.5, 0.8, 0.9]]
    metric = ImageQualityMetric(reference, reconstructed, data_range=1)
    print(round(metric.ERGAS(), 5))  # 2.77778

See :doc:`../image_quality` for notation, input formats and edge cases.
