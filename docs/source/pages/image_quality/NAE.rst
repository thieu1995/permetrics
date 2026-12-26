NAE - Normalized absolute error
===============================

Absolute error relative to total absolute reference intensity.
Use ``normalized_absolute_error()`` or ``NAE()``.

.. math::

    \frac{\sum_i|x_i-y_i|}{\sum_i |x_i|}

Compare a reconstructed grayscale patch to the reference on a unit intensity scale.

.. code-block:: python

    from permetrics import ImageQualityMetric

    reference = [[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0]]
    reconstructed = [[0.2, 0.4, 0.5], [0.3, 0.6, 0.8], [0.5, 0.8, 0.9]]
    metric = ImageQualityMetric(reference, reconstructed, data_range=1)
    print(round(metric.NAE(), 5))  # 0.07407

See :doc:`../image_quality` for notation, input formats and edge cases.
