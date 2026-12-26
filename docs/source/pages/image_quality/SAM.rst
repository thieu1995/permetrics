SAM - Spectral angle mapper
===========================

Mean angle in radians between corresponding pixel spectra.
Use ``spectral_angle_mapper()`` or ``SAM()``.

.. math::

    \frac{1}{HW}\sum_p\arccos\frac{x_p^\top y_p}{\|x_p\|_2\|y_p\|_2}

Compare a reconstructed grayscale patch to the reference on a unit intensity scale.

.. code-block:: python

    from permetrics import ImageQualityMetric

    reference = [[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0]]
    reconstructed = [[0.2, 0.4, 0.5], [0.3, 0.6, 0.8], [0.5, 0.8, 0.9]]
    metric = ImageQualityMetric(reference, reconstructed, data_range=1)
    print(round(metric.SAM(), 5))  # 0.0

See :doc:`../image_quality` for notation, input formats and edge cases.
