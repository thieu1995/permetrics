UQI - Universal quality index
=============================

Global universal image quality index averaged over channels.
Use ``universal_quality_index()`` or ``UQI()``.

.. math::

    \frac1C\sum_c \frac{2\mu_x\mu_y}{\mu_x^2+\mu_y^2}\frac{2\sigma_{xy}}{\sigma_x^2+\sigma_y^2}

Compare a reconstructed grayscale patch to the reference on a unit intensity scale.

.. code-block:: python

    from permetrics import ImageQualityMetric

    reference = [[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0]]
    reconstructed = [[0.2, 0.4, 0.5], [0.3, 0.6, 0.8], [0.5, 0.8, 0.9]]
    metric = ImageQualityMetric(reference, reconstructed, data_range=1)
    print(round(metric.UQI(), 5))  # 0.97353

See :doc:`../image_quality` for notation, input formats and edge cases.
