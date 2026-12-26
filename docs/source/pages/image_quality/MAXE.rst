MAXE - Maximum absolute error
=============================

Worst absolute error at any pixel and channel.
Use ``maximum_absolute_error()`` or ``MAXE()``.

.. math::

    \max_i |x_i-y_i|

Compare a reconstructed grayscale patch to the reference on a unit intensity scale.

.. code-block:: python

    from permetrics import ImageQualityMetric

    reference = [[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0]]
    reconstructed = [[0.2, 0.4, 0.5], [0.3, 0.6, 0.8], [0.5, 0.8, 0.9]]
    metric = ImageQualityMetric(reference, reconstructed, data_range=1)
    print(round(metric.MAXE(), 5))  # 0.1

See :doc:`../image_quality` for notation, input formats and edge cases.
