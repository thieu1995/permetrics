BS - Brier score
================

Mean squared probability error, summed over classes for a probability matrix.
Use ``brier_score()`` or ``BS()``.

.. math::

    \frac1n\sum_i \|p_i-y_i\|_2^2

Compare probability errors before and after binning.

.. code-block:: python

    from permetrics import CalibrationMetric

    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    print(round(metric.BS(), 5))  # 0.15

See :doc:`../calibration` for notation, input formats and edge cases.
