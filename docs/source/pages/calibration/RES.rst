RES - Resolution
================

Variation of bin event frequencies around the overall event frequency.
Use ``resolution()`` or ``RES()``.

.. math::

    \sum_b w_b(a_b-\bar a)^2

Compare probability errors before and after binning.

.. code-block:: python

    from permetrics import CalibrationMetric

    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    print(round(metric.RES(), 5))  # 0.0625

See :doc:`../calibration` for notation, input formats and edge cases.
