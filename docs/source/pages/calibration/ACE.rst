ACE - Adaptive calibration error
================================

Average classwise absolute gaps in equal-count bins, splitting tied scores in stable order.
Use ``adaptive_calibration_error()`` or ``ACE()``.

.. math::

    \frac{1}{K}\sum_k\frac{1}{B_k}\sum_b |c_{kb}-a_{kb}|

Compare probability errors before and after binning.

.. code-block:: python

    from permetrics import CalibrationMetric

    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    print(round(metric.ACE(), 5))  # 0.25

See :doc:`../calibration` for notation, input formats and edge cases.
