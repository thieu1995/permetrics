BBS - Binned Brier score
========================

Brier score after replacing individual confidences by their bin means.
Use ``binned_brier_score()`` or ``BBS()``.

.. math::

    REL-RES+UNC

Compare probability errors before and after binning.

.. code-block:: python

    from permetrics import CalibrationMetric

    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    print(round(metric.BBS(), 5))  # 0.19

See :doc:`../calibration` for notation, input formats and edge cases.
