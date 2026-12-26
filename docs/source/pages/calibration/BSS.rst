BSS - Brier skill score
=======================

Improvement in Brier score over constant empirical class frequencies.
Use ``brier_skill_score()`` or ``BSS()``.

.. math::

    1-BS/BS_{\mathrm{base}}

Compare probability errors before and after binning.

.. code-block:: python

    from permetrics import CalibrationMetric

    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    print(round(metric.BSS(), 5))  # 0.2

See :doc:`../calibration` for notation, input formats and edge cases.
