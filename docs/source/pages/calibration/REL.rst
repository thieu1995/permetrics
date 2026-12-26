REL - Reliability
=================

Reliability term of the binned Brier decomposition.
Use ``reliability()`` or ``REL()``.

.. math::

    \sum_b w_b(c_b-a_b)^2

Compare probability errors before and after binning.

.. code-block:: python

    from permetrics import CalibrationMetric

    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    print(round(metric.REL(), 5))  # 0.065

See :doc:`../calibration` for notation, input formats and edge cases.
