UNC - Uncertainty
=================

Bernoulli variance of the event used for the calibration curve.
Use ``uncertainty()`` or ``UNC()``.

.. math::

    \bar a(1-\bar a)

Compare probability errors before and after binning.

.. code-block:: python

    from permetrics import CalibrationMetric

    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    print(round(metric.UNC(), 5))  # 0.1875

See :doc:`../calibration` for notation, input formats and edge cases.
