NLL - Negative log likelihood
=============================

Mean negative log probability assigned to the observed class, in nats.
Use ``negative_log_likelihood()`` or ``NLL()``.

.. math::

    -\frac1n\sum_i\log p_{i,y_i}

Compare probability errors before and after binning.

.. code-block:: python

    from permetrics import CalibrationMetric

    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    print(round(metric.NLL(), 5))  # 0.44284

See :doc:`../calibration` for notation, input formats and edge cases.
