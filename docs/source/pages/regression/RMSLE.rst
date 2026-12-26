RMSLE - Root Mean Squared Logarithmic Error
===========================================

``root_mean_squared_log_error()`` measures errors on a logarithmic scale.
It is useful for targets such as demand, where a difference of ten units
can matter more for a small store than for a large one.

.. math::

    \mathrm{RMSLE} = \sqrt{\frac{1}{n}\sum_i
    \bigl(\ln(1+y_i)-\ln(1+\hat y_i)\bigr)^2}

Smaller values are better. A perfect prediction gives zero. The same
domain as :doc:`MSLE` applies. Each input must exceed -1. Invalid outputs
return ``finite_value`` (default ``1.0``) or NaN with ``force_finite=False``.
For multiple outputs the square root is taken separately for each column
before applying any ``multi_output`` weights.

.. code-block:: python

    from permetrics import RegressionMetric

    metric = RegressionMetric([0, 3], [1, 7])
    print(round(metric.RMSLE(), 4))  # 0.6931

See `scikit-learn's RMSLE <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.root_mean_squared_log_error.html>`_.
