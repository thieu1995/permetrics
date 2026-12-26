CCC - Concordance Correlation Coefficient
=========================================

``concordance_correlation_coefficient()`` measures how closely predictions
follow the identity line :cite:`lin1989concordance`. A systematic shift or
a scale difference reduces the score even when Pearson correlation is 1.

.. math::

    \rho_c = \frac{2\,\mathrm{cov}(y,\hat y)}
    {\mathrm{var}(y)+\mathrm{var}(\hat y)+(\bar y-\overline{\hat y})^2}

Covariance and variances use the population denominator :math:`n`.
The score ranges from -1 to 1. Identical nonconstant inputs give 1.
For identical constant inputs the denominator is zero. The method
returns ``finite_value`` (default ``0.0``), or NaN with ``force_finite=False``.

.. code-block:: python

    from permetrics import RegressionMetric

    metric = RegressionMetric([1, 2, 3], [2, 3, 4])
    print(round(metric.PCC(), 4))  # 1.0
    print(round(metric.CCC(), 4))  # 0.5714

This convention corresponds to ``bias=TRUE`` in
`yardstick's CCC <https://yardstick.tidymodels.org/reference/ccc.html>`_.
