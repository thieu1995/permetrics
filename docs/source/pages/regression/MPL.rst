MPL - Mean Pinball Loss
=======================

``mean_pinball_loss()`` evaluates a prediction of the conditional
``alpha`` quantile. At ``alpha=0.9`` an underestimate costs nine times
as much as an overestimate of the same size. This can help evaluate a
forecast used to avoid running out of stock.

For residual :math:`r_i=y_i-\hat y_i` and :math:`0\leq\alpha\leq1`,

.. math::

    L_\alpha = \frac{1}{n}\sum_i
    \max\{\alpha r_i,(\alpha-1)r_i\}.

The loss is nonnegative. At the default ``alpha=0.5`` it equals half
the :doc:`MAE`. Supply one prediction per target at the chosen quantile.
Multiple columns represent separate outputs at the same quantile.

.. code-block:: python

    from permetrics import RegressionMetric

    metric = RegressionMetric([10, 10], [8, 11])
    print(round(metric.MPL(alpha=0.9), 2))  # 0.95

For the corresponding skill score see :doc:`D2PS`. The scaling follows
`scikit-learn <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_pinball_loss.html>`_.
For the relation to interval forecasts see :cite:`bracher2021interval`.
