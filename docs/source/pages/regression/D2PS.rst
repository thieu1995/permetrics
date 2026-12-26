D2PS - D² Pinball Score
=======================

``d2_pinball_score()`` compares a quantile forecast against a constant
prediction of the same quantile of the observations. With :doc:`MPL`
denoted by :math:`L_\alpha` and the empirical quantile by :math:`q_\alpha`,

.. math::

    D^2_\alpha = 1 - \frac{L_\alpha(y,\hat y)}{L_\alpha(y,q_\alpha)}.

A score of 1 means zero loss. A score of 0 matches the baseline.
Negative scores mean the forecast performed worse. ``alpha`` defaults to
0.5 and accepts values in [0, 1]. Each column uses its own baseline,
computed with NumPy's ``averaged_inverted_cdf`` quantile method.

For a zero baseline loss, the default is 1 if the model also has zero
loss, otherwise ``finite_value`` (default ``0.0``). A single sample always
uses the fallback. With ``force_finite=False`` undefined scores remain
NaN or negative infinity.

.. code-block:: python

    from permetrics import RegressionMetric

    metric = RegressionMetric([0, 2, 4, 8], [1, 1, 2, 7])
    print(metric.D2PS())  # 0.5
    print(round(metric.D2PS(alpha=0.9), 4))  # -1.0556

See `scikit-learn's D² pinball score <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.d2_pinball_score.html>`_.
