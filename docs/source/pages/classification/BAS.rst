BAS - Balanced Accuracy Score
=============================

``balanced_accuracy_score()`` gives each true class equal weight.
This is useful for imbalanced classification :cite:`brodersen2010balanced`.
With :math:`K` classes observed in the ground truth,

.. math::

    \mathrm{BAS} = \frac{1}{K}\sum_{c=1}^K
    \frac{TP_c}{TP_c+FN_c}.

The default score lies in [0, 1]. A prediction of an unseen class
counts as a mistake and does not add a class to the mean.
With ``adjusted=True``, the result is
:math:`(\mathrm{BAS}-1/K)/(1-1/K)`. This maps chance performance to
zero, can be negative and requires at least two true classes.

.. code-block:: python

    from permetrics import ClassificationMetric

    metric = ClassificationMetric([0, 0, 0, 1], [0, 0, 0, 0])
    print(metric.AS())  # 0.75
    print(metric.BAS())  # 0.5
    print(metric.BAS(adjusted=True))  # 0.0

See `scikit-learn's balanced accuracy <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html>`_.
