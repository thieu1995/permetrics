AUC - ROC AUC
=============

Estimate how often a positive decision scores above a negative one.
Use ``roc_auc_score()`` or ``AUC()``.

.. math::

    AUC = \frac{C + T/2}{N_+N_-}

C is the number of correctly ordered pairs and T counts score ties. The
positive and negative counts must both be nonzero, otherwise the evaluator
uses ``zero_division``. Use ``average=None`` to inspect such labels. See
`scikit-learn <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html>`_.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 0], [0, 1]], [[0.9, 0.6], [0.2, 0.6]])
    print(round(metric.AUC(), 4))  # 0.75

See :doc:`../multilabel` for input formats, averaging and sample weights.
