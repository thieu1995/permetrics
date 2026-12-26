AUC - Area Under the ROC Curve
==============================

Estimate how often a relevant item outranks an irrelevant item in the same query.
Use ``area_under_roc_curve()`` or ``AUC()``.

.. math::

    AUC = \frac{C + T/2}{N_+ N_-}

C is the number of correctly ordered positive-negative pairs, and T the
number with equal scores. N counts positive and negative items using
``relevance_threshold``. Both classes must be present. The default score is
the macro average of query AUCs. For a pooled classification evaluation see
:doc:`../classification/ROC_AUC`. See also `scikit-learn <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html>`_.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([0, 2, 1], [0.9, 0.9, 0.2])
    print(round(metric.AUC(), 4))  # 0.25

See :doc:`../ranking` for input formats and query aggregation.
