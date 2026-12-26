OPA - Ordered Pair Accuracy
===========================

Measure the fraction of strictly correct preferences between unequal grades.
Use ``ordered_pair_accuracy()`` or ``OPA()``.

.. math::

    OPA = \frac{\sum_{i,j:y_i>y_j}\mathbf{1}\{s_i>s_j\}}
    {\sum_{i,j}\mathbf{1}\{y_i>y_j\}}

Items of equal grade have no preferred order. A score tie on unequal grades
counts as incorrect, following `TensorFlow Ranking <https://www.tensorflow.org/ranking/api_docs/python/tfr/keras/metrics/OPAMetric>`_.
OPA is undefined if all grades match. The implementation uses Kendall's tau-b
and tie counts to avoid storing a matrix of pairs.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([0, 2, 1], [0.9, 0.9, 0.2])
    print(round(metric.OPA(), 4))  # 0.3333

See :doc:`../ranking` for input formats and query aggregation.
