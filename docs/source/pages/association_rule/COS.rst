COS - Cosine Similarity
=======================

Geometric mean of forward and reverse confidence.
Use ``cosine_similarity()`` or ``COS()``.

.. math::

    a/\sqrt{xy}

Here a, b and c denote joint, antecedent-only and consequent-only probabilities. The
itemsets can be exchanged without changing this score.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.COS(), 5))  # 0.67082

See :doc:`../association_rule` for notation, input formats and edge cases.
