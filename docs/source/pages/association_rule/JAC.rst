JAC - Jaccard Similarity
========================

Fraction of transactions containing either side that contain both.
Use ``jaccard_similarity()`` or ``JAC()``.

.. math::

    a/(a+b+c)

Here a, b and c denote joint, antecedent-only and consequent-only probabilities. The
itemsets can be exchanged without changing this score.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    print(round(metric.JAC(), 5))  # 0.5

See :doc:`../association_rule` for notation, input formats and edge cases.
