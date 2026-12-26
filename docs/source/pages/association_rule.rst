Association Rule Metrics
========================

Evaluate a proposed rule X implies Y. For example, X can be the pair
of items tea and milk, and Y the item bread. The class measures
association in supplied transactions :cite:`hahsler2015measures`.

Three equivalent inputs
-----------------------

* Pass two aligned binary vectors, one indicator per transaction on
  each side. Optional ``sample_weight`` values are transaction frequencies.
* Use ``from_transactions`` with collections of item IDs. Each side
  must be nonempty and the sides must be disjoint. A basket matches
  a side only when it contains every item in that side.
* Use ``from_counts(n11, n10, n01, n00)`` for a frequency table. This
  takes constant space regardless of the total transaction count.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    baskets = [{"tea", "milk", "bread"}, {"tea", "milk"}, {"tea"}, set()]
    metric = AssociationRuleMetric.from_transactions(baskets, {"tea", "milk"}, {"bread"})
    print(metric.contingency_table().tolist())  # [[1.0, 1.0], [0.0, 2.0]]
    print(metric.get_metrics_by_list_names(["SUP", "CONF", "LIFT"]))  # {'SUP': 0.25, 'CONF': 0.5, 'LIFT': 2.0}

Reading the table
-----------------

Let N be the total frequency. Divide each cell of ``contingency_table()``
by N to obtain the following probability table.

.. list-table::
   :header-rows: 1

   * - Transaction
     - Y present
     - Y absent
   * - X present
     - a
     - b
   * - X absent
     - c
     - d

The marginal probabilities are x = a+b and y = a+c. The confidence
of X implying Y is a/x. Reversing the rule gives a/y. Lift compares
confidence with y, which can be high even when X and Y are independent.

.. code-block:: python

    from permetrics import AssociationRuleMetric

    metric = AssociationRuleMetric.from_counts(3, 1, 2, 4)
    print(round(metric.CONF(), 3))  # 0.75
    print(round(metric.RC(), 3))  # 0.6
    print(round(metric.LEV(), 3))  # 0.1

Interpretation and edge cases
------------------------------

Lift, conviction and the odds ratio equal one under nondegenerate
independence. Leverage, phi and Yule's Q equal zero. A large chi-square
statistic can reflect either direction of association and depends on N.
The method returns the statistic without continuity correction.

Undefined ratios use ``zero_division``, default 0. Conviction and the
odds ratio return positive infinity for a positive numerator and zero
denominator. Certainty uses the confidence gain divided by 1-y, including
for a negative gain. A transaction present on neither side still counts
towards N.

Metric reference
----------------

Use ``AssociationRuleMetric.get_support("all", verbose=False)`` for the
metric names and their ranges. Each link gives a formula and a runnable example.

Frequencies and conditional probabilities
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`SUP <association_rule/SUP>`
     - Support
     - Higher is better
   * - :doc:`COV <association_rule/COV>`
     - Coverage
     - Depends on the application
   * - :doc:`CS <association_rule/CS>`
     - Consequent Support
     - Depends on the application
   * - :doc:`CONF <association_rule/CONF>`
     - Confidence
     - Higher is better
   * - :doc:`RC <association_rule/RC>`
     - Reverse Confidence
     - Higher is better

Dependence and confidence gains
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`LIFT <association_rule/LIFT>`
     - Lift
     - Larger values indicate stronger positive association
   * - :doc:`LEV <association_rule/LEV>`
     - Leverage
     - Positive for positive association
   * - :doc:`CONV <association_rule/CONV>`
     - Conviction
     - Larger values indicate stronger positive association
   * - :doc:`AV <association_rule/AV>`
     - Added Value
     - Higher is better
   * - :doc:`CF <association_rule/CF>`
     - Certainty Factor
     - Higher is better
   * - :doc:`ZHANG <association_rule/ZHANG>`
     - Zhang's Metric
     - Higher is better

Itemset similarity and balance
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`COS <association_rule/COS>`
     - Cosine Similarity
     - Higher is better
   * - :doc:`JAC <association_rule/JAC>`
     - Jaccard Similarity
     - Higher is better
   * - :doc:`KULC <association_rule/KULC>`
     - Kulczynski Index
     - Higher is better
   * - :doc:`ALLCONF <association_rule/ALLCONF>`
     - All Confidence
     - Higher is better
   * - :doc:`MAXCONF <association_rule/MAXCONF>`
     - Max Confidence
     - Higher is better
   * - :doc:`IR <association_rule/IR>`
     - Imbalance Ratio
     - Lower is better

Contingency statistics
^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`OR <association_rule/OR>`
     - Odds Ratio
     - Larger values indicate stronger positive association
   * - :doc:`YQ <association_rule/YQ>`
     - Yule's Q
     - Higher is better
   * - :doc:`PHI <association_rule/PHI>`
     - Phi Coefficient
     - Higher is better
   * - :doc:`CHI2 <association_rule/CHI2>`
     - Chi-Square
     - Larger deviations from independence

.. toctree::
   :hidden:

   association_rule/SUP
   association_rule/COV
   association_rule/CS
   association_rule/CONF
   association_rule/RC
   association_rule/LIFT
   association_rule/LEV
   association_rule/CONV
   association_rule/AV
   association_rule/CF
   association_rule/ZHANG
   association_rule/COS
   association_rule/JAC
   association_rule/KULC
   association_rule/ALLCONF
   association_rule/MAXCONF
   association_rule/IR
   association_rule/OR
   association_rule/YQ
   association_rule/PHI
   association_rule/CHI2
