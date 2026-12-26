Recommendation Metrics
======================

Use ``RecommendationMetric`` for ordered item IDs, user-level relevance and the distribution
of exposure across a catalog :cite:`kaminskas2016diversity`. Use :doc:`ranking` for graded
relevance or candidate scores.

Inputs and cutoffs
------------------

Supply one list per user or flat lists for a single user. Each item ID is an integer
or a string. IDs must be unique within a list. A set is also valid for ground truth.
For user :math:`u`, :math:`T_u` denotes relevant items and :math:`L_u` the returned list,
truncated to ``k``. Without a cutoff each complete list determines its own depth.
The ranking scores share the conventions of ``RankingMetric``. In particular, a specified
cutoff counts missing slots in precision. Use ``MAP(denominator="min")`` to normalize
by the smaller of the cutoff and the number of relevant items.

Catalog and user measures
--------------------------

* ``catalog`` supplies the complete item set :math:`C` of size :math:`m` for CC, ENT
  and GINI. Exposure count :math:`c_i` includes all users, :math:`c_{(i)}` is sorted
  ascending and :math:`p_i` is the share of all slots. Empty exposure gives zero.
* ``popularity`` maps each item to a historical count :math:`f_i`. NOV is infinite
  for a returned item with zero historical probability. Use training counts to avoid leakage.
* PER averages over distinct user pairs. Two empty lists have distance zero. ILD
  compares nonzero attribute vectors :math:`v_i` from ``item_features`` within one list
  and returns zero for fewer than two items. No model is required.
* UNEXP and SER compare with the baseline :math:`B_u` truncated at the same cutoff.
  Only SER requires relevance. Both use the actual number of returned items.
* Per-user metrics take ``multi_output="raw_values"`` or user weights. The default is
  the mean over users. Empty lists contribute zero. Exposure metrics pool the lists.

Worked example
--------------

Relevance, list diversity and catalog coverage for two users.

.. code-block:: python

    from permetrics import RecommendationMetric

    metric = RecommendationMetric(
        [["a", "c"], ["b"]], [["a", "b"], ["b", "c"]],
        catalog=["a", "b", "c", "d"], popularity={"a": 2, "b": 1, "c": 1},
        item_features={"a": [1, 0], "b": [0, 1], "c": [0, 1]},
        baseline=[["b"], ["a", "c"]],
    )
    print(round(metric.P(), 5))  # 0.5
    print(round(metric.R(), 5))  # 0.75
    print(round(metric.CC(), 5))  # 0.75
    print(round(metric.GINI(), 5))  # 0.375

Metric reference
----------------

Use ``RecommendationMetric.get_support("all", verbose=False)`` for ranges and names.

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`P <recommendation/P>`
     - Precision at k
     - Higher is better
   * - :doc:`R <recommendation/R>`
     - Recall at k
     - Higher is better
   * - :doc:`F1 <recommendation/F1>`
     - F1 at k
     - Higher is better
   * - :doc:`HR <recommendation/HR>`
     - Hit rate at k
     - Higher is better
   * - :doc:`MAP <recommendation/MAP>`
     - Mean average precision
     - Higher is better
   * - :doc:`MRR <recommendation/MRR>`
     - Mean reciprocal rank
     - Higher is better
   * - :doc:`NDCG <recommendation/NDCG>`
     - Normalized discounted cumulative gain
     - Higher is better
   * - :doc:`CC <recommendation/CC>`
     - Catalog coverage
     - Higher is better
   * - :doc:`UC <recommendation/UC>`
     - User coverage
     - Higher is better
   * - :doc:`ENT <recommendation/ENT>`
     - Exposure entropy
     - Higher is better
   * - :doc:`GINI <recommendation/GINI>`
     - Exposure Gini index
     - Lower is better
   * - :doc:`POP <recommendation/POP>`
     - Average popularity
     - Descriptive
   * - :doc:`NOV <recommendation/NOV>`
     - Novelty
     - Higher is better
   * - :doc:`PER <recommendation/PER>`
     - Personalization
     - Higher is better
   * - :doc:`ILD <recommendation/ILD>`
     - Intra list diversity
     - Higher is better
   * - :doc:`UNEXP <recommendation/UNEXP>`
     - Unexpectedness
     - Higher is better
   * - :doc:`SER <recommendation/SER>`
     - Serendipity
     - Higher is better

.. toctree::
   :hidden:

   recommendation/P
   recommendation/R
   recommendation/F1
   recommendation/HR
   recommendation/MAP
   recommendation/MRR
   recommendation/NDCG
   recommendation/CC
   recommendation/UC
   recommendation/ENT
   recommendation/GINI
   recommendation/POP
   recommendation/NOV
   recommendation/PER
   recommendation/ILD
   recommendation/UNEXP
   recommendation/SER
