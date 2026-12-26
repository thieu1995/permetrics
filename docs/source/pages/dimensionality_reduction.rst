Dimensionality Reduction Metrics
================================

Compare an embedding with the original observations. Use neighborhood
measures to check whether nearby samples stay together and distance
measures to check whether separations keep their scale.

Original and embedded spaces
-----------------------------

Pass two finite matrices with the same n rows in the same order. Their
column counts may differ. The default distance is Euclidean. Set ``metric``
to a SciPy distance name or a callable. ``embedding_metric`` defaults to
the same choice. With ``"precomputed"`` supply a symmetric nonnegative
square distance matrix with a zero diagonal for that space.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric(
        [[0, 1, 3], [1, 0, 2], [3, 2, 0]], [[0], [2], [6]],
        metric="precomputed", embedding_metric="euclidean",
    )
    print(metric.get_metrics_by_list_names(["TW", "CT", "QNX"]))  # {'TW': 1.0, 'CT': 1.0, 'QNX': 1.0}
    print(metric.NS())  # 1.0

All distances doubled. The nearest neighbors and their ranks stayed
the same. Use :doc:`dimensionality_reduction/NS` if this change matters.

Neighborhoods and ranks
------------------------

Let :math:`r_{ij}` and :math:`s_{ij}` be the ranks of sample j from i
in the original and embedded spaces. The nearest other sample has rank
one. Self-pairs are excluded even for duplicate coordinates. Ties use
input order. The sets :math:`N_i^X(k),N_i^Y(k)` contain those with rank
at most k in each space :cite:`lee2009quality`.

* The default ``k=1`` can be overridden on individual calls. Trustworthiness
  and continuity require :math:`1\le k<n/2`.
* QNX, LCMC and neighborhood Jaccard accept k up to n-1. RNX stops at
  n-2 because all neighborhoods coincide at n-1.
* ``co_ranking_matrix()`` counts ordered pairs by original rank in rows
  and embedded rank in columns. Its leading k by k block sums to n times
  k times QNX. AUC_RNX uses all k from 1 to n-2, with weight 1/k.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0], [1], [3]], [[0], [2], [3]])
    print(metric.co_ranking_matrix().tolist())  # [[2, 1], [1, 2]]
    print(round(metric.QNX(), 4))  # 0.6667

Pairwise geometry
-----------------

D and d denote the original and embedded distances for the
:math:`M=n(n-1)/2` unordered pairs. Raw stress and distance errors depend
on the units. Normalized stress uses the original distance norm. Sammon
error emphasizes errors on short distances :cite:`sammon1969nonlinear`.
Both require a positive original distance. Correlations require variation
in both distance vectors. Spearman uses average ranks for tied distances.
Kendall uses concordant C and discordant D' pairs, with T counting ties in
one vector only. Exact pairwise distances and rankings require quadratic
memory in n.

Metric reference
----------------

Use ``DimensionalityReductionMetric.get_support("all", verbose=False)`` for the
metric names and their ranges. Each link gives a formula and a runnable example.

Neighborhood quality
^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`TW <dimensionality_reduction/TW>`
     - Trustworthiness
     - Higher is better
   * - :doc:`CT <dimensionality_reduction/CT>`
     - Continuity
     - Higher is better
   * - :doc:`QNX <dimensionality_reduction/QNX>`
     - Neighborhood Preservation
     - Higher is better
   * - :doc:`LCMC <dimensionality_reduction/LCMC>`
     - Local Continuity Meta Criterion
     - Compare at fixed k
   * - :doc:`RNX <dimensionality_reduction/RNX>`
     - Adjusted Neighborhood Preservation
     - Higher is better
   * - :doc:`NJS <dimensionality_reduction/NJS>`
     - Neighborhood Jaccard Similarity
     - Higher is better
   * - :doc:`AUC_RNX <dimensionality_reduction/AUC_RNX>`
     - Area Under RNX Curve
     - Higher is better

Distance distortion
^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`RS <dimensionality_reduction/RS>`
     - Raw Stress
     - Lower is better
   * - :doc:`NS <dimensionality_reduction/NS>`
     - Normalized Stress
     - Lower is better
   * - :doc:`SE <dimensionality_reduction/SE>`
     - Sammon Error
     - Lower is better
   * - :doc:`DMAE <dimensionality_reduction/DMAE>`
     - Distance Mean Absolute Error
     - Lower is better
   * - :doc:`DRMSE <dimensionality_reduction/DRMSE>`
     - Distance Root Mean Squared Error
     - Lower is better

Distance correlations
^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`PCC <dimensionality_reduction/PCC>`
     - Pearson Correlation Coefficient
     - Higher is better
   * - :doc:`SCC <dimensionality_reduction/SCC>`
     - Spearman Correlation Coefficient
     - Higher is better
   * - :doc:`KTAU <dimensionality_reduction/KTAU>`
     - Kendall Tau-b
     - Higher is better
   * - :doc:`RV <dimensionality_reduction/RV>`
     - Residual Variance
     - Lower is better

.. toctree::
   :hidden:

   dimensionality_reduction/TW
   dimensionality_reduction/CT
   dimensionality_reduction/QNX
   dimensionality_reduction/LCMC
   dimensionality_reduction/RNX
   dimensionality_reduction/NJS
   dimensionality_reduction/AUC_RNX
   dimensionality_reduction/RS
   dimensionality_reduction/NS
   dimensionality_reduction/SE
   dimensionality_reduction/DMAE
   dimensionality_reduction/DRMSE
   dimensionality_reduction/PCC
   dimensionality_reduction/SCC
   dimensionality_reduction/KTAU
   dimensionality_reduction/RV
