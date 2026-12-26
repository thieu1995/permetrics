DBCVI - Density-Based Clustering Validation Index
=================================================

.. toctree::
   :maxdepth: 3

.. contents:: Table of Contents
   :local:
   :depth: 2


The **Density-Based Clustering Validation Index (DBCVI)** measures the separation
of dense regions in clusters of arbitrary shape. It uses mutual reachability
distances and minimum spanning trees. See `Moulavi et al. (2014)
<https://www.imada.sdu.dk/~zimek/publications/SDM2014/DBCV.pdf>`_ for the definition.

-------------------------------------------------------------------------------

Mathematical Formulation
------------------------

DBCVI operates entirely without cluster centroids. Instead, it relies on the concept of **Mutual Reachability Distance (MRD)** to construct a shape-aware density graph.

**1. All-Points Core Distance**
To estimate the local density of an object :math:`o` within its cluster :math:`C_i`, DBCVI calculates the all-points core distance:

.. math::

    c_i(o) = \left(\frac{1}{|C_i|-1}
      \sum_{p\in C_i\setminus\{o\}}\|p-o\|_2^{-d}\right)^{-1/d}

Here :math:`d` is the feature dimension. A point with a coincident neighbor
has core distance zero by continuity.

**2. Mutual Reachability Distance (MRD)**
The distance between two objects considering their density properties is defined as:

.. math::

    d_{mreach}(o_i, o_j) = \max \left( c_i(o_i), c_j(o_j), d(o_i, o_j) \right)

**3. Density Sparseness and Separation**
A Minimum Spanning Tree (:math:`\text{MST}_{MRD}`) is constructed for each cluster using the MRD.

* **Density Sparseness (DSC):** The maximum edge weight of the internal edges in the :math:`\text{MST}_{MRD}` of cluster :math:`C_i`. It represents the lowest density (sparsest) region *inside* the cluster.
* **Density Separation (DSPC):** The minimum MRD between the internal nodes of cluster :math:`C_i` and cluster :math:`C_j`. It represents the highest density region *between* the clusters.

**4. Cluster Validity**
The validity of a single cluster :math:`C_i` is bounded in ``[-1, 1]``:

.. math::

    V_C(C_i) = \frac{\min_{j \neq i} (DSPC(C_i, C_j)) - DSC(C_i)}{\max \left( \min_{j \neq i} (DSPC(C_i, C_j)), DSC(C_i) \right)}

**5. Global DBCVI Index**
The final score is the weighted average of all cluster validities, heavily penalizing unclustered noise objects (:math:`|O|` includes noise):

.. math::

    \text{DBCVI}(C) = \sum_{i=1}^{l} \frac{|C_i|}{|O|} V_C(C_i)

-------------------------------------------------------------------------------

Handling Edge Cases & API
-------------------------

* Numeric label ``-1`` and singleton clusters count only toward the total sample size.
* Without an internal edge, sparseness uses the largest edge of the tree.
  Both points of a two-point cluster participate in separation.
* When fewer than two valid clusters remain, the global score defaults to
  ``finite_value`` (zero) and the score dictionary is empty. Set
  ``force_finite=False`` to raise a ``ValueError``. Method arguments override
  the settings on the evaluator.
* Use ``return_type="global"`` (default), ``"per-cluster"`` or ``"both"``.
  The dictionary keys retain the original cluster labels.

Example usage
-------------

.. code-block:: python

    from permetrics import ClusteringMetric

    X = [[0], [1], [2], [10], [11], [12], [100]]
    labels = [4, 4, 4, 9, 9, 9, -1]
    metric = ClusteringMetric(X=X, y_pred=labels)
    total, scores = metric.DBCVI(return_type="both")
    print(round(total, 5))  # 0.74286
    print(round(scores[4], 5))  # 0.86667
