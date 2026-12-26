CHI - Calinski-Harabasz Index
=============================

.. toctree::
   :maxdepth: 3

.. contents:: Table of Contents
   :local:
   :depth: 2


The **Calinski-Harabasz Index (CHI)** also known as the **Variance Ratio Criterion**, is an internal clustering evaluation metric :cite:`calinski1974dendrite` . It computes the ratio of the sum of between-cluster dispersion to within-cluster dispersion for all clusters.

Intuitively, CHI evaluates the validity of a clustering based on the average between- and within-cluster sum of squares. It answers the question: *"How well-separated are the clusters relative to how compact they are?"* A higher score implies that clusters are dense (low within-cluster variance) and well-separated (high between-cluster variance).

.. math::

    \text{CHI} = \frac{\text{Tr}(B_K)}{\text{Tr}(W_K)} \times \frac{N - K}{K - 1}

Where:

* :math:`N` is the total number of data points (samples).
* :math:`K` is the number of clusters.
* :math:`\text{Tr}(B_K)` is the trace of the between-group dispersion matrix.
* :math:`\text{Tr}(W_K)` is the trace of the within-cluster dispersion matrix.

-------------------------------------------------------------------------------

Handling Edge Cases (Finite Values)
-----------------------------------

The index is undefined for a single cluster, one cluster per sample, or
zero within-cluster dispersion. By default, ``CHI()`` returns ``0.0`` in
these cases. Set ``finite_value`` to select another fallback, or set
``force_finite=False`` to raise ``ValueError``. Arguments passed to ``CHI()``
override the settings supplied when creating ``ClusteringMetric``.

-------------------------------------------------------------------------------

Properties
----------

* **Best possible score:** No strict upper bound (Higher value is better).
* **Worst possible score:** ``0.0``
* **Range:** ``[0.0, +inf)``

-------------------------------------------------------------------------------

Example Usage
-------------

.. code-block:: python
    :emphasize-lines: 12,13,23-25

    from permetrics.clustering import ClusteringMetric
    import numpy as np

    # ==============================================================================
    # SCENARIO 1: Normal Clustering Evaluation
    # ==============================================================================
    print("--- 1. BASIC CALINSKI-HARABASZ INDEX EXAMPLE ---")

    X_data = np.array([[1, 2], [1, 4], [1, 0], [10, 2], [10, 4], [10, 0]])
    y_pred_labels = np.array([0, 0, 0, 1, 1, 1])

    cm = ClusteringMetric(X=X_data, y_pred=y_pred_labels)
    chi_score = cm.CHI()
    print(f"Calinski-Harabasz Index: {chi_score}")

    # ==============================================================================
    # SCENARIO 2: Edge Case with 1 Cluster (Demonstrating force_finite)
    # ==============================================================================
    print("\n--- 2. EDGE CASE (1 CLUSTER) EXAMPLE ---")

    # All data points are predicted to be in the same single cluster (label 0)
    y_pred_single = np.array([0, 0, 0, 0, 0, 0])
    cm_single = ClusteringMetric(X=X_data, y_pred=y_pred_single, finite_value=-7.0)
    print(cm_single.CHI())                  # -7.0
    print(cm_single.CHI(finite_value=0.0))  # 0.0
