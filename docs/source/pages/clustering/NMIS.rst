NMIS - Normalized Mutual Information Score
==========================================

.. toctree::
   :maxdepth: 3

.. contents:: Table of Contents
   :local:
   :depth: 2


The **Normalized Mutual Information Score (NMIS)** is an external clustering evaluation metric that scales the Mutual Information Score (MIS) to a range of [0, 1]. This normalization addresses the limitation of MIS, where the maximum value depends on the entropy of the partition, making it difficult to interpret or compare across different datasets.

Intuitively, NMIS answers: *"How much information is shared between the ground truth and the prediction, relative to the total entropy of both?"* A value of ``1.0`` indicates perfect agreement between partitions, while ``0.0`` indicates complete independence.

.. math::

    \text{NMIS}(Y, P) = \frac{\text{MIS}(Y, P)}{\text{mean}(\text{H}(Y), \text{H}(P))}

Where:

* :math:`\text{MIS}(Y, P)` is the Mutual Information Score.
* :math:`\text{H}(Y)` and :math:`\text{H}(P)` are the entropy of the true labels and predicted labels, respectively.
* The denominator is the arithmetic mean of the two entropies, which normalizes the score.

-------------------------------------------------------------------------------

Handling Edge Cases (Finite Values)
-----------------------------------

Two single-cluster partitions agree perfectly. Both entropies vanish, so
``NMIS()`` uses the conventional value of ``1.0``. Set ``finite_value`` to choose
another fallback or ``force_finite=False`` to raise a ``ValueError`` in this case.

If only one partition has zero entropy, the mean entropy remains positive.
The score is then ``0.0``, as it is for any independent pair of partitions
with positive mean entropy.

-------------------------------------------------------------------------------

Properties
----------

* **Best possible score:** ``1.0`` (Indicates perfect correspondence between the partitions).
* **Worst possible score:** ``0.0`` (Indicates the two partitions share no mutual information).
* **Range:** ``[0.0, 1.0]``
* **References:**

    * `Strehl, Alexander, and Joydeep Ghosh. "Cluster ensembles-a knowledge reuse framework for combining multiple partitions." Journal of machine learning research 3.Dec (2002): 583-617. <https://www.jmlr.org/papers/volume3/strehl02a/strehl02a.pdf>`_
    * `Scikit-Learn Normalized Mutual Information Documentation <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.normalized_mutual_info_score.html>`_

-------------------------------------------------------------------------------

Example Usage
-------------

.. code-block:: python
    :emphasize-lines: 13,15,24,26-28

    from permetrics.clustering import ClusteringMetric
    import numpy as np

    # ==============================================================================
    # SCENARIO 1: Basic Evaluation
    # ==============================================================================
    print("--- 1. BASIC NORMALIZED MUTUAL INFORMATION SCORE EXAMPLE ---")

    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 0, 1, 1, 2, 2]

    # Initialize the metric object
    cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)
    # Calculate the Normalized Mutual Information Score
    nmis_score = cm.NMIS()
    print(f"Normalized Mutual Information Score: {nmis_score}")

    # ==============================================================================
    # SCENARIO 2: Edge Case with 1 Cluster
    # ==============================================================================
    print("\n--- 2. EDGE CASE (1 CLUSTER) EXAMPLE ---")

    # Both partitions put every sample in the same cluster.
    cm_single = ClusteringMetric(y_true=[0, 0, 0], y_pred=[0, 0, 0])

    print(cm_single.NMIS())                  # 1.0
    print(cm_single.NMIS(finite_value=0.0))  # 0.0 with a custom fallback
    print(cm_single.NMIS(y_pred=[0, 0, 1]))  # 0.0 because the partitions disagree
