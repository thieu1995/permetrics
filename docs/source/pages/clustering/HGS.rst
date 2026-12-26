HGS - Hubert Gamma Score
========================

.. toctree::
   :maxdepth: 3

.. contents:: Table of Contents
   :local:
   :depth: 2


The **Hubert Gamma Score (HGS)** is an external clustering evaluation metric. It measures the similarity between two clustering partitions by computing the correlation between two binary indicator variables representing whether pairs of samples are co-clustered or separated.

For the internal Baker-Hubert Gamma index based on distances, use :doc:`GAI`.

For each unordered sample pair, record whether its two samples share a label
in each partition. Let :math:`yy` count pairs grouped in both partitions,
:math:`yn` and :math:`ny` pairs grouped in only the first or second partition,
and :math:`nn` pairs separated in both. The normalized correlation is

.. math::

    \mathrm{HGS} = \frac{yy \cdot nn - yn \cdot ny}
        {\sqrt{(yy + yn)(yy + ny)(nn + yn)(nn + ny)}}.

-------------------------------------------------------------------------------

Handling Edge Cases (Finite Values)
-----------------------------------

The normalized Hubert Gamma Score involves division by the standard deviations of the indicator variables. If either partition consists exclusively of a single universal cluster or strictly of isolated singletons, the variance of the partition's indicator variable evaluates to zero, triggering an undefined mathematical division.

* **force_finite (bool):** If ``True``, catches the zero-division error and returns a safe fallback value instead of raising a ``ZeroDivisionError``. Default is ``True``.
* **finite_value (float):** The fallback value returned when ``force_finite=True`` and the calculation fails. Since the worst possible normalized score is -1.0, the default fallback is ``0.0``.

-------------------------------------------------------------------------------

Properties
----------

* **Best possible score:** ``1.0`` for identical nonconstant indicators.
* **Worst possible score:** Strictly ``-1.0`` for normalized :math:`\hat{\Gamma}` (indicating severe disagreement).
* **Permutation Invariance:** Completely invariant to permutations of cluster labels.
* **Symmetry:** The metric is strictly symmetric: :math:`\text{HGS}(y_{true}, y_{pred}) = \text{HGS}(y_{pred}, y_{true})`.
* **Range:** ``[-1.0, 1.0]`` (for normalized :math:`\hat{\Gamma}`).
* **References:**

    * `Hubert, Lawrence, and Phipps Arabie. "Comparing partitions." Journal of classification 2.1 (1985): 193-218. <https://link.springer.com/article/10.1007/BF01908075>`_
    * `Desgraupes, Bernard. "Clustering indices." University of Paris Ouest-Lab Modal’X 1.1 (2013): 34. <https://cran.r-project.org/web/packages/clusterCrit/vignettes/clusterCrit.pdf>`_

-------------------------------------------------------------------------------

Example Usage
-------------

.. code-block:: python
    :emphasize-lines: 12,13,20,21

    import numpy as np
    from permetrics.clustering import ClusteringMetric

    # ==============================================================================
    # SCENARIO 1: Basic Evaluation
    # ==============================================================================
    print("--- 1. BASIC HUBERT GAMMA SCORE EXAMPLE ---")

    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 0, 1, 1, 1, 2]
    
    cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)
    hgs_score = cm.HGS()
    print(f"Hubert Gamma Score: {hgs_score}")

    # ==============================================================================
    # SCENARIO 2: Symmetry Verification
    # ==============================================================================
    print("\n--- 2. SYMMETRY EXAMPLE ---")

    hgs_reverse = cm.HGS(y_true=y_pred, y_pred=y_true)
    print(f"Is HGS exactly symmetric? {np.isclose(hgs_score, hgs_reverse)}")
