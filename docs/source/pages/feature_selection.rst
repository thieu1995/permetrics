Feature Selection Metrics
=========================

Evaluate a feature selector from its output masks. A known relevant
subset enables recovery scores. Repeated selections enable stability
estimates even when relevance is unknown.

Feature masks and named subsets
--------------------------------

Each column represents one of d candidate features in a fixed order.
Each row represents one of m selection runs. Use 1 for selected features
and 0 for all other candidates. For named sets, include every candidate
in ``features``, even those never selected. Removing unused features
changes the chance baseline for several measures.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric.from_subsets(
        [{"age", "height"}, {"age"}, {"height", "age", "weight"}],
        features=["age", "height", "weight", "temperature"],
        relevant={"age", "height"},
    )
    print(metric.NFS(multi_output="raw_values").tolist())  # [2.0, 1.0, 3.0]
    print(metric.SR())  # 0.5
    print(round(metric.EMR(), 4))  # 0.3333

Recovery and subset size
------------------------

Pass one reference mask in ``y_true`` for all runs or one per run.
TP counts selected relevant features, FP counts selected irrelevant
features, FN counts missed relevant features and TN counts correctly
excluded features. Undefined recovery ratios use ``zero_division``
(0 or 1, default 0).

Size and recovery scores average over runs by default. Use
``multi_output="raw_values"`` to inspect individual runs or supply
relative run weights. With a single selection the result is a scalar.
``selection_frequency()`` returns one inclusion fraction per feature.

Stability across repeated selections
-------------------------------------

Supply at least two rows in ``y_pred``. Stability treats runs equally.
It measures repeatability, so a selector can be perfectly stable while
consistently selecting the wrong features.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[0, 0, 1, 1], [0, 0, 1, 1]])
    print(metric.NS())  # 1.0
    print(metric.F1S())  # 0.0

In the formulas, :math:`S_i` denotes the selection in run i. For a pair
of runs, a and b are the two subset sizes, r is their intersection size
and angle brackets average over all unordered pairs.

* :doc:`feature_selection/NS` uses the sample variance of feature
  inclusion. Here :math:`f_j` denotes selection frequency for feature j
  and :math:`\bar f` is its mean across all features :cite:`nogueira2018stability`.
* :doc:`feature_selection/KI` requires all subset sizes to equal k
  :cite:`kuncheva2007stability`. For variable sizes use NS, LS or the
  other pairwise measures. Negative corrected scores indicate less
  agreement than the chance baseline.
* A pair of identical empty or full selections receives similarity one.
  For Pearson, Ochiai and Lustgarten, unequal selections with an undefined
  denominator receive zero. NS returns one for consistently empty or
  consistently full selections.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric(y_pred=[[1, 1, 0, 0], [1, 0, 1, 0]])
    print(round(metric.JS(), 4))  # 0.3333
    print(metric.KI())  # 0.0
    print(metric.NS())  # 0.0

One shared feature is exactly the expected overlap for two independent
subsets of size two drawn from four candidates.

Metric reference
----------------

Use ``FeatureSelectionMetric.get_support("all", verbose=False)`` for the
metric names and their ranges. Each link gives a formula and a runnable example.

Recovery of relevant features
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`PS <feature_selection/PS>`
     - Precision Score
     - Higher is better
   * - :doc:`RS <feature_selection/RS>`
     - Recall Score
     - Higher is better
   * - :doc:`F1S <feature_selection/F1S>`
     - F1 Score
     - Higher is better
   * - :doc:`FBS <feature_selection/FBS>`
     - F-beta Score
     - Higher is better
   * - :doc:`JSI <feature_selection/JSI>`
     - Jaccard Similarity Index
     - Higher is better
   * - :doc:`FDR <feature_selection/FDR>`
     - False Discovery Rate
     - Lower is better
   * - :doc:`FPR <feature_selection/FPR>`
     - False Positive Rate
     - Lower is better
   * - :doc:`FNR <feature_selection/FNR>`
     - False Negative Rate
     - Lower is better
   * - :doc:`HML <feature_selection/HML>`
     - Hamming Loss
     - Lower is better
   * - :doc:`EMR <feature_selection/EMR>`
     - Exact Match Ratio
     - Higher is better
   * - :doc:`MCC <feature_selection/MCC>`
     - Matthews Correlation Coefficient
     - Higher is better

Subset size
^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`NFS <feature_selection/NFS>`
     - Number Of Selected Features
     - Depends on the application
   * - :doc:`SR <feature_selection/SR>`
     - Selection Ratio
     - Depends on the application

Selection stability
^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`NS <feature_selection/NS>`
     - Nogueira Stability
     - Higher is better
   * - :doc:`KI <feature_selection/KI>`
     - Kuncheva Index
     - Higher is better
   * - :doc:`LS <feature_selection/LS>`
     - Lustgarten Stability
     - Higher is better
   * - :doc:`JS <feature_selection/JS>`
     - Jaccard Stability
     - Higher is better
   * - :doc:`DS <feature_selection/DS>`
     - Dice Stability
     - Higher is better
   * - :doc:`OS <feature_selection/OS>`
     - Ochiai Stability
     - Higher is better
   * - :doc:`HS <feature_selection/HS>`
     - Hamming Stability
     - Higher is better
   * - :doc:`PSS <feature_selection/PSS>`
     - Pearson Stability
     - Higher is better

.. toctree::
   :hidden:

   feature_selection/PS
   feature_selection/RS
   feature_selection/F1S
   feature_selection/FBS
   feature_selection/JSI
   feature_selection/FDR
   feature_selection/FPR
   feature_selection/FNR
   feature_selection/HML
   feature_selection/EMR
   feature_selection/MCC
   feature_selection/NFS
   feature_selection/SR
   feature_selection/NS
   feature_selection/KI
   feature_selection/LS
   feature_selection/JS
   feature_selection/DS
   feature_selection/OS
   feature_selection/HS
   feature_selection/PSS
