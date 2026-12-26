Multi-label Classification Metrics
==================================

Use ``MultiLabelMetric`` when a sample can have several labels or no labels.
For example, a photo can contain both a bicycle and a dog. For one mutually
exclusive class per sample see :doc:`classification`.

Which question are you asking?
------------------------------

* Did the model find **the entire set**? Use :doc:`multilabel/AS`.
  To count individual mistakes use :doc:`multilabel/HML`.
* How well does the model find positives? Use :doc:`multilabel/F1S`
  or :doc:`multilabel/JSI`. Choose the averaging rule to give equal
  importance to labels, samples or individual decisions.
* Are relevant labels **ranked first**? Use :doc:`multilabel/LRAP`,
  :doc:`multilabel/LRL` or :doc:`multilabel/CE`.
* Are the probabilities accurate? Use :doc:`multilabel/BCE` or
  :doc:`multilabel/BSL`. Each label is a separate binary event.

The distinction between label-wise and sample-wise evaluation is discussed
in :cite:`zhang2014multilabel,wu2017unified`.

Indicator matrices and scores
-----------------------------

Use a two-dimensional array with shape ``(n_samples, n_labels)``, including
for a single sample. The same column represents the same label in both arrays.
Each target is 0 or 1. The optional ``labels`` sequence names the columns in
their existing order. The default names are integer indices starting at zero.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric(
        y_true=[[1, 1, 0], [0, 0, 1]],
        y_pred=[[0.9, 0.4, 0.1], [0.2, 0.1, 0.8]],
        labels=["rain", "wind", "sun"],
    )
    print(metric.AS())  # 0.5
    print(metric.F1S(average=None))  # {'rain': 1.0, 'wind': 0.0, 'sun': 1.0}
    print(metric.AS(threshold=[0.5, 0.4, 0.5]))  # 1.0
    print(metric.LRAP())  # 1.0

Decision metrics predict a positive label when its score is at least
``threshold`` (default 0.5). Set a single number or one per label.
Choose thresholds on validation data. Each method can override the
instance's data, label names and applicable parameters for one call.

Ranking, AP and ROC AUC use the original finite scores. The two probability
losses require values in [0, 1]. Each column is independent, so the row sum
can exceed 1. In the example the ranking is perfect despite the missed
wind prediction at the default cutoff.

Label collections and sparse data
---------------------------------

For hard decisions, use SciPy sparse binary indicators, or specify
``input_format="labels"`` and supply one collection of unique string or
integer IDs per sample. Both representations support the set metrics,
binary contingency measures and confusion matrices. Ranking and probability
metrics require dense targets and scores.

.. code-block:: python

    from permetrics import MultiLabelMetric

    tags = MultiLabelMetric(
        [{"python", "testing"}, set()], [{"python"}, set()],
        input_format="labels", labels=["python", "testing", "docs"],
    )
    print(tags.AS())  # 0.5
    print(tags.CM().shape)  # (3, 2, 2)
    print(tags.CM(samplewise=True).shape)  # (2, 2, 2)

By default the vocabulary is the sorted union of true and predicted IDs,
with integers before strings. Pass an ordered ``labels`` sequence to include
unseen labels, compare models on the same vocabulary or represent an
entirely empty batch of label sets. Each ID must occur in that vocabulary.
Sparse and collection inputs already express binary decisions, so their
thresholds must lie in (0, 1].

Averages and weights
--------------------

For precision, recall, F-scores, Jaccard, specificity, NPV, balanced
accuracy, geometric mean, MCC, kappa, AP and ROC AUC, choose ``average``.

.. list-table::
   :header-rows: 1

   * - Setting
     - Computation
   * - ``"macro"`` (default)
     - Compute each label separately and give all labels equal weight.
   * - ``"weighted"``
     - Average label scores in proportion to true positive-label support (TP + FN).
   * - ``"micro"``
     - Pool all sample-label decisions or score pairs before computing the measure.
   * - ``"samples"``
     - Compute one score per sample, then average the scores.
   * - ``None``
     - Return a dictionary in label order.

Pass ``sample_weight`` to weight rows. Weights must be finite and
non-negative, with at least one positive entry. A weighted macro score
still treats each label equally after applying the sample weights.
For set, ranking and probability measures, ``multi_output="raw_values"``
returns the unweighted row scores in input order.

``CM()`` returns one matrix per label with rows for actual outcomes and
columns for predicted outcomes. Its entries are ``[[TN, FP], [FN, TP]]``.
Use ``CM(samplewise=True)`` for a matrix per sample.

Undefined scores and ties
-------------------------

* Undefined binary ratios, AP without positives, AUC without both outcomes
  and support-weighted averages without support use ``zero_division``
  (0 by default, optionally 1). An exact match of two empty sets scores 1.
* Empty targets have LRAP 1, ranking loss 0, coverage 0 and one-error 1.
  Their top-k recall and nDCG are 0. LRAP and sample-averaged AP therefore
  differ for empty targets under the default AP convention.
* LRAP, AP and coverage include the full group of equal scores.
  Ranking loss counts tied positive-negative pairs as errors.
  ROC AUC gives them half credit. One-error, precision at k and recall at k
  keep column order for ties. NDCG averages tied gains before truncation.

All multi-label metrics
-----------------------

Use the short or long method names with ``get_metric_by_name``,
``get_metrics_by_list_names`` and ``get_metrics_by_dict``.
Use ``MultiLabelMetric.get_support("all", verbose=False)`` for metadata.

.. list-table::
   :header-rows: 1
   :widths: 60 22 18

   * - Name
     - Range
     - Optimize
   * - :doc:`multilabel/AS`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/ZOL`
     - [0, 1]
     - Minimize
   * - :doc:`multilabel/HML`
     - [0, 1]
     - Minimize
   * - :doc:`multilabel/HAS`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/PS`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/RS`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/F1S`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/F2S`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/FBS`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/JSI`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/SS`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/NPV`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/BAS`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/GMS`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/MCC`
     - [-1, 1]
     - Maximize
   * - :doc:`multilabel/CKS`
     - [-1, 1]
     - Maximize
   * - :doc:`multilabel/LRAP`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/LRL`
     - [0, 1]
     - Minimize
   * - :doc:`multilabel/CE`
     - [0, +inf)
     - Minimize
   * - :doc:`multilabel/OE`
     - [0, 1]
     - Minimize
   * - :doc:`multilabel/P`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/R`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/NDCG`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/APS`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/AUC`
     - [0, 1]
     - Maximize
   * - :doc:`multilabel/BCE`
     - [0, +inf)
     - Minimize
   * - :doc:`multilabel/BSL`
     - [0, 1]
     - Minimize

.. toctree::
   :hidden:

   multilabel/AS
   multilabel/ZOL
   multilabel/HML
   multilabel/HAS
   multilabel/PS
   multilabel/RS
   multilabel/F1S
   multilabel/F2S
   multilabel/FBS
   multilabel/JSI
   multilabel/SS
   multilabel/NPV
   multilabel/BAS
   multilabel/GMS
   multilabel/MCC
   multilabel/CKS
   multilabel/LRAP
   multilabel/LRL
   multilabel/CE
   multilabel/OE
   multilabel/P
   multilabel/R
   multilabel/NDCG
   multilabel/APS
   multilabel/AUC
   multilabel/BCE
   multilabel/BSL
