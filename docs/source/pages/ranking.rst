Ranking Metrics
===============

Use ``RankingMetric`` to evaluate ordered results for a search query, a user
or another group of candidates. A rank of 1 means the first result.
The evaluator computes each query's score independently before averaging.
For example, a relevant document at rank 1 and another query's first
relevant document at rank 2 give MRR of 0.75.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([[1, 0, 1], [0, 1]], [[0.9, 0.6, 0.2], [0.8, 0.4]])
    print(metric.MRR())  # 0.75
    print(metric.R(k=2, multi_output="raw_values"))  # [0.5 1. ]
    print(metric.R(k=2, multi_output=[3, 1]))  # 0.625

Choosing a measure
------------------

* Use :doc:`ranking/MRR` when the first useful answer matters, or
  :doc:`ranking/HR` to check if any hit was visible on the first page.
* Use :doc:`ranking/R` for candidate generation and :doc:`ranking/MAP`
  for ordering multiple relevant documents.
* Use :doc:`ranking/NDCG` to reward highly relevant results near the top.
  :doc:`ranking/ERR` models a user stopping after a satisfactory result.
* Use :doc:`ranking/BPREF` when many retrieved documents have no judgments.
* Use :doc:`ranking/OPA`, :doc:`ranking/KTAU` or :doc:`ranking/SCC` to
  compare orderings of the complete set of scored candidates.

Input formats
-------------

**Scores** (default). Align each non-negative grade in ``y_true`` with a
finite model score in ``y_pred``. Higher scores rank first. Use a vector
for one query, or a matrix or list of non-empty rows for multiple queries.
Candidate counts can vary between queries. Each pair of rows must have the
same length. The supplied candidates define the entire comparison pool.

**Items** (``input_format="items"``). Pass a list of relevant IDs or a
dictionary of grades as ``y_true``. Pass retrieved IDs in rank order as
``y_pred``. IDs must be unique strings or integers within each list.
Use nested lists for multiple queries, with an empty result list for a
query that returned nothing. An omitted relevant ID still contributes to
the recall denominator and ideal DCG. An unknown ID gets grade zero.
For BPREF, a dictionary distinguishes unjudged IDs from judged negatives.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric({"a": 3, "b": 1, "c": 0}, ["x", "b"], input_format="items")
    print(metric.P(k=2))  # 0.5
    print(metric.R(k=2))  # 0.5
    print(metric.MRR(relevance_threshold=2))  # 0.0

ARP, OPA, AUC, KTAU and SCC require scores for all candidates.
For classifier scores with a single target class per sample, see
:doc:`classification/APS` and :doc:`classification/TKAS`.

Cutoffs, ties and aggregation
-----------------------------

* A positive integer ``k`` limits the results inspected. The default
  ``k=None`` uses the full list. Precision at an explicit cutoff divides
  by k even for short lists. Recall always uses the full relevant count.
* Binary measures use grades at least ``relevance_threshold`` (default 1).
  Grade-based measures use the original values. Set ``gain="exponential"``
  for exponential gain in CG, DCG or NDCG. Linear gain is the default.
* Binary retrieval measures and ERR keep the input order for equal scores.
  CG, DCG and NDCG average gains across the entire tied block before cutting
  the list, including items across the cutoff :cite:`mcsherry2008ties`.
  Pass ``ignore_ties=True`` to keep input order for these measures too.
  Complete-list measures describe their tie rules on their individual pages.
* ``multi_output="uniform_average"`` gives every query equal weight.
  Pass ``"raw_values"`` for a NumPy vector, or a sequence of non-negative
  weights for a normalized weighted mean. Zero weights exclude those queries.
* Undefined query scores use ``finite_value=0.0`` before aggregation.
  Set ``force_finite=False`` to preserve NaN. A query with no relevant
  items has undefined recall, AP and R-precision. A missing hit contributes
  zero to hit rate and reciprocal rank. Zero ideal gain makes NDCG undefined.
* Supply new data, output options or a binary relevance threshold to a
  method to override the corresponding instance defaults for that call.
  Use ``RankingMetric.get_support("all", verbose=False)`` to inspect metadata.

All ranking metrics
-------------------

.. list-table::
   :header-rows: 1
   :widths: 60 22 18

   * - Name
     - Range
     - Optimize
   * - :doc:`ranking/P`
     - [0, 1]
     - Maximize
   * - :doc:`ranking/R`
     - [0, 1]
     - Maximize
   * - :doc:`ranking/F1`
     - [0, 1]
     - Maximize
   * - :doc:`ranking/HR`
     - [0, 1]
     - Maximize
   * - :doc:`ranking/RP`
     - [0, 1]
     - Maximize
   * - :doc:`ranking/MAP`
     - [0, 1]
     - Maximize
   * - :doc:`ranking/MRR`
     - [0, 1]
     - Maximize
   * - :doc:`ranking/IP`
     - [0, 1]
     - Maximize
   * - :doc:`ranking/IAP`
     - [0, 1]
     - Maximize
   * - :doc:`ranking/BPREF`
     - [0, 1]
     - Maximize
   * - :doc:`ranking/RBP`
     - [0, 1]
     - Maximize
   * - :doc:`ranking/CG`
     - [0, +inf)
     - Maximize
   * - :doc:`ranking/DCG`
     - [0, +inf)
     - Maximize
   * - :doc:`ranking/NDCG`
     - [0, 1]
     - Maximize
   * - :doc:`ranking/ERR`
     - [0, 1]
     - Maximize
   * - :doc:`ranking/ARP`
     - [1, +inf)
     - Minimize
   * - :doc:`ranking/OPA`
     - [0, 1]
     - Maximize
   * - :doc:`ranking/AUC`
     - [0, 1]
     - Maximize
   * - :doc:`ranking/KTAU`
     - [-1, 1]
     - Maximize
   * - :doc:`ranking/SCC`
     - [-1, 1]
     - Maximize

.. toctree::
   :hidden:

   ranking/P
   ranking/R
   ranking/F1
   ranking/HR
   ranking/RP
   ranking/MAP
   ranking/MRR
   ranking/IP
   ranking/IAP
   ranking/BPREF
   ranking/RBP
   ranking/CG
   ranking/DCG
   ranking/NDCG
   ranking/ERR
   ranking/ARP
   ranking/OPA
   ranking/AUC
   ranking/KTAU
   ranking/SCC
