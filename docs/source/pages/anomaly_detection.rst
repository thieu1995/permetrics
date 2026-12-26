Anomaly Detection Metrics
=========================

Use ``AnomalyDetectionMetric`` for outlier scores, binary alerts and
incidents that extend over several consecutive observations.

* **Which records deserve review?** Use :doc:`anomaly_detection/PAK` for
  a fixed investigation budget or :doc:`anomaly_detection/APS` to compare
  score rankings across thresholds.
* **How many alerts were useful?** Report :doc:`anomaly_detection/PS`
  and :doc:`anomaly_detection/RS` at the operating threshold.
* **Did the detector catch each incident in time?** Pair
  :doc:`anomaly_detection/ER` with :doc:`anomaly_detection/MTTD`.
* **Did alerts cover the affected period?** Use :doc:`anomaly_detection/RF1`.
  For uncertain start or end times, evaluate a time tolerance with
  :doc:`anomaly_detection/RAUCPR` or :doc:`anomaly_detection/VUSPR`.

Inputs and operating thresholds
-------------------------------

Set ``y_true`` to 1 for anomalies and 0 for normal samples. Pass binary
alerts or finite real scores in ``y_pred``. The default decision rule is
``score >= threshold`` with a threshold of 0.5. Use ``higher_is_anomaly=False``
when smaller scores indicate more unusual samples. The rule becomes
``score <= threshold`` and rankings switch to ascending order.
For detectors that output -1 for an anomaly and +1 for a normal sample,
use this second orientation and set ``threshold=0``.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(metric.CM().tolist())  # [[3, 1], [2, 2]]
    print(metric.get_metrics_by_list_names(["RS", "ER", "MTTD"]))  # {'RS': 0.5, 'ER': 1.0, 'MTTD': 0.5}
    print(metric.RS(threshold=0.4))  # 0.75
    print(metric.RS())  # 0.5

The confusion matrix has true classes in rows and decisions in columns,
ordered as ``[[TN, FP], [FN, TP]]``. In this example two of four
anomalous samples trigger alerts, with one false alarm. Both incidents
are detected. Passing a threshold to a method changes just that call.

Ranking and selecting a cutoff
------------------------------

Curve and top-k methods use raw scores. Each distinct score contributes
one threshold, so tied samples enter the curves together. Average
precision uses the precision after each group. PR AUC interpolates
linearly between successive points. For a strict review budget, ties
are resolved by input order to select exactly k samples. Omitting k
uses the number of labeled anomalies in each column. Set k explicitly
when evaluating a fixed operational budget.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    validation = AnomalyDetectionMetric([0, 1, 0, 1], [0.2, 0.8, 0.1, 0.6])
    cutoff = validation.best_f1_threshold()
    print(cutoff)  # 0.6
    test = AnomalyDetectionMetric([1, 0, 1, 0], [0.8, 0.3, 0.4, 0.2], threshold=cutoff)
    print(test.RS())  # 0.5
    print(test.get_metrics_by_dict({"PAK": {"k": 2}, "RAK": {"k": 2}}))  # {'PAK': 1.0, 'RAK': 1.0}

``best_f1_threshold()`` chooses the strictest observed cutoff maximizing
point F1. Choose it on validation data. Evaluating :doc:`anomaly_detection/BF1`
on the test set optimizes the cutoff using test labels and can overstate
deployment performance.

Events and coverage
-------------------

Order observations by time. Each maximal contiguous run of ones forms one
event. Use separate columns or separate calls for independent streams.
Joining unrelated streams can merge events across a boundary.

An alert run intersects an event if they share at least one sample.
Event precision and recall allow multiple alert runs per event and
multiple events per run. :doc:`anomaly_detection/CF1` combines point
precision with event recall :cite:`garg2022evaluation`. Detection delay
counts samples from the first affected observation to the first in-event
alert. An alert already active at onset gives zero delay. The delay mean
excludes missed events. If none are detected, delay is infinite.

Range scores account for duration, timing and fragmentation
:cite:`tatbul2018precision`. For recall, consider each true event in turn.
For precision, consider each predicted run in turn. Within a reference
run of length L, number the positions from 1 through L.

* ``bias="flat"`` gives every position unit weight. ``"front"`` uses
  L-i+1, ``"back"`` uses i and ``"middle"`` uses the smaller of those two.
* The overlap fraction :math:`\omega` is the covered weight divided by
  the total weight of the run. Let c count the intersecting runs on the
  opposite side. With ``cardinality="reciprocal"``, multiply the fraction
  by :math:`\gamma(c)=1/\max(1,c)`. Use ``"one"`` to disable this penalty.
* ``alpha`` in [0, 1] sets the weight for any overlap. At zero, the default,
  the result depends on the weighted overlap and cardinality. At one, it
  equals the corresponding event score. For RF1 and RFBS set
  ``precision_alpha`` and ``precision_bias`` separately for the precision side.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric([1, 1, 1, 1, 1], [1, 0, 1, 0, 0])
    print(metric.ER())  # 1.0
    print(metric.RR(cardinality="one"))  # 0.4
    print(metric.RR())  # 0.2

The detector finds the event but covers just two of its five samples.
The two disjoint runs halve the range recall under reciprocal cardinality.

Point adjustment
----------------

Point adjustment can reward a single alert with credit for the entire
event :cite:`kim2022rigorous`. The PA%K methods fill an event if the
percentage of its samples already flagged is **strictly greater** than k.
Otherwise they retain the original alerts. False positives outside events
are unchanged. Here k is a percentage from 0 to 100. Only the adjusted
metrics apply this rule.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric([0, 1, 1, 1, 1, 0], [0, 1, 0, 0, 0, 0])
    print(metric.F1S())  # 0.4
    print(metric.PAF1(k=0))  # 1.0
    print(metric.PAF1(k=25))  # 0.4
    print(metric.AUPAF1())  # 0.55

Report the original F1 alongside any adjusted result. AUPAF1 integrates
the step function exactly between successive percentages of event coverage.

Time tolerance and buffered curves
----------------------------------

Range AUC and VUS extend the labels around an incident
:cite:`paparrizos2022volume`. PerMetrics uses symmetric linear slopes
as in the default `TimeEval implementation <https://timeeval.readthedocs.io/en/stable/api/timeeval.metrics.html>`_.
At integer width b, the radius on each side is :math:`r=\lfloor b/2\rfloor`.
An anomalous sample has weight one. A normal sample at distance d
from the nearest anomalous sample receives weight
:math:`1-(1-1/\sqrt{2})d/r` for :math:`0<d\le r` and zero otherwise.
For radius zero, the labels remain binary. Overlapping buffers use the
larger weight and preserve separate event identities.

At a score threshold let A be the alert set, N the number of samples,
P the number of anomalous samples and w the extended weights.
Let E be the fraction of extended events containing at least one alert.

.. math::

    P_b = (P + \sum_i w_i)/2, \qquad T_b = \sum_{i\in A}w_i

    R_b = E\min(1,T_b/P_b), \qquad
    F_b = \min(1,(|A|-T_b)/(N-P_b)), \qquad
    Q_b = T_b/|A|

Range ROC AUC integrates recall R against false positive rate F.
Range PR AUC integrates precision Q against recall R. PerMetrics evaluates
**every distinct score**. Implementations that sample thresholds or merge
overlapping events may give different areas. A zero-width buffer still
uses the event hit fraction E.

The default ``buffer_size`` is the median event length rounded down.
VUS averages the areas from width zero through ``max_buffer_size``
inclusive, defaulting to twice that rounded median. For comparisons
across datasets, specify a common time tolerance in samples. Runtime
grows with the maximum width. Adjacent widths with the same radius share
the same calculation.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        [0, 1, 1, 1, 0, 1, 0, 0],
        [0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.RAUCPR(buffer_size=2), 4))  # 0.9493
    print(round(metric.VUSPR(max_buffer_size=4), 4))  # 0.9084

Multiple series and undefined scores
-------------------------------------

Use shape ``(n_samples,)`` for one series or ``(n_samples, n_series)``
for independent series. A scalar cutoff applies to all columns. A vector
sets one cutoff per column. A single series yields a float. For several
series, ``multi_output="raw_values"`` returns the scores in column order.
Use ``"uniform_average"`` for their mean or pass nonnegative relative
weights with positive total weight. Zero-weight series are excluded.
The confusion matrices and best thresholds always stay separate.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        [[0, 1], [1, 1], [1, 0], [0, 0]],
        [[0.2, 6], [0.7, 8], [0.7, 5], [0.1, 1]],
        threshold=[0.6, 7],
    )
    print(metric.MTTD().tolist())  # [0.0, 1.0]
    print(metric.MTTD(multi_output=[1, 3]))  # 0.75
    print(metric.RS(multi_output="uniform_average"))  # 0.75
    print(metric.CM().shape)  # (2, 2, 2)

Undefined ratios use ``zero_division=0`` by default, with 1 as the other
choice. Examples include precision with no alerts, recall with no
anomalies and ROC AUC with only one class. If there are no anomalies,
PR areas and average precision also use this setting. With only anomalies
they are 1. MTTD uses positive infinity when there is no detected event.

Metric reference
----------------

Each page gives the formula and a runnable example. For a machine-readable
list use ``AnomalyDetectionMetric.get_support("all", verbose=False)``.

Point decisions
^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`AS <anomaly_detection/AS>`
     - Accuracy
     - Higher is better
   * - :doc:`PS <anomaly_detection/PS>`
     - Precision
     - Higher is better
   * - :doc:`RS <anomaly_detection/RS>`
     - Recall
     - Higher is better
   * - :doc:`F1S <anomaly_detection/F1S>`
     - F1 Score
     - Higher is better
   * - :doc:`FBS <anomaly_detection/FBS>`
     - F-beta Score
     - Higher is better
   * - :doc:`SS <anomaly_detection/SS>`
     - Specificity
     - Higher is better
   * - :doc:`FPR <anomaly_detection/FPR>`
     - False Positive Rate
     - Lower is better
   * - :doc:`FNR <anomaly_detection/FNR>`
     - False Negative Rate
     - Lower is better
   * - :doc:`BAS <anomaly_detection/BAS>`
     - Balanced Accuracy
     - Higher is better
   * - :doc:`GMS <anomaly_detection/GMS>`
     - Geometric Mean Score
     - Higher is better
   * - :doc:`MCC <anomaly_detection/MCC>`
     - Matthews Correlation Coefficient
     - Higher is better
   * - :doc:`JSI <anomaly_detection/JSI>`
     - Jaccard Similarity Index
     - Higher is better

Score curves and threshold selection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`AUC <anomaly_detection/AUC>`
     - ROC AUC
     - Higher is better
   * - :doc:`PAUC <anomaly_detection/PAUC>`
     - Standardized Partial ROC AUC
     - Higher is better
   * - :doc:`APS <anomaly_detection/APS>`
     - Average Precision
     - Higher is better
   * - :doc:`PRAUC <anomaly_detection/PRAUC>`
     - Precision-Recall AUC
     - Higher is better
   * - :doc:`BF1 <anomaly_detection/BF1>`
     - Best F1 Score
     - Higher is better

Review budgets
^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`PAK <anomaly_detection/PAK>`
     - Precision at K
     - Higher is better
   * - :doc:`RAK <anomaly_detection/RAK>`
     - Recall at K
     - Higher is better
   * - :doc:`F1K <anomaly_detection/F1K>`
     - F1 at K
     - Higher is better
   * - :doc:`LIFT <anomaly_detection/LIFT>`
     - Lift at K
     - Higher is better

Events and detection delay
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`EP <anomaly_detection/EP>`
     - Event Precision
     - Higher is better
   * - :doc:`ER <anomaly_detection/ER>`
     - Event Recall
     - Higher is better
   * - :doc:`EF1 <anomaly_detection/EF1>`
     - Event F1 Score
     - Higher is better
   * - :doc:`CF1 <anomaly_detection/CF1>`
     - Composite F1 Score
     - Higher is better
   * - :doc:`MTTD <anomaly_detection/MTTD>`
     - Mean Time to Detect
     - Lower is better

Range overlap
^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`RP <anomaly_detection/RP>`
     - Range Precision
     - Higher is better
   * - :doc:`RR <anomaly_detection/RR>`
     - Range Recall
     - Higher is better
   * - :doc:`RF1 <anomaly_detection/RF1>`
     - Range F1 Score
     - Higher is better
   * - :doc:`RFBS <anomaly_detection/RFBS>`
     - Range F-beta Score
     - Higher is better

Point adjustment
^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`PAP <anomaly_detection/PAP>`
     - Point-Adjusted Precision
     - Higher is better
   * - :doc:`PAR <anomaly_detection/PAR>`
     - Point-Adjusted Recall
     - Higher is better
   * - :doc:`PAF1 <anomaly_detection/PAF1>`
     - Point-Adjusted F1 Score
     - Higher is better
   * - :doc:`AUPAF1 <anomaly_detection/AUPAF1>`
     - Area Under the Point-Adjusted F1 Curve
     - Higher is better

Buffered curves and volumes
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`RAUCROC <anomaly_detection/RAUCROC>`
     - Range ROC AUC
     - Higher is better
   * - :doc:`RAUCPR <anomaly_detection/RAUCPR>`
     - Range PR AUC
     - Higher is better
   * - :doc:`VUSROC <anomaly_detection/VUSROC>`
     - Volume Under the ROC Surface
     - Higher is better
   * - :doc:`VUSPR <anomaly_detection/VUSPR>`
     - Volume Under the PR Surface
     - Higher is better

.. toctree::
   :hidden:

   anomaly_detection/AS
   anomaly_detection/PS
   anomaly_detection/RS
   anomaly_detection/F1S
   anomaly_detection/FBS
   anomaly_detection/SS
   anomaly_detection/FPR
   anomaly_detection/FNR
   anomaly_detection/BAS
   anomaly_detection/GMS
   anomaly_detection/MCC
   anomaly_detection/JSI
   anomaly_detection/AUC
   anomaly_detection/PAUC
   anomaly_detection/APS
   anomaly_detection/PRAUC
   anomaly_detection/BF1
   anomaly_detection/PAK
   anomaly_detection/RAK
   anomaly_detection/F1K
   anomaly_detection/LIFT
   anomaly_detection/EP
   anomaly_detection/ER
   anomaly_detection/EF1
   anomaly_detection/CF1
   anomaly_detection/MTTD
   anomaly_detection/RP
   anomaly_detection/RR
   anomaly_detection/RF1
   anomaly_detection/RFBS
   anomaly_detection/PAP
   anomaly_detection/PAR
   anomaly_detection/PAF1
   anomaly_detection/AUPAF1
   anomaly_detection/RAUCROC
   anomaly_detection/RAUCPR
   anomaly_detection/VUSROC
   anomaly_detection/VUSPR
