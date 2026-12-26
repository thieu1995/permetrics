Fairness Metrics
================

Use ``FairnessMetric`` to describe differences in binary decisions across observed
groups :cite:`hardt2016equality`. Interpret each disparity with its group sizes,
sampling uncertainty and the costs of errors in context. Equal rates alone cannot
establish that a system is fair.

Decisions and groups
--------------------

Supply binary ``y_true`` and binary labels or positive probabilities in ``y_pred``.
Predictions at or above ``threshold`` (default 0.5) count as positive. Provide a
vector of ``sensitive_features`` with at least two groups or a matrix with one row
per sample. Each distinct row becomes a tuple identifying an intersection.
Weights from ``sample_weight`` must be nonnegative and total positive within each group.

Call ``group_metrics()`` to inspect group weight and selection rate (SR). With
labels it also reports true and false positive rates (TPR, FPR), positive and
negative predictive values (PPV, NPV), accuracy (ACC) and error rate (ERR).
Demographic parity only needs predictions and group membership.

Interpreting disparity
----------------------

For group rates :math:`q_g`, the difference :math:`\Delta(q)=\max_g q_g-\min_g q_g`
is unsigned. The ratio :math:`\rho(q)=\min_g q_g/\max_g q_g` is one when all
rates are zero. No group is designated as privileged. Undefined group rates
propagate NaN by default. Set ``zero_division=0`` or ``1`` only if appropriate.

EOD compares TPR alone. EODDS takes the larger TPR or FPR gap. AAOD averages
the two gaps. TI instead measures inequality of individual benefits
:math:`b_i=1+\hat y_i-y_i` with weighted mean :math:`\bar b`. TI requires a
positive mean benefit and uses the limiting value zero for zero benefit.

Worked example
--------------

Compare the same binary decisions using selection and error rates.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    print(round(metric.DPD(), 5))  # 0.25
    print(round(metric.DPR(), 5))  # 0.66667
    print(round(metric.EOD(), 5))  # 0.5
    print(round(metric.EODDS(), 5))  # 0.5

Metric reference
----------------

Use ``FairnessMetric.get_support("all", verbose=False)`` for ranges and names.

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`DPD <fairness/DPD>`
     - Demographic parity difference
     - Lower is better
   * - :doc:`DPR <fairness/DPR>`
     - Demographic parity ratio
     - Higher is better
   * - :doc:`EOD <fairness/EOD>`
     - Equal opportunity difference
     - Lower is better
   * - :doc:`EOR <fairness/EOR>`
     - Equal opportunity ratio
     - Higher is better
   * - :doc:`FPRD <fairness/FPRD>`
     - False positive rate difference
     - Lower is better
   * - :doc:`FPRR <fairness/FPRR>`
     - False positive rate ratio
     - Higher is better
   * - :doc:`PPD <fairness/PPD>`
     - Predictive parity difference
     - Lower is better
   * - :doc:`PPR <fairness/PPR>`
     - Predictive parity ratio
     - Higher is better
   * - :doc:`ACCD <fairness/ACCD>`
     - Accuracy difference
     - Lower is better
   * - :doc:`ACCR <fairness/ACCR>`
     - Accuracy ratio
     - Higher is better
   * - :doc:`ERRD <fairness/ERRD>`
     - Error rate difference
     - Lower is better
   * - :doc:`ERRR <fairness/ERRR>`
     - Error rate ratio
     - Higher is better
   * - :doc:`NPVD <fairness/NPVD>`
     - Negative predictive value difference
     - Lower is better
   * - :doc:`NPVR <fairness/NPVR>`
     - Negative predictive value ratio
     - Higher is better
   * - :doc:`EODDS <fairness/EODDS>`
     - Equalized odds difference
     - Lower is better
   * - :doc:`EORATIO <fairness/EORATIO>`
     - Equalized odds ratio
     - Higher is better
   * - :doc:`AAOD <fairness/AAOD>`
     - Average absolute odds difference
     - Lower is better
   * - :doc:`TI <fairness/TI>`
     - Theil index
     - Lower is better

.. toctree::
   :hidden:

   fairness/DPD
   fairness/DPR
   fairness/EOD
   fairness/EOR
   fairness/FPRD
   fairness/FPRR
   fairness/PPD
   fairness/PPR
   fairness/ACCD
   fairness/ACCR
   fairness/ERRD
   fairness/ERRR
   fairness/NPVD
   fairness/NPVR
   fairness/EODDS
   fairness/EORATIO
   fairness/AAOD
   fairness/TI
