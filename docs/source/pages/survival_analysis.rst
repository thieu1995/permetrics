Survival Analysis Metrics
=========================

Use ``SurvivalAnalysisMetric`` for one event type with independent right censoring.
A high risk score predicts an earlier event. A high survival probability predicts
survival beyond a specified horizon. Keep these two scales separate.

Follow-up and comparable pairs
-------------------------------

``y_true`` contains nonnegative observed times :math:`T_i`. The corresponding
``event_observed`` flag :math:`\delta_i` is one for an event and zero for censoring.
Omitting it treats every observation as an event. For concordance, ``y_pred`` holds
one risk :math:`r_i` per subject. In a comparable pair :math:`(i,j)\in P`, subject
:math:`i` has an earlier observed event, or has an event at the time subject :math:`j`
is censored. The credit :math:`h` is one for higher risk, one half for a tie within
``tied_tol=1e-8`` and zero otherwise. No comparable pairs raises ``ValueError``.
For Cox NPLL supply log-relative hazards. Event ties use a common risk set.

Censoring and time grids
------------------------

The inverse probability weights use a reverse Kaplan-Meier estimate :math:`G` of
censoring survival :cite:`uno2011cstatistics`. At tied times events leave the risk
set before censoring. For held-out evaluation provide ``train_time`` and ``train_event``
together. Both default to the evaluation data. Use horizons within training support.
Zero or unidentifiable censoring survival raises ``ValueError``.

At time :math:`t`, cases :math:`C_t` are observed events by :math:`t` and controls
:math:`D_t` have follow-up beyond :math:`t`. Censored subjects at or before the
horizon have weight zero. Case weights are :math:`1/G(T_i)` and control weights
are :math:`1/G(t)` in :math:`W_i(t)`. Dynamic AUC needs both groups and accepts
one risk per subject or per subject and horizon. IAUC uses the evaluation
Kaplan-Meier event survival :math:`S`.

For BS and NBLL supply ``survival_probabilities`` of shape (subjects, horizons)
or pass these probabilities as ``y_pred`` to the loss method. Every row must be
nonincreasing. A single horizon also accepts a vector. BS, NBLL and AUC return a
scalar at one horizon and a vector on a grid. Log losses floor probabilities at
double precision machine epsilon. IBS and INBLL need two or more strictly
increasing times and divide the trapezoidal integral by the time span.

Worked example
--------------

The second subject leaves follow-up at time two without an observed event.

.. code-block:: python

    from permetrics import SurvivalAnalysisMetric

    metric = SurvivalAnalysisMetric(
        [1, 2, 3, 4], [4, 1, 2, 3], event_observed=[1, 0, 1, 1],
        times=[1, 3], survival_probabilities=[[0.4, 0.1], [1, 0.8], [1, 0.5], [1, 0.8]],
    )
    print(round(metric.CI(), 5))  # 0.75
    print(round(metric.IPCW(), 5))  # 0.57143
    print(metric.AUC().round(5).tolist())  # [1.0, 0.4]
    print(round(metric.IAUC(), 5))  # 0.64

Metric reference
----------------

Use ``SurvivalAnalysisMetric.get_support("all", verbose=False)`` for ranges and names.

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`CI <survival_analysis/CI>`
     - Harrell concordance index
     - Higher is better
   * - :doc:`DXY <survival_analysis/DXY>`
     - Somers' D
     - Higher is better
   * - :doc:`IPCW <survival_analysis/IPCW>`
     - Uno concordance index
     - Higher is better
   * - :doc:`NPLL <survival_analysis/NPLL>`
     - Negative Cox partial log likelihood
     - Lower is better
   * - :doc:`AUC <survival_analysis/AUC>`
     - Cumulative dynamic AUC
     - Higher is better
   * - :doc:`IAUC <survival_analysis/IAUC>`
     - Integrated AUC
     - Higher is better
   * - :doc:`BS <survival_analysis/BS>`
     - Brier score
     - Lower is better
   * - :doc:`IBS <survival_analysis/IBS>`
     - Integrated Brier score
     - Lower is better
   * - :doc:`NBLL <survival_analysis/NBLL>`
     - Negative binomial log likelihood
     - Lower is better
   * - :doc:`INBLL <survival_analysis/INBLL>`
     - Integrated negative binomial log likelihood
     - Lower is better

.. toctree::
   :hidden:

   survival_analysis/CI
   survival_analysis/DXY
   survival_analysis/IPCW
   survival_analysis/NPLL
   survival_analysis/AUC
   survival_analysis/IAUC
   survival_analysis/BS
   survival_analysis/IBS
   survival_analysis/NBLL
   survival_analysis/INBLL
