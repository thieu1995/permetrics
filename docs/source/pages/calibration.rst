Calibration Metrics
===================

Use ``CalibrationMetric`` to check probabilistic predictions :cite:`guo2017calibration`.
Reliability diagrams compare average confidence and observed frequency. Brier
and log scores also depend on how well the predictions discriminate events.

Binary and multiclass inputs
-----------------------------

For a probability vector, supply binary labels. For a matrix, rows must sum to
one and columns follow class indices starting at zero. Targets may be class
indices or one-hot rows. The default ``mode="auto"`` compares positive-class
probabilities to binary outcomes for vectors. For matrices it compares maximum
probability to correctness of the first highest-scoring class. Set ``mode="positive"``
or ``"top_label"`` to control the binary convention explicitly.

``calibration_curve(return_counts=True)`` returns observed frequencies :math:`a_b`,
mean confidences :math:`c_b` and counts for occupied bins. Divide the counts by
the sample size to obtain :math:`w_b`. Use ``strategy="uniform"`` for equal widths
or ``"quantile"`` for percentile edges. Edge ties go to the lower bin. Zero is
included and empty bins are omitted. SCE and ACE instead inspect every class
:cite:`nixon2019calibration`. SCE uses uniform widths. ACE splits the stably
sorted probabilities into groups of nearly equal size, up to one per observation.

Scoring rules
-------------

BS uses a single positive probability for a vector and sums over all class
columns for a matrix. A two-column binary matrix thus gives twice the vector BS.
BSS raises ``ValueError`` on constant labels because the empirical baseline
error vanishes. NLL floors the observed-class probability at machine epsilon.

REL, RES and UNC use the selected binary event and its mean :math:`\bar a`
:cite:`murphy1973partition`. Their combination equals BBS, the score of bin
means. Individual probabilities in a bin can differ, so BBS may differ from BS.

Worked example
--------------

Compare probability errors before and after binning.

.. code-block:: python

    from permetrics import CalibrationMetric

    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    print(round(metric.ECE(), 5))  # 0.25
    print(round(metric.MCE(), 5))  # 0.3
    print(round(metric.BS(), 5))  # 0.15
    print(round(metric.BBS(), 5))  # 0.19

Metric reference
----------------

Use ``CalibrationMetric.get_support("all", verbose=False)`` for ranges and names.

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`ECE <calibration/ECE>`
     - Expected calibration error
     - Lower is better
   * - :doc:`MCE <calibration/MCE>`
     - Maximum calibration error
     - Lower is better
   * - :doc:`RMSCE <calibration/RMSCE>`
     - Root mean squared calibration error
     - Lower is better
   * - :doc:`BIAS <calibration/BIAS>`
     - Calibration bias
     - Closest to zero
   * - :doc:`SCE <calibration/SCE>`
     - Static calibration error
     - Lower is better
   * - :doc:`ACE <calibration/ACE>`
     - Adaptive calibration error
     - Lower is better
   * - :doc:`BS <calibration/BS>`
     - Brier score
     - Lower is better
   * - :doc:`BSS <calibration/BSS>`
     - Brier skill score
     - Higher is better
   * - :doc:`NLL <calibration/NLL>`
     - Negative log likelihood
     - Lower is better
   * - :doc:`REL <calibration/REL>`
     - Reliability
     - Lower is better
   * - :doc:`RES <calibration/RES>`
     - Resolution
     - Higher is better
   * - :doc:`UNC <calibration/UNC>`
     - Uncertainty
     - Descriptive
   * - :doc:`BBS <calibration/BBS>`
     - Binned Brier score
     - Lower is better

.. toctree::
   :hidden:

   calibration/ECE
   calibration/MCE
   calibration/RMSCE
   calibration/BIAS
   calibration/SCE
   calibration/ACE
   calibration/BS
   calibration/BSS
   calibration/NLL
   calibration/REL
   calibration/RES
   calibration/UNC
   calibration/BBS
