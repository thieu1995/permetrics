Reinforcement Learning Metrics
==============================

Use ``ReinforcementMetric`` to summarize completed episodes, compare policies
across tasks or estimate a policy's return from logged discrete actions. The
evaluator works on recorded values without running an environment or a model.

Episodes and return distributions
---------------------------------

Supply one list of step rewards for one episode, or one row per episode.
Rows may have different lengths. A flat list such as ``[1, 2, 3]`` is one
three-step episode. For three independent one-step episodes use
``[[1], [2], [3]]``. Do not pad shorter episodes with zeros when measuring
lengths or reward per step. Only observed rewards are counted, including in
truncated runs. No future value is added.

For :math:`n` episodes with lengths :math:`T_i`, the return is
:math:`G_i(\gamma)=\sum_{t=0}^{T_i-1}\gamma^t r_{it}`. The first step has
weight one. ``episode_returns()`` returns one value per episode using the
configured ``gamma`` (default 1). ``episode_lengths()`` returns the lengths.
DR and off-policy estimates use the configured discount. ER, RPS, success
thresholds and dispersion measures use the undiscounted totals.

For SR supply ``successes`` or call ``SR(threshold=...)`` for an inclusive
return threshold. An explicit threshold overrides stored flags. Supply only
one of these two options per call.

:math:`Q` denotes the linearly interpolated empirical quantile and :math:`d`
is ``ddof``, zero by default. IQR and MAD measure dispersion. Interpret a small
spread alongside the level of returns :cite:`chan2020reliability`. CVAR measures
the mean return in the worst ``alpha`` share (default 0.1). The order statistics
:math:`G_{(i)}` are ascending. If the share cuts through a return, only the
required fraction contributes. An integer tail size omits the boundary term.

Runs and tasks
--------------

For benchmark summaries pass ``scores`` with one row per run and one column per
task, or a vector for multiple runs of one task. If omitted, the undiscounted
returns become single-task scores. Scores should be comparable across tasks,
with larger values preferred. For :math:`A` runs and :math:`K` tasks there are
:math:`N=AK` scores :math:`s_{aj}`. Use NS with shared or task-specific anchors
:math:`l_j,h_j`. Scores outside the reference range can fall below zero or exceed
one. NS does not change the stored scores.

MEAN and MEDIAN summarize task means :math:`\bar s_j`. IQM trims the pooled
scores. POI compares all pairs of independent runs within each task against
a ``baseline`` matrix :math:`u` with :math:`B` runs :cite:`agarwal2021precipice`.
The task columns must match but the number of runs may differ. PROFILE returns
a scalar for a scalar ``thresholds`` value (default 1), or a vector in the order
of the supplied thresholds. It uses strict exceedance.

.. code-block:: python

    from permetrics import ReinforcementMetric

    metric = ReinforcementMetric(scores=[[1, 2], [3, 4]], baseline=[[1, 3]])
    print(metric.IQM())  # 2.5
    print(metric.POI())  # 0.625
    print(metric.PROFILE(thresholds=[1, 3]).tolist())  # [0.75, 0.25]

Logged actions and off-policy estimates
---------------------------------------

Supply the probabilities assigned to each observed action under the behavior
policy :math:`b` and the target policy :math:`p` :cite:`thomas2016evaluation`.
Use the same episode boundaries and step ordering as ``rewards``. These inputs
are the probabilities of chosen actions, not complete vectors over actions.
Behavior probabilities must be positive. The behavior policy must cover every
action the target can take. The evaluator cannot check coverage of unobserved
actions from the log.

.. math::

    w_{it}=\prod_{k=0}^{t}\frac{p_{ik}}{b_{ik}}, \qquad w_i=w_{i,T_i-1}

TIS and WIS weight entire episodes. PDIS and WPDIS use prefix weights.
When episodes end at different times, WPDIS retains each final weight in later
denominators with zero subsequent reward. This corresponds to an absorbing
terminal state. The implementation uses log ratios. An action assigned zero
target probability eliminates its current and later weights. WIS, WPDIS and
ESS raise ``ValueError`` for a required zero denominator. ESS uses final weights
and can be calculated from probabilities alone. A small ESS indicates that a
few trajectories dominate the estimate.

.. code-block:: python

    from permetrics import ReinforcementMetric

    metric = ReinforcementMetric(
        [[1, 2], [3, 4]], gamma=0.5,
        behavior_probs=[[0.5, 1], [1, 1]],
        target_probs=[[1, 0.5], [0.5, 1]],
    )
    print(round(metric.TIS(), 5))  # 2.25
    print(round(metric.PDIS(), 5))  # 2.75
    print(round(metric.ESS(), 5))  # 1.8

Worked example
--------------

The four episode totals are 3, 4, 0 and 6. Discounting restarts at every episode.

.. code-block:: python

    from permetrics import ReinforcementMetric

    rewards = [[1, 2], [4], [-1, 1], [1, 2, 3]]
    metric = ReinforcementMetric(rewards, gamma=0.5, successes=[1, 1, 0, 1])
    print(round(metric.ER(), 5))  # 3.25
    print(round(metric.DR(), 5))  # 2.0625
    print(round(metric.RPS(), 5))  # 1.625
    print(round(metric.SR(), 5))  # 0.75

Metric reference
----------------

Use ``ReinforcementMetric.get_support("all", verbose=False)`` for ranges and names.


Episode rewards and lengths
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`ER <reinforcement/ER>`
     - Mean episode return
     - Higher is better
   * - :doc:`DR <reinforcement/DR>`
     - Mean discounted return
     - Higher is better
   * - :doc:`RPS <reinforcement/RPS>`
     - Reward per step
     - Higher is better
   * - :doc:`EL <reinforcement/EL>`
     - Mean episode length
     - Task dependent
   * - :doc:`SR <reinforcement/SR>`
     - Success rate
     - Higher is better

Return distribution
^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`MEDR <reinforcement/MEDR>`
     - Median return
     - Higher is better
   * - :doc:`RSTD <reinforcement/RSTD>`
     - Return standard deviation
     - Lower means less dispersion
   * - :doc:`IQR <reinforcement/IQR>`
     - Return interquartile range
     - Lower means less dispersion
   * - :doc:`MAD <reinforcement/MAD>`
     - Return median absolute deviation
     - Lower means less dispersion
   * - :doc:`QR <reinforcement/QR>`
     - Return quantile
     - Higher is better
   * - :doc:`CVAR <reinforcement/CVAR>`
     - Lower-tail conditional value at risk
     - Higher is better

Benchmark scores
^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`MEAN <reinforcement/MEAN>`
     - Aggregate mean
     - Higher is better
   * - :doc:`MEDIAN <reinforcement/MEDIAN>`
     - Aggregate median
     - Higher is better
   * - :doc:`IQM <reinforcement/IQM>`
     - Interquartile mean
     - Higher is better
   * - :doc:`POI <reinforcement/POI>`
     - Probability of improvement
     - Higher is better
   * - :doc:`PROFILE <reinforcement/PROFILE>`
     - Performance profile
     - Higher is better
   * - :doc:`NS <reinforcement/NS>`
     - Normalized score
     - Higher is better

Off-policy estimates
^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`TIS <reinforcement/TIS>`
     - Trajectory-wise importance sampling
     - Higher is better
   * - :doc:`WIS <reinforcement/WIS>`
     - Weighted importance sampling
     - Higher is better
   * - :doc:`PDIS <reinforcement/PDIS>`
     - Per-decision importance sampling
     - Higher is better
   * - :doc:`WPDIS <reinforcement/WPDIS>`
     - Weighted per-decision importance sampling
     - Higher is better
   * - :doc:`ESS <reinforcement/ESS>`
     - Effective sample size
     - Weight concentration diagnostic

.. toctree::
   :hidden:

   reinforcement/ER
   reinforcement/DR
   reinforcement/RPS
   reinforcement/EL
   reinforcement/SR
   reinforcement/MEDR
   reinforcement/RSTD
   reinforcement/IQR
   reinforcement/MAD
   reinforcement/QR
   reinforcement/CVAR
   reinforcement/MEAN
   reinforcement/MEDIAN
   reinforcement/IQM
   reinforcement/POI
   reinforcement/PROFILE
   reinforcement/NS
   reinforcement/TIS
   reinforcement/WIS
   reinforcement/PDIS
   reinforcement/WPDIS
   reinforcement/ESS
