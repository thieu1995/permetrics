Distribution Metrics
====================

Compare discrete probability masses, aligned histograms or samples
on a real line. Use a mass-based comparison for named categories and
an ordered distance when moving between positions has a physical cost.

Counts and probabilities
------------------------

Provide two nonnegative vectors in the same bin order. Counts can have
different totals. The default divides each vector by its own total.
Set ``normalize=False`` to require probability vectors that already
sum to one. A matrix represents multiple comparisons, one per row.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([2, 1, 1], [1, 1, 2], base=2)
    print(round(metric.KLD(), 4))  # 0.25
    print(metric.TVD())  # 0.25
    print(metric.HI())  # 0.75

For several rows, ``multi_output="raw_values"`` returns one score per
row. Use ``"uniform_average"`` for the mean or supply nonnegative relative
weights. Zero-weight rows are excluded even when their divergence is
infinite. Neither input is modified.

Information and overlap
-----------------------

In the formulas p is the normalized reference and q the comparison.
The default logarithm is natural. Choose ``base=2`` to report information
in bits. The Bhattacharyya distance always uses the natural logarithm.
Use :doc:`distribution/JSDIST` for the square root of the Jensen-Shannon
divergence :cite:`fuglede2004jensen`. For further definitions see
:cite:`cha2007survey`.

No smoothing is added. A zero probability in p contributes zero to
cross entropy and forward KL. A positive mass in p with zero mass in q
makes forward KL, cross entropy and Pearson divergence infinite.
Jensen-Shannon divergence stays finite even for disjoint supports.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([[1, 0], [1, 1]], [[0, 1], [2, 2]], base=2)
    print(metric.JSD().tolist())  # [1.0, 0.0]
    print(metric.KLD().tolist())  # [inf, 0.0]
    print(metric.KLD(multi_output=[0, 1]))  # 0.0

Samples and ordered support
---------------------------

``from_samples(x, y)`` forms empirical probabilities over the union of
observed values. Sample sizes may differ. If almost all observations
are distinct, raw KL often becomes infinite. Use a common histogram
partition or a distance between empirical cumulative distributions.

.. code-block:: python

    from permetrics import DistributionMetric

    empirical = DistributionMetric.from_samples([1, 1, 4], [4, 4, 4, 4])
    print(empirical.WD())  # 2.0
    print(round(empirical.KS(), 4))  # 0.6667

    counts = DistributionMetric([1, 0, 0], [0, 0, 1])
    print(counts.WD())  # 2.0
    print(counts.WD(support=[0, 1, 10]))  # 10.0

For WD, ED and KS, the optional ``support`` assigns a distinct real
coordinate to each bin. The default positions are consecutive integers
starting at zero. After sorting the m coordinates, :math:`F_i` and
:math:`G_i` are the cumulative probabilities through position :math:`x_i`.
The distances use a shared support for all rows. KS returns the statistic
only. No hypothesis tests are performed.

Metric reference
----------------

Use ``DistributionMetric.get_support("all", verbose=False)`` for the
metric names and their ranges. Each link gives a formula and a runnable example.

Information measures
^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`KLD <distribution/KLD>`
     - Kullback-Leibler Divergence
     - Lower is better
   * - :doc:`RKLD <distribution/RKLD>`
     - Reverse Kullback-Leibler Divergence
     - Lower is better
   * - :doc:`JD <distribution/JD>`
     - Jeffreys Divergence
     - Lower is better
   * - :doc:`JSD <distribution/JSD>`
     - Jensen-Shannon Divergence
     - Lower is better
   * - :doc:`JSDIST <distribution/JSDIST>`
     - Jensen-Shannon Distance
     - Lower is better
   * - :doc:`CE <distribution/CE>`
     - Cross Entropy
     - Lower is better

Probability overlap and divergences
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`TVD <distribution/TVD>`
     - Total Variation Distance
     - Lower is better
   * - :doc:`HI <distribution/HI>`
     - Histogram Intersection
     - Higher is better
   * - :doc:`BC <distribution/BC>`
     - Bhattacharyya Coefficient
     - Higher is better
   * - :doc:`BD <distribution/BD>`
     - Bhattacharyya Distance
     - Lower is better
   * - :doc:`HD <distribution/HD>`
     - Hellinger Distance
     - Lower is better
   * - :doc:`TD <distribution/TD>`
     - Triangular Discrimination
     - Lower is better
   * - :doc:`CHI2 <distribution/CHI2>`
     - Pearson Chi-Square Divergence
     - Larger deviations from independence

Vector distances and similarity
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`L1 <distribution/L1>`
     - Manhattan Distance
     - Lower is better
   * - :doc:`L2 <distribution/L2>`
     - Euclidean Distance
     - Lower is better
   * - :doc:`LINF <distribution/LINF>`
     - Chebyshev Distance
     - Lower is better
   * - :doc:`CAN <distribution/CAN>`
     - Canberra Distance
     - Lower is better
   * - :doc:`COS <distribution/COS>`
     - Cosine Similarity
     - Higher is better

Ordered distances
^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`WD <distribution/WD>`
     - Wasserstein Distance
     - Lower is better
   * - :doc:`KS <distribution/KS>`
     - Kolmogorov-Smirnov Distance
     - Lower is better
   * - :doc:`ED <distribution/ED>`
     - Energy Distance
     - Lower is better

.. toctree::
   :hidden:

   distribution/KLD
   distribution/RKLD
   distribution/JD
   distribution/JSD
   distribution/JSDIST
   distribution/CE
   distribution/TVD
   distribution/HI
   distribution/BC
   distribution/BD
   distribution/HD
   distribution/TD
   distribution/CHI2
   distribution/L1
   distribution/L2
   distribution/LINF
   distribution/CAN
   distribution/COS
   distribution/WD
   distribution/KS
   distribution/ED
