Distribution Metrics
====================

Compare aligned histograms directly or use two independent samples. Moving a unit point mass by three units costs three in Wasserstein distance.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric.from_samples([1, 1, 1], [4, 4])
    print(metric.WD())  # 3.0
    print(metric.JSD(base=2))  # 1.0

See :doc:`/pages/distribution` for input options, formulas and examples.
