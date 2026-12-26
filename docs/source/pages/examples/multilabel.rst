Multi-label Classification Metrics
==================================

A sample can carry multiple tags. Each column represents one tag.
In the first row below, both labels are correct but only one reaches the
default threshold of 0.5.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 1], [0, 1]], [[0.8, 0.4], [0.1, 0.9]])
    print(metric.subset_accuracy_score())  # 0.5
    print(metric.HML())  # 0.25
    print(metric.F1S(average="micro"))  # 0.8
    print(metric.AS(threshold=[0.5, 0.4]))  # 1.0

To evaluate named sets directly, specify a fixed vocabulary when
comparing models so that the Hamming loss denominator stays constant.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric(input_format="labels", labels=["rock", "pop", "jazz"])
    print(metric.AS([{"rock", "pop"}, set()], [{"pop"}, set()]))  # 0.5

See :doc:`/pages/multilabel` for decision, probability and ranking metrics.
