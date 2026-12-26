PS - Precision
==============

Among predicted positives, what fraction is correct?
Use ``precision_score()`` or ``PS()``.

.. math::

    P = \frac{TP}{TP+FP}

With no positive predictions the result uses ``zero_division``. This example
pools the decisions for all labels. See :doc:`RS` and :cite:`wu2017unified`.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1]])
    print(round(metric.PS(average="micro"), 4))  # 1.0

See :doc:`../multilabel` for input formats, averaging and sample weights.
