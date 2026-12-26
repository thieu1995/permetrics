NPV - Negative Predictive Value
===============================

When the model excludes a label, how often is it actually absent?
Use ``negative_predictive_value()`` or ``NPV()``.

.. math::

    NPV = \frac{TN}{TN+FN}

Use ``average=None`` to inspect individual labels. With no predicted
negatives the result uses ``zero_division``. Compare :doc:`SS`, which
conditions on the true negatives and false positives.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1], [1], [0], [0]], [[1], [0], [0], [0]])
    print(round(metric.NPV(), 4))  # 0.6667

See :doc:`../multilabel` for input formats, averaging and sample weights.
