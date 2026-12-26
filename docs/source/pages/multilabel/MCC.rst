MCC - Matthews Correlation Coefficient
======================================

Measure correlation between true and predicted binary decisions.
Use ``matthews_correlation_coefficient()`` or ``MCC()``.

.. math::

    MCC = \frac{TP\,TN-FP\,FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}

MCC uses all four contingency counts :cite:`chicco2020advantages`.
The range is -1 to 1. A constant target or prediction yields a zero
denominator and uses ``zero_division``.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1], [1], [0], [0]], [[1], [0], [0], [0]])
    print(round(metric.MCC(), 4))  # 0.5774

See :doc:`../multilabel` for input formats, averaging and sample weights.
