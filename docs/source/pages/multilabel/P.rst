P - Precision at k
==================

How many of the k displayed labels are relevant?
Use ``precision_at_k()`` or ``P()``.

.. math::

    P_i@k = \frac{|Y_i \cap T_{i,k}|}{k}

T is the set of k highest-scoring labels, preserving column order for ties.
Use an integer k from 1 through the label count. The default is 1. See
:doc:`../ranking/P` and the `Extreme Classification Repository <https://manikvarma.org/downloads/XC/XMLRepository.html>`_.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 0, 1]], [[0.9, 0.6, 0.3]])
    print(round(metric.P(k=2), 4))  # 0.5

See :doc:`../multilabel` for input formats, averaging and sample weights.
