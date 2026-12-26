R - Recall at k
===============

How many of the true labels appear among the first k predictions?
Use ``recall_at_k()`` or ``R()``.

.. math::

    R_i@k = \frac{|Y_i \cap T_{i,k}|}{|Y_i|}

T contains the k highest-scoring labels. Equal scores retain column order.
Empty targets score zero. The default k is 1. See :doc:`../ranking/R`.
For thresholded decisions see :doc:`RS`.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 0, 1]], [[0.9, 0.6, 0.3]])
    print(round(metric.R(k=2), 4))  # 0.5

See :doc:`../multilabel` for input formats, averaging and sample weights.
