RS - Recall
===========

What fraction of positive labels did the model find?
Use ``recall_score()`` or ``RS()``.

.. math::

    R = \frac{TP}{TP+FN}

With no true positives in the target set, the ratio uses ``zero_division``.
In the example, the model finds two of the three true labels. See
:doc:`PS` and :cite:`wu2017unified`.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1]])
    print(round(metric.RS(average="micro"), 4))  # 0.6667

See :doc:`../multilabel` for input formats, averaging and sample weights.
