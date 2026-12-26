LRL - Label Ranking Loss
========================

What fraction of positive-negative label pairs are incorrectly ordered?
Use ``label_ranking_loss()`` or ``LRL()``.

.. math::

    LRL_i = \frac{\sum_{j\in Y_i}\sum_{l\notin Y_i}
    \mathbf{1}\{s_{ij}\le s_{il}\}}{|Y_i|(L-|Y_i|)}

A tied pair counts as an error. When there are no comparable pairs the
loss is zero. Grouping by score avoids allocating a pairwise matrix.
See `scikit-learn <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.label_ranking_loss.html>`_.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 0, 1]], [[0.9, 0.6, 0.3]])
    print(round(metric.LRL(), 4))  # 0.5

See :doc:`../multilabel` for input formats, averaging and sample weights.
