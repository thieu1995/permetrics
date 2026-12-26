LRAP - Label Ranking Average Precision
======================================

How high do relevant labels rank within each sample?
Use ``label_ranking_average_precision_score()`` or ``LRAP()``.

.. math::

    LRAP_i = \frac{1}{|Y_i|}\sum_{j\in Y_i}
    \frac{|\{l\in Y_i:s_{il}\ge s_{ij}\}|}{|\{l:s_{il}\ge s_{ij}\}|}

For each true label, precision includes all labels tied at its score.
An empty or fully positive target row receives 1. The two positive labels
in the example contribute 1 and 2/3. See :doc:`APS` and
`scikit-learn <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.label_ranking_average_precision_score.html>`_.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 0, 1]], [[0.9, 0.6, 0.3]])
    print(round(metric.LRAP(), 4))  # 0.8333

See :doc:`../multilabel` for input formats, averaging and sample weights.
