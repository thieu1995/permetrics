OE - One-Error
==============

How often is the highest-scoring label irrelevant?
Use ``one_error()`` or ``OE()``.

.. math::

    OE_i = \mathbf{1}\{\arg\max_j s_{ij}\notin Y_i\}

The first column wins a score tie. An empty target contributes 1. This
is one minus :doc:`P` at k equal to 1. See :cite:`zhang2014multilabel`.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[0, 1, 1]], [[0.9, 0.6, 0.3]])
    print(round(metric.OE(), 4))  # 1.0

See :doc:`../multilabel` for input formats, averaging and sample weights.
