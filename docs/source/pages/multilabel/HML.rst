HML - Hamming Loss
==================

What fraction of individual label decisions are wrong?
Use ``hamming_loss()`` or ``HML()``.

.. math::

    \frac{1}{nL}\sum_i |Y_i\mathbin{\triangle}\hat Y_i|

The symmetric difference counts missed and spurious labels. Divide by the
number of samples n and labels L :cite:`zhang2014multilabel`. The example
has one missed label among six decisions. See also :doc:`ZOL`.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1]])
    print(round(metric.HML(), 4))  # 0.1667

See :doc:`../multilabel` for input formats, averaging and sample weights.
