HAS - Hamming Accuracy
======================

What fraction of positive and negative decisions are correct?
Use ``hamming_accuracy_score()`` or ``HAS()``.

.. math::

    1-\mathrm{HML} = \frac{1}{nL}\sum_{i,j}\mathbf{1}\{y_{ij}=\hat y_{ij}\}

This is the complement of :doc:`HML`. A large vocabulary with few positive
labels can make this value high even when recall is poor. See :doc:`JSI`
for overlap that excludes shared negatives.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1]])
    print(round(metric.HAS(), 4))  # 0.8333

See :doc:`../multilabel` for input formats, averaging and sample weights.
