BCE - Binary Cross-Entropy
==========================

Evaluate independent Bernoulli probabilities with natural logarithms.
Use ``binary_cross_entropy()`` or ``BCE()``.

.. math::

    BCE_i = -\frac{1}{L}\sum_{j=1}^L \log\left(y_{ij}p_{ij}+(1-y_{ij})(1-p_{ij})\right)

The probability assigned to each observed outcome is floored at float64
machine epsilon. The loss is averaged over labels and then samples.
Rows need no normalization. Pass probabilities in [0, 1]. See also
:doc:`BSL` and `PyTorch <https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html>`_
for the corresponding loss on logits.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 1, 0]], [[0.5, 0.5, 0.5]])
    print(round(metric.BCE(), 4))  # 0.6931

See :doc:`../multilabel` for input formats, averaging and sample weights.
