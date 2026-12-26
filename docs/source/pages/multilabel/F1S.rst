F1S - F1 Score
==============

Balance precision and recall for the chosen unit of evaluation.
Use ``f1_score()`` or ``F1S()``.

.. math::

    F_1 = \frac{2TP}{2TP+FP+FN}

For ``average="samples"`` each sample's F1 contributes equally. The row
scores below are 2/3 and 1. Use ``average="micro"`` to pool counts first.
See :cite:`wu2017unified` and :doc:`FBS`.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1]])
    print(round(metric.F1S(average="samples"), 4))  # 0.8333

See :doc:`../multilabel` for input formats, averaging and sample weights.
