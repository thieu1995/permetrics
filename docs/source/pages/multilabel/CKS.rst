CKS - Cohen’s Kappa
===================

Adjust the observed agreement for agreement expected from the marginals.
Use ``cohen_kappa_score()`` or ``CKS()``.

.. math::

    \kappa = \frac{2(TP\,TN-FP\,FN)}{(TP+FP)(FP+TN)+(TP+FN)(FN+TN)}

This binary form of Cohen's kappa :cite:`cohen1960coefficient` is applied
independently to each label by default. A zero denominator uses
``zero_division``. Positive values indicate more agreement than expected.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1], [1], [0], [0]], [[1], [0], [0], [0]])
    print(round(metric.CKS(), 4))  # 0.5

See :doc:`../multilabel` for input formats, averaging and sample weights.
