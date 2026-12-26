APS - Average Precision Score
=============================

``average_precision_score()`` evaluates how well a classifier ranks
positive examples. It weights precision :math:`P_j` by the increase in
recall :math:`R_j` at each distinct threshold, starting with :math:`R_0=0`.

.. math::

    \mathrm{AP} = \sum_j (R_j-R_{j-1})P_j.

Scores tied at a threshold enter together. No interpolation is used.
The result lies in [0, 1]. If there are no positives, the result is 0.

For binary classification, pass scores of ``pos_label`` as a vector or
a score matrix with one column per class. The second class is positive
by default. Binary input returns a single score. For multiclass input
the method computes one-vs-rest scores. Pass ``average=None`` for a
dictionary, ``"macro"`` for the mean (default), ``"weighted"`` for a
support-weighted mean or ``"micro"`` to pool all class decisions.
Use ``labels`` to specify the order of score columns explicitly.

.. code-block:: python

    from permetrics import ClassificationMetric

    metric = ClassificationMetric([0, 1, 1, 0], [0.1, 0.4, 0.8, 0.4])
    print(round(metric.APS(), 4))  # 0.8333

See `scikit-learn's average precision <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html>`_.
