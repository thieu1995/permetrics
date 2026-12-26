TKAS - Top-k Accuracy Score
===========================

``top_k_accuracy_score()`` counts a prediction as correct when the true
label appears among the ``k`` highest scores. This is useful when a model
produces a shortlist of candidates.

.. math::

    \mathrm{TKAS} = \frac{1}{n}\sum_i
    \mathbf{1}\{y_i \in \mathrm{TopK}(s_i,k)\}.

The default ``k=2`` can be changed to any integer from 1 through the
number of classes. Set ``normalize=False`` to return the count.
Pass ``labels`` in score-column order when the columns are unsorted or
classes are missing from the target. For a matrix, ties favor higher
column indices. For a binary score vector, the second class wins when
its score exceeds 0.5 for probabilities in [0, 1] or 0 for decision
scores outside that range.

.. code-block:: python

    from permetrics import ClassificationMetric

    scores = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]]
    metric = ClassificationMetric(["cat", "fox"], scores)
    labels = ["cat", "dog", "fox"]
    print(metric.TKAS(k=1, labels=labels))  # 0.5
    print(metric.TKAS(k=2, labels=labels))  # 1.0

See `scikit-learn's top-k accuracy <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.top_k_accuracy_score.html>`_.
