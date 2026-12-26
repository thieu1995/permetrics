Classification Metrics
======================

Binary decisions
----------------

A filter checks six messages. A label of 1 means spam. The filter flags
two messages, catches one spam message and misses the other one.
Precision and recall are both 1/2. Accuracy also counts the three genuine
messages that the filter correctly leaves alone.

.. code-block:: python

    from permetrics import ClassificationMetric

    actual = [0, 1, 0, 0, 1, 0]
    predicted = [0, 1, 0, 0, 0, 1]

    # Supply data when calling a single method.
    print(ClassificationMetric().precision_score(actual, predicted))  # 0.5

    # Store the labels once to evaluate several scores.
    spam = ClassificationMetric(actual, predicted)
    print(spam.get_metrics_by_list_names(["PS", "RS", "F1S"]))
    print(spam.AS())  # 4 correct decisions out of 6

Class probabilities
-------------------

For a forecast of rain, use a probability per day. Predicting 0.3 on a dry
day contributes 0.09 to the sum of squared probability errors. A lower
Brier score indicates more accurate probabilities.

.. code-block:: python

    from permetrics import ClassificationMetric

    rain = ClassificationMetric([0, 1, 1, 0], [0.3, 0.7, 0.9, 0.2])
    print(round(rain.BSL(), 4))  # (0.09 + 0.09 + 0.01 + 0.04) / 4 = 0.0575

For multiclass decisions, use ``average="macro"`` to give each class equal
weight, or ``average=None`` to inspect individual classes. See
:doc:`/pages/classification` for averaging and probability inputs.
