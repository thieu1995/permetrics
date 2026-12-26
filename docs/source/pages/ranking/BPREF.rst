BPREF - Binary Preference
=========================

Evaluate a ranking when only some retrieved items have judgments.
Use ``binary_preference()`` or ``BPREF()``.

.. math::

    \mathrm{bpref} = \frac{1}{R}\sum_{r\in\mathrm{retrieved\ relevant}}
    \left(1-\frac{\min(n_r,R)}{\min(N,R)}\right)

R and N count judged positives and negatives. For each retrieved positive r,
count judged negatives above it as :math:`n_r`. A missed positive contributes
zero. With N equal to zero, each retrieved positive counts fully. With R equal
to zero, the score is undefined :cite:`buckley2004incomplete`.

Use an ID-to-grade mapping to mark judgments explicitly. Other inputs treat all
returned items as judged. In the example, X is unjudged and A is missing.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric({"A": 3, "B": 2, "C": 0}, ["X", "B", "C"], input_format="items")
    print(round(metric.BPREF(), 4))  # 0.5

See :doc:`../ranking` for input formats and query aggregation.
