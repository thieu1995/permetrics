COS - Cosine Similarity
=======================

Compare the directions of the two probability vectors.
Use ``cosine_similarity()`` or ``COS()``.

.. math::

    \frac{\sum_i p_i q_i}{\|p\|_2\|q\|_2}

Each bin contributes according to its mass. The positions of the bins do not affect
this score.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.COS(), 5))  # 0.83333

See :doc:`../distribution` for notation, input formats and edge cases.
