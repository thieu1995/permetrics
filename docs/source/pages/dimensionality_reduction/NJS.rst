NJS - Neighborhood Jaccard Similarity
=====================================

Average the Jaccard similarity of the two neighbor sets for each observation.
Use ``neighborhood_jaccard_similarity()`` or ``NJS()``.

.. math::

    \frac1n\sum_i\frac{|N_i^X(k)\cap N_i^Y(k)|}{|N_i^X(k)\cup N_i^Y(k)|}

The ranks exclude self-pairs. The default neighborhood size is one. Except for
AUC_RNX, pass ``k`` to change it.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]])
    print(round(metric.NJS(), 5))  # 0.0

See :doc:`../dimensionality_reduction` for notation, input formats and edge cases.
