Clustering Metrics
==================

Internal validation
-------------------

Four locations lie on a road. The first proposed partition groups nearby
locations. The second mixes opposite ends. With coordinates and proposed
labels, an internal index can measure separation without a reference
partition. Larger silhouette values indicate better separation.

.. code-block:: python

    from permetrics import ClusteringMetric

    locations = [[0], [1], [9], [10]]
    nearby = [0, 0, 1, 1]
    mixed = [0, 1, 0, 1]
    print(ClusteringMetric(X=locations, y_pred=nearby).SI())
    print(ClusteringMetric().silhouette_index(X=locations, y_pred=mixed))

External validation
-------------------

Suppose the first two locations belong to district A and the others to B.
External scores compare memberships. Renaming a group has no effect on
which pairs of locations stay together.

.. code-block:: python

    from permetrics import ClusteringMetric

    districts = ["A", "A", "B", "B"]
    partition = ClusteringMetric(y_true=districts, y_pred=[1, 1, 0, 0])
    print(partition.ARS())  # 1.0, exact agreement after relabeling
    print(partition.VIS())  # 0 bits
    print(partition.VIS(y_pred=[0, 1, 0, 1]))  # 2 bits

See :doc:`/pages/clustering` for other indices and label-based scores.
