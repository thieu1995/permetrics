ES - Energy Score
=================

Does the ensemble describe all series jointly?
Use ``energy_score()`` or ``ES()``.

.. math::

    \mathrm{ES}=A\left[\frac1M\sum_i \lVert x_{hi}-y_h\rVert_2-
    \frac{1}{2M^2}\sum_{i,j}\lVert x_{hi}-x_{hj}\rVert_2\right]

Each member x is a vector over the series at one time step. Euclidean distances give
a single joint score :cite:`gneiting2007proper`. With one series this is empirical
:doc:`CRPS`. Match member IDs across columns and choose comparable units.

.. code-block:: python

    from permetrics import ForecastingMetric

    metric = ForecastingMetric([[0, 0]], [[[0, 2], [0, 2]]])
    print(round(metric.ES(), 4))  # 0.7071

See :doc:`../forecasting` for shapes, horizon averages and output options.
