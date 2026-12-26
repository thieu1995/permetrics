#!/usr/bin/env python
# Created by "Thieu" at 18:17, 22/08/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
import time
from permetrics import ClusteringMetric
import permetrics.utils.cluster_util as cut

np.random.seed(100)


def generate_dataset(num_samples, num_features, num_clusters, cluster_std):
    centroids = np.random.randn(num_clusters, num_features)
    labels = np.random.randint(0, num_clusters, num_samples)
    data = centroids[labels] + np.random.randn(num_samples, num_features) * cluster_std
    return data, centroids, labels



# Each row is a synthetic point. Its label identifies the group that generated it.
# DBCV rewards separation in sparse regions. Values near 1 indicate well-separated dense groups.
# Each timing ends with elapsed seconds. Increase num_samples to benchmark larger inputs.
num_samples = 500
num_features = 2
num_clusters = 5
cluster_std = 0.5

data, centroids, labels = generate_dataset(num_samples, num_features, num_clusters, cluster_std)


time02 = time.perf_counter()
cm = ClusteringMetric(y_true=labels, y_pred=labels, X=data)
res = cm.density_based_clustering_validation_index()
print("DBCVI", res, "seconds", time.perf_counter() - time02)

time03 = time.perf_counter()
s3, _ = cut.calculate_dbcv_score(data, labels)
print("DBCVI", s3, "seconds", time.perf_counter() - time03)
