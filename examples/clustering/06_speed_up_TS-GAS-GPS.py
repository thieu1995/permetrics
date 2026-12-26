#!/usr/bin/env python
# Created by "Thieu" at 18:17, 22/08/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
import time
from permetrics import ClusteringMetric
import permetrics.utils.cluster_util as cut
from sklearn.datasets import make_blobs

np.random.seed(100)


def generate_dataset(n_samples, n_features, n_clusters, random_state=42):
    X, y_true, centers = make_blobs(n_samples=n_samples, n_features=n_features, centers=n_clusters,
                           cluster_std=1.0, random_state=random_state, return_centers=True)
    y_pred = np.random.randint(0, n_clusters, n_samples)
    return X, y_true, y_pred, centers


# Generated blob IDs are the reference classes. Predicted groups are assigned at random.
# The active G-plus example counts the fraction of pairs on which the assignments disagree.
# Each timing ends with elapsed seconds. Increase num_samples to benchmark larger inputs.
num_samples = 500
num_features = 2
num_clusters = 7
cluster_std = 0.5

data, y_true, y_pred, centers = generate_dataset(num_samples, num_features, num_clusters)


# time02 = time.perf_counter()
# cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)
# res = cm.tau_score()
# print("res: ", res, time.perf_counter() - time02 )
#
# time03 = time.perf_counter()
# s3 = cut.calculate_tau_score(y_true, y_pred)
# print("res: ", s3, time.perf_counter() - time03)


# time02 = time.perf_counter()
# cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)
# res = cm.gamma_score()
# print("res: ", res, time.perf_counter() - time02 )
#
# time03 = time.perf_counter()
# s3 = cut.calculate_gamma_score(y_true, y_pred)
# print("res: ", s3, time.perf_counter() - time03)


time02 = time.perf_counter()
cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)
res = cm.gplus_score()
print("TS-GAS-GPS", res, "seconds", time.perf_counter() - time02)

time03 = time.perf_counter()
s3 = cut.calculate_gplus_score(y_true, y_pred)
print("TS-GAS-GPS", s3, "seconds", time.perf_counter() - time03)
