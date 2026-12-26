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
# The active Sokal-Sneath comparison rewards agreement on which pairs belong together.
# Each timing ends with elapsed seconds. Increase num_samples to benchmark larger inputs.
num_samples = 500
num_features = 2
num_clusters = 7
cluster_std = 0.5

data, y_true, y_pred, centers = generate_dataset(num_samples, num_features, num_clusters)


# time02 = time.perf_counter()
# cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)
# res = cm.czekanowski_dice_score()
# print("res: ", res, time.perf_counter() - time02 )
#
# time03 = time.perf_counter()
# s3 = cut.calculate_czekanowski_dice_score(y_true, y_pred)
# print("res: ", s3, time.perf_counter() - time03)


# time02 = time.perf_counter()
# cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)
# res = cm.hubert_gamma_score()
# print("res: ", res, time.perf_counter() - time02 )
#
# time03 = time.perf_counter()
# s3 = cut.calculate_hubert_gamma_score(y_true, y_pred)
# print("res: ", s3, time.perf_counter() - time03)


# time02 = time.perf_counter()
# cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)
# res = cm.jaccard_score()
# print("res: ", res, time.perf_counter() - time02 )
#
# time03 = time.perf_counter()
# s3 = cut.calculate_jaccard_score(y_true, y_pred)
# print("res: ", s3, time.perf_counter() - time03)


# time02 = time.perf_counter()
# cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)
# res = cm.kulczynski_score()
# print("res: ", res, time.perf_counter() - time02 )
#
# time03 = time.perf_counter()
# s3 = cut.calculate_kulczynski_score(y_true, y_pred)
# print("res: ", s3, time.perf_counter() - time03)


# time02 = time.perf_counter()
# cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)
# res = cm.mc_nemar_score()
# print("res: ", res, time.perf_counter() - time02 )
#
# time03 = time.perf_counter()
# s3 = cut.calculate_mc_nemar_score(y_true, y_pred)
# print("res: ", s3, time.perf_counter() - time03)


# time02 = time.perf_counter()
# cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)
# res = cm.phi_score()
# print("res: ", res, time.perf_counter() - time02 )
#
# time03 = time.perf_counter()
# s3 = cut.calculate_phi_score(y_true, y_pred)
# print("res: ", s3, time.perf_counter() - time03)


# time02 = time.perf_counter()
# cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)
# res = cm.rogers_tanimoto_score()
# print("res: ", res, time.perf_counter() - time02 )
#
# time03 = time.perf_counter()
# s3 = cut.calculate_rogers_tanimoto_score(y_true, y_pred)
# print("res: ", s3, time.perf_counter() - time03)


# time02 = time.perf_counter()
# cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)
# res = cm.russel_rao_score()
# print("res: ", res, time.perf_counter() - time02 )
#
# time03 = time.perf_counter()
# s3 = cut.calculate_russel_rao_score(y_true, y_pred)
# print("res: ", s3, time.perf_counter() - time03)


# time02 = time.perf_counter()
# cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)
# res = cm.sokal_sneath1_score()
# print("res: ", res, time.perf_counter() - time02 )
#
# time03 = time.perf_counter()
# s3 = cut.calculate_sokal_sneath1_score(y_true, y_pred)
# print("res: ", s3, time.perf_counter() - time03)


time02 = time.perf_counter()
cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)
res = cm.sokal_sneath2_score()
print("others", res, "seconds", time.perf_counter() - time02)

time03 = time.perf_counter()
s3 = cut.calculate_sokal_sneath2_score(y_true, y_pred)
print("others", s3, "seconds", time.perf_counter() - time03)
