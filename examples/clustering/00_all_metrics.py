#!/usr/bin/env python
# Created by "Thieu" at 06:17, 27/07/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

# Four groups generate the points. Random labels give a reproducible baseline unrelated to their locations.
# Ball-Hall measures within-group dispersion. The full method name and BHI should give the same number.
import numpy as np
from permetrics import ClusteringMetric
from sklearn.datasets import make_blobs

# generate sample data
rng = np.random.default_rng(42)
X, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)
y_pred = rng.integers(0, 4, size=300)

evaluator = ClusteringMetric(y_true=y_true, y_pred=y_pred, X=X)

## Call specific function inside object, each function has 2 names (fullname and short name)
##    + Internal metrics: Need X and y_pred and has suffix as index
##    + External metrics: Need y_true and y_pred and has suffix as score

print(evaluator.ball_hall_index())
print(evaluator.BHI())

# BHI = ball_hall_index
# CHI = calinski_harabasz_index
# XBI = xie_beni_index
# BRI = banfeld_raftery_index
# DBI = davies_bouldin_index
# DRI = det_ratio_index
# DI = dunn_index
# KDI = ksq_detw_index
# LDRI = log_det_ratio_index
# LSRI = log_ss_ratio_index
# SI = silhouette_index
#
# MIS = mutual_info_score
# NMIS = normalized_mutual_info_score
# RaS = rand_score
# FMS = fowlkes_mallows_score
# HS = homogeneity_score
# CS = completeness_score
# VMS = v_measure_score
# PrS = precision_score
# ReS = recall_score
# FS = f_measure_score
# CDS = czekanowski_dice_score
# HGS = hubert_gamma_score
# JS = jaccard_score
# KS = kulczynski_score
# MNS = mc_nemar_score
# PhS = phi_score
# RTS = rogers_tanimoto_score
# RRS = russel_rao_score
# SS1S = sokal_sneath1_score
# SS2S = sokal_sneath2_score
