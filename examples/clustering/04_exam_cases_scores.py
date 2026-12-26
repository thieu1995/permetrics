#!/usr/bin/env python
# Created by "Thieu" at 10:56, 02/08/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

# Each row belongs to one of four known groups. G-plus counts the fraction of pairs on which the partitions disagree.
# Identical partitions yield zero. The last three arrays assign all samples to a single group under different names.
import numpy as np
from permetrics import ClusteringMetric
from sklearn.datasets import make_blobs
from sklearn.metrics import mutual_info_score, completeness_score, recall_score

# generate sample data
rng = np.random.default_rng(42)
X, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)
y_pred_rand = (y_true + rng.integers(1, 4, len(y_true))) % 4

temp = [
    y_true.copy(), y_pred_rand,
    rng.integers(0, 2, 300), rng.integers(0, 6, 300),
    np.zeros((300,)), np.ones((300,)),
    9*np.ones((300))
]
for idx in range(7):
    evaluator = ClusteringMetric(y_true=y_true, y_pred=temp[idx], X=X)
    print(evaluator.gplus_score())

# print(evaluator.get_metrics_by_list_names(["MIS", "NMIS", "RaS", "ARS", "FMS", "HS", "CS", "VMS", "PrS", "ReS", "FS",
#                                            "CDS", "HGS", "JS", "KS", "MNS", "PhS", "RTS", "RRS", "SS1S", "SS2S",
#                                            "PuS", "EnS", "TauS", "GAS", "GPS"]))

# MIS = mutual_info_score
# NMIS = normalized_mutual_info_score
# RaS = rand_score
# ARS = adjusted_rand_score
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
# PuS = purity_score
# EnS = entropy_score
# TauS = tau_score
# GAS = gamma_score
# GPS = gplus_score
