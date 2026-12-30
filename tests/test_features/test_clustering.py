#!/usr/bin/env python
# Created by "Thieu" at 00:15, 29/06/2026 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np
import pytest

from permetrics import ClusteringMetric

# ==============================================================================
# GLOBAL SETUP
# ==============================================================================
np.random.seed(42)


INTERNAL_METRICS = ["BHI", "CHI", "XBI", "DBI", "BRI", "DRI", "KDI", "DI", "LDRI", "LSRI", "SI",
                    "SSEI", "MSEI", "DHI", "BI", "RSI", "HI", "GAI", "TauI", "CI", "MRI", "GPI"]
EXTERNAL_METRICS = [
    "MIS", "NMIS", "RaS", "ARS", "FMS", "HS", "CS", "VMS",
    "PrS", "ReS", "FS", "CDS", "HGS",
    "JS", "KS", "MNS", "PhS", "RTS", "RRS", "SS1S", "SS2S", "PuS", "EnS",
    "TauS", "GAS", "GPS", "VIS"
]


# ==============================================================================
# FIXTURES: DATA GENERATORS
# ==============================================================================

@pytest.fixture(scope="module")
def normal_internal_data():
    X = np.random.uniform(-10, 10, size=(100, 5))
    y_pred = np.random.randint(0, 4, size=100)
    return X, y_pred


@pytest.fixture(scope="module")
def normal_external_data():
    y_true = np.random.randint(0, 5, size=200)
    y_pred = np.random.randint(0, 5, size=200)
    return y_true, y_pred


@pytest.fixture(scope="module")
def dbcv_data():
    X = np.random.rand(100, 2)
    y_pred = np.array([0] * 45 + [1] * 45 + [-1] * 10)
    return X, y_pred


# ==============================================================================
# 1. NORMAL SCENARIOS
# ==============================================================================

@pytest.mark.parametrize("metric", INTERNAL_METRICS)
def test_internal_metrics_normal(normal_internal_data, metric):
    X, y_pred = normal_internal_data
    cm = ClusteringMetric(X=X, y_pred=y_pred, force_finite=True)

    method = getattr(cm, metric)
    res = method()

    assert isinstance(res, float), f"{metric} must return a float"
    assert not np.isnan(res), f"{metric} returned NaN"


@pytest.mark.parametrize("metric", EXTERNAL_METRICS)
def test_external_metrics_normal(normal_external_data, metric):
    y_true, y_pred = normal_external_data
    cm = ClusteringMetric(y_true=y_true, y_pred=y_pred, force_finite=True)

    method = getattr(cm, metric)
    res = method()

    assert isinstance(res, float), f"{metric} must return a float"
    assert not np.isnan(res), f"{metric} returned NaN"


def test_banfeld_raftery_zero_dispersion():
    cm = ClusteringMetric(X=[[0], [0], [2], [3]], y_pred=[0, 0, 1, 1])
    assert cm.BRI(finite_value=42.0) == 42.0
    with pytest.raises(ValueError, match="zero dispersion"):
        cm.BRI(force_finite=False)


def test_silhouette_duplicate_samples_and_singletons():
    cm = ClusteringMetric(X=[[0], [0], [2]], y_pred=[0, 0, 1])
    np.testing.assert_array_equal(cm.SI(multi_output=True, chunk_size=1), [1, 1, 0])
    assert cm.SI() == pytest.approx(2 / 3)
    assert cm.SI(X=[[0], [0], [0]]) == 0.0


def test_dbcv_metric_normal(dbcv_data):
    X, y_pred = dbcv_data
    cm = ClusteringMetric(X=X, y_pred=y_pred, force_finite=True)
    res = cm.DBCVI(return_type="global")

    assert isinstance(res, float), "DBCV must return a float"
    assert -1.0 <= res <= 1.0, "DBCV must be bounded in [-1.0, 1.0]"


def test_dbcvi_noise_labels_and_inverse_power_core():
    # Each endpoint's core distance is the harmonic mean of 1 and 2.
    # The internal vertices are 10 apart. The noise point contributes only to n.
    X = np.array([[0], [1], [2], [10], [11], [12], [100]], dtype=float)
    labels = [4, 4, 4, 9, 9, 9, -1]
    score = 1 - (4 / 3) / 10
    for scale in [1.0, 1e-11, 1e6]:
        cm = ClusteringMetric(X=X * scale, y_pred=labels)
        total, by_cluster = cm.DBCVI(return_type="both")
        assert total == pytest.approx(score * 6 / 7)
        assert by_cluster == pytest.approx({4: score, 9: score})
        assert cm.DBCVI(return_type="per-cluster") == by_cluster
        assert cm.DBCVI(y_pred=["a"] * 3 + ["b"] * 3 + ["singleton"]) == pytest.approx(total)
        assert cm.DBCVI(X=X[:-1], y_pred=labels[:-1]) == pytest.approx(score)


def test_dbcvi_reference_and_duplicates():
    # hdbscan.validity.validity_index with Euclidean distance, version 0.8.44.
    X = [[0, 0], [1, 1], [0.2, 0.2], [1, 0.8], [5, 4], [4.8, 5], [5, 6], [4, 4], [8, 9]]
    cm = ClusteringMetric(X=X, y_pred=[0] * 4 + [1] * 4 + [-1])
    total, scores = cm.DBCVI(return_type="both")
    assert total == pytest.approx(0.7010727496346723)
    assert scores == pytest.approx({0: 0.8047827976392424, 1: 0.77263088903877})
    labels = [0, 0, 1, 1]
    assert cm.DBCVI(X=[[0], [0], [1], [1]], y_pred=labels) == 1
    assert cm.DBCVI(X=[[0]] * 4, y_pred=labels) == 0
    with pytest.raises(ValueError, match="zero sparseness"):
        cm.DBCVI(X=[[0]] * 4, y_pred=labels, force_finite=False)


@pytest.mark.parametrize("labels", [[-1, -1, -1], [1, 1, -1], [2, 2, 2], [1, 2, 3]])
def test_dbcvi_insufficient_clusters(labels):
    cm = ClusteringMetric(X=[[0], [1], [2]], y_pred=labels, finite_value=-0.5)
    assert cm.DBCVI() == -0.5
    assert cm.DBCVI(return_type="both", finite_value=0) == (0.0, {})
    assert cm.DBCVI(return_type="per-cluster") == {}
    with pytest.raises(ValueError, match="at least 2"):
        cm.DBCVI(force_finite=False)
    with pytest.raises(ValueError, match="at least 2"):
        ClusteringMetric(X=cm.X, y_pred=labels, force_finite=False).DBCVI()


@pytest.mark.parametrize("params", [{"y_pred": [1]}, {"y_pred": [1, np.nan]}, {"X": [[0], [np.inf]]}, {"return_type": "bad"}])
def test_dbcvi_rejects_invalid_data(params):
    with pytest.raises(ValueError):
        ClusteringMetric(X=[[0], [1]], y_pred=[0, 1]).DBCVI(**params)
    with pytest.raises(ValueError):
        ClusteringMetric(X=[[0], [1]]).DBCVI()


# ==============================================================================
# 2. EXTREME EDGE CASES
# ==============================================================================

EDGE_CASES_EXTERNAL = {
    "identical_partitions": ([0, 1, 2, 3], [0, 1, 2, 3]),
    "completely_different": ([0, 0, 1, 1], [2, 3, 4, 5]),
    "all_true_singletons": ([0, 1, 2, 3, 4], [0, 0, 0, 0, 0]),
    "all_pred_singletons": ([0, 0, 0, 0, 0], [0, 1, 2, 3, 4]),
    "single_universal_cluster": ([0, 0, 0, 0], [0, 0, 0, 0]),
    "two_samples_only": ([0, 1], [0, 1]),
    "string_labels": (['cat', 'dog', 'cat'], ['cat', 'dog', 'dog'])
}


@pytest.mark.parametrize("edge_name, data", EDGE_CASES_EXTERNAL.items())
@pytest.mark.parametrize("metric", EXTERNAL_METRICS)
def test_external_metrics_edge_cases(edge_name, data, metric):
    y_true, y_pred = data
    cm = ClusteringMetric(y_true=y_true, y_pred=y_pred, force_finite=True)
    method = getattr(cm, metric)

    try:
        res = method()
        assert isinstance(res, float), f"Failed {metric} on {edge_name}: expected float"
        assert not np.isnan(res), f"Failed {metric} on {edge_name}: returned NaN"
    except Exception as e:
        pytest.fail(f"{metric} crashed on edge case '{edge_name}' with error: {str(e)}")


EDGE_CASES_INTERNAL = {
    "single_cluster": (np.random.rand(10, 2), [0] * 10),
    "all_singletons": (np.random.rand(5, 2), [0, 1, 2, 3, 4]),
    "zero_variance_data": (np.zeros((10, 3)), [0, 0, 1, 1, 2, 2, 2, 3, 3, 3])
}


@pytest.mark.parametrize("data", EDGE_CASES_INTERNAL.values(), ids=EDGE_CASES_INTERNAL.keys())
def test_calinski_harabasz_finite_value(data):
    X, y_pred = data
    cm = ClusteringMetric(X=X, y_pred=y_pred)

    assert cm.calinski_harabasz_index() == 0.0
    assert cm.calinski_harabasz_index(finite_value=-7.0) == -7.0
    with pytest.raises(ValueError, match="undefined"):
        cm.CHI(force_finite=False)


def test_calinski_harabasz_instance_defaults_and_overrides():
    X, y_pred = EDGE_CASES_INTERNAL["single_cluster"]
    cm = ClusteringMetric(X=X, y_pred=y_pred, finite_value=-7.0)
    assert cm.CHI() == -7.0
    assert cm.CHI(finite_value=0.0) == 0.0
    strict = ClusteringMetric(X=X, y_pred=y_pred, force_finite=False)
    with pytest.raises(ValueError, match="undefined"):
        strict.CHI()
    assert strict.CHI(force_finite=True) == 0.0


@pytest.mark.parametrize("edge_name, data", EDGE_CASES_INTERNAL.items())
@pytest.mark.parametrize("metric", INTERNAL_METRICS)
def test_internal_metrics_edge_cases(edge_name, data, metric):
    X, y_pred = data
    cm = ClusteringMetric(X=X, y_pred=y_pred, force_finite=True)
    method = getattr(cm, metric)

    try:
        res = method()
        assert isinstance(res, float), f"Failed {metric} on {edge_name}: expected float"
        assert not np.isnan(res), f"Failed {metric} on {edge_name}: returned NaN"
    except Exception as e:
        pytest.fail(f"{metric} crashed on edge case '{edge_name}' with error: {str(e)}")


# ==============================================================================
# 3. MATHEMATICAL IDENTITY & BOUNDARY VERIFICATIONS
# ==============================================================================

@pytest.mark.parametrize("positions", [
    [0, 1, 9, 10],  # All within-cluster distances are shorter.
    [0, 9, 1, 10],  # Overlap and ties.
    [0, 0, 0, 1],   # Duplicate samples.
    [0, 3, 1, 2],
])
def test_distance_indices_against_direct_comparisons(positions):
    labels = ["a", "a", "b", "b"]
    X = np.array(positions)[:, None]
    within, between = [], []
    for i in range(len(X)):
        for j in range(i):
            distances = within if labels[i] == labels[j] else between
            distances.append(abs(positions[i] - positions[j]))
    plus = sum(w < b for w in within for b in between)
    minus = sum(w > b for w in within for b in between)
    cm = ClusteringMetric(X=X, y_pred=labels)
    assert cm.GAI() == pytest.approx((plus - minus) / (plus + minus))
    # Six distances give 15 pairs of distances, including ties.
    assert cm.TauI() == pytest.approx((plus - minus) / np.sqrt(len(within) * len(between) * 15))
    assert cm.GPI() == pytest.approx(minus / 15)
    assert cm.MRI() == pytest.approx(np.mean(within) / np.mean(between))
    ordered = sorted(within + between)
    minimum = sum(ordered[:len(within)])
    maximum = sum(ordered[-len(within):])
    assert cm.CI() == pytest.approx((sum(within) - minimum) / (maximum - minimum))


@pytest.mark.parametrize("name, default", [
    ("gamma_index", 0.0), ("tau_index", 0.0), ("gplus_index", 1.0), ("mcclain_rao_index", 1e10), ("c_index", 1.0),
])
@pytest.mark.parametrize("labels", [[0, 0, 0], [1, 2, 3]])
def test_distance_indices_require_both_pair_types(name, default, labels):
    method = getattr(ClusteringMetric(X=[[0], [1], [2]], y_pred=labels), name)
    assert method() == default
    assert method(finite_value=-7) == -7.0
    with pytest.raises(ValueError):
        method(force_finite=False)


def test_distance_indices_all_tied():
    cm = ClusteringMetric(X=np.zeros((3, 2)), y_pred=[0, 0, 1])
    assert cm.GAI(finite_value=-7) == -7.0
    with pytest.raises(ValueError):
        cm.GAI(force_finite=False)
    assert cm.TauI(force_finite=False) == 0.0
    assert cm.GPI(force_finite=False) == 0.0
    for metric in (cm.MRI, cm.CI):
        assert metric(finite_value=7) == 7.0
        with pytest.raises(ValueError):
            metric(force_finite=False)


def test_distance_indices_instance_overrides():
    cm = ClusteringMetric(X=[[0], [1], [2]], y_pred=[2, 2, 2], finite_value=-7)
    for metric in (cm.CI, cm.MRI, cm.GPI, cm.GAI, cm.TauI):
        assert metric() == -7
        assert metric(finite_value=0) == 0
        with pytest.raises(ValueError, match="same number"):
            metric(y_pred=[0, 0])
    assert cm.CI(y_pred=[0, 1, 0]) == 1
    assert cm.MRI(y_pred=[0, 1, 0]) == 2
    assert cm.GPI(y_pred=[0, 1, 0]) == pytest.approx(2 / 3)


def test_variation_of_information_in_bits():
    cm = ClusteringMetric(y_true=["a", "a", "b", "b"], y_pred=[0, 1, 0, 1])
    assert cm.VIS() == 2
    assert cm.VIS(y_pred=[1, 1, 0, 0]) == 0
    assert cm.VIS(y_pred=[0, 0, 0, 0]) == 1
    assert cm.VIS(y_pred=[1, 2, 3, 4]) == 1
    assert cm.VIS([1], [9]) == 0
    with pytest.raises(ValueError, match="sample"):
        cm.VIS([], [])


def test_distance_indices_with_external_labels_and_overrides():
    labels = [0, 0, 1, 1]
    cm = ClusteringMetric(X=[[0], [1], [9], [10]], y_pred=labels, y_true=labels)
    assert cm.gamma_index() == 1.0
    assert cm.tau_index() == pytest.approx(8 / np.sqrt(120))
    assert cm.GAI(y_pred=[0, 1, 0, 1]) < 0
    assert cm.TauI(X=[[0], [9], [1], [10]]) < 0
    assert cm.GAS() == 1.0
    assert cm.TauS() == pytest.approx(6 / np.sqrt(24))
    assert cm.HGS() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="y_pred"):
        cm.GAI(y_pred=[0, 1])
    with pytest.raises(ValueError, match="finite"):
        cm.TauI(X=[[0], [1], [np.nan], [2]])


def test_mathematical_identities():
    """Verify known mathematical relationships between metrics."""
    y_true = [0, 0, 1, 1, 2, 2, 3]
    y_pred = [0, 1, 1, 2, 2, 2, 3]

    cm = ClusteringMetric(y_true=y_true, y_pred=y_pred)

    # 1. Gamma = 2 * Rand - 1
    assert np.isclose(cm.GAS(), 2 * cm.RaS() - 1.0)

    # 2. G-Plus = 1 - Rand
    assert np.isclose(cm.GPS(), 1.0 - cm.RaS())

    # 3. Hierarchy Check
    assert cm.SS1S() <= cm.JS() <= cm.CDS()
    assert cm.RTS() <= cm.RaS() <= cm.SS2S()


@pytest.mark.parametrize("name", ["HS", "CS", "NMIS"])
def test_partition_zero_entropy_fallbacks(name):
    metric = getattr(ClusteringMetric([1, 1], [2, 2], finite_value=-1), name)
    assert metric() == -1
    assert metric(finite_value=0) == 0
    with pytest.raises(ValueError, match="zero entropy"):
        metric(force_finite=False)


def test_zero_information_is_valid_with_nonzero_entropy():
    cm = ClusteringMetric([0, 0, 1, 1], [0, 1, 0, 1], finite_value=-1)
    assert cm.NMIS(force_finite=False) == 0
    assert cm.VMS() == -1
    with pytest.raises(ValueError, match="both homogeneity"):
        cm.VMS(force_finite=False)
    assert cm.VMS(beta=0) == cm.HS()
    with pytest.raises(ValueError, match="beta"):
        cm.VMS(beta=-1)


def test_single_predicted_cluster_is_complete_but_impure():
    cm = ClusteringMetric([0, 1], [1, 1], finite_value=-1)
    assert cm.HS(force_finite=False) == 0
    assert cm.NMIS(force_finite=False) == 0
    assert cm.VMS() == 0
    assert cm.CS() == -1


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_det_ratios_do_not_depend_on_units(scale):
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1, 2], 100)
    X = rng.normal(size=(300, 60)) + 0.2 * labels[:, None]
    within = np.concatenate([X[labels == k] - X[labels == k].mean(axis=0) for k in range(3)])
    eigenvalues = np.linalg.eigvals(np.linalg.solve(within.T @ within, (X - X.mean(axis=0)).T @ (X - X.mean(axis=0))))
    cm = ClusteringMetric(X=scale * X, y_pred=labels)
    assert cm.DRI(force_finite=False) == pytest.approx(np.prod(eigenvalues).real)
    assert cm.LDRI(force_finite=False) == pytest.approx(300 * np.log(np.prod(eigenvalues).real))


@pytest.mark.parametrize("name", ["DRI", "LDRI"])
def test_det_ratios_with_a_singular_within_matrix(name):
    X = np.array([[1, 1], [2, 2], [3, 3], [10, 10], [11, 11], [12, 12]])
    metric = getattr(ClusteringMetric(X=X, y_pred=[0, 0, 0, 1, 1, 1]), name)
    assert metric(finite_value=-5.0) == -5.0
    with pytest.raises(ValueError, match="undefined"):
        metric(force_finite=False)
