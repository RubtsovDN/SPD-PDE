"""Геометрические свойства и данные для карт семейств."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pdeid.diagnostics import field_map, log_average
from pdeid.geometry import (
    class_scores,
    distances,
    pca_coords,
    regularize,
    scales_from_train,
    spectral,
    svec,
)


def test_minimum_direction_recovers_known_linear_law():
    x = np.random.default_rng(59).normal(size=(200, 16))
    beta = np.zeros(16)
    beta[[3, 4, 5]] = [-0.4, 0.12, 0.02]
    h = np.column_stack([x, x @ beta])
    g = h.T @ h / len(h)
    scales = scales_from_train(g[None])
    logvec, q, lam = spectral(regularize(g, scales))
    assert lam[0] == pytest.approx(1e-5, abs=1e-12)
    assert logvec.shape == (153,)
    # Направление задаёт коэффициенты в нормированных координатах.
    v = q / scales
    assert_allclose(-v[:-1] / v[-1], beta, atol=1e-12)


def test_log_average_inverts_spectral_coordinates():
    s = np.array([[4.0, 1.0], [1.0, 2.0]])
    vec, _, _ = spectral(s[None])
    assert_allclose(log_average(vec, dim=2), s)
    assert_allclose(np.linalg.norm(svec(s)), np.linalg.norm(s))


def test_invalid_spd_or_channel():
    with pytest.raises(ValueError):
        spectral(np.diag([1.0, 0.0]))
    with pytest.raises(ValueError):
        scales_from_train(np.diag([1.0, 0.0])[None])
    with pytest.raises(ValueError):
        regularize(np.eye(2), np.ones(2), eps=0)


def test_distance_between_lines_is_insensitive_to_sign():
    x = np.eye(2)
    assert_allclose(distances("Gr(1,17)", x, -x), [[0, np.pi / 2], [np.pi / 2, 0]])


def test_ranking_takes_neighbours_from_each_class():
    # Ближайшая точка в первом классе, ближайшая тройка во втором.
    d = np.array([[0.01, 2, 1, 0.4, 0.5, 0.3, 0.2, 9]])
    labels = np.repeat([0, 1], 4)
    assert_allclose(class_scores(d, labels), [[0.47, 1 / 3]])
    with pytest.raises(ValueError):
        class_scores(d, labels, k=5)


def test_pca_is_fit_on_references_only():
    x = np.random.default_rng(2).normal(size=(20, 5))
    train = np.arange(10)
    coords, ratio = pca_coords(x, train)
    x[10:] += 1e4
    shifted, new_ratio = pca_coords(x, train)
    assert_allclose(coords[train], shifted[train])
    assert new_ratio == pytest.approx(ratio)


def test_family_regions_are_disjoint_and_independent_of_paint():
    labels = np.repeat([0, 1], 18)
    pts = np.random.default_rng(12).normal(size=(36, 2)) * 0.1
    pts[:, 0] += labels * 2
    colors = np.array([[0.1, 0.2, 0.3], [0.3, 0.7, 0.5]])
    args = (pts, labels, np.array([0, 1]), colors)
    _, _, rgba, zones = field_map(*args, grid=(100, 70))
    assert rgba.shape == (70, 100, 4)
    assert 0.09 <= rgba[..., 3].min() <= rgba[..., 3].max() <= 0.79
    assert (zones > 0).any(axis=(1, 2)).all()
    assert (zones > 0).sum(axis=0).max() == 1
    _, _, empty, plain = field_map(*args, grid=(100, 70), paint=False)
    assert empty is None
    assert_array_equal(zones, plain)
