"""Проверка этапа B на данных с заданным точным законом."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pdeid.catalog import ablation, identify, residual, solve_mask
from pdeid.models import N_KNOWN


def moments(beta, seed):
    x = np.random.default_rng(seed).normal(size=(160, len(beta)))
    h = np.column_stack([x, x @ beta])
    return h.T @ h / len(h)


def search(beta, order, prob=None):
    if prob is None:
        prob = np.full(16, np.nan)
    return identify(moments(beta, 1), moments(beta, 2), order, prob, 0.5, 1.0e-6)


def test_quadratic_residual_matches_direct_calculation():
    h = np.random.default_rng(7).normal(size=(111, 17))
    g = h.T @ h / len(h)
    beta = solve_mask(g, [5, 6, 7])
    explicit = np.linalg.norm(h[:, :-1] @ beta - h[:, -1]) / np.linalg.norm(h[:, -1])
    assert_allclose(residual(g, beta), explicit, rtol=1.0e-12)


def test_simple_law_preferred_to_nested_model():
    beta = np.zeros(16)
    beta[5] = 0.03
    # Все три закона допускают точную подгонку. У Фика только один параметр.
    order = np.array([1, 10, 0, 2, 3, 4, 5, 6, 7, 8, 9, 11])
    result = search(beta, order)
    assert (result.source, result.label, result.attempts) == ("Каталог", 0, 3)
    assert_allclose(result.coefficients, beta)


def test_full_catalog_checked_if_first_three_fail():
    beta = np.zeros(16)
    beta[8] = -0.001
    result = search(beta, np.r_[[0, 1], 3:N_KNOWN, 2])
    assert result.label == 2
    assert result.attempts == N_KNOWN


def test_new_pair_of_operators_found_by_sparse_regression():
    beta = np.zeros(16)
    beta[[5, 15]] = [0.03, -1.0]
    result = search(beta, np.arange(N_KNOWN))
    assert result.source == "STLSQ" and result.label is None
    assert result.validation < 1.0e-6 < result.catalog_error
    assert_allclose(result.coefficients, beta)
    impact = ablation(moments(beta, 1), moments(beta, 2), result.coefficients)
    assert (impact["Прирост"] > 0).all()


def test_unexplained_derivative_is_sent_to_discovery():
    # Диагональная матрица означает отсутствие корреляции y с операторами.
    g = np.eye(17)
    result = identify(g, g, np.arange(N_KNOWN), np.zeros(16), 0.5, 0.1)
    assert result.source == "C" and result.label is None
    assert_array_equal(result.coefficients, np.zeros(16))


def test_invalid_ranking_and_constant_target():
    with pytest.raises(ValueError):
        search(np.ones(16), np.zeros(N_KNOWN, dtype=int))
    with pytest.raises(ValueError):
        residual(np.zeros((17, 17)), np.zeros(16))
