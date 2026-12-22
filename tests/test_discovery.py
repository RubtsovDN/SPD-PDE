"""Отдельно проверяем численное предсказание и структуру формулы."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pdeid.data import sample, split_time
from pdeid.discovery import POLY_NAMES, Formula, P, discover, error, select, sindy
from pdeid.evaluation import signature, target_signature
from pdeid.expressions import expression_tree, network_edges, strongest_edge
from pdeid.models import simulate
from pdeid.splines import fit_mult


def test_select_simplest_within_tolerance():
    assert select([0.1, 0.101, 0.103], [5, 3, 1]) == 1


def test_sindy_returns_weights_in_physical_units():
    x = np.random.default_rng(3).normal(size=(120, 4)) * [1, 10, 1e-3, 1e3]
    b = np.array([0.0, -2.0, 0.0, 0.01])
    y = x @ b
    assert_allclose(sindy(x[:80], y[:80], x[80:], y[80:]), b, atol=1.0e-12)


def test_sign_of_tanh_argument_is_not_identifiable():
    poly = np.zeros(len(POLY_NAMES))
    poly[3] = 0.03
    inner = np.zeros(2 * P)
    inner[[0, 3]] = [2.0, -0.05]
    a = Formula(poly, -0.3, inner)
    b = Formula(poly, 0.3, -inner)
    x = np.random.default_rng(1).normal(size=(30, P))
    assert_allclose(a.predict(x), 0.03 * x[:, 3] - 0.3 * np.tanh(2 * x[:, 0] - 0.05 * x[:, 3]))
    assert_allclose(a.predict(x), b.predict(x))
    assert signature(a) == signature(b)
    assert signature(a) != signature(Formula(poly, 0.3, inner))
    nodes = expression_tree(a)
    assert nodes[-1].kind == "root"
    assert sum(node.label == "tanh" for node in nodes) == 1
    assert all(0 <= child < i for i, n in enumerate(nodes) for child in n.children)


@pytest.mark.parametrize("model,method", [(17, "KAN"), (18, "SINDy")])
def test_complementary_libraries(model, method):
    fields, params = simulate(100, model)
    a, v, t = split_time(fields)
    fit = discover(sample(a, 1024), sample(v), mult_steps=0)
    target = target_signature(model, params)
    assert signature(fit.formulas[method]) == target
    assert signature(fit.formulas[fit.choice]) == target
    assert fit.test_errors(sample(t))[method] < 5e-5
    other = "KAN" if method == "SINDy" else "SINDy"
    assert signature(fit.formulas[other]) != target


def test_multkan_pruning_and_restoration():
    a, v, _ = split_time(simulate(100, 17)[0])
    x, y = sample(v, 80)
    # Короткий запуск проверяет работу самой pykan и восстановление масок, а не сходимость.
    model = fit_mult(sample(a, 128), (x, y), steps=2)
    pred = model.predict(x)
    assert model.path[0][1] == 82 and 0 < model.size <= 82
    assert pred.shape == y.shape
    assert_allclose(error(y, pred), model.best[0])
    before, after, inputs = model.activations(x)
    nodes, edges = network_edges(after)
    assert sum(label == "×" for _, _, label in nodes) == 2
    assert len(edges) <= model.size + 7
    assert len(before) == len(after) == len(inputs) == 3
    _, _, xs, ys = strongest_edge(inputs[0], after[0])
    assert (np.diff(xs) >= 0).all() and np.isfinite(ys).all()
    assert_allclose(model.predict(x), pred)


def test_spline_initialization_is_reproducible():
    # При обычном режиме torch начальное решение МНК в pykan может немного различаться.
    from pdeid.splines import new_mult

    a, b = new_mult(seed=127), new_mult(seed=127)
    for left, right in zip(a.parameters(), b.parameters(), strict=True):
        assert_allclose(left.detach().numpy(), right.detach().numpy(), rtol=0, atol=1e-12)
