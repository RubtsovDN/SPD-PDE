"""Аналитическая KAN, последовательный пороговый отбор и дистилляция."""

from dataclasses import dataclass
from itertools import combinations
from typing import Protocol

import numpy as np
from scipy.optimize import least_squares

from .models import INPUTS

P = len(INPUTS)
PAIRS = tuple(combinations(range(P), 2))
POLY_NAMES = (
    *INPUTS,
    *(f"({s})²" for s in INPUTS),
    *(f"({s})³" for s in INPUTS),
    *(f"({INPUTS[i]})·({INPUTS[j]})" for i, j in PAIRS),
)
LIBRARY_NAMES = (*POLY_NAMES, *(f"tanh({x})" for x in INPUTS), *(f"sin({x})" for x in INPUTS))
METHODS_C = ("SINDy", "KAN", "KAN → S", "KAN → S+")


def polynomial(x):
    return np.column_stack([x, x * x, x**3] + [x[:, i] * x[:, j] for i, j in PAIRS])


def dictionary(x):
    return np.column_stack([polynomial(x), np.tanh(x), np.sin(x)])


def error(y, pred):
    return float(np.linalg.norm(y - pred) / max(np.linalg.norm(y), 1.0e-14))


def rms(x):
    return np.sqrt(np.mean(x * x, axis=0))


def fit_linear(a, y):
    # Нормировка устраняет различие масштабов производных разных порядков.
    s = np.maximum(np.linalg.norm(a, axis=0), 1e-14)
    return np.linalg.lstsq(a / s, y, rcond=1e-9)[0] / s


def expression(weights, names):
    parts = []
    for weight, name in zip(weights, names, strict=True):
        if weight:
            if name in ("wₓₓ−wᵧᵧ", "u·wₓ+v·wᵧ"):
                name = f"({name})"
            parts.append(f"{weight:+.6g}·{name}")
    return " ".join(parts).lstrip("+") or "0"


@dataclass
class Formula:
    """Сумма базисных функций и, при необходимости, одного обученного узла."""

    weights: np.ndarray
    alpha: float = 0.0
    inner: np.ndarray | None = None

    def __post_init__(self):
        if len(self.weights) not in (len(POLY_NAMES), len(LIBRARY_NAMES)):
            raise ValueError("Ожидается полиномиальная или расширенная библиотека")
        if self.alpha and (self.inner is None or len(self.inner) != 2 * P):
            raise ValueError("Нелинейной ветви нужны веса её аргумента")

    @property
    def size(self):
        return np.count_nonzero(self.weights) + (
            1 + np.count_nonzero(self.inner) if self.alpha else 0
        )

    def evaluate(self, matrix):
        y = matrix[:, : len(self.weights)] @ self.weights
        if self.alpha:
            y = y + self.alpha * np.tanh(matrix[:, : 2 * P] @ self.inner)
        return y

    def predict(self, x):
        return self.evaluate(dictionary(x))

    def text(self):
        base = expression(self.weights, LIBRARY_NAMES[: len(self.weights)])
        if self.alpha:
            arg = expression(self.inner, POLY_NAMES[: 2 * P])
            base += f" {self.alpha:+.6g}·tanh({arg})"
        return "wₜ = " + base


def _fit_hidden(poly, y, baseline):
    # Переменное проектирование. Линейную часть исключаем из нелинейной задачи.
    residual = y - poly @ baseline
    scales = np.maximum(rms(poly[:, : 2 * P]), 1e-10)
    d = poly[:, : 2 * P] / scales
    q, s, _ = np.linalg.svd(poly / np.maximum(rms(poly), 1e-10), full_matrices=False)
    q = q[:, s > s[0] * 1.0e-9]

    def project(z):
        return z - q @ (q.T @ z)

    def initial(b):
        direction = project(np.tanh(d @ b))
        alpha = direction @ residual / max(direction @ direction, 1e-18)
        return np.linalg.norm(residual - alpha * direction), alpha, b

    def objective(ab):
        return ab[0] * project(np.tanh(d @ ab[1:])) - residual

    def jacobian(ab):
        h = np.tanh(d @ ab[1:])
        return project(np.column_stack([h, ab[0] * (1 - h[:, None] ** 2) * d]))

    _, a0, b0 = min((initial(b) for b in np.eye(2 * P)), key=lambda t: t[0])
    sol = least_squares(objective, np.r_[a0, b0], jac=jacobian, max_nfev=28)
    alpha, b = sol.x[0], sol.x[1:] / scales
    weights = fit_linear(poly, y - alpha * np.tanh(poly[:, : 2 * P] @ b))
    return Formula(weights, alpha, b)


def select(errors, sizes, atol=1.0e-6):
    """Среди достаточно точных формул выбираем кратчайшую."""
    limit = 1.02 * min(errors) + atol
    return min(
        (j for j, e in enumerate(errors) if e <= limit), key=lambda j: (sizes[j], errors[j], j)
    )


def train_kan(train, val):
    x, y = train
    v, z = val
    poly, check = polynomial(x), polynomial(v)
    c = fit_linear(poly, y)
    candidates = [Formula(c, 0.0, np.zeros(2 * P))]
    if error(y, poly @ c) > 0.0005:
        candidates.append(_fit_hidden(poly, y, c))

    def validation(net):
        return error(z, net.evaluate(check))

    dense = min(candidates, key=validation)
    pool = list(candidates)
    for net in candidates:
        for cut in (0.001, 0.005, 0.015, 0.04):
            # Веса аргумента и веса выхода имеют разные физические единицы.
            b = net.inner.copy()
            inside = max(rms(poly[:, : 2 * P] @ b), 1.0e-14)
            b[abs(b) * rms(poly[:, : 2 * P]) < cut * inside] = 0
            h = np.tanh(poly[:, : 2 * P] @ b)
            use = np.flatnonzero(abs(net.weights) * rms(poly) >= cut * rms(y))
            hidden = abs(net.alpha) * rms(h) >= cut * rms(y)
            a = np.column_stack([poly[:, use], h]) if hidden else poly[:, use]
            if not a.shape[1]:
                continue
            weights = fit_linear(a, y)
            coeff = np.zeros_like(c)
            coeff[use] = weights[: len(use)]
            pool.append(
                Formula(coeff, weights[-1] if hidden else 0.0, b if hidden else np.zeros_like(b))
            )
    idx = select([validation(n) for n in pool], [n.size for n in pool], atol=2e-4)
    return dense, pool[idx]


def sindy(a, y, v, z):
    """STLSQ. Маску меняем по обучению, порог выбираем на валидации."""
    scale = np.maximum(np.linalg.norm(a, axis=0), 1.0e-14)
    b = a / scale
    gram, rhs = b.T @ b, b.T @ y
    models = []
    for threshold in (0.001, 0.005, 0.02, 0.05, 0.1):
        ids = np.arange(b.shape[1])
        while len(ids):
            w = np.linalg.lstsq(gram[np.ix_(ids, ids)], rhs[ids], rcond=1e-12)[0]
            keep = abs(w) > threshold * np.linalg.norm(y)
            if keep.all():
                break
            ids = ids[keep]
        c = np.zeros(b.shape[1])
        if len(ids):
            c[ids] = fit_linear(a[:, ids], y)
        models.append(c)
    j = select([error(z, v @ c) for c in models], [np.count_nonzero(c) for c in models], atol=2e-4)
    return models[j]


class Predictor(Protocol):
    @property
    def size(self) -> int: ...
    def predict(self, x: np.ndarray) -> np.ndarray: ...
    def text(self) -> str: ...


@dataclass
class Comparison:
    formulas: dict[str, Predictor]
    scores: dict[str, float]
    choice: str
    dense: Formula

    def test_errors(self, test):
        x, y = test
        return {name: error(y, model.predict(x)) for name, model in self.formulas.items()}


def discover(train, val, *, mult_steps=65, seed=127):
    """Идентификация без доступа к отложенному тесту или номеру уравнения."""
    x, y = train
    v, z = val
    dense, net = train_kan(train, val)
    a, b = dictionary(x), dictionary(v)
    direct = Formula(sindy(a, y, b, z))
    # Обе дистилляции учатся на выходах KAN. Истинная производная нужна для выбора.
    teacher, teacher_val = net.predict(x), net.predict(v)
    student = Formula(sindy(a, teacher, b, teacher_val))
    if net.alpha:
        h = np.tanh(a[:, : 2 * P] @ net.inner)
        hv = np.tanh(b[:, : 2 * P] @ net.inner)
        c = sindy(np.column_stack([a, h]), teacher, np.column_stack([b, hv]), teacher_val)
        extended = Formula(c[:-1], c[-1], net.inner)
    else:
        extended = student
    models = dict(zip(METHODS_C, (direct, net, student, extended), strict=True))
    if mult_steps:
        from .splines import fit_mult

        spline = fit_mult(train, val, mult_steps, seed)
        models["MultKAN"] = spline
        models["Mult → S"] = Formula(sindy(a, spline.predict(x), b, spline.predict(v)))
    scores = {name: error(z, model.predict(v)) for name, model in models.items()}
    chosen = select(list(scores.values()), [m.size for m in models.values()])
    return Comparison(models, scores, list(models)[chosen], dense)
