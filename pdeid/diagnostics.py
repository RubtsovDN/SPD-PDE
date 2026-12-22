"""Данные для визуализаций. Все фигуры и подписи строятся в ноутбуке."""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from .data import gram
from .geometry import METHODS, class_scores, distances, regularize, spectral
from .models import DT, N_KNOWN, simulate


def field_map(
    points,
    labels,
    families,
    colors,
    *,
    bounds=None,
    grid=(560, 380),
    k=3,
    opacity=(0.09, 0.79),
    paint=True,
):
    """Цвета соседей и невыпуклые области семейств в пространстве проекции."""
    if k < 1 or k > len(points) or min(grid) < 2 or not (0 <= opacity[0] <= opacity[1] <= 1):
        raise ValueError("Проверьте k, размер сетки и диапазон прозрачности")
    if bounds is None:
        span = np.maximum(np.ptp(points, axis=0), 1e-8)
        lo = points.min(axis=0) - 0.11 * span
        hi = points.max(axis=0) + 0.11 * span
    else:
        lo, hi = bounds
    x, y = [np.linspace(l, h, n) for l, h, n in zip(lo, hi, grid)]
    pixels = np.column_stack([a.ravel() for a in np.meshgrid(x, y)])
    radius = np.linalg.norm(hi - lo) * 0.085
    rgba = None
    if paint:
        d, idx = cKDTree(points).query(pixels, k=list(range(1, k + 1)))
        weights = 1 / (d + 1e-8)
        weights /= weights.sum(axis=1, keepdims=True)
        rgb = (colors[labels[idx]] * weights[..., None]).sum(axis=1)
        alpha = opacity[0] + (opacity[1] - opacity[0]) * np.exp(-d[:, 0] / radius)
        rgba = np.column_stack([rgb, alpha]).reshape(len(y), len(x), 4)
    votes = []
    for group in np.unique(families):
        centers = points[families[labels] == group]
        if len(centers) < 5:
            raise ValueError("Для контура нужны пять опорных точек семейства")
        tree = cKDTree(centers)
        h = max(np.quantile(tree.query(centers, k=5)[0][:, -1], 0.85), radius * 0.18)
        ds = tree.query(pixels, k=3)[0].mean(axis=1)
        score = np.exp(-0.5 * (ds / min(1.45 * h, 0.68 * radius)) ** 2)
        votes.append(gaussian_filter(score.reshape(len(y), len(x)), 2))
    votes = np.array(votes)
    # Область должна превосходить соседние семейства и абсолютный порог плотности.
    zones = np.array(
        [
            np.minimum(v - 0.20, v - np.max(np.delete(votes, i, axis=0), axis=0) - 0.025)
            for i, v in enumerate(votes)
        ]
    )
    return x, y, rgba, zones


def log_average(logvec, dim=17):
    """Лог-евклидово среднее из взвешенных треугольных координат."""
    a = np.empty((dim, dim))
    i, j = np.triu_indices(dim)
    a[i, j] = a[j, i] = logvec.mean(0) / np.where(i == j, 1, np.sqrt(2.0))
    lam, q = np.linalg.eigh(a)
    return (q * np.exp(lam)) @ q.T


def sensitivity(data, scales, net, embeddings, eps=1e-5):
    """Меняются только сетка и длина фрагмента, исходное поле фиксировано."""
    ref = data.indices("train")
    ids = np.concatenate(
        [np.flatnonzero((data.phase == "test") & (data.model == m))[:5] for m in range(N_KNOWN)]
    )
    rows = []
    for n, size, stride in (
        (21, 32, 1),
        (9, 32, 1),
        (13, 32, 1),
        (11, 32, 2),
        (21, 24, 1),
        (21, 48, 1),
    ):
        grams = []
        for i in ids:
            w, _ = simulate(int(data.trial[i]), int(data.model[i]), seed=data.plan.seed, size=size)
            grams.append(gram(w[: n * stride : stride], DT * stride))
        new = regularize(np.stack(grams), scales, eps)
        vectors = [*spectral(new)[:2], net.encode(new)[1]]
        row = {"Кадры": n, "Сетка": size, "Шаг": DT * stride}
        for name, x in zip(METHODS, vectors, strict=True):
            base = embeddings[name]
            scores = class_scores(distances(name, x, base[ref]), data.model[ref])
            row[name + " верно"] = np.mean(np.argmin(scores, axis=1) == data.model[ids])
            row[name + " сдвиг"] = np.median(np.diag(distances(name, x, base[ids])))
        rows.append(row)
    return pd.DataFrame(rows)
