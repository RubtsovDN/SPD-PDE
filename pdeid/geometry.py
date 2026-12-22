"""Геометрия SPD и поиск среди размеченных опорных траекторий."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

from .models import N_KNOWN, support_matrix

METHODS = ("log-SPD", "Gr(1,17)", "SPDNet")


def scales_from_train(grams):
    rms = np.sqrt(np.diag(np.mean(grams, axis=0)))
    if not np.all(np.isfinite(rms) & (rms > 0)):
        raise ValueError("Один из каналов вырожден на опорных примерах")
    return rms


def regularize(grams, scales, eps=1e-5):
    """Масштабы фиксированы для всех траекторий, включая скрытые."""
    if (
        not np.isfinite(eps)
        or eps <= 0
        or not np.isfinite(scales).all()
        or np.any(np.asarray(scales) <= 0)
    ):
        raise ValueError("Масштабы и регуляризация должны быть положительными")
    return grams / np.outer(scales, scales) + eps * np.eye(len(scales))


def svec(a):
    """Верхний треугольник с весами, сохраняющими норму Фробениуса."""
    i, j = np.triu_indices(a.shape[-1])
    return a[..., i, j] * np.where(i == j, 1.0, np.sqrt(2.0))


def spectral(s):
    """Логарифм матрицы в 153 координатах, минимальное направление и спектр."""
    lam, q = np.linalg.eigh(s)
    if np.any(lam <= 0):
        raise ValueError("Логарифм нужен только для положительно определённых матриц")
    log_s = (q * np.log(lam)[..., None, :]) @ q.swapaxes(-1, -2)
    return svec(log_s), q[..., 0], lam


def distances(method, x, y):
    if method not in METHODS:
        raise ValueError("Неизвестный способ измерять расстояние")
    if method == METHODS[1]:
        # Прямые q и -q совпадают. Векторы из eigh уже единичные.
        return np.arccos(np.clip(abs(x @ y.T), 0, 1))
    return cdist(x, y)


def class_scores(dist, labels, k=3):
    """Среднее расстояние до k соседей внутри каждого класса."""
    groups = np.unique(labels)
    if not np.array_equal(groups, np.arange(len(groups))) or k < 1:
        raise ValueError("Нужны последовательные метки с нуля и k ≥ 1")
    if np.bincount(labels).min() < k:
        raise ValueError("Недостаточно опорных траекторий")
    return np.column_stack(
        [np.sort(dist[:, labels == m], axis=1)[:, :k].mean(axis=1) for m in groups]
    )


def evaluate(embeddings, data):
    """Выбираем метрику по dev. Тестовые метки нужны только для итоговой таблицы."""
    train = data.indices("train")
    dev = data.indices("dev")
    seen = np.flatnonzero((data.phase == "test") & (data.model < N_KNOWN))
    rows, orders = [], {}
    for method, x in embeddings.items():
        d = distances(method, x, x[train])
        order = np.argsort(class_scores(d, data.model[train]), axis=1)
        orders[method] = order
        same = data.model[seen, None] == data.model[train]
        intra, inter = np.median(d[seen][same]), np.median(d[seen][~same])
        rows.append(
            (
                method,
                np.mean(order[dev, 0] == data.model[dev]),
                np.mean((order[dev, :3] == data.model[dev, None]).any(axis=1)),
                np.mean(order[seen, 0] == data.model[seen]),
                np.mean((order[seen, :3] == data.model[seen, None]).any(axis=1)),
                np.sum(order[seen, 0] == data.model[seen]),
                intra,
                inter,
                intra / inter,
            )
        )
    # При равенстве двух долей берём первый метод в порядке объявления.
    chosen = max(rows, key=lambda r: (r[2], r[1]))[0]
    table = pd.DataFrame(
        rows,
        columns=[
            "Метрика",
            "dev top-1",
            "dev top-3",
            "test top-1",
            "test top-3",
            "Верно",
            "Внутри",
            "Между",
            "Отношение",
        ],
    )
    return table.set_index("Метрика"), chosen, orders[chosen]


def pca_coords(features, train):
    """Проекция обучается только на опорах, остальные точки добавляются позже."""
    pca = PCA(n_components=2, svd_solver="full").fit(features[train])
    return pca.transform(features), pca.explained_variance_ratio_.sum()


def structure_pairs(data, embeddings):
    """Одна строка на неупорядоченную пару классов. Обе ориентации равноправны."""
    train = data.indices("train")
    seen = np.flatnonzero((data.phase == "test") & (data.model < N_KNOWN))
    a, b = data.model[seen], data.model[train]
    masks = support_matrix()[:N_KNOWN]
    jac = cdist(masks, masks, metric="jaccard")
    i, j = np.triu_indices(N_KNOWN, 1)
    pairs = pd.DataFrame({"Класс 1": i + 1, "Класс 2": j + 1, "Жаккар": jac[i, j]})
    for method, x in embeddings.items():
        d = distances(method, x[seen], x[train])
        values = []
        for u, v in zip(i, j):
            both = ((a[:, None] == u) & (b == v)) | ((a[:, None] == v) & (b == u))
            values.append(np.median(d[both]))
        pairs[method] = values
    rho = pd.Series({m: spearmanr(pairs["Жаккар"], pairs[m]).statistic for m in embeddings})
    return pairs, rho


def compare_hidden(data, order):
    """Эталонные маски используются после поиска, только для анализа результатов."""
    mask = support_matrix()
    ids = np.flatnonzero((data.model >= N_KNOWN) & (data.model < 16) & (data.phase == "test"))
    d = cdist(mask[data.model[ids]], mask[:N_KNOWN], metric="jaccard")
    nearest = order[ids, 0]
    return pd.DataFrame(
        {
            "Модель": data.model[ids] + 1,
            "Первый класс": nearest + 1,
            "Поиск": d[np.arange(len(ids)), nearest],
            "Оптимум": d.min(1),
            "Равномерно": d.mean(1),
        }
    )
