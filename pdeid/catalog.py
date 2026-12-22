"""Проверка каталога и отбор нового набора операторов."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import CHANNELS, LAWS, N_KNOWN


@dataclass
class Decision:
    source: str
    label: int | None
    attempts: int
    coefficients: np.ndarray
    validation: float
    catalog_error: float


def solve_mask(gram, ids):
    """МНК по выбранным столбцам с обратным переходом в физические единицы."""
    ids = np.asarray(ids, dtype=int)
    beta = np.zeros(len(gram) - 1)
    if ids.size:
        scales = np.maximum(np.sqrt(gram.diagonal()[ids]), 1.0e-14)
        system = gram[np.ix_(ids, ids)] / np.outer(scales, scales)
        beta[ids] = np.linalg.lstsq(system, gram[ids, -1] / scales, rcond=1e-10)[0] / scales
    return beta


def residual(gram, beta):
    """Относительная норма ошибки, вычисленная по нецентрированным моментам."""
    if gram[-1, -1] <= 0:
        raise ValueError("Для постоянного во времени поля относительная ошибка не определена")
    a = np.r_[beta, -1.0]
    return float(np.sqrt(max(a @ gram @ a, 0) / gram[-1, -1]))


def candidate(train, val, ids):
    beta = solve_mask(train, ids)
    return residual(val, beta), beta


def calibrate(data, quantile=0.95):
    best = []
    for i in data.indices("cal"):
        best.append(min(candidate(data.fit[i], data.val[i], m.support)[0] for m in LAWS[:N_KNOWN]))
    return float(np.quantile(best, quantile, method="higher"))


def sparse_masks(train):
    """STLSQ сравнивает вклады операторов, а не размерные коэффициенты."""
    if train[-1, -1] <= 0:
        raise ValueError("Нет динамики в обучающем блоке")
    weight = np.sqrt(train.diagonal()[:-1] / train[-1, -1])
    for cut in (0.001, 0.005, 0.02, 0.05):
        ids = np.arange(len(weight))
        while len(ids):
            b = solve_mask(train, ids)
            keep = abs(b[ids]) * weight[ids] >= cut
            if keep.all():
                break
            ids = ids[keep]
        yield ids


def recombine(train, val, prob, cut, tau):
    masks = [("SPDNet", np.flatnonzero(prob >= cut))]
    masks.extend(("STLSQ", ids) for ids in sparse_masks(train))
    results = []
    for source, ids in masks:
        while len(ids):
            err, b = candidate(train, val, ids)
            results.append((err, b, source))
            if len(ids) == 1:
                break
            # После каждого удаления заново подбираем оставшиеся веса.
            drops = [candidate(train, val, np.delete(ids, j))[0] for j in range(len(ids))]
            ids = np.delete(ids, np.argmin(drops))
    valid = [r for r in results if r[0] <= tau]
    if valid:
        return min(valid, key=lambda r: (np.count_nonzero(r[1]), r[0]))
    if not results:
        return np.inf, np.zeros(len(CHANNELS)), "C"
    error, b, _ = min(results, key=lambda r: r[0])
    return error, b, "C"


def identify(train, val, order, prob, cut, tau):
    """Тестовых данных и истинной метки в интерфейсе намеренно нет."""
    if not np.array_equal(np.sort(order), np.arange(N_KNOWN)):
        raise ValueError("Нужен полный порядок всех классов каталога")
    if train[-1, -1] <= 0:
        raise ValueError("Нет динамики в обучающем блоке")
    fits = []
    for m in order:
        e, b = candidate(train, val, LAWS[m].support)
        fits.append((e, int(m), b))
        if len(fits) == 3 and min(row[0] for row in fits) <= tau:
            break
    valid = [r for r in fits if r[0] <= tau]
    if valid:
        e, m, b = min(valid, key=lambda r: (len(LAWS[r[1]].support), r[0]))
        return Decision("Каталог", m, len(fits), b, e, e)
    error, b, source = recombine(train, val, prob, cut, tau)
    return Decision(source, None, len(fits), b, error, min(r[0] for r in fits))


def ablation(train, val, beta):
    ids = np.flatnonzero(beta)
    base = residual(val, beta)
    rows = []
    for j in ids:
        error, _ = candidate(train, val, ids[ids != j])
        rows.append((CHANNELS[j], beta[j], base, error, error - base))
    return pd.DataFrame(rows, columns=["Член", "Вес", "Все члены", "Без члена", "Прирост"])


def evaluate_decisions(data, decisions, order):
    """Сводка этапа B. У переданных в C случаев точность финальной формулы ещё неизвестна."""
    rows = []
    for i, d in decisions.items():
        m = data.model[i]
        support = LAWS[m].support
        ok = False
        param_error = np.nan
        test_error = np.nan
        if d.source != "C":
            test_error = residual(data.test[i], d.coefficients)
            if support is not None and set(np.flatnonzero(d.coefficients)) == set(support):
                fitted = d.coefficients[list(support)]
                truth = data.params[i]
                ok = np.array_equal(np.sign(fitted), np.sign(truth))
                param_error = np.linalg.norm(fitted - truth) / np.linalg.norm(truth)
        rows.append(
            (
                i,
                m + 1,
                m < N_KNOWN,
                order[i, 0] + 1,
                d.source,
                d.label is not None,
                d.label == m,
                d.attempts,
                ok,
                d.validation,
                test_error,
                param_error,
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "Опыт",
            "Класс",
            "Известен",
            "Сосед",
            "Метод",
            "Принят",
            "Верная метка",
            "Проверено",
            "Структура B",
            "E val",
            "E test B",
            "Ошибка весов",
        ],
    ).set_index("Опыт")
