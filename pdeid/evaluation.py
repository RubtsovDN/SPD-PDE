"""Оценка готовых формул. Истинные параметры не передаются в процедуры поиска."""

import numpy as np
import pandas as pd

from .data import sample, split_time
from .discovery import PAIRS, POLY_NAMES, P, discover, error, expression
from .models import CHANNELS, LAWS, N_KNOWN


def signed(indices, weights):
    return tuple(
        sorted((int(j), int(np.sign(a))) for j, a in zip(indices, weights, strict=True) if a)
    )


def signature(formula):
    """tanh нечётна, поэтому перенос общего знака наружу не меняет структуру."""
    outer = signed(range(len(formula.weights)), formula.weights)
    if formula.alpha and np.any(formula.inner):
        b = formula.inner
        sign = np.sign(b[np.flatnonzero(b)[0]])
        return outer, int(np.sign(formula.alpha * sign)), signed(range(len(b)), b * sign)
    return outer, 0, ()


def target_signature(model, params):
    # Для сравнения раскрываем оператор переноса в два произведения.
    sin_w = len(POLY_NAMES) + P
    ids = (
        (3,),
        (3, 4),
        (6,),
        (1, 2),
        (1, 2, 3),
        (0, 1, 2),
        (7,),
        (3, 7),
        (0, 7),
        (0,),
        (0, 3),
        (2 * P,),
        (3, 4, 5),
        (3, 0, 2 * P),
        (3, 3 * P + PAIRS.index((0, 1))),
        (3, 3 * P + PAIRS.index((1, 8)), 3 * P + PAIRS.index((2, 9))),
        (3,),
        (3,),
        (3, sin_w),
    )[model]
    if model == 15:
        params = np.r_[params[0], params[1], params[1]]
    inner = {16: ((0, 1),), 17: ((0, 1), (3, -1))}.get(model, ())
    return signed(ids, params[: len(ids)]), -1 if inner else 0, inner


def benchmark(data, decisions, limit=1024, mult_steps=65):
    """Отдельно оцениваем все скрытые законы и фактические вызовы этапа C."""
    results = {}
    rows = []
    for i, d in decisions.items():
        model = data.model[i]
        if model < N_KNOWN and d.source != "C":
            continue
        a, v, t = split_time(data.frames(i))
        result = discover(sample(a, limit), sample(v), mult_steps=mult_steps, seed=data.plan.seed)
        results[i] = result
        # До выбора кандидата тестовый блок не используется.
        test = sample(t)
        x, y = test
        predictions = {name: f.predict(x) for name, f in result.formulas.items()}
        truth = target_signature(model, data.params[i])
        teachers = {"KAN → S": "KAN", "KAN → S+": "KAN", "Mult → S": "MultKAN"}
        for method, formula in result.formulas.items():
            same = None if method == "MultKAN" else signature(formula) == truth
            gap = (
                error(predictions[teachers[method]], predictions[method])
                if method in teachers
                else np.nan
            )
            rows.append(
                (
                    i,
                    model + 1,
                    method,
                    result.scores[method],
                    error(y, predictions[method]),
                    same,
                    formula.size,
                    result.choice == method,
                    d.source == "C",
                    gap,
                )
            )
    columns = [
        "Опыт",
        "Класс",
        "Метод",
        "E val",
        "E test",
        "Структура",
        "Весов",
        "Выбран",
        "Вызов C",
        "Расхождение",
    ]
    return results, pd.DataFrame(rows, columns=columns)


def pipeline_summary(catalog, comparison):
    final = catalog.copy()
    selected = comparison[comparison["Выбран"] & comparison["Вызов C"]].set_index("Опыт")
    requested = final.index[final["Метод"] == "C"]
    if not selected.index.is_unique or set(requested) != set(selected.index):
        raise ValueError("Для каждого отказа нужен ровно один результат C")
    final["Структура"] = final["Структура B"]
    final["E test"] = final["E test B"]
    for column in ("Структура", "E test", "Метод"):
        values = selected.loc[requested, column]
        if column == "Структура":
            values = values.eq(True)
        final.loc[requested, column] = values
    return final


def method_table(comparison, metric="Структура", agg="sum"):
    hidden = comparison[comparison["Класс"] > N_KNOWN]
    if metric == "Структура":
        hidden = hidden.dropna(subset=[metric]).copy()
        hidden[metric] = hidden[metric].astype(int)
    return hidden.pivot_table(index="Класс", columns="Метод", values=metric, aggfunc=agg)[
        hidden["Метод"].unique()
    ]


def report_table(data, catalog, decisions, comparison, results):
    """Одна строка на траекторию. Диагностический запуск C не меняет принятые формулы B."""
    out = pipeline_summary(catalog, comparison)
    out.insert(0, "Номер поля", data.trial[out.index])
    out.insert(2, "Уравнение", [LAWS[m - 1].name for m in out["Класс"]])
    out["Выбор каталога"] = [
        "отказ" if decisions[i].label is None else LAWS[decisions[i].label].name for i in out.index
    ]
    out["Ветка B"] = [decisions[i].source for i in out.index]
    out["Формула"] = [
        results[i].formulas[results[i].choice].text()
        if d.source == "C"
        else "wₜ = " + expression(d.coefficients, CHANNELS)
        for i, d in ((i, decisions[i]) for i in out.index)
    ]
    return out
