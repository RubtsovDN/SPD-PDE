"""Малый сквозной опыт без загрузки готовых таблиц и весов."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pdeid import catalog, evaluation, geometry
from pdeid.data import Plan, collect, gram
from pdeid.models import N_KNOWN
from pdeid.networks import fit_mask


@pytest.fixture(scope="module")
def data():
    return collect(Plan(train=3, dev=1, cal=1, test=1))


def test_split_keeps_initial_fields_together(data):
    groups = [data.indices(part) for part in ("train", "dev", "cal", "test")]
    assert list(map(len, groups)) == [36, 12, 12, 19]
    for a, b in combinations(groups, 2):
        assert set(data.trial[a]).isdisjoint(data.trial[b])
    assert (data.model[data.phase != "test"] < N_KNOWN).all()
    assert set(data.test) == set(groups[-1])
    assert set(data.val) == set(groups[2]) | set(groups[3])
    i = groups[-1][-1]
    assert_allclose(data.fit[i], gram(data.frames(i)[:21]))


def test_calibration_ignores_test(data):
    stripped = replace(data, test={}, val={i: data.val[i] for i in data.indices("cal")})
    assert catalog.calibrate(data) == catalog.calibrate(stripped) > 0


@pytest.mark.parametrize("spd", [False, True])
def test_unseen_channels_not_treated_as_negative(data, spd):
    scales = geometry.scales_from_train(data.fit[data.indices("train")])
    s = geometry.regularize(data.fit, scales)
    net = fit_mask(s, data, spd=spd, epochs=2)
    prob, features = net.encode(s)
    assert features.shape == (len(s), 32)
    assert_array_equal(net.channels, [0, 2, 3, 4, 5, 6, 8, 9])
    observed = np.isfinite(prob)
    assert (observed.sum(axis=1) == len(net.channels)).all()
    assert np.isnan(prob[:, [7, 11, 15]]).all()
    assert ((0 <= prob[observed]) & (prob[observed] <= 1)).all()


def test_from_field_to_report(data):
    scales = geometry.scales_from_train(data.fit[data.indices("train")])
    _, directions, _ = geometry.spectral(geometry.regularize(data.fit, scales))
    embeddings = {"Gr(1,17)": directions}
    _, _, order = geometry.evaluate(embeddings, data)
    threshold = catalog.calibrate(data)
    # Идентификация с пустыми предсказаниями сети оставляет только STLSQ для новых масок.
    decisions = {
        i: catalog.identify(data.fit[i], data.val[i], order[i], np.full(16, np.nan), 0.5, threshold)
        for i in data.indices("test")
    }
    stage_b = catalog.evaluate_decisions(data, decisions, order)
    results, methods = evaluation.benchmark(data, decisions, mult_steps=0)
    report = evaluation.report_table(data, stage_b, decisions, methods, results)
    assert len(report) == 19 and report.index.is_unique
    assert (methods.groupby("Опыт")["Выбран"].sum() == 1).all()
    assert not report.loc[report["Класс"] > 12, "Принят"].any()
    assert np.isfinite(report["E test"]).all()
    saved = stage_b["Метод"] != "C"
    assert_allclose(report.loc[saved, "E test"], stage_b.loc[saved, "E test B"])
    assert report.loc[report["Класс"] == 1, "Верная метка"].item()
    assert report.loc[report["Класс"] == 18, "Структура"].item()


def test_missing_or_duplicate_choice_is_rejected():
    b = pd.DataFrame({"Метод": ["C"]})
    row = {"Опыт": 0, "Вызов C": True, "Выбран": True}
    for rows in ([dict(row, Выбран=False)], [row, row]):
        with pytest.raises(ValueError):
            evaluation.pipeline_summary(b, pd.DataFrame(rows))
