"""Проверки решателя и схемы дифференцирования по известным решениям."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pdeid.data import Plan, design, gram, load_measurements, split_time
from pdeid.models import DT, LAWS, simulate


@pytest.mark.parametrize("model", range(len(LAWS)), ids=[law.name for law in LAWS])
def test_shared_initial_condition(model):
    frames, params = simulate(8, model)
    ref, _ = simulate(8, 0)
    assert frames.shape == (41, 32, 32)
    assert np.isfinite(frames).all() and np.isfinite(params).all()
    assert_allclose(frames[0], ref[0], atol=1e-14)
    assert not np.allclose(frames[0], frames[-1])


def test_fick_mode_decay_and_reproducibility():
    frames, (diffusivity,) = simulate(21, 0)
    assert_array_equal(frames, simulate(21, 0)[0])
    other, params = simulate(22, 0)
    assert params[0] != diffusivity and not np.allclose(other[0], frames[0])
    # Для моды (2,1) лапласиан даёт множитель −5.
    coeff = np.fft.fft2(frames)[:, 1, 2]
    expected = coeff[0] * np.exp(-5 * diffusivity * DT * np.arange(len(frames)))
    assert_allclose(coeff, expected, atol=1e-12)


def test_periodic_derivatives_and_fourth_order_stencil():
    x, y = np.meshgrid(*[np.arange(16) * 2 * np.pi / 16] * 2)
    t = np.arange(9)[:, None, None] * 0.1
    w = t**4 + np.sin(x) + 2 * np.cos(y)
    h, features = design(w, 0.1)
    assert h.shape == (5, 16, 16, 17)
    assert features.shape == (5, 16, 16, 10)
    assert_allclose(h[2, ..., 3], np.cos(x), atol=1e-12)
    assert_allclose(h[2, ..., 4], -2 * np.sin(y), atol=1e-12)
    assert_allclose(h[2, ..., 5], -np.sin(x) - 2 * np.cos(y), atol=1e-12)
    assert_allclose(h[..., -1], np.broadcast_to(4 * t[2:-2] ** 3, h.shape[:-1]), atol=1e-12)


@pytest.mark.parametrize("length,size", [(5, 24), (9, 32), (21, 48)])
def test_gram_averages_all_valid_rows(length, size):
    w = simulate(4, 3, size=size)[0][:length]
    h, _ = design(w)
    expected = np.einsum("tyxi,tyxj->ij", h, h) / ((length - 4) * size**2)
    assert gram(w).shape == (17, 17)
    assert_allclose(gram(w), expected, atol=1e-10)


def test_later_frames_do_not_change_context():
    w = simulate(0, 0)[0]
    a, v, t = split_time(w)
    assert [len(block) for block in (a, v, t)] == [21, 10, 10]
    initial = gram(a)
    w[21:] = 100
    assert_array_equal(gram(split_time(w)[0]), initial)


def test_reject_undersized_plan():
    with pytest.raises(ValueError):
        Plan(train=2)


@pytest.fixture
def record():
    x = np.arange(32) * 2 * np.pi / 32
    return {"w": simulate(2, 7)[0], "x": x, "y": x.copy(), "t": 5 + np.arange(41) * DT}


def test_read_measurements(tmp_path, record):
    path = tmp_path / "field.npz"
    np.savez(path, **record)
    assert_array_equal(load_measurements(path), record["w"])


@pytest.mark.parametrize("fault", ["time", "grid", "nan", "shape", "missing"])
def test_invalid_record_rejected(tmp_path, record, fault):
    if fault == "time":
        record["t"][20] += 0.005
    elif fault == "grid":
        record["y"] = np.linspace(0, 2 * np.pi, 32)
    elif fault == "nan":
        record["w"][0, 0, 0] = np.nan
    elif fault == "shape":
        record["w"] = record["w"].transpose(1, 2, 0)
    else:
        del record["x"]
    path = tmp_path / "broken.npz"
    np.savez(path, **record)
    with pytest.raises(ValueError):
        load_measurements(path)
