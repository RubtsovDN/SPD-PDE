"""Наблюдения, производные и независимые временные блоки."""

from dataclasses import dataclass

import numpy as np

from .models import DT, LAWS, N_KNOWN, physical, simulate, symbols


def design(w, dt=DT):
    """Оси результата — время, y, x, канал. В последнем канале находится w_t."""
    w = np.asarray(w, dtype=float)
    if w.ndim != 3 or len(w) < 5 or w.shape[1] != w.shape[2]:
        raise ValueError("Ожидается поле размера (T,N,N), T ≥ 5")
    if not np.isfinite(w).all() or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Нужны конечные наблюдения и положительный шаг времени")
    # Шаблон не пересекает границы блока, переданного вызывающим кодом.
    y = (w[:-4] - 8 * w[1:-3] + 8 * w[3:-1] - w[4:]) / (12 * dt)
    z = np.fft.fft2(w[2:-2])
    op = symbols(w.shape[-1])
    features = np.stack([physical(a * z) for a in op], axis=-1)
    f, fx, fy, lap, diff, xy, bih, px, u, v = np.moveaxis(features, -1, 0)
    py = physical(op[2] * op[3] * z)
    H = np.stack(
        [
            f,
            f * f,
            f**3,
            fx,
            fy,
            lap,
            diff,
            xy,
            bih,
            px,
            py,
            f * fx,
            f * fy,
            fx * fx + fy * fy,
            f * lap,
            u * fx + v * fy,
            y,
        ],
        axis=-1,
    )
    return H, features


def gram(w, dt=DT):
    """Нецентрированные вторые моменты по всем доступным точкам блока."""
    H, _ = design(w, dt)
    rows = H.reshape(-1, H.shape[-1])
    return rows.T @ rows / len(rows)


def sample(w, limit=3000, dt=DT, seed=42):
    """Одни и те же строки для всех сравниваемых регрессоров."""
    H, x = design(w, dt)
    y = H[..., -1].ravel()
    ids = np.random.default_rng(seed).choice(len(y), min(limit, len(y)), replace=False)
    return x.reshape(-1, x.shape[-1])[ids], y[ids]


def split_time(w):
    if len(w) != 41:
        raise ValueError("В основном протоколе используется ровно 41 кадр")
    return w[:21], w[21:31], w[31:]


def load_measurements(path):
    """NPZ с w, t, x, y. Допустима только та же безразмерная периодическая сетка."""
    with np.load(path, allow_pickle=False) as data:
        if not {"w", "t", "x", "y"} <= set(data.files):
            raise ValueError("В файле нужны массивы w, t, x и y")
        w, t, x, y = (np.asarray(data[k], dtype=float) for k in ("w", "t", "x", "y"))
    if w.shape != (41, 32, 32) or t.shape != (41,) or not np.isfinite(w).all():
        raise ValueError("Нужны 41 конечное поле 32×32 и вектор времени")
    grid = np.arange(32) * 2 * np.pi / 32
    for axis in (x, y):
        if axis.shape != grid.shape or not np.allclose(axis, grid):
            raise ValueError("Требуются узлы [0,2π) без повторения правой границы")
    if not np.allclose(np.diff(t), DT):
        raise ValueError("Шаг времени должен быть 0.04 в тех же единицах, что и каталог")
    return w


@dataclass(frozen=True)
class Plan:
    train: int = 80
    dev: int = 10
    cal: int = 10
    test: int = 20
    seed: int = 127

    def __post_init__(self):
        if self.train < 3 or min(self.dev, self.cal, self.test) < 1:
            raise ValueError("Нужны три опоры на класс и непустые части выборки")


@dataclass
class Dataset:
    plan: Plan
    model: np.ndarray
    trial: np.ndarray
    phase: np.ndarray
    params: list
    fit: np.ndarray
    val: dict
    test: dict

    def indices(self, group):
        return np.flatnonzero(self.phase == group)

    def frames(self, i):
        # При необходимости генерируем только одну траекторию. Хранить весь куб не нужно.
        return simulate(int(self.trial[i]), int(self.model[i]), seed=self.plan.seed)[0]


def collect(plan=Plan()):
    """Разбиваем по номерам начальных полей, затем перебираем законы."""
    models, trials, phases, params, grams = [], [], [], [], []
    val, test = {}, {}
    trial = 0
    for phase in ("train", "dev", "cal", "test"):
        n_laws = len(LAWS) if phase == "test" else N_KNOWN
        for _ in range(getattr(plan, phase)):
            for model in range(n_laws):
                i = len(grams)
                w, theta = simulate(trial, model, seed=plan.seed)
                a, v, t = split_time(w)
                grams.append(gram(a))
                if phase in ("cal", "test"):
                    val[i] = gram(v)
                if phase == "test":
                    test[i] = gram(t)
                models.append(model)
                trials.append(trial)
                phases.append(phase)
                params.append(theta)
            trial += 1
    return Dataset(
        plan,
        np.array(models),
        np.array(trials),
        np.array(phases),
        params,
        np.stack(grams),
        val,
        test,
    )
