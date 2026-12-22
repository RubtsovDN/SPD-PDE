"""Каталог законов и спектральный генератор на периодическом квадрате."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.signal import resample

DT = 0.04
SIZE = 32
N_KNOWN = 12
FAMILIES = ("Диффузия", "Перенос", "Дисперсия", "Реакция")
CHANNELS = (
    "w",
    "w²",
    "w³",
    "wₓ",
    "wᵧ",
    "Δw",
    "wₓₓ−wᵧᵧ",
    "wₓᵧ",
    "Δ²w",
    "∂ₓΔw",
    "∂ᵧΔw",
    "w·wₓ",
    "w·wᵧ",
    "|∇w|²",
    "w·Δw",
    "u·wₓ+v·wᵧ",
)
INPUTS = ("w", "wₓ", "wᵧ", "Δw", "wₓₓ−wᵧᵧ", "wₓᵧ", "Δ²w", "∂ₓΔw", "u", "v")


@dataclass(frozen=True)
class Law:
    name: str
    family: int
    rhs: str
    # Порядок индексов совпадает с порядком коэффициентов генератора.
    support: tuple[int, ...] | None


LAWS = (
    Law("Фик", 0, "DΔw", (5,)),
    Law("Анизотропия", 0, "DΔw + aA", (5, 6)),
    Law("Бигармоника", 0, "−BΔ²w", (8,)),
    Law("Перенос", 1, "T", (3, 4)),
    Law("Перенос + диффузия", 1, "T + DΔw", (3, 4, 5)),
    Law("Перенос + потери", 1, "T − rw", (0, 3, 4)),
    Law("Дисперсия", 2, "sP", (9,)),
    Law("Дисперсия + диффузия", 2, "DΔw + sP", (5, 9)),
    Law("Дисперсия + потери", 2, "sP − rw", (0, 9)),
    Law("Распад", 3, "−rw", (0,)),
    Law("Диффузия + распад", 3, "DΔw − rw", (0, 5)),
    Law("Кубические потери", 3, "−gw³", (2,)),
    Law("Поворот осей", 0, "DΔw + aA + bwₓᵧ", (5, 6, 7)),
    Law("Аллен–Кан", 3, "DΔw + rw − gw³", (5, 0, 2)),
    Law("Бюргерс", 1, "DΔw − cₓwwₓ", (5, 11)),
    Law("Навье–Стокс", 1, "DΔw − (uwₓ + vwᵧ)", (5, 15)),
    Law("Насыщение", 3, "DΔw − r tanh(βw)", None),
    Law("Смешанный аргумент", 3, "DΔw − r tanh(βw − ηΔw)", None),
    Law("Синусоидальная реакция", 3, "DΔw − r sin(w)", None),
)


def support_matrix():
    """Для сравнения масок. У последних трёх законов точной маски нет."""
    result = np.zeros((len(LAWS), len(CHANNELS)), dtype=bool)
    for i, law in enumerate(LAWS):
        if law.support is not None:
            result[i, list(law.support)] = True
    return result


@lru_cache(maxsize=12)
def symbols(size):
    """Множители Фурье для 10 полей INPUTS. Ось x последняя."""
    if size < 4:
        raise ValueError("Нужно хотя бы четыре узла по каждой оси")
    freq = np.fft.fftfreq(size, d=1 / size)
    kx, ky = np.meshgrid(freq, freq)
    k2 = kx**2 + ky**2
    # Нечётные производные на частоте Найквиста обнуляем.
    ix = 1j * kx * (abs(kx) < size / 2)
    iy = 1j * ky * (abs(ky) < size / 2)
    inv = np.divide(1.0, k2, out=np.zeros_like(k2), where=k2 > 0)
    # Δψ=w−mean(w), (u,v)=(-ψ_y,ψ_x).
    ops = np.stack(
        [
            np.ones_like(k2),
            ix,
            iy,
            -k2,
            ky**2 - kx**2,
            ix * iy,
            k2 * k2,
            -ix * k2,
            iy * inv,
            -ix * inv,
        ]
    )
    ops.setflags(write=False)
    return ops


def physical(spectrum):
    return np.fft.ifft2(spectrum).real


def initial_spectrum(trial, seed, size=SIZE):
    """Один номер опыта задаёт одно начальное поле для всех уравнений."""
    rng = np.random.default_rng([seed, trial])
    k2 = -symbols(SIZE)[3].real
    initial = np.fft.fft2(rng.normal(size=k2.shape))
    initial *= ((k2 > 0) & (k2 <= 36)) * np.exp(-k2 / rng.uniform(14, 42))
    initial *= rng.uniform(0.45, 0.70) / physical(initial).std()
    if size != SIZE:
        if size <= 12:
            raise ValueError("Для начальных частот до 6 нужна сетка крупнее 12×12")
        field = resample(resample(physical(initial), size, axis=0), size, axis=1)
        initial = np.fft.fft2(field)
    return initial


def simulate(trial, model, *, seed=127, size=SIZE):
    """Вернуть 41 кадр и параметры. Параметры нужны только для оценки результата."""
    if not 0 <= model < len(LAWS):
        raise ValueError("Номер модели вне каталога")
    if size != SIZE and model >= N_KNOWN:
        raise ValueError("Другие размеры сетки предусмотрены для проверки известных законов")
    ops = symbols(size)
    spectrum = initial_spectrum(trial, seed, size)
    rng = np.random.default_rng([seed, trial, model, 1])
    D = rng.uniform(0.017, 0.043)
    a = D * rng.uniform(0.28, 0.62)
    B = rng.uniform(0.00045, 0.0014)
    cx, cy = rng.uniform(0.34, 0.91), rng.uniform(-0.57, 0.57)
    s, r, g = rng.uniform(0.008, 0.025), rng.uniform(0.24, 0.56), rng.uniform(0.25, 0.55)
    times = np.arange(41)[:, None, None] * DT

    # Для линейных уравнений каждая мода эволюционирует независимо.
    if model < 11 or model == 12:
        coef = [
            (D,),
            (D, a),
            (-B,),
            (-cx, -cy),
            (-cx, -cy, D),
            (-r, -cx, -cy),
            (s,),
            (D, s),
            (-r, s),
            (-r,),
            (-r, D),
        ]
        params = coef[model] if model < 11 else (D, a, D * rng.uniform(0.45, 0.96))
        op_ids = {0: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7}
        rate = sum(c * ops[op_ids[j]] for j, c in zip(LAWS[model].support, params, strict=True))
        return physical(spectrum * np.exp(times * rate)), np.array(params)
    if model == 11:
        w0 = physical(spectrum)
        return w0 / np.sqrt(1 + 2 * g * times * w0**2), np.array([-g])

    if model == 14:
        D, cx = rng.uniform(0.06, 0.085), rng.uniform(0.16, 0.30)
    beta, eta = rng.uniform(1.65, 2.4), rng.uniform(0.045, 0.09)
    params = {
        13: (D, r, -g),
        14: (D, -cx),
        15: (D, -1.0),
        16: (D, -r, beta),
        17: (D, -r, beta, -eta),
        18: (D, -r),
    }[model]
    k2 = -ops[3].real

    def rhs(z):
        w = physical(z)
        if model == 13:
            reaction = r * w - g * w**3
        elif model == 14:
            reaction = -cx * w * physical(ops[1] * z)
        elif model == 15:
            reaction = -physical(ops[8] * z) * physical(ops[1] * z) - physical(
                ops[9] * z
            ) * physical(ops[2] * z)
        elif model == 16:
            reaction = -r * np.tanh(beta * w)
        elif model == 17:
            reaction = -r * np.tanh(beta * w - eta * physical(-k2 * z))
        else:
            reaction = -r * np.sin(w)
        return -D * k2 * z + np.fft.fft2(reaction)

    # Два подшага RK4 на каждый сохранённый кадр.
    h = DT / 2
    frames = [physical(spectrum)]
    for _ in range(40):
        for _ in range(2):
            k1 = rhs(spectrum)
            k2_step = rhs(spectrum + h * k1 / 2)
            k3 = rhs(spectrum + h * k2_step / 2)
            k4 = rhs(spectrum + h * k3)
            spectrum += h * (k1 + 2 * k2_step + 2 * k3 + k4) / 6
        frames.append(physical(spectrum))
    return np.stack(frames), np.array(params)
