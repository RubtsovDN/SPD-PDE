"""Сплайновая MultKAN из pykan. Архитектура и пороги взяты из опыта C2."""

from dataclasses import dataclass

import numpy as np
import torch

from .discovery import INPUTS, error, rms


def new_mult(seed=127):
    # Импорт нужен только при запуске сплайновой ветви.
    from kan import MultKAN

    return MultKAN(
        width=[len(INPUTS), [3, 2], 2, 1],
        grid=4,
        k=3,
        mult_arity=2,
        seed=seed,
        base_fun="identity",
        symbolic_enabled=False,
        auto_save=False,
        save_act=False,
        grid_range=[-2, 2],
        device="cpu",
    ).double()


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64)


@dataclass
class Spline:
    state: dict
    sx: np.ndarray
    sy: float
    path: list
    best: tuple
    seed: int

    @property
    def size(self):
        return self.best[1]

    def text(self):
        return "MultKAN · символьная формула не извлечена"

    def restore(self):
        net = new_mult(self.seed)
        net.load_state_dict(self.state)
        return net

    @torch.no_grad()
    def predict(self, x):
        return self.restore()(tensor(x / self.sx))[:, 0].numpy() * self.sy

    @torch.no_grad()
    def activations(self, x):
        """До и после отсечения для одних и тех же входных точек."""
        net = self.restore()
        net.save_act = True
        net(tensor(x / self.sx))
        after = [a.numpy().copy() for a in net.spline_postacts]
        before_x = [a.numpy().copy() for a in net.spline_preacts]
        for layer in net.act_fun:
            layer.mask.fill_(1)
        net(tensor(x / self.sx))
        before = [a.numpy().copy() for a in net.spline_postacts]
        return before, after, before_x


def fit_mult(train, val, steps=65, seed=127):
    """Масштабы по первому блоку, число активных рёбер по второму."""
    x, y = train
    v, z = val
    sx, sy = np.maximum(2 * rms(x), 1e-10), float(rms(y))
    if sy <= 0:
        raise ValueError("Для обучения нужна ненулевая производная")
    net = new_mult(seed)
    tx, ty, vx = tensor(x / sx), tensor(y / sy), tensor(v / sx)
    optim = torch.optim.LBFGS(
        [w for w in net.parameters() if w.requires_grad],
        lr=0.8,
        max_iter=steps,
        history_size=15,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optim.zero_grad()
        loss = (net(tx)[:, 0] - ty).square().mean()
        loss.backward()
        return loss

    optim.step(closure)
    net.save_act = True
    with torch.no_grad():
        net(tx)
        # Вклад каждого ребра выражен в долях максимума внутри его слоя.
        influence = [a.square().mean(0).sqrt().T for a in net.spline_postacts]
        influence = [s / s.max().clamp_min(1e-10) for s in influence]
        net.save_act = False
        options = []
        for cut in (0.0, 0.005, 0.015, 0.03, 0.06, 0.12, 0.20, 0.35):
            for layer, s in zip(net.act_fun, influence):
                layer.mask.copy_(s >= cut)
            loss = error(z, net(vx)[:, 0].numpy() * sy)
            options.append((loss, sum(int(layer.mask.sum()) for layer in net.act_fun), cut))
        tol = min(e[0] for e in options) * 1.03 + 0.001
        best = min([o for o in options if o[0] <= tol], key=lambda o: (o[1], o[0]))
        for layer, s in zip(net.act_fun, influence):
            layer.mask.copy_(s >= best[2])
        # Не сохраняем обучающие активации у всех 143 сетей.
        state = {name: value.clone() for name, value in net.state_dict().items()}
    return Spline(state, sx, sy, options, best, seed)
