"""SPDNet и контрольная полносвязная сеть с общей функцией потерь."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from .models import support_matrix


class MaskNet(nn.Module):
    def __init__(self, n_outputs, spd=True, eps=1e-5):
        super().__init__()
        self.spd = spd
        self.floor = 1.1 * eps
        d = 12 if spd else 17
        if spd:
            self.W = nn.Parameter(torch.linalg.qr(torch.randn(17, d, dtype=torch.float64)).Q)
        self.register_buffer("indices", torch.triu_indices(d, d))
        self.head = nn.Sequential(
            nn.Linear(d * (d + 1) // 2, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU()
        )
        self.out = nn.Linear(32, n_outputs)
        self.double()

    def forward(self, s):
        if self.spd:
            # QR сохраняет полный ранг проекции и положительную определённость.
            w = torch.linalg.qr(self.W).Q
            lam, q = torch.linalg.eigh(w.T @ s @ w)
            s = (q * lam.clamp_min(self.floor).log().unsqueeze(1)) @ q.mT
        i, j = self.indices
        h = self.head(s[:, i, j] * torch.where(i == j, 1.0, 2**0.5))
        return self.out(h), h


@dataclass
class FittedMask:
    network: MaskNet
    channels: np.ndarray
    cut: float
    losses: list

    @torch.no_grad()
    def encode(self, matrices):
        logits, hidden = self.network(torch.as_tensor(matrices, dtype=torch.float64))
        # NaN обозначает каналы без положительных примеров в обучении.
        prob = np.full((len(matrices), 16), np.nan)
        prob[:, self.channels] = logits.sigmoid().numpy()
        return prob, hidden.numpy()


def fit_mask(s, data, *, spd=True, epochs=90, eps=1e-5):
    """Ни порог, ни момент остановки не зависят от скрытых законов."""
    if epochs < 1:
        raise ValueError("Нужна хотя бы одна эпоха")
    train, dev = data.indices("train"), data.indices("dev")
    masks = support_matrix()
    channels = np.flatnonzero(masks[data.model[train]].any(axis=0))
    torch.manual_seed(data.plan.seed)
    net = MaskNet(len(channels), spd, eps)
    x = torch.as_tensor(s, dtype=torch.float64)
    y = torch.as_tensor(masks[data.model][:, channels], dtype=torch.float64)
    n_pos = y[train].sum(0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=((len(train) - n_pos) / n_pos).sqrt())
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.0005)
    gen = np.random.default_rng(data.plan.seed)
    history = []
    best, at, state = np.inf, 0, None
    for epoch in range(epochs):
        for batch in np.array_split(gen.permutation(train), int(np.ceil(len(train) / 96))):
            opt.zero_grad()
            loss = criterion(net(x[batch])[0], y[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            value = criterion(net(x[dev])[0], y[dev]).item()
        history.append(value)
        if value < best:
            best, at, state = value, epoch, deepcopy(net.state_dict())
        if epoch - at >= 15:
            break
    if state is None:
        raise FloatingPointError("Сеть не получила конечную ошибку на dev")
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        prob = net(x[dev])[0].sigmoid().numpy()
    cut = max(
        np.arange(0.20, 0.81, 0.05),
        key=lambda t: f1_score(y[dev].numpy(), prob >= t, average="micro"),
    )
    return FittedMask(net, channels, cut, history)
