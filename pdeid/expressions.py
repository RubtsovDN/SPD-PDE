"""Деревья значений и рёбра сети. Разметку и отрисовку задаёт ноутбук."""

from dataclasses import dataclass

import numpy as np

from .discovery import INPUTS, PAIRS, POLY_NAMES, P


@dataclass(frozen=True)
class Node:
    label: str
    kind: str
    children: tuple[int, ...] = ()


def expression_tree(formula):
    """Постфиксное представление формулы. Номера детей всегда меньше номера родителя."""
    nodes = []

    def add(label, kind, *children):
        nodes.append(Node(label, kind, children))
        return len(nodes) - 1

    def term(i, value):
        if i >= len(POLY_NAMES):
            j = i - len(POLY_NAMES)
            t = add("tanh" if j < P else "sin", "op", add(INPUTS[j % P], "x"))
        elif i < 3 * P:
            t = add(INPUTS[i % P], "x")
            if i >= P:
                t = add("z²" if i < 2 * P else "z³", "op", t)
        else:
            j, k = PAIRS[i - 3 * P]
            t = add("×", "op", add(INPUTS[j], "x"), add(INPUTS[k], "x"))
        return add(f"× {value:+.6g}", "weight", t)

    children = [term(i, formula.weights[i]) for i in np.flatnonzero(formula.weights)]
    if formula.alpha:
        args = [term(i, formula.inner[i]) for i in np.flatnonzero(formula.inner)]
        arg = args[0] if len(args) == 1 else add("Σ", "sum", *args)
        children.append(add(f"× {formula.alpha:+.6g}", "weight", add("tanh", "op", arg)))
    total = add("Σ", "sum", *children) if children else add("0", "weight")
    add("∂w/∂t", "root", total)
    return nodes


def network_edges(layers):
    """Топология MultKAN. Две пары из семи сумм участвуют в произведениях."""
    levels = [
        np.linspace(0.95, 0.05, 10),
        np.linspace(0.88, 0.12, 7),
        np.linspace(0.8, 0.2, 2),
        [0.5],
    ]
    source = levels[0]
    nodes = [(0, y, str(j + 1)) for j, y in enumerate(source)]
    edges = []
    for layer, f in enumerate(layers):
        strength = np.sqrt(np.mean(f**2, axis=0))
        strength = strength / max(strength.max(), 1.0e-10)
        right = [1.0, 2.55, 3.55][layer]
        left = [0.0, 1.62, 2.55][layer]
        dest = levels[layer + 1]
        for a, y in enumerate(dest):
            for b, z in enumerate(source):
                if strength[a, b] > 0:
                    edges.append((left, z, right, y, strength[a, b]))
            nodes.append((right, y, "Σ" if layer < 2 else "∂t"))
        if layer == 0:
            source = list(dest[:3]) + [np.mean(dest[3:5]), np.mean(dest[5:])]
            for a, y in enumerate(source):
                for j in [a] if a < 3 else [2 * a - 3, 2 * a - 2]:
                    edges.append((right, dest[j], 1.62, y, 0.75))
                nodes.append((1.62, y, "×" if a >= 3 else str(a + 1)))
        else:
            source = dest
    return nodes, edges


def strongest_edge(before, after):
    """Вход и выход активной функции с наибольшим разбросом на обучении."""
    std = after.std(axis=0)
    j, k = np.unravel_index(std.argmax(), std.shape)
    x, y = before[:, j, k], after[:, j, k]
    order = np.argsort(x)
    return k, j, x[order], y[order]
