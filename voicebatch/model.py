"""Tiny deterministic softmax classifier used as the trainable 'parameters'."""

from __future__ import annotations

import math
import random

from . import N_CLASSES, N_FEATURES

INIT_SEED = 20261208
LEARNING_RATE = 0.1


class SoftmaxModel:
    def __init__(self, seed: int = INIT_SEED):
        rng = random.Random(seed)
        self.W = [
            [rng.gauss(0.0, 0.1) for _ in range(N_FEATURES)]
            for _ in range(N_CLASSES)
        ]
        self.b = [0.0] * N_CLASSES

    def logits(self, x: tuple[float, ...]) -> list[float]:
        return [
            self.b[c] + sum(self.W[c][k] * x[k] for k in range(N_FEATURES))
            for c in range(N_CLASSES)
        ]

    def predict(self, x: tuple[float, ...]) -> tuple[int, list[float]]:
        z = self.logits(x)
        m = max(z)
        exps = [math.exp(v - m) for v in z]
        total = sum(exps)
        probs = [e / total for e in exps]
        return max(range(N_CLASSES), key=lambda c: probs[c]), probs

    def apply_gradients(
        self, grad_W: list[list[float]], grad_b: list[float], scale: float
    ) -> None:
        for c in range(N_CLASSES):
            self.b[c] -= LEARNING_RATE * scale * grad_b[c]
            for k in range(N_FEATURES):
                self.W[c][k] -= LEARNING_RATE * scale * grad_W[c][k]

    def parameters(self) -> list[float]:
        flat = []
        for row in self.W:
            flat.extend(row)
        flat.extend(self.b)
        return flat

    def load_parameters(self, flat: list[float]) -> None:
        w_count = N_CLASSES * N_FEATURES
        for c in range(N_CLASSES):
            for k in range(N_FEATURES):
                self.W[c][k] = flat[c * N_FEATURES + k]
        self.b = flat[w_count:]
