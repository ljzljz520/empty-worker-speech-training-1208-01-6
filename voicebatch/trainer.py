"""Training loop with explicit mask handling for the trailing remainder.

The masked trainer always sees fixed-size batches: missing seats in the final
batch carry ``mask=0`` and contribute nothing. The reference trainer only ever
sees the valid utterances. Both average gradients over the *same valid count*,
so their parameter updates must match within floating-point tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import BATCH_SIZE, N_CLASSES, N_FEATURES
from .corpus import Utterance, plan_batches
from .model import SoftmaxModel


@dataclass
class StepRecord:
    step: int
    epoch: int
    batch_index: int
    valid_count: int
    loss: float


@dataclass
class TrainResult:
    remainder: int | None
    n_valid: int
    steps: int
    losses: list[float] = field(default_factory=list)
    parameters: list[float] = field(default_factory=list)
    last_utt_index: int = -1
    last_utt_label: int = -1
    last_pred: int = -1
    last_probs: list[float] = field(default_factory=list)
    last_wav: str = ""
    max_abs_diff_vs_ref: float = 0.0
    step_records: list[StepRecord] = field(default_factory=list)


def _softmax(z: list[float]) -> list[float]:
    import math

    m = max(z)
    exps = [math.exp(v - m) for v in z]
    total = sum(exps)
    return [e / total for e in exps]


def _zero_grads():
    return [[0.0] * N_FEATURES for _ in range(N_CLASSES)], [0.0] * N_CLASSES


def _accumulate(model: SoftmaxModel, x, label: int, grad_W, grad_b):
    probs = _softmax(model.logits(x))
    import math

    loss = -math.log(max(probs[label], 1e-12))
    for c in range(N_CLASSES):
        err = probs[c] - (1.0 if c == label else 0.0)
        grad_b[c] += err
        for k in range(N_FEATURES):
            grad_W[c][k] += err * x[k]
    return loss


def train_masked(
    corpus: list[Utterance], n_valid: int, epochs: int = 2
) -> tuple[SoftmaxModel, list[StepRecord]]:
    """Fixed-size batches; invalid padding slots are masked out of the update."""
    model = SoftmaxModel()
    sizes = plan_batches(n_valid)
    records: list[StepRecord] = []
    step = 0
    for epoch in range(epochs):
        cursor = 0
        for batch_index, size in enumerate(sizes):
            grad_W, grad_b = _zero_grads()
            loss_sum = 0.0
            for slot in range(BATCH_SIZE):
                valid = slot < size
                if not valid:
                    continue
                u = corpus[cursor + slot]
                loss_sum += _accumulate(model, u.features, u.label, grad_W, grad_b)
            # Mean over valid voices only -- padding never enters the update.
            model.apply_gradients(grad_W, grad_b, 1.0 / size)
            step += 1
            records.append(
                StepRecord(step, epoch, batch_index, size, loss_sum / size)
            )
            cursor += size
    return model, records


def train_reference(
    corpus: list[Utterance], n_valid: int, epochs: int = 2
) -> SoftmaxModel:
    """Reference: iterate only the valid utterances, no padding at all."""
    model = SoftmaxModel()
    sizes = plan_batches(n_valid)
    for _ in range(epochs):
        cursor = 0
        for size in sizes:
            grad_W, grad_b = _zero_grads()
            for j in range(size):
                u = corpus[cursor + j]
                _accumulate(model, u.features, u.label, grad_W, grad_b)
            model.apply_gradients(grad_W, grad_b, 1.0 / size)
            cursor += size
    return model


def run(
    corpus: list[Utterance],
    remainder: int | None,
    n_valid: int,
    epochs: int = 2,
) -> TrainResult:
    if n_valid == 0:
        # Empty seat: no utterances, no optimizer step, parameters are the
        # deterministic initialization and the step number is untouched.
        model = SoftmaxModel()
        return TrainResult(
            remainder=remainder,
            n_valid=0,
            steps=0,
            parameters=model.parameters(),
        )

    model, records = train_masked(corpus, n_valid, epochs)
    ref = train_reference(corpus, n_valid, epochs)
    params = model.parameters()
    ref_params = ref.parameters()
    max_diff = max(abs(a - b) for a, b in zip(params, ref_params))

    last = corpus[n_valid - 1]
    pred, probs = model.predict(last.features)
    return TrainResult(
        remainder=remainder,
        n_valid=n_valid,
        steps=len(records),
        losses=[r.loss for r in records],
        parameters=params,
        last_utt_index=last.index,
        last_utt_label=last.label,
        last_pred=pred,
        last_probs=probs,
        last_wav=last.wav_path,
        max_abs_diff_vs_ref=max_diff,
        step_records=records,
    )
