"""Historical emission calibration for trajectory belief smoothing.

The teacher/student log probabilities already computed by SDAR contain more
than a signed gap.  This module extracts a compact decision-span feature vector
and learns how that vector relates to a recoverable on/off-track state using
only completed trajectories from earlier training steps.  It has no model
forward pass and is deliberately independent from Ray and trainer state.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Sequence

import torch


DECISION_FEATURE_NAMES = (
    "mean_abs_teacher_student_gap",
    "mean_teacher_log_probability",
    "mean_student_log_probability",
)


@dataclass(frozen=True)
class EmissionFitConfig:
    """Configuration for terminal-supervised sequence emission fitting."""

    switch_probability: float = 0.15
    ridge: float = 0.10
    feature_clip: float = 4.0
    llr_clip: float = 4.0
    minimum_feature_scale: float = 1.0e-3
    minimum_class_count: int = 4
    max_iterations: int = 100
    base_rate_smoothing: float = 1.0

    def validate(self) -> None:
        if not 0.0 < self.switch_probability < 1.0:
            raise ValueError("switch_probability must be in (0, 1)")
        if self.ridge < 0.0:
            raise ValueError("ridge must be non-negative")
        if self.feature_clip <= 0.0 or self.llr_clip <= 0.0:
            raise ValueError("feature_clip and llr_clip must be positive")
        if self.minimum_feature_scale <= 0.0:
            raise ValueError("minimum_feature_scale must be positive")
        if self.minimum_class_count < 1 or self.max_iterations < 1:
            raise ValueError("minimum_class_count and max_iterations must be positive")
        if self.base_rate_smoothing <= 0.0:
            raise ValueError("base_rate_smoothing must be positive")


@dataclass(frozen=True)
class FittedTerminalEmission:
    """A fitted linear observation LLR with historical normalization."""

    center: torch.Tensor
    scale: torch.Tensor
    weights: torch.Tensor
    historical_base_rate: float
    switch_probability: float
    feature_clip: float
    llr_clip: float
    training_log_loss: float
    null_log_loss: float
    available: bool


@dataclass(frozen=True)
class ReliabilityGateResult:
    """Paired held-out improvement over a constant base-rate predictor."""

    brier: float
    null_brier: float
    mean_improvement: float
    improvement_standard_error: float
    lower_confidence_bound: float
    strength: float
    enabled: bool


def _validate_probability(name: str, value: float) -> float:
    value = float(value)
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be in (0, 1), got {value}")
    return value


def stationary_transition_matrix(
    base_rate: float,
    switch_probability: float,
) -> torch.Tensor:
    """Return a two-state transition whose stationary on-track mass is fixed.

    ``switch_probability`` controls the second eigenvalue, ``1 - kappa``,
    independently of the base rate.  This avoids the old default transition's
    accidental 0.692 stationary on-track probability.
    """
    pi = _validate_probability("base_rate", base_rate)
    kappa = _validate_probability("switch_probability", switch_probability)
    recovery = kappa * pi
    derailment = kappa * (1.0 - pi)
    return torch.tensor(
        [[1.0 - recovery, recovery], [derailment, 1.0 - derailment]],
        dtype=torch.float64,
    )


def beta_smoothed_base_rate(
    outcomes: torch.Tensor | Sequence[float],
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> float:
    """Estimate a non-degenerate batch base rate with a Beta prior."""
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError("alpha and beta must be positive")
    values = torch.as_tensor(outcomes, dtype=torch.float64).reshape(-1)
    if values.numel() == 0 or not bool(torch.isfinite(values).all()):
        raise ValueError("outcomes must be non-empty and finite")
    if bool(((values < 0.0) | (values > 1.0)).any()):
        raise ValueError("outcomes must be in [0, 1]")
    return float((values.sum() + alpha) / (values.numel() + alpha + beta))


def decision_token_indices(
    tokens: Sequence[str],
    *,
    tags: Sequence[str] = ("action", "search", "answer"),
) -> list[int]:
    """Locate the last complete decision block, case-insensitively.

    Search agents use ``<search>``/``<answer>`` while embodied agents use
    ``<action>``.  A suffix after ``</think>`` or ``</reason>`` is used for other agent formats,
    and the full response is the final conservative fallback.
    """
    if not tokens:
        return []
    text = "".join(tokens)
    lowered = text.lower()
    best_span: tuple[int, int] | None = None
    for tag in tags:
        opening = f"<{tag.lower()}>"
        closing = f"</{tag.lower()}>"
        start = lowered.rfind(opening)
        if start < 0:
            continue
        content_start = start + len(opening)
        content_end = lowered.find(closing, content_start)
        if content_end >= 0 and (best_span is None or start > best_span[0]):
            best_span = (content_start, content_end)

    if best_span is None:
        reasoning_ends = [
            lowered.rfind(tag) + len(tag)
            for tag in ("</think>", "</reason>")
            if tag in lowered
        ]
        if reasoning_ends:
            best_span = (max(reasoning_ends), len(text))
        else:
            best_span = (0, len(text))

    content_start, content_end = best_span
    indices = []
    offset = 0
    for index, token in enumerate(tokens):
        token_end = offset + len(token)
        if token_end > content_start and offset < content_end:
            indices.append(index)
        offset = token_end
    return indices or list(range(len(tokens)))


@torch.no_grad()
def aggregate_decision_features(
    tokens: Sequence[str],
    teacher_log_probs: torch.Tensor | Sequence[float],
    student_log_probs: torch.Tensor | Sequence[float],
) -> torch.Tensor:
    """Build the three decision-span features used by the learned emission."""
    teacher = torch.as_tensor(teacher_log_probs, dtype=torch.float64).reshape(-1)
    student = torch.as_tensor(student_log_probs, dtype=torch.float64).reshape(-1)
    if teacher.shape != student.shape or teacher.numel() != len(tokens):
        raise ValueError("tokens and teacher/student log probabilities must align")
    if teacher.numel() == 0 or not bool(torch.isfinite(teacher).all()) or not bool(
        torch.isfinite(student).all()
    ):
        raise ValueError("decision features require non-empty finite log probabilities")
    indices = torch.tensor(decision_token_indices(tokens), dtype=torch.long)
    teacher = teacher[indices]
    student = student[indices]
    gap = teacher - student
    return torch.stack((gap.abs().mean(), teacher.mean(), student.mean()))


def _validate_sequences(
    sequences: Sequence[torch.Tensor],
    outcomes: torch.Tensor | Sequence[float] | None = None,
) -> tuple[list[torch.Tensor], torch.Tensor | None]:
    if not sequences:
        raise ValueError("at least one feature sequence is required")
    normalized = [torch.as_tensor(value, dtype=torch.float64) for value in sequences]
    feature_count = normalized[0].shape[1] if normalized[0].ndim == 2 else -1
    for sequence in normalized:
        if sequence.ndim != 2 or sequence.shape[0] < 1 or sequence.shape[1] != feature_count:
            raise ValueError("feature sequences must be non-empty [turns, features] tensors")
        if not bool(torch.isfinite(sequence).all()):
            raise ValueError("feature sequences must be finite")
    target = None
    if outcomes is not None:
        target = torch.as_tensor(outcomes, dtype=torch.float64).reshape(-1)
        if target.numel() != len(normalized) or not bool(torch.isfinite(target).all()):
            raise ValueError("outcomes must be finite and match the sequence count")
        if bool(((target < 0.0) | (target > 1.0)).any()):
            raise ValueError("outcomes must be in [0, 1]")
    return normalized, target


def _trajectory_balanced_statistics(
    sequences: Sequence[torch.Tensor],
    minimum_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    values = torch.cat(list(sequences), dim=0)
    row_weights = torch.cat(
        [torch.full((len(sequence),), 1.0 / len(sequence), dtype=torch.float64) for sequence in sequences]
    )
    row_weights /= row_weights.sum()
    center = (values * row_weights[:, None]).sum(dim=0)
    raw_scale = ((values - center).square() * row_weights[:, None]).sum(dim=0).sqrt()
    variable = raw_scale >= minimum_scale
    scale = raw_scale.clamp_min(minimum_scale)
    return center, scale, variable


def _pad_sequences(sequences: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    max_length = max(len(sequence) for sequence in sequences)
    feature_count = sequences[0].shape[1]
    padded = torch.zeros((len(sequences), max_length, feature_count), dtype=torch.float64)
    mask = torch.zeros((len(sequences), max_length), dtype=torch.bool)
    for row, sequence in enumerate(sequences):
        padded[row, : len(sequence)] = sequence
        mask[row, : len(sequence)] = True
    return padded, mask


def _final_on_track_probability(
    standardized: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
    *,
    base_rate: float,
    switch_probability: float,
    llr_clip: float,
) -> torch.Tensor:
    transition = stationary_transition_matrix(base_rate, switch_probability)
    log_transition = transition.log()
    log_prior = torch.tensor([1.0 - base_rate, base_rate], dtype=torch.float64).log()
    llr = (standardized @ weights).clamp(-llr_clip, llr_clip)
    emission = torch.stack((-0.5 * llr, 0.5 * llr), dim=-1)

    log_alpha = log_prior + emission[:, 0]
    log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True)
    for turn in range(1, standardized.shape[1]):
        prediction = torch.logsumexp(log_alpha[:, :, None] + log_transition, dim=1)
        updated = prediction + emission[:, turn]
        updated = updated - torch.logsumexp(updated, dim=1, keepdim=True)
        log_alpha = torch.where(mask[:, turn, None], updated, log_alpha)
    return log_alpha[:, 1].exp()


def fit_terminal_supervised_emission(
    sequences: Sequence[torch.Tensor],
    outcomes: torch.Tensor | Sequence[float],
    *,
    config: EmissionFitConfig = EmissionFitConfig(),
) -> FittedTerminalEmission:
    """Fit a linear turn LLR through final-state sequence likelihood.

    Every trajectory receives equal weight in feature normalization and in the
    objective.  There is no per-turn pseudo-label: terminal outcomes supervise
    the final filtered state through the Markov recurrence.
    """
    config.validate()
    normalized, target = _validate_sequences(sequences, outcomes)
    assert target is not None
    center, scale, variable = _trajectory_balanced_statistics(
        normalized, config.minimum_feature_scale
    )
    standardized = [((value - center) / scale).clamp(-config.feature_clip, config.feature_clip) for value in normalized]
    padded, mask = _pad_sequences(standardized)
    base_rate = beta_smoothed_base_rate(
        target,
        alpha=config.base_rate_smoothing,
        beta=config.base_rate_smoothing,
    )
    null_probability = torch.full_like(target, base_rate).clamp(1.0e-8, 1.0 - 1.0e-8)
    null_loss = float(
        -(target * null_probability.log() + (1.0 - target) * (1.0 - null_probability).log()).mean()
    )
    enough_classes = bool(
        (target >= 0.5).sum() >= config.minimum_class_count
        and (target < 0.5).sum() >= config.minimum_class_count
    )
    if not enough_classes or not bool(variable.any()):
        return FittedTerminalEmission(
            center=center,
            scale=scale,
            weights=torch.zeros_like(center),
            historical_base_rate=base_rate,
            switch_probability=config.switch_probability,
            feature_clip=config.feature_clip,
            llr_clip=config.llr_clip,
            training_log_loss=null_loss,
            null_log_loss=null_loss,
            available=False,
        )

    weights = torch.zeros(center.numel(), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weights],
        lr=0.5,
        max_iter=config.max_iterations,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        predicted = _final_on_track_probability(
            padded,
            mask,
            weights,
            base_rate=base_rate,
            switch_probability=config.switch_probability,
            llr_clip=config.llr_clip,
        ).clamp(1.0e-8, 1.0 - 1.0e-8)
        log_loss = -(
            target * predicted.log() + (1.0 - target) * (1.0 - predicted).log()
        ).mean()
        loss = log_loss + config.ridge * weights.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        fitted_weights = weights.detach().clone()
        fitted_weights[~variable] = 0.0
        predicted = _final_on_track_probability(
            padded,
            mask,
            fitted_weights,
            base_rate=base_rate,
            switch_probability=config.switch_probability,
            llr_clip=config.llr_clip,
        ).clamp(1.0e-8, 1.0 - 1.0e-8)
        training_loss = float(
            -(target * predicted.log() + (1.0 - target) * (1.0 - predicted).log()).mean()
        )
    return FittedTerminalEmission(
        center=center,
        scale=scale,
        weights=fitted_weights,
        historical_base_rate=base_rate,
        switch_probability=config.switch_probability,
        feature_clip=config.feature_clip,
        llr_clip=config.llr_clip,
        training_log_loss=training_loss,
        null_log_loss=null_loss,
        available=bool(fitted_weights.abs().max() > 1.0e-8),
    )


@torch.no_grad()
def emission_log_likelihood_ratio(
    model: FittedTerminalEmission,
    sequence: torch.Tensor,
) -> torch.Tensor:
    """Apply a historical emission model to one current trajectory."""
    values = torch.as_tensor(sequence, dtype=torch.float64)
    if values.ndim != 2 or values.shape[1] != model.weights.numel() or values.shape[0] < 1:
        raise ValueError("sequence must be a non-empty [turns, features] tensor")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("sequence must be finite")
    standardized = ((values - model.center) / model.scale).clamp(
        -model.feature_clip, model.feature_clip
    )
    return (standardized @ model.weights).clamp(-model.llr_clip, model.llr_clip)


@torch.no_grad()
def predict_terminal_on_track(
    model: FittedTerminalEmission,
    sequences: Sequence[torch.Tensor],
    *,
    base_rate: float | None = None,
) -> torch.Tensor:
    """Predict unanchored final on-track probabilities for held-out sequences."""
    normalized, _ = _validate_sequences(sequences)
    standardized = [
        ((value - model.center) / model.scale).clamp(-model.feature_clip, model.feature_clip)
        for value in normalized
    ]
    padded, mask = _pad_sequences(standardized)
    prediction_base_rate = model.historical_base_rate if base_rate is None else base_rate
    return _final_on_track_probability(
        padded,
        mask,
        model.weights,
        base_rate=_validate_probability("base_rate", prediction_base_rate),
        switch_probability=model.switch_probability,
        llr_clip=model.llr_clip,
    )


@torch.no_grad()
def heldout_reliability_gate(
    predictions: torch.Tensor | Sequence[float],
    outcomes: torch.Tensor | Sequence[float],
    *,
    null_probability: float | torch.Tensor | Sequence[float],
    confidence_z: float = 1.645,
    maximum_strength: float = 1.0,
) -> ReliabilityGateResult:
    """Build a conservative scalar gate from paired held-out Brier gains."""
    if confidence_z < 0.0 or maximum_strength < 0.0:
        raise ValueError("confidence_z and maximum_strength must be non-negative")
    predicted = torch.as_tensor(predictions, dtype=torch.float64).reshape(-1)
    target = torch.as_tensor(outcomes, dtype=torch.float64).reshape(-1)
    if predicted.shape != target.shape or predicted.numel() < 2:
        raise ValueError("predictions and outcomes must match and contain at least two rows")
    if not bool(torch.isfinite(predicted).all()) or not bool(torch.isfinite(target).all()):
        raise ValueError("predictions and outcomes must be finite")
    if bool(((target < 0.0) | (target > 1.0)).any()):
        raise ValueError("outcomes must be in [0, 1]")

    null = torch.as_tensor(null_probability, dtype=torch.float64).reshape(-1)
    if null.numel() == 1:
        null = torch.full_like(target, float(null))
    if null.shape != target.shape or not bool(torch.isfinite(null).all()):
        raise ValueError("null_probability must be finite and scalar or match outcomes")
    if bool(((null <= 0.0) | (null >= 1.0)).any()):
        raise ValueError("null_probability must be strictly between zero and one")

    model_loss = (predicted - target).square()
    null_loss = (null - target).square()
    improvement = null_loss - model_loss
    mean_improvement = float(improvement.mean())
    standard_error = float(improvement.std(unbiased=True) / sqrt(improvement.numel()))
    lower_bound = mean_improvement - confidence_z * standard_error
    null_brier = float(null_loss.mean())
    strength = 0.0
    if lower_bound > 0.0 and null_brier > 0.0:
        strength = min(float(maximum_strength), lower_bound / null_brier)
    return ReliabilityGateResult(
        brier=float(model_loss.mean()),
        null_brier=null_brier,
        mean_improvement=mean_improvement,
        improvement_standard_error=standard_error,
        lower_confidence_bound=lower_bound,
        strength=strength,
        enabled=strength > 0.0,
    )
