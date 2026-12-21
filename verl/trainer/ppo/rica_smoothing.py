"""Detached trajectory-level belief smoothing for multi-turn credit assignment.

The module is deliberately independent from Ray and trainer state. It turns
SDAR's token-level teacher/student gaps into bounded turn evidence, infers a
recoverable two-state trajectory in log space, and produces credit that can be
tested on CPU before any training integration.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class BeliefSmoothingConfig:
    """Parameters for a two-state off-track/on-track smoother."""

    derail_probability: float = 0.08
    recovery_probability: float = 0.18
    initial_on_track_probability: float = 0.75
    terminal_reliability: float = 0.90
    evidence_polarity: int = 1
    evidence_strength: float = 1.0
    evidence_clip: float = 4.0
    minimum_evidence_scale: float = 1.0e-3

    def validate(self) -> None:
        for name, value in (
            ("derail_probability", self.derail_probability),
            ("recovery_probability", self.recovery_probability),
        ):
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be in (0, 1), got {value}")
        if not 0.0 < self.initial_on_track_probability < 1.0:
            raise ValueError("initial_on_track_probability must be in (0, 1)")
        if not 0.5 <= self.terminal_reliability < 1.0:
            raise ValueError("terminal_reliability must be in [0.5, 1)")
        if self.evidence_polarity not in (-1, 1):
            raise ValueError("evidence_polarity must be either -1 or 1")
        if self.evidence_strength < 0.0:
            raise ValueError("evidence_strength must be non-negative")
        if self.evidence_clip <= 0.0 or self.minimum_evidence_scale <= 0.0:
            raise ValueError("evidence_clip and minimum_evidence_scale must be positive")


@dataclass(frozen=True)
class BeliefSmoothingResult:
    """Causal and hindsight beliefs for one ordered trajectory."""

    log_likelihood_ratio: torch.Tensor
    filtered_on_track: torch.Tensor
    smoothed_on_track: torch.Tensor
    transition_posterior: torch.Tensor
    credit: torch.Tensor


@dataclass(frozen=True)
class BatchBeliefSmoothingResult:
    """Row-aligned outputs for a batch containing one or more trajectories."""

    turn_evidence: torch.Tensor
    log_likelihood_ratio: torch.Tensor
    filtered_on_track: torch.Tensor
    smoothed_on_track: torch.Tensor
    filtered_credit: torch.Tensor
    smoothed_credit: torch.Tensor
    recovery_posterior: torch.Tensor
    derailment_posterior: torch.Tensor
    evidence_available: bool


@torch.no_grad()
def aggregate_turn_evidence(
    teacher_log_probs: torch.Tensor,
    student_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gate_beta: float = 5.0,
) -> torch.Tensor:
    """Aggregate SDAR token gaps into one bounded evidence value per turn.

    ``tanh(beta * gap / 2)`` is exactly ``2 * sigmoid(beta * gap) - 1``, so
    this reuses SDAR's existing confidence gate while preventing a few extreme
    token log-probabilities from dominating an entire turn.
    """
    if teacher_log_probs.shape != student_log_probs.shape:
        raise ValueError("teacher_log_probs and student_log_probs must have the same shape")
    if response_mask.shape != teacher_log_probs.shape:
        raise ValueError("response_mask must match the log-probability tensors")
    if teacher_log_probs.ndim != 2:
        raise ValueError("turn evidence expects tensors shaped [rows, response_tokens]")
    if gate_beta <= 0.0:
        raise ValueError("gate_beta must be positive")

    mask = response_mask.detach().to(device="cpu", dtype=torch.float64)
    token_gap = (
        teacher_log_probs.detach().to(device="cpu", dtype=torch.float64)
        - student_log_probs.detach().to(device="cpu", dtype=torch.float64)
    )
    bounded_support = torch.tanh(0.5 * float(gate_beta) * token_gap)
    token_count = mask.sum(dim=1)
    if bool((token_count <= 0).any()):
        raise ValueError("every turn must contain at least one valid response token")
    return (bounded_support * mask).sum(dim=1) / token_count


@torch.no_grad()
def robust_evidence_to_log_likelihood_ratio(
    evidence: torch.Tensor,
    *,
    strength: float = 1.0,
    clip: float = 4.0,
    minimum_scale: float = 1.0e-3,
) -> torch.Tensor:
    """Convert drifting turn evidence into calibrated observation potentials.

    Calibration is batch-level rather than trajectory-level so differences
    between trajectories are retained. Median/MAD makes the result invariant
    to positive affine changes in evidence. A standard-deviation fallback is
    used when the MAD is degenerate; completely constant evidence becomes a
    neutral likelihood ratio instead of an arbitrary state signal.
    """
    if strength < 0.0 or clip <= 0.0 or minimum_scale <= 0.0:
        raise ValueError("strength must be non-negative; clip and minimum_scale must be positive")
    values = evidence.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    if values.numel() == 0:
        raise ValueError("evidence must not be empty")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("evidence must contain only finite values")

    center = values.median()
    scale = 1.4826 * (values - center).abs().median()
    if float(scale) < minimum_scale:
        scale = values.std(unbiased=False)
    if float(scale) < minimum_scale:
        return torch.zeros_like(values)
    standardized = ((values - center) / scale).clamp(-clip, clip)
    return float(strength) * standardized


def _normalize_log_probabilities(log_values: torch.Tensor) -> torch.Tensor:
    return log_values - torch.logsumexp(log_values, dim=-1, keepdim=True)


def _terminal_log_potential(
    terminal_success: float | torch.Tensor | None,
    reliability: float,
) -> torch.Tensor:
    if terminal_success is None or reliability == 0.5:
        return torch.zeros(2, dtype=torch.float64)
    success = float(torch.as_tensor(terminal_success).detach())
    if not 0.0 <= success <= 1.0:
        raise ValueError("terminal_success must be in [0, 1]")
    on_probability = success * reliability + (1.0 - success) * (1.0 - reliability)
    off_probability = 1.0 - on_probability
    return torch.tensor([off_probability, on_probability], dtype=torch.float64).log()


@torch.no_grad()
def smooth_binary_trajectory(
    log_likelihood_ratio: torch.Tensor,
    *,
    terminal_success: float | torch.Tensor | None,
    config: BeliefSmoothingConfig = BeliefSmoothingConfig(),
) -> BeliefSmoothingResult:
    """Run causal filtering and terminal-anchored forward-backward smoothing.

    States are ordered as ``[off_track, on_track]``. The observation input is
    a log likelihood ratio ``log phi(e|on) - log phi(e|off)``; symmetric
    potentials ``[-llr/2, +llr/2]`` avoid requiring a separately fitted
    generative emission density.
    """
    config.validate()
    llr = log_likelihood_ratio.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    if llr.numel() == 0:
        raise ValueError("a trajectory must contain at least one turn")
    if not bool(torch.isfinite(llr).all()):
        raise ValueError("log_likelihood_ratio must contain only finite values")

    transition = torch.tensor(
        [
            [1.0 - config.recovery_probability, config.recovery_probability],
            [config.derail_probability, 1.0 - config.derail_probability],
        ],
        dtype=torch.float64,
    )
    log_transition = transition.log()
    log_prior = torch.tensor(
        [1.0 - config.initial_on_track_probability, config.initial_on_track_probability],
        dtype=torch.float64,
    ).log()
    log_emission = torch.stack((-0.5 * llr, 0.5 * llr), dim=1)

    log_alpha = torch.empty((llr.numel(), 2), dtype=torch.float64)
    log_alpha[0] = _normalize_log_probabilities(log_prior + log_emission[0])
    for turn in range(1, llr.numel()):
        prediction = torch.logsumexp(log_alpha[turn - 1][:, None] + log_transition, dim=0)
        log_alpha[turn] = _normalize_log_probabilities(prediction + log_emission[turn])
    filtered = log_alpha[:, 1].exp()

    log_beta = torch.empty_like(log_alpha)
    log_beta[-1] = _terminal_log_potential(
        terminal_success, config.terminal_reliability
    )
    for turn in range(llr.numel() - 2, -1, -1):
        continuation = log_transition + log_emission[turn + 1] + log_beta[turn + 1]
        log_beta[turn] = torch.logsumexp(continuation, dim=1)
        log_beta[turn] -= torch.logsumexp(log_beta[turn], dim=0)

    log_smoothed = _normalize_log_probabilities(log_alpha + log_beta)
    smoothed = log_smoothed[:, 1].exp()

    transition_posterior = torch.empty((max(llr.numel() - 1, 0), 2, 2), dtype=torch.float64)
    for turn in range(1, llr.numel()):
        log_pair = (
            log_alpha[turn - 1][:, None]
            + log_transition
            + log_emission[turn][None, :]
            + log_beta[turn][None, :]
        )
        transition_posterior[turn - 1] = (
            log_pair - torch.logsumexp(log_pair.reshape(-1), dim=0)
        ).exp()

    credit = torch.empty_like(smoothed)
    credit[0] = smoothed[0] - config.initial_on_track_probability
    if llr.numel() > 1:
        credit[1:] = transition_posterior[:, 0, 1] - transition_posterior[:, 1, 0]

    return BeliefSmoothingResult(
        log_likelihood_ratio=llr,
        filtered_on_track=filtered,
        smoothed_on_track=smoothed,
        transition_posterior=transition_posterior,
        credit=credit,
    )


@torch.no_grad()
def smooth_trajectory_batch(
    turn_evidence: torch.Tensor,
    trajectory_ids: Sequence[str],
    turn_steps: Sequence[int],
    terminal_success: Sequence[float],
    *,
    config: BeliefSmoothingConfig = BeliefSmoothingConfig(),
) -> BatchBeliefSmoothingResult:
    """Deduplicate adjusted rows, calibrate globally, and smooth each trajectory.

    Multi-turn batch balancing may duplicate a trajectory-turn row. Such
    copies are averaged before evidence calibration and receive identical
    outputs afterward, preventing duplicated long rows from changing the
    observation scale or the inferred trajectory.
    """
    config.validate()
    evidence = turn_evidence.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    row_count = evidence.numel()
    if not (
        len(trajectory_ids) == row_count
        and len(turn_steps) == row_count
        and len(terminal_success) == row_count
    ):
        raise ValueError("trajectory metadata lengths must match turn_evidence")
    if row_count == 0:
        raise ValueError("turn_evidence must not be empty")

    grouped_rows = defaultdict(lambda: defaultdict(list))
    for row, (trajectory_id, turn_step) in enumerate(
        zip(trajectory_ids, turn_steps, strict=True)
    ):
        grouped_rows[str(trajectory_id)][int(turn_step)].append(row)

    unique_keys = []
    unique_evidence = []
    trajectory_success = {}
    for trajectory_id, turns in grouped_rows.items():
        success_values = {
            float(terminal_success[row])
            for rows in turns.values()
            for row in rows
        }
        if len(success_values) != 1:
            raise ValueError(f"terminal_success is inconsistent for trajectory {trajectory_id!r}")
        success = success_values.pop()
        if not 0.0 <= success <= 1.0:
            raise ValueError("terminal_success must be in [0, 1]")
        trajectory_success[trajectory_id] = success
        for turn_step in sorted(turns):
            rows = turns[turn_step]
            unique_keys.append((trajectory_id, turn_step))
            unique_evidence.append(evidence[rows].mean())

    unique_evidence_tensor = torch.stack(unique_evidence)
    unique_llr = robust_evidence_to_log_likelihood_ratio(
        unique_evidence_tensor,
        strength=config.evidence_strength,
        clip=config.evidence_clip,
        minimum_scale=config.minimum_evidence_scale,
    )
    unique_llr *= config.evidence_polarity
    evidence_available = bool((unique_llr.abs() > 0.0).any())
    key_to_unique = {key: index for index, key in enumerate(unique_keys)}

    unique_filtered = torch.empty_like(unique_llr)
    unique_smoothed = torch.empty_like(unique_llr)
    unique_filtered_credit = torch.empty_like(unique_llr)
    unique_smoothed_credit = torch.empty_like(unique_llr)
    unique_recovery = torch.zeros_like(unique_llr)
    unique_derailment = torch.zeros_like(unique_llr)

    for trajectory_id, turns in grouped_rows.items():
        ordered_keys = [(trajectory_id, turn_step) for turn_step in sorted(turns)]
        indices = torch.tensor(
            [key_to_unique[key] for key in ordered_keys], dtype=torch.long
        )
        result = smooth_binary_trajectory(
            unique_llr[indices],
            terminal_success=trajectory_success[trajectory_id],
            config=config,
        )
        unique_filtered[indices] = result.filtered_on_track
        unique_smoothed[indices] = result.smoothed_on_track
        unique_smoothed_credit[indices] = result.credit
        unique_filtered_credit[indices[0]] = (
            result.filtered_on_track[0] - config.initial_on_track_probability
        )
        if indices.numel() > 1:
            unique_filtered_credit[indices[1:]] = (
                result.filtered_on_track[1:] - result.filtered_on_track[:-1]
            )
            unique_recovery[indices[1:]] = result.transition_posterior[:, 0, 1]
            unique_derailment[indices[1:]] = result.transition_posterior[:, 1, 0]

    row_to_unique = torch.tensor(
        [
            key_to_unique[(str(trajectory_id), int(turn_step))]
            for trajectory_id, turn_step in zip(trajectory_ids, turn_steps, strict=True)
        ],
        dtype=torch.long,
    )
    row_evidence = unique_evidence_tensor[row_to_unique]
    row_llr = unique_llr[row_to_unique]
    row_filtered = unique_filtered[row_to_unique]
    row_smoothed = unique_smoothed[row_to_unique]
    row_filtered_credit = unique_filtered_credit[row_to_unique]
    row_smoothed_credit = unique_smoothed_credit[row_to_unique]
    row_recovery = unique_recovery[row_to_unique]
    row_derailment = unique_derailment[row_to_unique]
    if not evidence_available:
        row_filtered_credit.zero_()
        row_smoothed_credit.zero_()

    return BatchBeliefSmoothingResult(
        turn_evidence=row_evidence,
        log_likelihood_ratio=row_llr,
        filtered_on_track=row_filtered,
        smoothed_on_track=row_smoothed,
        filtered_credit=row_filtered_credit,
        smoothed_credit=row_smoothed_credit,
        recovery_posterior=row_recovery,
        derailment_posterior=row_derailment,
        evidence_available=evidence_available,
    )


@torch.no_grad()
def bounded_credit_multiplier(
    credit: torch.Tensor,
    advantage: torch.Tensor,
    *,
    budget_weights: torch.Tensor | None = None,
    strength: float = 0.25,
    minimum: float = 0.5,
    maximum: float = 1.5,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Create sign-aligned multipliers while exactly preserving credit budget.

    Positive credit strengthens positive advantages; negative credit strengthens
    negative advantages. The weighted mean multiplier is exactly one, so this
    redistributes a fixed update budget rather than silently increasing the
    effective learning rate. For token-level budget matching, callers should
    use ``token_count * abs(advantage)`` as ``budget_weights``.
    """
    if credit.shape != advantage.shape:
        raise ValueError("credit and advantage must have the same shape")
    if strength < 0.0 or eps <= 0.0:
        raise ValueError("strength must be non-negative and eps must be positive")
    if not 0.0 < minimum <= 1.0 <= maximum:
        raise ValueError("multiplier bounds must satisfy 0 < minimum <= 1 <= maximum")

    credit_cpu = credit.detach().to(device="cpu", dtype=torch.float64)
    advantage_cpu = advantage.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(credit_cpu).all()) or not bool(
        torch.isfinite(advantage_cpu).all()
    ):
        raise ValueError("credit and advantage must contain only finite values")
    if budget_weights is None:
        weights = advantage_cpu.abs()
    else:
        if budget_weights.shape != credit.shape:
            raise ValueError("budget_weights must have the same shape as credit")
        weights = budget_weights.detach().to(device="cpu", dtype=torch.float64)
    if bool((weights < 0).any()) or not bool(torch.isfinite(weights).all()):
        raise ValueError("budget_weights must be finite and non-negative")
    if float(weights.sum()) <= eps:
        return torch.ones_like(credit_cpu)

    aligned = credit_cpu * advantage_cpu.sign()
    mean = (aligned * weights).sum() / weights.sum()
    variance = ((aligned - mean).square() * weights).sum() / weights.sum()
    if float(variance) <= eps:
        return torch.ones_like(credit_cpu)
    direction = torch.tanh((aligned - mean) / variance.sqrt().clamp_min(eps))
    direction -= (direction * weights).sum() / weights.sum()

    scale = float(strength)
    positive = direction.max()
    negative = direction.min()
    if float(positive) > 0.0:
        scale = min(scale, (maximum - 1.0) / float(positive))
    if float(negative) < 0.0:
        scale = min(scale, (1.0 - minimum) / float(-negative))
    multiplier = 1.0 + scale * direction

    # Centering above makes this equality hold up to floating-point error.
    budget_error = (multiplier * weights).sum() / weights.sum() - 1.0
    multiplier -= budget_error
    return multiplier.clamp(minimum, maximum)


@torch.no_grad()
def build_batch_credit_multipliers(
    credit: torch.Tensor,
    trajectory_ids: Sequence[str],
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    strength: float = 0.25,
    minimum: float = 0.5,
    maximum: float = 1.5,
) -> torch.Tensor:
    """Build row multipliers with a separate update budget per trajectory."""
    row_credit = credit.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    if advantages.shape != response_mask.shape or advantages.ndim != 2:
        raise ValueError("advantages and response_mask must match and be two-dimensional")
    if advantages.size(0) != row_credit.numel() or len(trajectory_ids) != row_credit.numel():
        raise ValueError("credit and trajectory_ids must match the number of advantage rows")

    mask = response_mask.detach().to(device="cpu", dtype=torch.float64)
    token_count = mask.sum(dim=1)
    if bool((token_count <= 0.0).any()):
        raise ValueError("every turn must contain at least one valid response token")
    row_advantage = (
        advantages.detach().to(device="cpu", dtype=torch.float64) * mask
    ).sum(dim=1) / token_count
    budget_weight = (
        advantages.detach().to(device="cpu", dtype=torch.float64).abs() * mask
    ).sum(dim=1)

    trajectory_rows = defaultdict(list)
    for row, trajectory_id in enumerate(trajectory_ids):
        trajectory_rows[str(trajectory_id)].append(row)
    multiplier = torch.ones_like(row_credit)
    for rows in trajectory_rows.values():
        indices = torch.tensor(rows, dtype=torch.long)
        multiplier[indices] = bounded_credit_multiplier(
            row_credit[indices],
            row_advantage[indices],
            budget_weights=budget_weight[indices],
            strength=strength,
            minimum=minimum,
            maximum=maximum,
        )
    return multiplier
