"""Online, strictly lagged training state for trajectory belief smoothing."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Sequence

import torch

from verl.trainer.ppo.rica_emission import (
    EmissionFitConfig,
    ReliabilityGateResult,
    beta_smoothed_base_rate,
    emission_log_likelihood_ratio,
    fit_terminal_supervised_emission,
    heldout_reliability_gate,
    predict_terminal_on_track,
)
from verl.trainer.ppo.rica_smoothing import (
    BeliefSmoothingConfig,
    build_batch_credit_multipliers,
    smooth_binary_trajectory,
)
from verl.trainer.ppo.rica_token import feature_neutralization_influence


@dataclass(frozen=True)
class RICATrainingConfig:
    """Pre-registered online fitting, gating, and credit parameters."""

    history_steps: int = 8
    reliability_window_steps: int = 8
    switch_probability: float = 0.15
    ridge: float = 0.10
    minimum_class_count: int = 4
    max_fit_iterations: int = 100
    confidence_z: float = 1.645
    success_terminal_reliability: float = 0.98
    failure_terminal_reliability: float = 0.80
    censored_failure_reliability: float = 0.55
    symmetric_terminal_reliability: float = 0.90
    anchor_mode: str = "censor_aware"
    smoothing_mode: str = "forward_backward"
    credit_strength: float = 0.25
    multiplier_minimum: float = 0.50
    multiplier_maximum: float = 1.50
    warmdown_start_step: int = 120
    warmdown_end_step: int = 150
    warmdown_min_strength: float = 0.0
    shuffle_credit: bool = False
    shuffle_seed: int = 20260827
    shuffle_outcomes: bool = False

    def validate(self) -> None:
        if self.history_steps < 1:
            raise ValueError("history_steps must be positive")
        if self.reliability_window_steps < 1:
            raise ValueError("reliability_window_steps must be positive")
        if not 0.0 < self.switch_probability < 1.0:
            raise ValueError("switch_probability must be in (0, 1)")
        if self.ridge < 0.0 or self.minimum_class_count < 1 or self.max_fit_iterations < 1:
            raise ValueError("emission fitting parameters are invalid")
        if self.confidence_z < 0.0:
            raise ValueError("confidence_z must be non-negative")
        for name, value in (
            ("success_terminal_reliability", self.success_terminal_reliability),
            ("failure_terminal_reliability", self.failure_terminal_reliability),
            ("censored_failure_reliability", self.censored_failure_reliability),
            ("symmetric_terminal_reliability", self.symmetric_terminal_reliability),
        ):
            if not 0.5 <= value < 1.0:
                raise ValueError(f"{name} must be in [0.5, 1)")
        if self.anchor_mode not in {"none", "symmetric", "censor_aware"}:
            raise ValueError("anchor_mode must be none, symmetric, or censor_aware")
        if self.smoothing_mode not in {"forward_only", "forward_backward"}:
            raise ValueError("smoothing_mode must be forward_only or forward_backward")
        if self.credit_strength < 0.0:
            raise ValueError("credit_strength must be non-negative")
        if self.warmdown_start_step < 0 or self.warmdown_end_step < self.warmdown_start_step:
            raise ValueError("warmdown step range is invalid")
        if not 0.0 <= self.warmdown_min_strength <= 1.0:
            raise ValueError("warmdown_min_strength must be in [0, 1]")
        if not 0.0 < self.multiplier_minimum <= 1.0 <= self.multiplier_maximum:
            raise ValueError("multiplier bounds must contain one")

    def emission_config(self) -> EmissionFitConfig:
        return EmissionFitConfig(
            switch_probability=self.switch_probability,
            ridge=self.ridge,
            minimum_class_count=self.minimum_class_count,
            max_iterations=self.max_fit_iterations,
        )


@dataclass(frozen=True)
class RICAStepBatch:
    """Unique trajectory sequences plus row mapping for an adjusted batch."""

    global_step: int
    trajectory_ids: tuple[str, ...]
    turn_steps: tuple[tuple[int, ...], ...]
    sequences: tuple[torch.Tensor, ...]
    outcomes: torch.Tensor
    episode_lengths: torch.Tensor
    row_trajectory_ids: tuple[str, ...]
    row_turn_steps: tuple[int, ...]


@dataclass(frozen=True)
class RICATrainingResult:
    multiplier: torch.Tensor
    row_credit: torch.Tensor
    model_available: bool
    gate_enabled: bool
    next_gate: ReliabilityGateResult | None
    history_trajectory_count: int
    heldout_trajectory_count: int
    current_base_rate: float
    current_brier: float
    current_null_brier: float
    training_log_loss: float
    null_training_log_loss: float
    emission_weights: torch.Tensor
    censored_failure_fraction: float
    row_token_influence: tuple[torch.Tensor, ...] | None = None


def build_trajectory_step_batch(
    *,
    global_step: int,
    row_features: torch.Tensor,
    row_trajectory_ids: Sequence[str],
    row_turn_steps: Sequence[int],
    row_outcomes: Sequence[float],
    row_episode_lengths: Sequence[float],
) -> RICAStepBatch:
    """Deduplicate copied rows before fitting or smoothing."""
    features = torch.as_tensor(row_features, dtype=torch.float64)
    row_count = features.shape[0] if features.ndim == 2 else -1
    if row_count < 1 or features.shape[1] < 1 or not bool(torch.isfinite(features).all()):
        raise ValueError("row_features must be a non-empty finite [rows, features] tensor")
    if not all(
        len(values) == row_count
        for values in (
            row_trajectory_ids,
            row_turn_steps,
            row_outcomes,
            row_episode_lengths,
        )
    ):
        raise ValueError("row metadata must match row_features")

    grouped: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for row, (trajectory_id, turn_step) in enumerate(
        zip(row_trajectory_ids, row_turn_steps, strict=True)
    ):
        grouped[str(trajectory_id)][int(turn_step)].append(row)

    trajectory_ids = []
    turn_steps = []
    sequences = []
    outcomes = []
    episode_lengths = []
    for trajectory_id, turns in grouped.items():
        rows = [row for turn_rows in turns.values() for row in turn_rows]
        outcome_values = torch.as_tensor(
            [row_outcomes[row] for row in rows], dtype=torch.float64
        )
        length_values = torch.as_tensor(
            [row_episode_lengths[row] for row in rows], dtype=torch.float64
        )
        if not bool(torch.isfinite(outcome_values).all()) or bool(
            ((outcome_values < 0.0) | (outcome_values > 1.0)).any()
        ):
            raise ValueError("trajectory outcomes must be finite and in [0, 1]")
        if not bool(torch.isfinite(length_values).all()) or bool((length_values < 1.0).any()):
            raise ValueError("episode lengths must be finite and positive")
        if float(outcome_values.max() - outcome_values.min()) > 1.0e-8:
            raise ValueError(f"inconsistent outcome for trajectory {trajectory_id!r}")
        if float(length_values.max() - length_values.min()) > 1.0e-8:
            raise ValueError(f"inconsistent episode length for trajectory {trajectory_id!r}")

        ordered_turns = tuple(sorted(turns))
        trajectory_ids.append(trajectory_id)
        turn_steps.append(ordered_turns)
        sequences.append(
            torch.stack([features[turns[turn]].mean(dim=0) for turn in ordered_turns])
        )
        outcomes.append(float(outcome_values[0]))
        episode_lengths.append(float(length_values[0]))

    return RICAStepBatch(
        global_step=int(global_step),
        trajectory_ids=tuple(trajectory_ids),
        turn_steps=tuple(turn_steps),
        sequences=tuple(sequences),
        outcomes=torch.tensor(outcomes, dtype=torch.float64),
        episode_lengths=torch.tensor(episode_lengths, dtype=torch.float64),
        row_trajectory_ids=tuple(str(value) for value in row_trajectory_ids),
        row_turn_steps=tuple(int(value) for value in row_turn_steps),
    )


class RICATrainingState:
    """Bounded historical buffer with one-step-lag reliability control."""

    state_version = 1

    def __init__(self, config: RICATrainingConfig):
        config.validate()
        self.config = config
        self.history: list[RICAStepBatch] = []
        self.heldout_predictions: list[torch.Tensor] = []
        self.heldout_outcomes: list[torch.Tensor] = []
        self.heldout_nulls: list[torch.Tensor] = []
        self.current_gate: ReliabilityGateResult | None = None
        self.last_global_step = 0

    def _terminal_reliability(
        self, outcome: float, episode_length: float, max_episode_steps: int
    ) -> tuple[float, bool]:
        censored = outcome < 0.5 and episode_length >= max_episode_steps
        if self.config.anchor_mode == "none":
            return 0.5, censored
        if self.config.anchor_mode == "symmetric":
            return self.config.symmetric_terminal_reliability, censored
        if outcome >= 0.5:
            return self.config.success_terminal_reliability, censored
        if censored:
            return self.config.censored_failure_reliability, censored
        return self.config.failure_terminal_reliability, censored

    def _smooth_current(
        self,
        step: RICAStepBatch,
        model,
        current_base_rate: float,
        max_episode_steps: int,
        row_token_features: Sequence[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, float, tuple[torch.Tensor, ...] | None]:
        config = BeliefSmoothingConfig(
            initial_on_track_probability=current_base_rate,
            recovery_probability=model.switch_probability * current_base_rate,
            derail_probability=model.switch_probability * (1.0 - current_base_rate),
        )
        credit_by_key = {}
        token_influence = None
        rows_by_key = defaultdict(list)
        if row_token_features is not None:
            if self.config.smoothing_mode != "forward_backward" or self.config.shuffle_credit:
                raise ValueError("token influence requires unshuffled forward-backward RICA")
            token_influence = [torch.zeros(len(phi), dtype=torch.float64) for phi in row_token_features]
            for row, key in enumerate(zip(step.row_trajectory_ids, step.row_turn_steps, strict=True)):
                rows_by_key[key].append(row)
        censored_count = 0
        generator = torch.Generator().manual_seed(
            self.config.shuffle_seed + step.global_step
        )
        for trajectory_id, turns, sequence, outcome, episode_length in zip(
            step.trajectory_ids,
            step.turn_steps,
            step.sequences,
            step.outcomes,
            step.episode_lengths,
            strict=True,
        ):
            llr = emission_log_likelihood_ratio(model, sequence)
            reliability, censored = self._terminal_reliability(
                float(outcome), float(episode_length), max_episode_steps
            )
            censored_count += int(censored)
            if self.config.smoothing_mode == "forward_only":
                smoothed = smooth_binary_trajectory(
                    llr, terminal_success=None, config=config
                )
                credit = torch.empty_like(smoothed.filtered_on_track)
                credit[0] = smoothed.filtered_on_track[0] - current_base_rate
                if credit.numel() > 1:
                    credit[1:] = (
                        smoothed.filtered_on_track[1:] - smoothed.filtered_on_track[:-1]
                    )
            else:
                terminal_success = None if reliability == 0.5 else float(outcome)
                smoothed = smooth_binary_trajectory(
                    llr,
                    terminal_success=terminal_success,
                    config=replace(config, terminal_reliability=reliability),
                )
                credit = smoothed.credit
            if self.config.shuffle_credit and credit.numel() > 1:
                credit = credit[torch.randperm(credit.numel(), generator=generator)]
            for position, (turn, value) in enumerate(zip(turns, credit, strict=True)):
                credit_by_key[(trajectory_id, turn)] = value
                copied_rows = rows_by_key[(trajectory_id, turn)]
                if copied_rows and len(row_token_features[copied_rows[0]]) >= 2:
                    # Match build_trajectory_step_batch's averaging of copies;
                    # do not treat alignment padding as independent evidence.
                    phi = torch.stack([row_token_features[row] for row in copied_rows]).mean(dim=0)
                    influence = feature_neutralization_influence(
                        model, sequence, smoothed, position, phi, current_base_rate
                    )
                    for row in copied_rows:
                        token_influence[row] = influence

        row_credit = torch.stack(
            [
                credit_by_key[(trajectory_id, turn)]
                for trajectory_id, turn in zip(
                    step.row_trajectory_ids, step.row_turn_steps, strict=True
                )
            ]
        )
        return (row_credit, censored_count / len(step.trajectory_ids),
                tuple(token_influence) if token_influence is not None else None)

    def process_step(
        self,
        step: RICAStepBatch,
        advantages: torch.Tensor,
        response_mask: torch.Tensor,
        *,
        max_episode_steps: int,
        row_token_features: Sequence[torch.Tensor] | None = None,
    ) -> RICATrainingResult:
        """Apply only prior-step evidence, then update gate/history for the future."""
        if step.global_step <= self.last_global_step:
            raise ValueError("global steps must be strictly increasing")
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        if row_token_features is not None and len(row_token_features) != len(step.row_trajectory_ids):
            raise ValueError("token features must align with trajectory rows")
        if advantages.shape != response_mask.shape or advantages.shape[0] != len(
            step.row_trajectory_ids
        ):
            raise ValueError("advantages and response mask must match the adjusted rows")

        # Permute once per update, after grouping rows by trajectory. Only RICA
        # sees these labels, including terminal conditioning, the gate and history.
        if self.config.shuffle_outcomes and step.outcomes.numel() > 1:
            generator = torch.Generator().manual_seed(self.config.shuffle_seed + step.global_step)
            order = torch.randperm(step.outcomes.numel(), generator=generator)
            step = replace(step, outcomes=step.outcomes[order])

        history_sequences = [
            sequence for historical_step in self.history for sequence in historical_step.sequences
        ]
        history_outcomes = (
            torch.cat([historical_step.outcomes for historical_step in self.history])
            if self.history
            else torch.empty(0, dtype=torch.float64)
        )
        history_count = len(history_sequences)
        model = None
        if history_sequences:
            model = fit_terminal_supervised_emission(
                history_sequences,
                history_outcomes,
                config=self.config.emission_config(),
            )

        row_count = len(step.row_trajectory_ids)
        multiplier = torch.ones(row_count, dtype=torch.float64)
        row_credit = torch.zeros(row_count, dtype=torch.float64)
        row_token_influence = None
        current_base_rate = beta_smoothed_base_rate(step.outcomes)
        current_brier = 0.0
        current_null_brier = 0.0
        censored_fraction = float(
            ((step.outcomes < 0.5) & (step.episode_lengths >= max_episode_steps))
            .double()
            .mean()
        )
        gate_enabled = bool(
            self.current_gate is not None and self.current_gate.enabled
        )
        model_available = bool(model is not None and model.available)

        if model_available:
            predictions = predict_terminal_on_track(
                model, step.sequences, base_rate=current_base_rate
            )
            nulls = torch.full_like(step.outcomes, current_base_rate)
            current_brier = float((predictions - step.outcomes).square().mean())
            current_null_brier = float((nulls - step.outcomes).square().mean())
            if gate_enabled:
                row_credit, censored_fraction, row_token_influence = self._smooth_current(
                    step, model, current_base_rate, max_episode_steps, row_token_features
                )
                multiplier = build_batch_credit_multipliers(
                    row_credit,
                    step.row_trajectory_ids,
                    advantages,
                    response_mask,
                    strength=self._effective_credit_strength(step.global_step),
                    minimum=self.config.multiplier_minimum,
                    maximum=self.config.multiplier_maximum,
                )

            # This held-out result can affect only the next global step.
            self.heldout_predictions.append(predictions)
            self.heldout_outcomes.append(step.outcomes.clone())
            self.heldout_nulls.append(nulls)
            # Keep reliability calibration on the same recent horizon as the
            # emission history so stale task distributions cannot dominate.
            window = self.config.reliability_window_steps
            self.heldout_predictions = self.heldout_predictions[-window:]
            self.heldout_outcomes = self.heldout_outcomes[-window:]
            self.heldout_nulls = self.heldout_nulls[-window:]
            self.current_gate = heldout_reliability_gate(
                torch.cat(self.heldout_predictions),
                torch.cat(self.heldout_outcomes),
                null_probability=torch.cat(self.heldout_nulls),
                confidence_z=self.config.confidence_z,
            )

        self.history.append(step)
        self.history = self.history[-self.config.history_steps :]
        self.last_global_step = step.global_step
        return RICATrainingResult(
            multiplier=multiplier,
            row_credit=row_credit,
            model_available=model_available,
            gate_enabled=gate_enabled and model_available,
            next_gate=self.current_gate,
            history_trajectory_count=history_count,
            heldout_trajectory_count=sum(
                value.numel() for value in self.heldout_outcomes
            ),
            current_base_rate=current_base_rate,
            current_brier=current_brier,
            current_null_brier=current_null_brier,
            training_log_loss=model.training_log_loss if model is not None else 0.0,
            null_training_log_loss=model.null_log_loss if model is not None else 0.0,
            emission_weights=(
                model.weights.clone()
                if model is not None
                else torch.zeros(step.sequences[0].shape[1], dtype=torch.float64)
            ),
            censored_failure_fraction=censored_fraction,
            row_token_influence=row_token_influence,
        )

    def _effective_credit_strength(self, global_step: int) -> float:
        """Reduce auxiliary credit late in training to protect final stability."""
        strength = float(self.config.credit_strength)
        start = self.config.warmdown_start_step
        end = self.config.warmdown_end_step
        if end <= start or global_step <= start:
            return strength
        progress = min(1.0, max(0.0, (global_step - start) / (end - start)))
        floor = float(self.config.warmdown_min_strength)
        return strength * (1.0 - progress * (1.0 - floor))

    def state_dict(self) -> dict:
        return {
            "version": self.state_version,
            "outcome_shuffle_seed": self.config.shuffle_seed if self.config.shuffle_outcomes else None,
            "history": self.history,
            "heldout_predictions": self.heldout_predictions,
            "heldout_outcomes": self.heldout_outcomes,
            "heldout_nulls": self.heldout_nulls,
            "current_gate": self.current_gate,
            "last_global_step": self.last_global_step,
        }

    def load_state_dict(self, state: dict) -> None:
        if int(state.get("version", -1)) != self.state_version:
            raise ValueError("unsupported RICA state version")
        # Older checkpoints contain unpermuted histories and have no seed field.
        expected_seed = self.config.shuffle_seed if self.config.shuffle_outcomes else None
        if state.get("outcome_shuffle_seed") != expected_seed:
            raise ValueError("RICA checkpoint has a different outcome shuffle setting or seed")
        self.history = list(state["history"])[-self.config.history_steps :]
        window = self.config.reliability_window_steps
        self.heldout_predictions = list(state["heldout_predictions"])[-window:]
        self.heldout_outcomes = list(state["heldout_outcomes"])[-window:]
        self.heldout_nulls = list(state["heldout_nulls"])[-window:]
        self.current_gate = state["current_gate"]
        self.last_global_step = int(state["last_global_step"])
