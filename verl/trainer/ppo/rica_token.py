"""Token feature influence on a frozen, terminal-conditioned RICA posterior.

This is an attribution of the statistical RICA model, not an intervention on
the environment or a causal estimate of token utility. No LM calls are made.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch

from verl.trainer.ppo.rica_emission import (
    FittedTerminalEmission,
    decision_token_indices,
    emission_log_likelihood_ratio,
)
from verl.trainer.ppo.rica_smoothing import BeliefSmoothingResult


@dataclass(frozen=True)
class TokenInfluenceConfig:
    enabled: bool = False
    strength: float = 0.10
    minimum_scale: float = 1.0e-3
    zero_tolerance: float = 1.0e-8
    diagnostic_every: int = 5
    diagnostic_rows: int = 8

    def validate(self) -> None:
        if not math.isfinite(self.strength) or not 0.0 <= self.strength < 1.0:
            raise ValueError("token influence strength must be finite and in [0, 1)")
        if not math.isfinite(self.minimum_scale) or self.minimum_scale <= 0:
            raise ValueError("token influence minimum_scale must be finite and positive")
        if not math.isfinite(self.zero_tolerance) or not 0 <= self.zero_tolerance < self.minimum_scale:
            raise ValueError("token influence zero_tolerance must be in [0, minimum_scale)")
        if self.diagnostic_every < 0 or self.diagnostic_rows < 0:
            raise ValueError("token diagnostic cadence and row count must be non-negative")


def action_token_indices(tokens: Sequence[str]) -> list[int]:
    """Use a complete final action/search/answer span, never a reasoning fallback.

    Keep the overlap convention of the existing feature extractor. A tokenizer
    token straddling an action boundary is indivisible and is included as a
    whole. Require the original RICA extractor to select the same span.
    """
    text = "".join(tokens).lower()
    # SearchQA uses search/answer rather than the embodied action format.
    # Keep the turn-level extractor unchanged: token neutralization must use
    # exactly the same observations as the existing pooled turn feature.
    best_span = None
    for tag in ("action", "search", "answer"):
        opening = text.rfind(f"<{tag}>")
        if opening < 0:
            continue
        start = opening + len(f"<{tag}>")
        end = text.find(f"</{tag}>", start)
        if end >= 0 and (best_span is None or opening > best_span[0]):
            best_span = (opening, start, end)
    if best_span is None:
        return []
    _, start, end = best_span
    if end <= start or not text[start:end].strip():
        return []
    selected, offset = [], 0
    for index, token in enumerate(tokens):
        token_end = offset + len(token)
        if token_end > start and offset < end:
            selected.append(index)
        offset = token_end
    return selected if selected == decision_token_indices(tokens) else []


@torch.no_grad()
def feature_neutralization_influence(
    model: FittedTerminalEmission,
    sequence: torch.Tensor,
    smoothed: BeliefSmoothingResult,
    turn: int,
    token_features: torch.Tensor,
    base_rate: float,
) -> torch.Tensor:
    """Exact single-site posterior change, batched across the action tokens.

    Replacing phi_i by mean(phi) changes the turn feature by (mean-phi_i)/N.
    Other features, model parameters, transition prior and terminal potential
    are frozen. The original marginal/pair posterior can be tilted by the
    changed local emission. This is algebraically the same as full HMM
    smoothing for each replacement, but costs O(tokens), not O(tokens*turns).
    """
    phi = token_features.detach().to(device="cpu", dtype=torch.float64)
    if phi.ndim != 2 or phi.shape[1] != 3 or not bool(torch.isfinite(phi).all()):
        raise ValueError("token features must be finite [tokens, 3]")
    if phi.shape[0] < 2:
        return torch.zeros(phi.shape[0], dtype=torch.float64)
    mean = phi.mean(dim=0)
    if not torch.allclose(mean, sequence[turn], atol=1.0e-8, rtol=1.0e-8):
        raise ValueError("action token features disagree with the RICA turn feature")
    alternative = sequence[turn][None, :] + (mean[None, :] - phi) / phi.shape[0]
    delta = emission_log_likelihood_ratio(model, alternative) - smoothed.log_likelihood_ratio[turn]
    log_tilt = torch.stack((-delta / 2.0, delta / 2.0), dim=-1)
    if turn == 0:
        on = smoothed.smoothed_on_track[0]
        marginal = torch.stack((1.0 - on, on))
        posterior = torch.softmax(marginal.log()[None, :] + log_tilt, dim=-1)
        altered_credit = posterior[:, 1] - base_rate
    else:
        pair = smoothed.transition_posterior[turn - 1]
        log_pair = pair.log()[None, :, :] + log_tilt[:, None, :]
        posterior = torch.softmax(log_pair.reshape(-1, 4), dim=-1).reshape(-1, 2, 2)
        altered_credit = posterior[:, 0, 1] - posterior[:, 1, 0]
    influence = smoothed.credit[turn] - altered_credit
    if not bool(torch.isfinite(influence).all()):
        raise FloatingPointError("non-finite RICA token influence")
    return influence


@torch.no_grad()
def influence_weights(
    influence: torch.Tensor,
    turn_advantage: float,
    config: TokenInfluenceConfig,
    *,
    warmdown: float = 1.0,
) -> torch.Tensor:
    """Mean-one positive weights; weak influences are not inflated to full scale."""
    config.validate()
    values = influence.detach().to(device="cpu", dtype=torch.float64)
    weights = torch.ones_like(values)
    if not bool(torch.isfinite(values).all()) or not math.isfinite(turn_advantage):
        raise FloatingPointError("non-finite token credit or advantage")
    if not math.isfinite(warmdown) or not 0 <= warmdown <= 1:
        raise ValueError("warmdown must be in [0, 1]")
    if values.numel() < 2 or turn_advantage == 0.0:
        return weights
    centered = values - values.mean()
    amplitude = float(centered.abs().max())
    if amplitude <= config.zero_tolerance:
        return weights
    direction = 1.0 if turn_advantage > 0 else -1.0
    weights += config.strength * warmdown * direction * centered / max(amplitude, config.minimum_scale)
    # Centering preserves the action's mean scalar advantage for uniform GRPO
    # advantages. It makes no claim about parameter-gradient conservation.
    if abs(float(weights.mean()) - 1.0) > 1.0e-10:
        raise FloatingPointError("token influence violated mean-one constraint")
    return weights
