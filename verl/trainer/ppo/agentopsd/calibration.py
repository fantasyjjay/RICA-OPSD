# Adapted from AgentOPSD: import namespaces and method display name only.
# SkillProvider module retains only the loading helpers used by this baseline.
"""CPU-side components for Outcome-Calibrated Recursive OPSD.

The helpers in this module deliberately do not depend on Ray, model workers, or
the environment.  They are therefore usable both from the trainer and from
small unit tests.  The calibrator is updated *after* evidence is computed for
the current batch; terminal outcomes from the current batch can consequently
never affect its current prediction.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import numpy as np
import torch


def _as_bool_mask(mask: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    if mask is None:
        return torch.ones(shape, dtype=torch.bool)
    return mask.to(dtype=torch.bool)


def build_action_token_mask(
    response_ids: torch.Tensor,
    response_mask: torch.Tensor,
    tokenizer: Any,
) -> torch.Tensor:
    """Return tokens inside action/search/answer decision spans.

    Searching the encoded tag sequences keeps the token alignment exact even
    when a tokenizer splits a tag into several sub-tokens.  If a response does
    not contain a complete non-empty action span, all valid response tokens are
    selected as a compatibility fallback.
    """

    ids = response_ids.detach().cpu()
    valid = response_mask.detach().cpu().bool()
    target_device = response_mask.device
    out = torch.zeros_like(valid, dtype=torch.bool)

    def _decode(values):
        try:
            return tokenizer.decode(
                values,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        except TypeError:
            return tokenizer.decode(values, skip_special_tokens=False)

    tag_pairs = [("<action>", "</action>"), ("<search>", "</search>"), ("<answer>", "</answer>")]
    encoded_pairs = []
    for open_tag, close_tag in tag_pairs:
        try:
            open_ids = list(tokenizer.encode(open_tag, add_special_tokens=False))
            close_ids = list(tokenizer.encode(close_tag, add_special_tokens=False))
        except Exception:
            continue
        if open_ids and close_ids:
            encoded_pairs.append((open_tag, close_tag, open_ids, close_ids))
    if not encoded_pairs:
        return valid.to(device=target_device)

    for row in range(ids.shape[0]):
        row_ids = ids[row].tolist()
        valid_positions = valid[row].nonzero(as_tuple=False).flatten().tolist()
        if not valid_positions:
            continue
        selected = False

        # Prefer character-span alignment.  Chat tokenizers frequently merge
        # the boundary between ``</think><action>`` into a token, so searching
        # encoded tag ids alone is insufficient (as with Qwen's ``><`` token).
        try:
            valid_ids = [row_ids[pos] for pos in valid_positions]
            if hasattr(tokenizer, "convert_ids_to_tokens") and hasattr(tokenizer, "convert_tokens_to_string"):
                raw_tokens = tokenizer.convert_ids_to_tokens(valid_ids)
                token_pieces = [tokenizer.convert_tokens_to_string([token]) for token in raw_tokens]
                text = tokenizer.convert_tokens_to_string(raw_tokens)
                # Some slow tokenizers expose token conversion but normalize
                # individual pieces differently; decode is the safe fallback.
                if not any(open_tag in text for open_tag, _, _, _ in encoded_pairs):
                    token_pieces = [_decode([token_id]) for token_id in valid_ids]
                    text = "".join(token_pieces)
            else:
                token_pieces = [_decode([token_id]) for token_id in valid_ids]
                text = "".join(token_pieces)
            # Decode each token once to obtain its character interval.  This
            # remains linear in response length while handling tags split or
            # merged across BPE boundaries.
            boundaries = []
            previous_end = 0
            for local_idx, piece in enumerate(token_pieces):
                token_end = previous_end + len(piece)
                boundaries.append((previous_end, token_end, local_idx))
                previous_end = token_end

            for open_tag, close_tag, _, _ in encoded_pairs:
                span_start = text.find(open_tag)
                while span_start >= 0:
                    content_start = span_start + len(open_tag)
                    close_start = text.find(close_tag, content_start)
                    if close_start < 0:
                        break
                    for token_start, token_end, local_idx in boundaries:
                        if token_end > content_start and token_start < close_start:
                            out[row, valid_positions[local_idx]] = True
                    selected = bool(out[row].any()) or selected
                    span_start = text.find(open_tag, close_start + len(close_tag))
            if selected:
                continue
        except Exception:
            # Fall back to exact id matching for lightweight/test tokenizers.
            pass

        # ID matching fallback for tokenizers without a usable decode method.
        for _, _, open_ids, close_ids in encoded_pairs:
            cursor = 0
            while cursor <= len(row_ids) - len(open_ids):
                if row_ids[cursor : cursor + len(open_ids)] != open_ids:
                    cursor += 1
                    continue
                content_start = cursor + len(open_ids)
                close_at: Optional[int] = None
                for end in range(content_start, len(row_ids) - len(close_ids) + 1):
                    if row_ids[end : end + len(close_ids)] == close_ids:
                        close_at = end
                        break
                if close_at is None:
                    break
                if close_at > content_start:
                    out[row, content_start:close_at] = valid[row, content_start:close_at]
                    selected = bool(out[row].any()) or selected
                cursor = close_at + len(close_ids)
        if not selected:
            out[row] = valid[row]
    return out.to(device=target_device)


def _robust_standardize(values: torch.Tensor, valid: torch.Tensor, clip: float, eps: float) -> torch.Tensor:
    """Median/MAD standardization over valid entries, with stable fallbacks."""

    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        return torch.zeros_like(values)
    flat = values[valid]
    median = flat.median()
    mad = (flat - median).abs().median()
    scale = 1.4826 * mad
    if not torch.isfinite(scale) or float(scale) <= eps:
        scale = flat.std(unbiased=False)
    # A constant batch has no relative evidence to standardize.  Retain its
    # bounded value instead of turning every signal into zero.
    if not torch.isfinite(scale) or float(scale) <= eps:
        normalized = values
    else:
        normalized = (values - median) / (scale + eps)
    normalized = torch.nan_to_num(normalized, nan=0.0, posinf=clip, neginf=-clip)
    return normalized.clamp(-float(clip), float(clip))


def compute_bounded_evidence(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    action_mask: Optional[torch.Tensor] = None,
    beta: float = 5.0,
    clip: float = 4.0,
    normalize: bool = True,
    aggregate: bool = True,
) -> torch.Tensor:
    """Compute length-robust teacher/student evidence.

    ``aggregate=True`` returns one scalar per rollout turn.  With
    ``aggregate=False`` a token matrix is returned.  The action mask is used
    when supplied; otherwise all response tokens are valid.  Evidence is
    bounded before averaging, so a long ``<think>`` section cannot linearly
    inflate a turn's signal.
    """

    mask = response_mask.to(dtype=torch.bool)
    selected = mask if action_mask is None else (action_mask.to(dtype=torch.bool) & mask)
    delta = teacher_log_probs - student_log_probs
    bounded = torch.tanh(0.5 * float(beta) * delta)
    if aggregate:
        count = selected.sum(dim=-1).clamp_min(1).to(dtype=bounded.dtype)
        evidence = (bounded * selected.to(dtype=bounded.dtype)).sum(dim=-1) / count
        if normalize:
            evidence = _robust_standardize(evidence, torch.ones_like(evidence, dtype=torch.bool), clip, 1e-6)
        return evidence

    if normalize:
        evidence = _robust_standardize(bounded, selected, clip, 1e-6)
    else:
        evidence = bounded.clamp(-float(clip), float(clip))
    return evidence * selected.to(dtype=evidence.dtype)


def extract_tpg_features(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    action_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return TPG's three interpretable per-turn features.

    Columns are signed gap mean, absolute gap mean, and fraction of tokens for
    which the teacher assigns a higher probability.
    """

    mask = response_mask.to(dtype=torch.bool)
    selected = mask if action_mask is None else (action_mask.to(dtype=torch.bool) & mask)
    d = teacher_log_probs - student_log_probs
    denom = selected.sum(dim=-1).clamp_min(1).to(dtype=d.dtype)
    signed = (d * selected.to(dtype=d.dtype)).sum(dim=-1) / denom
    absolute = (d.abs() * selected.to(dtype=d.dtype)).sum(dim=-1) / denom
    preferred = ((d > 0) & selected).sum(dim=-1).to(dtype=d.dtype) / denom
    return torch.stack((signed, absolute, preferred), dim=-1)


@dataclass
class _GaussianEmission:
    mean_pos: np.ndarray
    var_pos: np.ndarray
    mean_neg: np.ndarray
    var_neg: np.ndarray
    prior_pos: float


class OutcomeCalibrator:
    """Small online Gaussian emission model for historical TPG evidence."""

    def __init__(self, history_steps: int = 128, reliability_window_steps: int = 32, min_records: int = 8):
        self.history_steps = max(1, int(history_steps))
        self.reliability_window_steps = max(2, int(reliability_window_steps))
        self.min_records = max(2, int(min_records))
        self._records: deque[dict[str, Any]] = deque()
        self._model: Optional[_GaussianEmission] = None
        self._rho = 0.0
        self._last_fit_size = -1

    @property
    def reliability(self) -> float:
        return float(self._rho)

    @property
    def ready(self) -> bool:
        return self._model is not None and self._rho > 0.0

    @staticmethod
    def _fit(records: Iterable[dict[str, Any]]) -> Optional[_GaussianEmission]:
        records = list(records)
        if not records:
            return None
        x = np.asarray([r["features"] for r in records], dtype=np.float64)
        y = np.asarray([r["outcome"] for r in records], dtype=np.float64)
        pos, neg = x[y >= 0.5], x[y < 0.5]
        if len(pos) == 0 or len(neg) == 0:
            return None
        var_floor = 1e-4
        return _GaussianEmission(
            mean_pos=pos.mean(axis=0),
            var_pos=np.maximum(pos.var(axis=0), var_floor),
            mean_neg=neg.mean(axis=0),
            var_neg=np.maximum(neg.var(axis=0), var_floor),
            prior_pos=float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4)),
        )

    @staticmethod
    def _llr(model: _GaussianEmission, x: np.ndarray) -> np.ndarray:
        log_pos = -0.5 * (np.log(model.var_pos) + (x - model.mean_pos) ** 2 / model.var_pos)
        log_neg = -0.5 * (np.log(model.var_neg) + (x - model.mean_neg) ** 2 / model.var_neg)
        prior = np.log(model.prior_pos / (1.0 - model.prior_pos))
        return np.clip((log_pos - log_neg).sum(axis=-1) + prior, -4.0, 4.0)

    @staticmethod
    def _prob(model: _GaussianEmission, x: np.ndarray) -> np.ndarray:
        llr = OutcomeCalibrator._llr(model, x)
        return 1.0 / (1.0 + np.exp(-llr))

    def _refit(self) -> None:
        if len(self._records) == self._last_fit_size:
            return
        records = list(self._records)
        self._model = self._fit(records) if len(records) >= self.min_records else None
        self._last_fit_size = len(records)
        self._rho = 0.0
        # Estimate reliability on a held-out tail.  It is intentionally
        # conservative: no held-out split means no TPG contribution.
        holdout_count = min(max(2, len(records) // 5), self.reliability_window_steps)
        if self._model is None or holdout_count < 2 or len(records) - holdout_count < 2:
            return
        train = records[:-holdout_count]
        holdout = records[-holdout_count:]
        held_model = self._fit(train)
        if held_model is None:
            return
        x = np.asarray([r["features"] for r in holdout], dtype=np.float64)
        y = np.asarray([r["outcome"] for r in holdout], dtype=np.float64)
        p_model = self._prob(held_model, x)
        p_base = np.full_like(y, np.clip(np.mean([r["outcome"] for r in train]), 1e-4, 1.0 - 1e-4))
        brier_model = float(np.mean((p_model - y) ** 2))
        brier_base = float(np.mean((p_base - y) ** 2))
        if brier_base > 1e-8:
            self._rho = float(np.clip((brier_base - brier_model) / brier_base, 0.0, 1.0))

    def predict(self, features: torch.Tensor | np.ndarray) -> tuple[torch.Tensor, float]:
        """Predict historical LLR and return the current reliability gate."""

        self._refit()
        device = features.device if isinstance(features, torch.Tensor) else None
        x = np.asarray(features.detach().cpu() if isinstance(features, torch.Tensor) else features, dtype=np.float64)
        if self._model is None or x.size == 0:
            result = np.zeros(x.shape[0] if x.ndim > 1 else 0, dtype=np.float32)
            return torch.as_tensor(result, device=device), 0.0
        llr = self._llr(self._model, x.reshape(-1, x.shape[-1])).astype(np.float32)
        return torch.as_tensor(llr, device=device), float(self._rho)

    def update(self, features: torch.Tensor | np.ndarray, outcomes: Iterable[float], step: int) -> None:
        """Add completed trajectories after current-batch evidence was formed."""

        x = np.asarray(features.detach().cpu() if isinstance(features, torch.Tensor) else features, dtype=np.float64)
        y = np.asarray(list(outcomes), dtype=np.float64).reshape(-1)
        if x.ndim != 2 or len(x) != len(y):
            return
        for row, outcome in zip(x, y):
            self._records.append({"step": int(step), "features": row.tolist(), "outcome": float(outcome >= 0.5)})
        min_step = int(step) - self.history_steps + 1
        while self._records and int(self._records[0]["step"]) < min_step:
            self._records.popleft()
        self._last_fit_size = -1
        self._refit()

    def state_dict(self) -> dict[str, Any]:
        return {
            "history_steps": self.history_steps,
            "reliability_window_steps": self.reliability_window_steps,
            "min_records": self.min_records,
            "records": list(self._records),
            "reliability": self._rho,
        }

    def load_state_dict(self, state: Optional[dict[str, Any]]) -> None:
        if not state:
            return
        self.history_steps = max(1, int(state.get("history_steps", self.history_steps)))
        self.reliability_window_steps = max(2, int(state.get("reliability_window_steps", self.reliability_window_steps)))
        self.min_records = max(2, int(state.get("min_records", self.min_records)))
        self._records = deque(state.get("records", []))
        self._last_fit_size = -1
        self._refit()
