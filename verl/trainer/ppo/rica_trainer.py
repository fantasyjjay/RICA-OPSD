"""RICA trainer with retrospective calibration, HMM smoothing and CreditLens."""

from __future__ import annotations

import math
import os
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from verl import DataProto
from verl.trainer.ppo.skillsd_ray_trainer import SkillSDRayTrainer
from verl.trainer.ppo.rica_emission import aggregate_decision_features
from verl.trainer.ppo.rica_token import (
    TokenInfluenceConfig,
    action_token_indices,
    influence_weights,
)
from verl.trainer.ppo.rica_training import (
    RICATrainingConfig,
    RICATrainingState,
    build_trajectory_step_batch,
)


class RICATrainer(SkillSDRayTrainer):
    """Redistribute GRPO advantage only after lagged emission reliability."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.config.algorithm.rica
        self.rica_config = RICATrainingConfig(
            history_steps=int(cfg.get("history_steps", 8)),
            reliability_window_steps=int(cfg.get("reliability_window_steps", 8)),
            switch_probability=float(cfg.get("switch_probability", 0.15)),
            ridge=float(cfg.get("ridge", 0.10)),
            minimum_class_count=int(cfg.get("minimum_class_count", 4)),
            max_fit_iterations=int(cfg.get("max_fit_iterations", 100)),
            confidence_z=float(cfg.get("confidence_z", 1.645)),
            success_terminal_reliability=float(
                cfg.get("success_terminal_reliability", 0.98)
            ),
            failure_terminal_reliability=float(
                cfg.get("failure_terminal_reliability", 0.80)
            ),
            censored_failure_reliability=float(
                cfg.get("censored_failure_reliability", 0.55)
            ),
            symmetric_terminal_reliability=float(
                cfg.get("symmetric_terminal_reliability", 0.90)
            ),
            anchor_mode=str(cfg.get("anchor_mode", "censor_aware")),
            smoothing_mode=str(cfg.get("smoothing_mode", "forward_backward")),
            credit_strength=float(cfg.get("credit_strength", 0.25)),
            multiplier_minimum=float(cfg.get("multiplier_minimum", 0.50)),
            multiplier_maximum=float(cfg.get("multiplier_maximum", 1.50)),
            warmdown_start_step=int(cfg.get("warmdown_start_step", 120)),
            warmdown_end_step=int(cfg.get("warmdown_end_step", 150)),
            warmdown_min_strength=float(cfg.get("warmdown_min_strength", 0.0)),
            shuffle_outcomes=bool(cfg.get("shuffle_outcomes", False)),
            shuffle_credit=bool(cfg.get("shuffle_credit", False)),
            shuffle_seed=int(cfg.get("shuffle_seed", 20260827)),
        )
        self.rica_state = RICATrainingState(
            self.rica_config
        )
        token_cfg = cfg.get("token_influence", {})
        self.token_influence_config = TokenInfluenceConfig(
            enabled=bool(token_cfg.get("enabled", False)),
            strength=float(token_cfg.get("strength", 0.10)),
            minimum_scale=float(token_cfg.get("minimum_scale", 1.0e-3)),
            zero_tolerance=float(token_cfg.get("zero_tolerance", 1.0e-8)),
            diagnostic_every=int(token_cfg.get("diagnostic_every", 5)),
            diagnostic_rows=int(token_cfg.get("diagnostic_rows", 8)),
        )
        self.token_influence_config.validate()
        if self.token_influence_config.enabled and (
            self.rica_config.smoothing_mode != "forward_backward"
            or self.rica_config.shuffle_credit
        ):
            raise ValueError("token influence requires unshuffled forward-backward RICA")
        self._rica_metrics = {}
        self._decoded_token_cache: dict[int, str] = {}
        self._token_action_positions = []
        self._token_action_features = []

    def _decode_token(self, token_id: int) -> str:
        token_id = int(token_id)
        if token_id not in self._decoded_token_cache:
            self._decoded_token_cache[token_id] = self.tokenizer.decode([token_id])
        return self._decoded_token_cache[token_id]

    @torch.no_grad()
    def _extract_step_batch(self, batch: DataProto):
        required = ("traj_uid", "turn_step", "trajectory_success", "episode_lengths")
        missing = [key for key in required if key not in batch.non_tensor_batch]
        if missing:
            raise ValueError(
                "trajectory belief smoothing requires rollout metadata: " + str(missing)
            )

        response_ids = batch.batch["responses"].detach().to(device="cpu")
        response_mask = batch.batch["response_mask"].detach().to(
            device="cpu", dtype=torch.bool
        )
        teacher = batch.batch["teacher_log_probs"].detach().to(
            device="cpu", dtype=torch.float64
        )
        student = batch.batch["old_log_probs"].detach().to(
            device="cpu", dtype=torch.float64
        )
        features = []
        copied_action_tokens = {}
        self._token_action_positions = []
        self._token_action_features = []
        for row in range(response_ids.size(0)):
            mask = response_mask[row]
            token_ids = response_ids[row][mask].tolist()
            tokens = [self._decode_token(token_id) for token_id in token_ids]
            if self.token_influence_config.enabled:
                selected = torch.tensor(action_token_indices(tokens), dtype=torch.long)
                positions = torch.nonzero(mask, as_tuple=True)[0][selected]
                key = (str(batch.non_tensor_batch["traj_uid"][row]),
                       int(batch.non_tensor_batch["turn_step"][row]))
                action_ids = tuple(response_ids[row, positions].tolist())
                if key in copied_action_tokens and copied_action_tokens[key] != action_ids:
                    raise ValueError("Copied RICA rows have inconsistent action tokens")
                copied_action_tokens[key] = action_ids
                self._token_action_positions.append(positions)
                t, s = teacher[row][positions], student[row][positions]
                self._token_action_features.append(torch.stack(((t - s).abs(), t, s), dim=-1))
            features.append(
                aggregate_decision_features(
                    tokens,
                    teacher[row][mask],
                    student[row][mask],
                )
            )
        return build_trajectory_step_batch(
            global_step=self.global_steps,
            row_features=torch.stack(features),
            row_trajectory_ids=batch.non_tensor_batch["traj_uid"],
            row_turn_steps=batch.non_tensor_batch["turn_step"],
            row_outcomes=batch.non_tensor_batch["trajectory_success"],
            row_episode_lengths=batch.non_tensor_batch["episode_lengths"],
        )

    def _after_advantage(self, batch: DataProto) -> None:
        started = time.perf_counter()
        response_mask = batch.batch["response_mask"]
        original_advantages = batch.batch["advantages"]
        mask = response_mask.detach().to(device="cpu", dtype=torch.float64)
        original_cpu = original_advantages.detach().to(device="cpu", dtype=torch.float64)
        token_counts = mask.sum(dim=1).clamp_min(1.0)
        original_turn_advantage = (original_cpu * mask).sum(dim=1) / token_counts
        original_abs_budget = (original_cpu.abs() * mask).sum(dim=1)

        step = self._extract_step_batch(batch)
        result = self.rica_state.process_step(
            step,
            original_cpu,
            mask,
            max_episode_steps=int(self.config.env.max_steps),
            row_token_features=(self._token_action_features if self.token_influence_config.enabled else None),
        )
        multiplier = result.multiplier.to(
            device=original_advantages.device, dtype=original_advantages.dtype
        )
        batch.batch["advantages"] = original_advantages * multiplier[:, None]
        token_metrics = {}
        if self.token_influence_config.enabled:
            token_metrics = self._apply_token_influence(batch, result)
        batch.non_tensor_batch["rica_multiplier"] = result.multiplier.numpy()
        batch.non_tensor_batch["rica_credit"] = result.row_credit.numpy()
        batch.non_tensor_batch[
            "rica_original_turn_advantage"
        ] = original_turn_advantage.numpy()
        batch.non_tensor_batch[
            "rica_original_abs_budget"
        ] = original_abs_budget.numpy()

        adjusted_cpu = batch.batch["advantages"].detach().to(
            device="cpu", dtype=torch.float64
        )
        adjusted_abs_budget = (adjusted_cpu.abs() * mask).sum(dim=1)
        trajectory_budget_errors = []
        trajectory_ids = np.asarray(step.row_trajectory_ids, dtype=object)
        for trajectory_id in step.trajectory_ids:
            rows = torch.from_numpy(trajectory_ids == trajectory_id)
            before = original_abs_budget[rows].sum()
            after = adjusted_abs_budget[rows].sum()
            trajectory_budget_errors.append(
                float((after - before).abs() / before.clamp_min(1.0e-12))
            )

        gate = result.next_gate
        metrics = {
            "rica/model_available": float(result.model_available),
            "rica/gate_enabled": float(result.gate_enabled),
            "rica/next_gate_enabled": float(gate.enabled if gate else False),
            "rica/history_trajectory_count": float(result.history_trajectory_count),
            "rica/heldout_trajectory_count": float(result.heldout_trajectory_count),
            "rica/current_base_rate": result.current_base_rate,
            "rica/current_brier": result.current_brier,
            "rica/current_null_brier": result.current_null_brier,
            "rica/training_log_loss": result.training_log_loss,
            "rica/null_training_log_loss": result.null_training_log_loss,
            "rica/censored_failure_fraction": result.censored_failure_fraction,
            "rica/credit_abs_mean": float(result.row_credit.abs().mean()),
            "rica/multiplier_mean": float(result.multiplier.mean()),
            "rica/multiplier_min": float(result.multiplier.min()),
            "rica/multiplier_max": float(result.multiplier.max()),
            "rica/multiplier_non_neutral_fraction": float(
                (result.multiplier - 1.0).abs().gt(1.0e-10).double().mean()
            ),
            "rica/max_trajectory_budget_relative_error": max(
                trajectory_budget_errors, default=0.0
            ),
            "rica/effective_credit_strength": self.rica_state._effective_credit_strength(
                step.global_step
            ),
        }
        metrics.update(token_metrics)
        if self.token_influence_config.enabled:
            metrics["rica_token/credit_pipeline_seconds"] = time.perf_counter() - started
        if gate is not None:
            metrics.update(
                {
                    "rica/reliability_brier": gate.brier,
                    "rica/reliability_null_brier": gate.null_brier,
                    "rica/reliability_improvement": gate.mean_improvement,
                    "rica/reliability_lower_bound": gate.lower_confidence_bound,
                    "rica/reliability_strength": gate.strength,
                }
            )
        for index, weight in enumerate(result.emission_weights):
            metrics[f"rica/emission_weight_{index}"] = float(weight)
        if not all(math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError("trajectory belief metrics contain non-finite values")
        self._rica_metrics = metrics

    @torch.no_grad()
    def _apply_token_influence(self, batch: DataProto, result) -> dict:
        """Refine action tokens only; retain the original turn budget and sign."""
        cfg = self.token_influence_config
        advantages = batch.batch["advantages"]
        adjusted = advantages.detach().to(device="cpu", dtype=torch.float64).clone()
        mask = batch.batch["response_mask"].detach().to(device="cpu", dtype=torch.bool)
        strength = self.rica_config.credit_strength
        warmdown = (self.rica_state._effective_credit_strength(self.global_steps) / strength
                    if strength > 0 else 0.0)
        rows = adjusted.shape[0]
        selected_count = sum(p.numel() for p in self._token_action_positions)
        parsed_rows = sum(p.numel() > 0 for p in self._token_action_positions)
        measured, raw_gaps, weight_values, samples = [], [], [], []
        changed_rows = changed_tokens = nonuniform_rows = 0
        max_mean_error = max_budget_error = 0.0
        row_influence_abs = np.zeros(rows, dtype=np.float64)
        diagnostics_due = cfg.diagnostic_every > 0 and self.global_steps % cfg.diagnostic_every == 0
        token_ids = batch.batch["responses"].detach().to(device="cpu") if diagnostics_due else None
        for row, positions in enumerate(self._token_action_positions):
            if positions.numel() < 2 or result.row_token_influence is None:
                continue
            influence = result.row_token_influence[row]
            if influence.numel() != positions.numel():
                raise ValueError("RICA token influence and action positions do not align")
            before = adjusted[row, positions].clone()
            # The mean-one guarantee is a scalar GRPO budget guarantee. Refuse
            # to silently apply it to a different, nonuniform advantage method.
            if not torch.allclose(before, before[0].expand_as(before), atol=1.0e-10, rtol=1.0e-8):
                nonuniform_rows += 1
                continue
            weights = influence_weights(influence, float(before[0]), cfg, warmdown=warmdown)
            adjusted[row, positions] = before * weights
            phi = self._token_action_features[row]
            gaps = phi[:, 1] - phi[:, 2]
            measured.append(influence)
            raw_gaps.append(gaps)
            weight_values.append(weights)
            row_influence_abs[row] = float(influence.abs().mean())
            count = int((weights - 1).abs().gt(1.0e-8).sum())
            changed_tokens += count
            changed_rows += int(count > 0)
            max_mean_error = max(max_mean_error, abs(float(weights.mean()) - 1))
            max_budget_error = max(max_budget_error, float(
                (adjusted[row, positions].abs().sum() - before.abs().sum()).abs()
                / before.abs().sum().clamp_min(1.0e-12)
            ))
            if diagnostics_due and cfg.diagnostic_rows > 0:
                ids = token_ids[row, positions].tolist()
                samples.append({
                    "row": row, "trajectory_id": str(batch.non_tensor_batch["traj_uid"][row]),
                    "turn": int(batch.non_tensor_batch["turn_step"][row]),
                    "positions": positions.tolist(), "token_ids": ids,
                    "tokens": [self._decode_token(i) for i in ids],
                    "raw_gap": gaps.tolist(), "influence": influence.tolist(),
                    "weights": weights.tolist(), "turn_advantage": float(before[0]),
                    "turn_credit": float(result.row_credit[row]),
                    "advantages_after": adjusted[row, positions].tolist(),
                    "max_weight_change": float((weights - 1).abs().max()),
                })
        all_influence = torch.cat(measured) if measured else torch.zeros(0, dtype=torch.float64)
        all_weights = torch.cat(weight_values) if weight_values else torch.ones(1, dtype=torch.float64)
        correlation = 0.0
        correlation_available = False
        if all_influence.numel() > 1:
            x, y = all_influence, torch.cat(raw_gaps)
            x, y = x - x.mean(), y - y.mean()
            denominator = x.norm() * y.norm()
            if float(denominator) > 1.0e-12:
                correlation = float((x @ y) / denominator)
                correlation_available = True
        if not bool(torch.isfinite(adjusted[mask]).all()):
            raise FloatingPointError("token refinement produced non-finite advantages")
        if (float(all_weights.min()) < 1 - cfg.strength - 1.0e-10
                or float(all_weights.max()) > 1 + cfg.strength + 1.0e-10):
            raise FloatingPointError("token refinement exceeded multiplier bounds")
        batch.batch["advantages"] = adjusted.to(device=advantages.device, dtype=advantages.dtype)
        batch.non_tensor_batch["rica_token_influence_abs"] = row_influence_abs
        metrics = {
            "rica_token/enabled": 1.0,
            "rica_token/lagged_gate_enabled": float(result.gate_enabled),
            "rica_token/effective_max_adjustment": cfg.strength * warmdown * float(result.gate_enabled),
            "rica_token/action_rows": float(parsed_rows),
            "rica_token/action_tokens": float(selected_count),
            "rica_token/unparsed_row_fraction": 1.0 - parsed_rows / max(rows, 1),
            "rica_token/measured_tokens": float(all_influence.numel()),
            "rica_token/nonuniform_advantage_rows": float(nonuniform_rows),
            "rica_token/changed_rows": float(changed_rows),
            "rica_token/changed_tokens": float(changed_tokens),
            "rica_token/changed_row_fraction": changed_rows / max(rows, 1),
            "rica_token/changed_action_token_fraction": changed_tokens / max(selected_count, 1),
            "rica_token/changed_response_token_fraction": changed_tokens / max(int(mask.sum()), 1),
            "rica_token/influence_abs_mean": float(all_influence.abs().mean()) if measured else 0.0,
            "rica_token/influence_abs_max": float(all_influence.abs().max()) if measured else 0.0,
            "rica_token/raw_gap_correlation": correlation,
            "rica_token/raw_gap_correlation_available": float(correlation_available),
            "rica_token/weight_min": min(1.0, float(all_weights.min())),
            "rica_token/weight_max": max(1.0, float(all_weights.max())),
            "rica_token/max_action_mean_weight_error": max_mean_error,
            "rica_token/max_action_budget_relative_error": max_budget_error,
        }
        if not all(math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError("token refinement metrics contain non-finite values")
        report_dir = Path(self.config.trainer.default_local_dir).parent / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        with (report_dir / "rica_token_influence.jsonl").open("a") as handle:
            handle.write(json.dumps({"step": self.global_steps, **metrics}, allow_nan=False) + "\n")
        if diagnostics_due:
            # These are intentionally high-influence examples, not a random
            # sample for estimating prevalence. Aggregate metrics cover all rows.
            samples.sort(key=lambda sample: sample["max_weight_change"], reverse=True)
            with (report_dir / "rica_token_examples.jsonl").open("a") as handle:
                handle.write(json.dumps({"step": self.global_steps, "selection": "largest_weight_change",
                                         "rows": samples[:cfg.diagnostic_rows]},
                                        ensure_ascii=False, allow_nan=False) + "\n")
        return metrics

    def _pop_method_metrics(self) -> dict:
        metrics = self._rica_metrics
        self._rica_metrics = {}
        return metrics

    def _validate(self):
        metrics = super()._validate()
        if self.config.trainer.get("rica_save_best_only", False):
            score = float(metrics["val/success_rate"])
            if not math.isfinite(score):
                raise ValueError("Non-finite best-checkpoint validation score")
            self._best_candidate = (self.global_steps, score)
            if not hasattr(self, "_best_saved_score"):
                # Fresh runs select the best trained checkpoint (step >= 5).
                # Legacy resumes require beating the preserved source.
                # Explicit final-only continuations select within their new run.
                current_run_scope = self.config.trainer.get("rica_best_scope_current_run", False)
                self._best_saved_score = (float("-inf") if self.config.trainer.resume_mode == "disable" or current_run_scope else score)
                if self.config.trainer.get("rica_best_score_floor") is not None:
                    floor = float(self.config.trainer.rica_best_score_floor)
                    if not math.isfinite(floor):
                        raise ValueError("Non-finite historical best score")
                    self._best_saved_score = max(self._best_saved_score, floor)
                self._best_saved_path = None
                print(f"BEST checkpoint baseline: step={self.global_steps}, score={score}", flush=True)
        return metrics

    def _save_checkpoint(self):
        best_only = self.config.trainer.get("rica_save_best_only", False)
        if best_only:
            step, score = getattr(self, "_best_candidate", (-1, float("-inf")))
            if step != self.global_steps or score <= self._best_saved_score:
                print(f"BEST checkpoint skipped: step={self.global_steps}", flush=True)
                return
            root = Path(self.config.trainer.default_local_dir).resolve()
            root.mkdir(parents=True, exist_ok=True)
            source = (Path(self.config.trainer.resume_from_path).resolve()
                      if self.config.trainer.resume_mode == "resume_path" else None)
            if source is not None and (source == root or root in source.parents or source in root.parents):
                raise ValueError("Best checkpoint output must be separate from resume source")
            if self.config.trainer.max_actor_ckpt_to_keep is not None:
                raise ValueError("Best-only requires max_actor_ckpt_to_keep=null for safe replacement")
            min_free_gib = float(self.config.trainer.get("rica_min_free_gib", 110))
            if not math.isfinite(min_free_gib) or min_free_gib < 110:
                raise ValueError("rica_min_free_gib must be finite and at least 110")
            if shutil.disk_usage(root).free < min_free_gib * 1024**3:
                raise RuntimeError(f"Need {min_free_gib:g} GiB free for safe checkpoint replacement; old best retained")
        super()._save_checkpoint()
        checkpoint_dir = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )
        torch.save(
            self.rica_state.state_dict(),
            os.path.join(checkpoint_dir, "rica_state.pt"),
        )
        if best_only:
            saved = Path(checkpoint_dir).resolve()
            world = self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes
            required = [saved / "data.pt", saved / "rica_state.pt"]
            required += [saved / "actor" / f"{kind}_world_size_{world}_rank_{rank}.pt"
                         for kind in ("model", "optim", "extra_state") for rank in range(world)]
            if any(not p.is_file() or p.stat().st_size == 0 for p in required):
                raise RuntimeError("Incomplete new checkpoint; previous best retained")
            record = root / "best_checkpoint.json"
            temporary = root / "best_checkpoint.json.tmp"
            temporary.write_text(json.dumps({"step": step, "score": score, "path": str(saved),
                                             "resume_source": str(source) if source else None}, indent=2))
            temporary.replace(record)
            previous = self._best_saved_path
            self._best_saved_score, self._best_saved_path = score, saved
            if previous is not None and previous != saved:
                if previous.parent != root or previous == source or previous.is_symlink():
                    raise RuntimeError("Unsafe previous-best cleanup target")
                shutil.rmtree(previous)
            print(f"BEST checkpoint saved: step={step}, score={score}, path={saved}", flush=True)

    def _load_checkpoint(self):
        result = super()._load_checkpoint()
        if self.config.trainer.resume_mode == "disable" or self.global_steps <= 0:
            return result
        if self.config.trainer.resume_mode == "resume_path":
            checkpoint_dir = self.config.trainer.resume_from_path
            if not os.path.isabs(checkpoint_dir):
                checkpoint_dir = os.path.join(os.getcwd(), checkpoint_dir)
        else:
            checkpoint_dir = os.path.join(
                self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
            )
        state_path = os.path.join(checkpoint_dir, "rica_state.pt")
        if not os.path.isfile(state_path):
            raise FileNotFoundError(f"RICA resume requires its state checkpoint: {state_path}")
        self.rica_state.load_state_dict(
            torch.load(state_path, map_location="cpu", weights_only=False)
        )
        return result
