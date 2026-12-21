import torch

from verl.trainer.ppo.rica_training import (
    RICATrainingConfig,
    RICATrainingState,
    build_trajectory_step_batch,
)


def _make_step(global_step: int, trajectory_count: int = 24):
    row_features = []
    row_trajectory_ids = []
    row_turn_steps = []
    row_outcomes = []
    row_episode_lengths = []
    for trajectory in range(trajectory_count):
        outcome = float(trajectory % 2)
        trajectory_id = f"step-{global_step}-trajectory-{trajectory}"
        for turn in range(3):
            # Successful trajectories become increasingly on-track; failures
            # move in the opposite direction before their terminal outcome.
            direction = 1.0 if outcome else -1.0
            progress = direction * (turn - 1) * 0.8
            row_features.append(
                torch.tensor(
                    [1.2 - 0.5 * progress, -3.0 + progress, -2.4 + 0.7 * progress],
                    dtype=torch.float64,
                )
            )
            row_trajectory_ids.append(trajectory_id)
            row_turn_steps.append(turn)
            row_outcomes.append(outcome)
            row_episode_lengths.append(3.0 if outcome else 4.0)
    step = build_trajectory_step_batch(
        global_step=global_step,
        row_features=torch.stack(row_features),
        row_trajectory_ids=row_trajectory_ids,
        row_turn_steps=row_turn_steps,
        row_outcomes=row_outcomes,
        row_episode_lengths=row_episode_lengths,
    )
    row_count = len(row_trajectory_ids)
    advantages = torch.empty((row_count, 4), dtype=torch.float64)
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=torch.float64).repeat(
        row_count, 1
    )
    for row, outcome in enumerate(row_outcomes):
        advantages[row] = (1.0 if outcome else -1.0) * mask[row]
    return step, advantages, mask


def test_step_builder_deduplicates_copied_turn_rows():
    step = build_trajectory_step_batch(
        global_step=1,
        row_features=torch.tensor(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [9.0, 10.0]]
        ),
        row_trajectory_ids=["a", "a", "a", "b"],
        row_turn_steps=[0, 1, 1, 0],
        row_outcomes=[1.0, 1.0, 1.0, 0.0],
        row_episode_lengths=[2.0, 2.0, 2.0, 1.0],
    )

    assert step.trajectory_ids == ("a", "b")
    assert step.turn_steps == ((0, 1), (0,))
    torch.testing.assert_close(
        step.sequences[0],
        torch.tensor([[1.0, 2.0], [4.0, 5.0]], dtype=torch.float64),
    )


def test_online_gate_is_strictly_lagged_and_credit_preserves_budget():
    config = RICATrainingConfig(
        history_steps=4,
        minimum_class_count=2,
        max_fit_iterations=40,
        credit_strength=0.25,
    )
    state = RICATrainingState(config)

    step_1, advantages_1, mask_1 = _make_step(1)
    result_1 = state.process_step(
        step_1, advantages_1, mask_1, max_episode_steps=4
    )
    assert not result_1.model_available
    assert not result_1.gate_enabled
    torch.testing.assert_close(result_1.multiplier, torch.ones_like(result_1.multiplier))

    step_2, advantages_2, mask_2 = _make_step(2)
    result_2 = state.process_step(
        step_2, advantages_2, mask_2, max_episode_steps=4
    )
    assert result_2.model_available
    assert not result_2.gate_enabled
    assert result_2.next_gate is not None and result_2.next_gate.enabled
    torch.testing.assert_close(result_2.multiplier, torch.ones_like(result_2.multiplier))

    step_3, advantages_3, mask_3 = _make_step(3)
    result_3 = state.process_step(
        step_3, advantages_3, mask_3, max_episode_steps=4
    )
    assert result_3.gate_enabled
    assert bool((result_3.multiplier - 1.0).abs().gt(1.0e-8).any())
    assert float(result_3.multiplier.min()) >= config.multiplier_minimum
    assert float(result_3.multiplier.max()) <= config.multiplier_maximum

    token_budget = (advantages_3.abs() * mask_3).sum(dim=1)
    for trajectory_id in step_3.trajectory_ids:
        rows = torch.tensor(
            [value == trajectory_id for value in step_3.row_trajectory_ids]
        )
        torch.testing.assert_close(
            (result_3.multiplier[rows] * token_budget[rows]).sum(),
            token_budget[rows].sum(),
        )


def test_censor_aware_anchor_and_state_round_trip():
    config = RICATrainingConfig(
        success_terminal_reliability=0.97,
        failure_terminal_reliability=0.81,
        censored_failure_reliability=0.56,
    )
    state = RICATrainingState(config)
    assert state._terminal_reliability(1.0, 4.0, 4) == (0.97, False)
    assert state._terminal_reliability(0.0, 3.0, 4) == (0.81, False)
    assert state._terminal_reliability(0.0, 4.0, 4) == (0.56, True)

    step, advantages, mask = _make_step(1)
    state.process_step(step, advantages, mask, max_episode_steps=4)
    restored = RICATrainingState(config)
    restored.load_state_dict(state.state_dict())
    assert restored.last_global_step == 1
    assert len(restored.history) == 1
    torch.testing.assert_close(restored.history[0].outcomes, step.outcomes)


def test_reliability_window_discards_stale_heldout_steps():
    config = RICATrainingConfig(
        history_steps=4,
        reliability_window_steps=2,
        minimum_class_count=2,
        max_fit_iterations=20,
    )
    state = RICATrainingState(config)
    for global_step in range(1, 5):
        step, advantages, mask = _make_step(global_step)
        state.process_step(step, advantages, mask, max_episode_steps=4)

    assert len(state.history) == 4
    assert len(state.heldout_predictions) == 2
    assert len(state.heldout_outcomes) == 2
    assert len(state.heldout_nulls) == 2


def test_late_warmdown_reduces_credit_strength():
    config = RICATrainingConfig(
        credit_strength=0.2,
        warmdown_start_step=10,
        warmdown_end_step=20,
        warmdown_min_strength=0.0,
    )
    state = RICATrainingState(config)
    assert state._effective_credit_strength(10) == 0.2
    assert state._effective_credit_strength(15) == 0.1
    assert state._effective_credit_strength(20) == 0.0
