import itertools

import torch

from verl.trainer.ppo.rica_smoothing import (
    BeliefSmoothingConfig,
    aggregate_turn_evidence,
    bounded_credit_multiplier,
    build_batch_credit_multipliers,
    robust_evidence_to_log_likelihood_ratio,
    smooth_binary_trajectory,
    smooth_trajectory_batch,
)


def _brute_force_posteriors(llr, terminal_success, config):
    transition = torch.tensor(
        [
            [1.0 - config.recovery_probability, config.recovery_probability],
            [config.derail_probability, 1.0 - config.derail_probability],
        ],
        dtype=torch.float64,
    )
    prior = torch.tensor(
        [1.0 - config.initial_on_track_probability, config.initial_on_track_probability],
        dtype=torch.float64,
    )
    if terminal_success is None:
        anchor = torch.ones(2, dtype=torch.float64)
    else:
        on_probability = (
            terminal_success * config.terminal_reliability
            + (1.0 - terminal_success) * (1.0 - config.terminal_reliability)
        )
        anchor = torch.tensor([1.0 - on_probability, on_probability], dtype=torch.float64)

    paths = list(itertools.product((0, 1), repeat=llr.numel()))
    weights = []
    for path in paths:
        weight = prior[path[0]]
        for turn, state in enumerate(path):
            weight = weight * torch.exp((state - 0.5) * llr[turn])
            if turn:
                weight = weight * transition[path[turn - 1], state]
        weights.append(weight * anchor[path[-1]])
    weights = torch.stack(weights)
    weights /= weights.sum()

    marginal = torch.zeros((llr.numel(), 2), dtype=torch.float64)
    pair = torch.zeros((max(llr.numel() - 1, 0), 2, 2), dtype=torch.float64)
    for path, weight in zip(paths, weights, strict=True):
        for turn, state in enumerate(path):
            marginal[turn, state] += weight
            if turn:
                pair[turn - 1, path[turn - 1], state] += weight
    return marginal, pair


def test_turn_evidence_reuses_bounded_sdar_gate_and_detaches():
    teacher = torch.tensor([[0.0, -1.0, 100.0], [0.5, 0.5, 0.5]], requires_grad=True)
    student = torch.tensor([[-1.0, -1.0, -100.0], [0.5, 1.0, 0.0]], requires_grad=True)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])

    evidence = aggregate_turn_evidence(teacher, student, mask, gate_beta=2.0)
    expected = torch.tensor(
        [
            0.5 * (torch.tanh(torch.tensor(1.0)) + 0.0),
            (
                0.0
                + torch.tanh(torch.tensor(-0.5))
                + torch.tanh(torch.tensor(0.5))
            )
            / 3.0,
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(evidence, expected)
    assert not evidence.requires_grad
    assert bool((evidence.abs() <= 1.0).all())


def test_robust_calibration_is_affine_invariant_and_constant_safe():
    evidence = torch.tensor([-2.0, -1.0, 0.5, 4.0, 8.0])
    first = robust_evidence_to_log_likelihood_ratio(evidence, strength=1.7)
    transformed = robust_evidence_to_log_likelihood_ratio(3.5 * evidence + 11.0, strength=1.7)
    torch.testing.assert_close(first, transformed)

    constant = robust_evidence_to_log_likelihood_ratio(torch.full((6,), -0.4))
    torch.testing.assert_close(constant, torch.zeros_like(constant))


def test_forward_backward_matches_exhaustive_path_enumeration():
    config = BeliefSmoothingConfig(
        derail_probability=0.2,
        recovery_probability=0.3,
        initial_on_track_probability=0.6,
        terminal_reliability=0.85,
    )
    llr = torch.tensor([0.4, -1.1, 0.7], dtype=torch.float64)
    result = smooth_binary_trajectory(llr, terminal_success=1.0, config=config)
    marginal, pair = _brute_force_posteriors(llr, 1.0, config)

    torch.testing.assert_close(result.smoothed_on_track, marginal[:, 1])
    torch.testing.assert_close(result.transition_posterior, pair)
    torch.testing.assert_close(
        result.credit[1:],
        pair[:, 0, 1] - pair[:, 1, 0],
    )
    expected_credit = torch.cat(
        (
            marginal[:1, 1] - config.initial_on_track_probability,
            marginal[1:, 1] - marginal[:-1, 1],
        )
    )
    torch.testing.assert_close(result.credit, expected_credit)
    torch.testing.assert_close(
        result.credit.sum(),
        result.smoothed_on_track[-1] - config.initial_on_track_probability,
    )


def test_random_small_trajectories_match_exhaustive_enumeration():
    generator = torch.Generator().manual_seed(20260827)
    config = BeliefSmoothingConfig(
        derail_probability=0.17,
        recovery_probability=0.29,
        initial_on_track_probability=0.63,
        terminal_reliability=0.88,
    )
    for length in range(1, 7):
        for trial in range(4):
            llr = torch.randn(length, generator=generator, dtype=torch.float64) * 2.0
            terminal_success = float((length + trial) % 2)
            result = smooth_binary_trajectory(
                llr, terminal_success=terminal_success, config=config
            )
            marginal, pair = _brute_force_posteriors(
                llr, terminal_success, config
            )
            torch.testing.assert_close(result.smoothed_on_track, marginal[:, 1])
            torch.testing.assert_close(result.transition_posterior, pair)


def test_future_evidence_and_terminal_anchor_revise_the_same_prefix():
    config = BeliefSmoothingConfig(
        derail_probability=0.1,
        recovery_probability=0.2,
        initial_on_track_probability=0.5,
        terminal_reliability=0.95,
    )
    recovered = smooth_binary_trajectory(
        torch.tensor([0.2, -2.0, 2.5, 3.0]),
        terminal_success=1.0,
        config=config,
    )
    failed = smooth_binary_trajectory(
        torch.tensor([0.2, -2.0, -2.5, -3.0]),
        terminal_success=0.0,
        config=config,
    )

    torch.testing.assert_close(recovered.filtered_on_track[0], failed.filtered_on_track[0])
    assert recovered.smoothed_on_track[0] > failed.smoothed_on_track[0]
    assert recovered.smoothed_on_track[-1] > recovered.filtered_on_track[-1]
    assert failed.smoothed_on_track[-1] < failed.filtered_on_track[-1]


def test_smoother_identifies_a_drop_followed_by_recovery():
    config = BeliefSmoothingConfig(
        derail_probability=0.12,
        recovery_probability=0.25,
        initial_on_track_probability=0.8,
        terminal_reliability=0.95,
    )
    result = smooth_binary_trajectory(
        torch.tensor([3.0, -4.0, -4.0, 4.0, 4.0]),
        terminal_success=1.0,
        config=config,
    )

    assert result.smoothed_on_track[2] < result.smoothed_on_track[0]
    assert result.smoothed_on_track[4] > result.smoothed_on_track[2]
    assert result.credit[3] > 0.0
    assert result.transition_posterior[2, 0, 1] > result.transition_posterior[2, 1, 0]


def test_terminal_anchor_is_optional_and_length_one_is_well_defined():
    config = BeliefSmoothingConfig(terminal_reliability=0.9)
    neutral = smooth_binary_trajectory(
        torch.zeros(4), terminal_success=None, config=config
    )
    success = smooth_binary_trajectory(
        torch.zeros(4), terminal_success=1.0, config=config
    )
    failure = smooth_binary_trajectory(
        torch.zeros(4), terminal_success=0.0, config=config
    )
    assert success.smoothed_on_track[-1] > neutral.smoothed_on_track[-1]
    assert failure.smoothed_on_track[-1] < neutral.smoothed_on_track[-1]

    single = smooth_binary_trajectory(
        torch.tensor([1000.0]), terminal_success=1.0, config=config
    )
    assert single.transition_posterior.shape == (0, 2, 2)
    assert bool(torch.isfinite(single.smoothed_on_track).all())
    assert bool(torch.isfinite(single.credit).all())


def test_batch_smoothing_deduplicates_adjusted_rows_before_calibration():
    config = BeliefSmoothingConfig()
    duplicated = smooth_trajectory_batch(
        torch.tensor([3.0, -1.0, 5.0, 0.0, 2.0]),
        trajectory_ids=["a", "a", "a", "b", "b"],
        turn_steps=[1, 0, 1, 0, 1],
        terminal_success=[1.0, 1.0, 1.0, 0.0, 0.0],
        config=config,
    )
    unique = smooth_trajectory_batch(
        torch.tensor([-1.0, 4.0, 0.0, 2.0]),
        trajectory_ids=["a", "a", "b", "b"],
        turn_steps=[0, 1, 0, 1],
        terminal_success=[1.0, 1.0, 0.0, 0.0],
        config=config,
    )

    assert duplicated.evidence_available
    torch.testing.assert_close(
        duplicated.turn_evidence[[1, 0, 3, 4]],
        torch.tensor([-1.0, 4.0, 0.0, 2.0], dtype=torch.float64),
    )
    torch.testing.assert_close(
        duplicated.log_likelihood_ratio[[1, 0, 3, 4]],
        unique.log_likelihood_ratio,
    )
    torch.testing.assert_close(
        duplicated.smoothed_credit[[1, 0, 3, 4]],
        unique.smoothed_credit,
    )
    torch.testing.assert_close(duplicated.smoothed_credit[0], duplicated.smoothed_credit[2])


def test_batch_smoothing_is_noop_when_evidence_is_unidentifiable():
    result = smooth_trajectory_batch(
        torch.full((4,), -0.2),
        trajectory_ids=["a", "a", "b", "b"],
        turn_steps=[0, 1, 0, 1],
        terminal_success=[1.0, 1.0, 0.0, 0.0],
    )
    assert not result.evidence_available
    torch.testing.assert_close(result.log_likelihood_ratio, torch.zeros(4, dtype=torch.float64))
    torch.testing.assert_close(result.filtered_credit, torch.zeros(4, dtype=torch.float64))
    torch.testing.assert_close(result.smoothed_credit, torch.zeros(4, dtype=torch.float64))


def test_evidence_polarity_is_an_explicit_ablation():
    arguments = {
        "turn_evidence": torch.tensor([-2.0, -0.5, 1.0, 3.0]),
        "trajectory_ids": ["a", "a", "b", "b"],
        "turn_steps": [0, 1, 0, 1],
        "terminal_success": [1.0, 1.0, 0.0, 0.0],
    }
    positive = smooth_trajectory_batch(
        **arguments, config=BeliefSmoothingConfig(evidence_polarity=1)
    )
    negative = smooth_trajectory_batch(
        **arguments, config=BeliefSmoothingConfig(evidence_polarity=-1)
    )
    torch.testing.assert_close(
        positive.log_likelihood_ratio, -negative.log_likelihood_ratio
    )


def test_credit_multiplier_is_bounded_sign_aligned_and_budget_preserving():
    credit = torch.tensor([1.0, -1.0, 1.0, -1.0], requires_grad=True)
    advantage = torch.tensor([2.0, 2.0, -3.0, -3.0], requires_grad=True)
    weights = torch.tensor([2.0, 2.0, 3.0, 3.0])
    multiplier = bounded_credit_multiplier(
        credit,
        advantage,
        budget_weights=weights,
        strength=2.0,
        minimum=0.7,
        maximum=1.3,
    )

    assert not multiplier.requires_grad
    assert float(multiplier.min()) >= 0.7
    assert float(multiplier.max()) <= 1.3
    torch.testing.assert_close(
        (multiplier * weights).sum() / weights.sum(),
        torch.tensor(1.0, dtype=torch.float64),
    )
    assert multiplier[0] > 1.0
    assert multiplier[1] < 1.0
    assert multiplier[2] < 1.0
    assert multiplier[3] > 1.0


def test_credit_multiplier_returns_noop_when_signal_is_unidentifiable():
    multiplier = bounded_credit_multiplier(
        torch.ones(3),
        torch.ones(3),
        budget_weights=torch.tensor([1.0, 2.0, 3.0]),
    )
    torch.testing.assert_close(multiplier, torch.ones_like(multiplier))


def test_batch_multipliers_preserve_each_trajectory_token_advantage_budget():
    credit = torch.tensor([0.8, -0.2, -0.7, 0.1, 0.9])
    trajectory_ids = ["a", "a", "b", "b", "b"]
    advantages = torch.tensor(
        [
            [2.0, 2.0, 0.0],
            [2.0, 0.0, 0.0],
            [-3.0, -3.0, -3.0],
            [-3.0, -3.0, 0.0],
            [-3.0, 0.0, 0.0],
        ]
    )
    mask = torch.tensor(
        [
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )
    multiplier = build_batch_credit_multipliers(
        credit,
        trajectory_ids,
        advantages,
        mask,
        strength=0.5,
        minimum=0.7,
        maximum=1.3,
    )

    token_count = mask.sum(dim=1)
    row_advantage = (advantages * mask).sum(dim=1) / token_count
    weights = token_count * row_advantage.abs()
    for rows in ([0, 1], [2, 3, 4]):
        index = torch.tensor(rows)
        torch.testing.assert_close(
            (multiplier[index] * weights[index]).sum() / weights[index].sum(),
            torch.tensor(1.0, dtype=torch.float64),
        )
    assert multiplier[0] > multiplier[1]
    assert multiplier[2] > multiplier[4]
