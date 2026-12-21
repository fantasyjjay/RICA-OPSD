import torch

from verl.trainer.ppo.rica_emission import (
    EmissionFitConfig,
    FittedTerminalEmission,
    aggregate_decision_features,
    beta_smoothed_base_rate,
    decision_token_indices,
    emission_log_likelihood_ratio,
    fit_terminal_supervised_emission,
    heldout_reliability_gate,
    predict_terminal_on_track,
    stationary_transition_matrix,
)
from verl.trainer.ppo.rica_smoothing import (
    BeliefSmoothingConfig,
    smooth_binary_trajectory,
)


def test_stationary_transition_preserves_the_requested_base_rate():
    for base_rate in (0.1, 0.35, 0.8):
        transition = stationary_transition_matrix(base_rate, 0.15)
        stationary = torch.tensor([1.0 - base_rate, base_rate], dtype=torch.float64)
        torch.testing.assert_close(stationary @ transition, stationary)
        torch.testing.assert_close(transition.sum(dim=1), torch.ones(2, dtype=torch.float64))


def test_beta_smoothed_base_rate_never_reaches_a_degenerate_boundary():
    assert 0.0 < beta_smoothed_base_rate(torch.zeros(8)) < 1.0
    assert 0.0 < beta_smoothed_base_rate(torch.ones(8)) < 1.0
    assert beta_smoothed_base_rate(torch.tensor([0.0, 1.0])) == 0.5


def test_decision_span_is_case_insensitive_and_supports_search_tags():
    tokens = ["<", "think", ">reason", "</", "think", ">", "<", "Action", ">", " go", " north", "</", "ACTION", ">"]
    assert decision_token_indices(tokens) == [9, 10]

    search_tokens = ["<think>x</think>", "<search>", " query", " text", "</search>"]
    assert decision_token_indices(search_tokens) == [2, 3]


def test_decision_features_ignore_reasoning_tokens():
    tokens = ["<think>", "reason", "</think>", "<action>", " move", " left", "</action>"]
    teacher = torch.tensor([-100.0, -100.0, -100.0, -100.0, -1.0, -2.0, -100.0])
    student = torch.tensor([100.0, 100.0, 100.0, 100.0, -2.0, -4.0, 100.0])
    features = aggregate_decision_features(tokens, teacher, student)
    torch.testing.assert_close(features, torch.tensor([1.5, -1.5, -3.0], dtype=torch.float64))


def _generate_sequences(count, generator):
    base_rate = 0.3
    transition = stationary_transition_matrix(base_rate, 0.2)
    sequences = []
    outcomes = []
    for _ in range(count):
        length = int(torch.randint(5, 11, (), generator=generator))
        state = int(torch.rand((), generator=generator) < base_rate)
        rows = []
        for _turn in range(length):
            noise = 0.25 * torch.randn(3, generator=generator, dtype=torch.float64)
            state_mean = torch.tensor(
                [1.0 - 0.8 * state, -3.0 + 1.8 * state, -2.5 + 1.2 * state],
                dtype=torch.float64,
            )
            rows.append(state_mean + noise)
            state = int(torch.rand((), generator=generator) < transition[state, 1])
        sequences.append(torch.stack(rows))
        outcomes.append(float(state))
    return sequences, torch.tensor(outcomes, dtype=torch.float64)


def test_terminal_supervised_emission_generalizes_on_synthetic_sequences():
    generator = torch.Generator().manual_seed(20260827)
    train_sequences, train_outcomes = _generate_sequences(320, generator)
    test_sequences, test_outcomes = _generate_sequences(160, generator)
    model = fit_terminal_supervised_emission(
        train_sequences,
        train_outcomes,
        config=EmissionFitConfig(switch_probability=0.2, ridge=0.05),
    )
    prediction = predict_terminal_on_track(model, test_sequences, base_rate=0.3)
    model_brier = (prediction - test_outcomes).square().mean()
    null_brier = (torch.full_like(test_outcomes, 0.3) - test_outcomes).square().mean()

    assert model.available
    assert model.weights[0] < 0.0
    assert model.weights[1] > 0.0
    assert model.weights[2] > 0.0
    assert model_brier < null_brier - 0.03


def test_vectorized_prediction_matches_the_reference_filter():
    model = FittedTerminalEmission(
        center=torch.zeros(3, dtype=torch.float64),
        scale=torch.ones(3, dtype=torch.float64),
        weights=torch.tensor([-0.2, 0.3, 0.1], dtype=torch.float64),
        historical_base_rate=0.3,
        switch_probability=0.2,
        feature_clip=4.0,
        llr_clip=4.0,
        training_log_loss=0.0,
        null_log_loss=0.0,
        available=True,
    )
    sequences = [
        torch.tensor([[1.0, -2.0, -1.0], [0.2, 0.5, 0.1]], dtype=torch.float64),
        torch.tensor([[0.1, -0.3, 0.7]], dtype=torch.float64),
    ]
    prediction = predict_terminal_on_track(model, sequences)
    config = BeliefSmoothingConfig(
        initial_on_track_probability=0.3,
        recovery_probability=0.2 * 0.3,
        derail_probability=0.2 * 0.7,
    )
    expected = []
    for sequence in sequences:
        llr = emission_log_likelihood_ratio(model, sequence)
        expected.append(
            smooth_binary_trajectory(llr, terminal_success=None, config=config).filtered_on_track[-1]
        )
    torch.testing.assert_close(prediction, torch.stack(expected))


def test_constant_features_and_insufficient_classes_are_safe_noops():
    sequences = [torch.ones((3, 3), dtype=torch.float64) for _ in range(8)]
    model = fit_terminal_supervised_emission(
        sequences,
        torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        config=EmissionFitConfig(minimum_class_count=2),
    )
    assert not model.available
    torch.testing.assert_close(model.weights, torch.zeros(3, dtype=torch.float64))


def test_reliability_gate_requires_a_positive_confidence_bound():
    outcomes = torch.tensor(([0.0] * 20) + ([1.0] * 20))
    good = torch.tensor(([0.1] * 20) + ([0.9] * 20))
    enabled = heldout_reliability_gate(good, outcomes, null_probability=0.5)
    disabled = heldout_reliability_gate(
        torch.full_like(outcomes, 0.5), outcomes, null_probability=0.5
    )
    assert enabled.enabled
    assert enabled.strength > 0.0
    assert not disabled.enabled
    assert disabled.strength == 0.0

    vector_null = heldout_reliability_gate(
        good,
        outcomes,
        null_probability=torch.tensor(([0.4] * 20) + ([0.6] * 20)),
    )
    assert vector_null.enabled
