import pytest
import torch

from verl.trainer.ppo.rica_emission import (
    FittedTerminalEmission,
    aggregate_decision_features,
    decision_token_indices,
    emission_log_likelihood_ratio,
)
from verl.trainer.ppo.rica_smoothing import BeliefSmoothingConfig, smooth_binary_trajectory
from verl.trainer.ppo.rica_token import (
    TokenInfluenceConfig,
    action_token_indices,
    feature_neutralization_influence,
    influence_weights,
)


@pytest.mark.parametrize("tag", ["action", "search", "answer", "SEARCH", "ANSWER"])
def test_decision_tags_with_split_delimiters(tag):
    tokens = ["<reason>private reasoning</reason>", "<", tag, ">", "Paris", " France", "</", tag, ">"]
    assert action_token_indices(tokens) == [4, 5]
    assert action_token_indices(tokens) == decision_token_indices(tokens)


@pytest.mark.parametrize("tag", ["action", "search", "answer"])
def test_boundary_overlapping_tokens_match_turn_features(tag):
    tokens = ["<reason>plan</reason>", f"<{tag}>Paris", f" France</{tag}>", "trailing text"]
    assert action_token_indices(tokens) == [1, 2]


@pytest.mark.parametrize("text", [
    "", "plain answer", "<reason>plan</reason>untagged answer",
    "<search>unfinished", "<answer>wrong close</search>",
    "<search></search>", "<answer>   </answer>",
    "<action>old</action><answer></answer>",
])
def test_missing_malformed_or_empty_spans_do_not_fall_back(text):
    assert action_token_indices(list(text)) == []


@pytest.mark.parametrize("text, expected", [
    ("<search>old</search><answer>new</answer>", "new"),
    ("<answer>old</answer><search>new</search>", "new"),
    ("<search>old</search><search>new</search>", "new"),
    ("<action>old</action><answer>new</answer>", "new"),
    ("<search>new</search><answer>unfinished", "new"),
])
def test_last_complete_span_matches_existing_turn_extractor(text, expected):
    tokens = list(text)
    selected = action_token_indices(tokens)
    assert "".join(tokens[i] for i in selected) == expected
    assert selected == decision_token_indices(tokens)


@pytest.mark.parametrize("tag", ["search", "answer", "action"])
@pytest.mark.parametrize("advantage", [-1.0, 1.0])
def test_search_features_produce_budget_preserving_token_updates(tag, advantage):
    tokens = ["<reason>plan</reason>", f"<{tag}>", "Paris", " France", f"</{tag}>"]
    teacher = torch.tensor([-9., -2., -0.3, -1.8, -2.], dtype=torch.float64)
    student = torch.tensor([-5., -2., -1.4, -0.4, -2.], dtype=torch.float64)
    selected = action_token_indices(tokens)
    phi = torch.stack(((teacher - student).abs(), teacher, student), dim=-1)[selected]
    turn = aggregate_decision_features(tokens, teacher, student)
    torch.testing.assert_close(phi.mean(dim=0), turn)
    sequence = torch.stack((turn, turn + 0.1))
    model = FittedTerminalEmission(
        center=torch.zeros(3, dtype=torch.float64),
        scale=torch.ones(3, dtype=torch.float64),
        weights=torch.tensor([0.2, 0.4, -0.3], dtype=torch.float64),
        historical_base_rate=0.5, switch_probability=0.15,
        feature_clip=4.0, llr_clip=4.0,
        training_log_loss=0.5, null_log_loss=0.7, available=True,
    )
    config = BeliefSmoothingConfig(initial_on_track_probability=0.5)
    smoothed = smooth_binary_trajectory(emission_log_likelihood_ratio(model, sequence), terminal_success=1.0, config=config)
    influence = feature_neutralization_influence(model, sequence, smoothed, 0, phi, 0.5)
    # Compare the optimized local calculation against full HMM recomputation.
    for i in range(len(selected)):
        changed = sequence.clone()
        changed[0] += (turn - phi[i]) / len(selected)
        recomputed = smooth_binary_trajectory(emission_log_likelihood_ratio(model, changed), terminal_success=1.0, config=config)
        torch.testing.assert_close(influence[i], smoothed.credit[0] - recomputed.credit[0])
    weights = influence_weights(influence, advantage, TokenInfluenceConfig(enabled=True, strength=0.2))
    assert not torch.allclose(weights, torch.ones_like(weights))
    assert bool(((weights >= 0.8) & (weights <= 1.2)).all())
    torch.testing.assert_close(weights.mean(), torch.tensor(1., dtype=torch.float64))
    updated = torch.full((len(tokens),), advantage, dtype=torch.float64)
    updated[selected] *= weights
    torch.testing.assert_close(updated[[0, 1, 4]], torch.full((3,), advantage, dtype=torch.float64))
    torch.testing.assert_close(updated.sum(), torch.tensor(len(tokens) * advantage, dtype=torch.float64))
