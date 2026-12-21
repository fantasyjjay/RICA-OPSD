"""CPU numerical contract of the imported native AgentOPSD baseline."""
import torch

from verl.trainer.ppo.agentopsd.utils import compute_group_mean_v0, compute_opsd_turn_advantage


def test_native_signed_turn_recursion_keeps_direction_and_padding():
    mask = torch.tensor([[1., 1., 0.]] * 4)
    student = torch.tensor([[-1., -2., 0.]] * 4)
    teacher = student + torch.tensor([[.5, .1, 0.], [-.2, .1, 0.], [-.3, -.1, 0.], [.1, .1, 0.]])
    advantage = torch.tensor([1., 1., -1., -1.])
    result = compute_opsd_turn_advantage(
        torch.zeros_like(student), student, teacher, mask,
        traj_uid=["a", "a", "b", "b"], turn_step=[0, 1, 0, 1],
        episode_rewards=[10., 10., 0., 0.], uid=["g"] * 4,
        seq_advantage_per_row=advantage,
        belief_decay_gamma=.95, belief_mult=True,
        mult_lambda=.5, mult_band=.2, belief_gate=True, mult_signed=True, signed=True,
    )
    assert bool(torch.isfinite(result).all())
    assert bool((result[:, 2] == 0).all())
    torch.testing.assert_close(result[:, 0], result[:, 1])
    assert bool((result[:, 0] * advantage > 0).all())
    multiplier = result[:, 0] / advantage
    assert bool(((multiplier >= .9 - 1e-6) & (multiplier <= 1.1 + 1e-6)).all())
    assert not torch.allclose(multiplier, torch.ones_like(multiplier))


def test_legacy_prior_behavior_is_explicit_and_not_silently_changed():
    rewards = torch.tensor([[10.], [10.], [0.], [0.]])
    kwargs = dict(response_mask=torch.ones_like(rewards), index=["g"] * 4,
                  traj_index=["a", "a", "b", "b"], trajectory_success=[1., 1., 0., 0.])
    legacy = compute_group_mean_v0(rewards, v0_mode="legacy_reward_mean", **kwargs)
    beta = compute_group_mean_v0(rewards, v0_mode="beta_loo", **kwargs)
    assert bool((legacy > .99).all())
    assert bool((beta < .99).all())
