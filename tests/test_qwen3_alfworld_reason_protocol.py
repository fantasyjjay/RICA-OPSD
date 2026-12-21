"""Regression checks for non-thinking Qwen3 task tags (no model/GPU load)."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from agent_system.environments.env_package.alfworld.projection import alfworld_projection
from agent_system.environments.prompts.alfworld import ALFWORLD_TEMPLATE_NO_HIS
from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from verl import DataProto
from verl.trainer.ppo.rlsd_ray_trainer import build_teacher_batch
from verl.trainer.ppo.rica_emission import aggregate_decision_features, decision_token_indices


@pytest.fixture(scope="module")
def tokenizer():
    path = Path(os.environ.get("QWEN3_TOKENIZER_PATH", Path(__file__).resolve().parents[1] / "models/Qwen3-8B"))
    if not path.is_dir():
        pytest.skip("Set QWEN3_TOKENIZER_PATH to a local Qwen3 tokenizer")
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


@pytest.mark.parametrize("tag", ["think", "reason"])
def test_collector_and_teacher_share_task_protocol(tokenizer, tag):
    config = OmegaConf.create({
        "data": {"apply_chat_template_kwargs": {"enable_thinking": False},
                 "max_prompt_length": 2048, "truncation": "error", "return_raw_chat": True},
        "env": {"thinking_tag": tag},
    })
    observation = ALFWORLD_TEMPLATE_NO_HIS.format(current_observation="You see a fridge.", admissible_actions="look")
    gen_batch = SimpleNamespace(non_tensor_batch={"raw_prompt": [[{"role": "user", "content": "unused"}]], "data_source": ["text"]})
    row = TrajectoryCollector(config, tokenizer).preprocess_single_sample(0, gen_batch, {"text": [observation]})
    prompt = tokenizer.decode(row["raw_prompt_ids"], skip_special_tokens=False)
    user_text, assistant_prefix = prompt.split("<|im_start|>assistant\n")
    assert f"<{tag}> </{tag}>" in user_text
    if tag == "reason":
        assert "<think>" not in user_text
    assert assistant_prefix == "<think>\n\n</think>\n\n"
    assert f"<{tag}> </{tag}>" in row["raw_prompt"][0]["content"]
    assert "<think> </think>" in observation  # shared input was not mutated

    response = f"<{tag}>Inspect the room.</{tag}><action>look</action>"
    response_ids = torch.tensor([tokenizer.encode(response, add_special_tokens=False)])
    prompt_ids = row["input_ids"].unsqueeze(0)
    batch = DataProto.from_dict(tensors={
        "input_ids": torch.cat([prompt_ids, response_ids], dim=1),
        "attention_mask": torch.cat([row["attention_mask"].unsqueeze(0), torch.ones_like(response_ids)], dim=1),
        "responses": response_ids,
    }, non_tensors={"data_source": np.array(["text"], dtype=object)})
    provider = SimpleNamespace(get_privileged_info_from_data_source=lambda *_: "Choose an admissible action.")
    teacher = build_teacher_batch(batch, provider, tokenizer, max_prompt_length=2048)
    teacher_text = tokenizer.decode(teacher.batch["input_ids"][0], skip_special_tokens=False)
    assert f"<{tag}> </{tag}>" in teacher_text
    torch.testing.assert_close(teacher.batch["responses"], response_ids)
    assert alfworld_projection([tokenizer.decode(response_ids[0], skip_special_tokens=True)], [["look"]]) == (["look"], [1])


@pytest.mark.parametrize("response,valid", [
    ("<reason>Inspect.</reason><action>look</action>", 1),
    ("<think>Inspect.</think><action>look</action>", 1),
    ("<reason>Inspect.</reason><action>look", 0),
    ("<reason>Inspect.</reason>", 0),
    ("</think>\n\n" * 256, 0),
])
def test_action_projection_rejects_missing_action_and_label_loops(response, valid):
    actions, flags = alfworld_projection([response], [["look"]])
    assert flags == [valid]
    if valid:
        assert actions == ["look"]


def test_rica_features_use_action_under_reason_protocol():
    tokens = ["<reason>", "Inspect", "</reason>", "<action>", "look", "</action>"]
    teacher = torch.tensor([-100., -100., -100., -100., -1., -100.])
    student = torch.tensor([100., 100., 100., 100., -2., 100.])
    assert decision_token_indices(tokens) == [4]
    torch.testing.assert_close(aggregate_decision_features(tokens, teacher, student), torch.tensor([1., -1., -2.], dtype=torch.float64))
    assert decision_token_indices(["<reason>", "Inspect", "</reason>", "look"]) == [3]
