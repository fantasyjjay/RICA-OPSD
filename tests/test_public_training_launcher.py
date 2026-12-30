"""CPU checks for public entry points; no models, Ray or GPUs are imported."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("public_training", REPO / "scripts/train.py")
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


class PublicTrainingTests(unittest.TestCase):
    def test_shuffle_outcomes_keeps_creditlens_and_turn_order(self):
        for task in ("alfworld", "webshop"):
            args = ("rica", task, "4b", 0, Path("./run"), Path("./data"))
            self.assertFalse(launcher.build_config(*args).algorithm.rica.shuffle_outcomes)
            cfg = launcher.build_config(*args, overrides=["algorithm.rica.shuffle_outcomes=true"])
            self.assertTrue(cfg.algorithm.rica.shuffle_outcomes)
            self.assertFalse(cfg.algorithm.rica.shuffle_credit)
            self.assertTrue(cfg.algorithm.rica.token_influence.enabled)

    def test_agentopsd_profiles_and_native_trainer_route(self):
        for task in ("alfworld", "search", "webshop"):
            for size in ("4b", "8b"):
                with self.subTest(task=task, size=size):
                    cfg = launcher.build_config("agentopsd", task, size, 0, Path("./run"), Path("./data"))
                    baseline = launcher.build_config("sdar", task, size, 0, Path("./run"), Path("./data"))
                    for key in ("data", "env", "actor_rollout_ref.rollout"):
                        self.assertEqual(OmegaConf.select(cfg, key), OmegaConf.select(baseline, key))
                    opsd = cfg.algorithm.opsd
                    self.assertEqual(opsd.granularity, "turn")
                    self.assertEqual(opsd.v0_mode, "legacy_reward_mean")
                    self.assertEqual(opsd.evidence_mode, "raw")
                    self.assertEqual(opsd.belief_decay_gamma, .95)
                    self.assertEqual(opsd.mult_lambda, .5)
                    self.assertEqual(opsd.mult_band, .2)
                    self.assertTrue(opsd.belief_mult)
                    self.assertTrue(opsd.signed)
                    self.assertFalse(opsd.calibration_enabled)
                    self.assertFalse(opsd.hcac_enabled)
                    self.assertFalse(cfg.algorithm.rica.enabled)
                    self.assertEqual(cfg.algorithm.sdar.sdar_coef, 0)
                    self.assertFalse(cfg.actor_rollout_ref.actor.use_sdar_loss)
                    self.assertEqual(cfg.actor_rollout_ref.actor.clip_ratio_high, .24)
                    self.assertEqual(cfg.trainer.test_freq, 150 if task == "search" else 5)
                    self.assertEqual(cfg.trainer.val_before_train, task != "search")
                    self.assertEqual(cfg.trainer.save_freq, -1)
                    self.assertEqual(cfg.trainer.total_training_steps, 150)
                    if task == "webshop":
                        self.assertFalse(cfg.actor_rollout_ref.ref.fsdp_config.param_offload)
        self.assertEqual(launcher.trainer_module("agentopsd"), "verl.trainer.main_agentopsd")
        self.assertEqual(launcher.trainer_module("rica"), "verl.trainer.main_rica")

    def test_method_profiles_preserve_task_protocol_and_method_boundaries(self):
        for task in ("alfworld", "search", "webshop"):
            for size in ("4b", "8b"):
                with self.subTest(task=task, size=size):
                    configs = {m: launcher.build_config(m, task, size, 2, Path("./run with spaces"), Path("./data with spaces")) for m in ("rica", "sdar")}
                    a, b = configs["rica"], configs["sdar"]
                    for key in ("data", "env", "actor_rollout_ref.rollout"):
                        self.assertEqual(OmegaConf.select(a, key), OmegaConf.select(b, key))
                    self.assertEqual(a.env.seed, 2)
                    self.assertEqual(a.data.seed, 2)
                    self.assertNotIn("seed", a.actor_rollout_ref.rollout)
                    self.assertEqual(a.actor_rollout_ref.model.path, f"Qwen/Qwen3-{size.upper()}")
                    self.assertEqual(a.algorithm.sdar.sdar_coef, 0)
                    self.assertEqual(b.algorithm.sdar.sdar_coef, .01)
                    rica = a.algorithm.rica
                    self.assertTrue(rica.enabled)
                    self.assertEqual(rica.smoothing_mode, "forward_backward")
                    self.assertEqual(rica.history_steps, 8)
                    self.assertTrue(rica.token_influence.enabled)
                    self.assertEqual(rica.token_influence.strength, .2)
                    self.assertEqual(rica.token_influence.minimum_scale, .001)
                    self.assertFalse(b.algorithm.rica.enabled)
                    self.assertTrue(a.trainer.rica_save_best_only)
                    self.assertEqual(b.trainer.save_freq, -1)
                    for cfg in configs.values():
                        self.assertEqual(cfg.trainer.total_training_steps, 150)
                        self.assertEqual(cfg.trainer.test_freq, 150)
                        self.assertFalse(cfg.trainer.val_before_train)
                        self.assertEqual(cfg.trainer.n_gpus_per_node, 8)
                        self.assertEqual(cfg.ray_init.address, "local")

    def test_exactly_six_shell_entries_each_and_check_from_another_directory(self):
        with tempfile.TemporaryDirectory(prefix="public launch check ") as tmp:
            for method, folder in ((m, f"{m}_trainer") for m in ("rica", "sdar", "agentopsd", "grpo", "opsd", "grpo_opsd", "skillsd", "rlsd")):
                files = sorted((REPO / "examples" / folder).iterdir())
                expected = {f"run_{task}_qwen3_{size}.sh" for task in ("alfworld", "search", "webshop") for size in ("4b", "8b")}
                self.assertEqual({p.name for p in files}, expected)
                for script in files:
                    subprocess.run(["bash", "-n", str(script)], check=True)
                    config = Path(tmp) / f"{method}-{script.stem}.yaml"
                    env = dict(os.environ, PYTHON_BIN=sys.executable, CUDA_VISIBLE_DEVICES="", WANDB_API_KEY="")
                    subprocess.run(["bash", str(script), "check", "--config-output", str(config)], env=env, cwd=tmp, check=True, capture_output=True, text=True)
                    self.assertEqual(OmegaConf.load(config).trainer.total_training_steps, 150)
            self.assertFalse((Path(tmp) / "outputs").exists())

    def test_baseline_objectives_and_routes(self):
        routes = {"grpo": "main_ppo", "opsd": "main_sdar", "grpo_opsd": "main_sdar",
                  "skillsd": "main_skillsd", "rlsd": "main_rlsd"}
        for method, module in routes.items():
            self.assertEqual(launcher.trainer_module(method), f"verl.trainer.{module}")
            for task in ("alfworld", "search", "webshop"):
                for size in ("4b", "8b"):
                    cfg = launcher.build_config(method, task, size, 0, Path("./run"), Path("./data"))
                    actor = cfg.actor_rollout_ref.actor
                    self.assertFalse(cfg.algorithm.rica.enabled)
                    self.assertEqual(actor.pg_loss_coef, 0 if method == "opsd" else 1)
                    self.assertEqual(actor.use_sdar_loss, method in ("opsd", "grpo_opsd"))
                    self.assertEqual(actor.use_sdl_loss, method == "skillsd")
                    self.assertEqual(cfg.actor_rollout_ref.model.path, f"Qwen/Qwen3-{size.upper()}")
                    if method == "skillsd":
                        self.assertEqual(cfg.algorithm.skillsd.sdl_lambda, .001)
                        self.assertEqual(cfg.algorithm.skillsd.warmdown_steps, -1)
                    if method == "rlsd":
                        self.assertEqual(cfg.algorithm.rlsd.rlsd_lambda, .5)
                        self.assertEqual(cfg.algorithm.rlsd.warmdown_steps, 100)
                        self.assertEqual(cfg.algorithm.rlsd.clip_eps, .2)

    def test_overrides_preflight_and_offline_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, val = root / "train.parquet", root / "val.parquet"
            train.touch(); val.touch()
            cfg = launcher.build_config("rica", "search", "8b", 0, root / "run", root,
                                        train_data=str(train), val_data=str(val),
                                        search_urls=["http://localhost:9000/retrieve"],
                                        overrides=["trainer.test_freq=5"])
            launcher.preflight(cfg)
            self.assertEqual(cfg.env.search.search_url, ["http://localhost:9000/retrieve"])
            self.assertEqual(cfg.trainer.test_freq, 5)
            train.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "train_files"):
                launcher.preflight(cfg)
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "WANDB_RUN_ID": "old", "WANDB_MODE": "online"}):
                env = launcher.training_environment(root)
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
                self.assertEqual(env["WANDB_MODE"], "offline")
                self.assertNotIn("WANDB_RUN_ID", env)
                self.assertTrue(env["PYTHONPATH"].startswith(str(REPO)))
            with patch.dict(os.environ, {"OC_OPSD": "1", "HCAC_OPSD": "1"}):
                env = launcher.training_environment(root, "agentopsd")
                self.assertNotIn("OC_OPSD", env)
                self.assertNotIn("HCAC_OPSD", env)

    def test_training_command_config_logging_and_nonzero_exit_propagation(self):
        # Exercise child command assembly without starting training.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            cfg = launcher.build_config("rica", "alfworld", "4b", 0, run, root)
            class FailedProcess:
                stdout = iter(["example log line\n"])
                def wait(self): return 7
            with patch.object(launcher.subprocess, "Popen", return_value=FailedProcess()) as start:
                code = launcher.run_training(cfg, run)
            self.assertEqual(code, 7)
            self.assertEqual(json.loads((run / "reports/exit_status.json").read_text())["train_exit_code"], 7)
            self.assertEqual((run / "logs/train.log").read_text(), "example log line\n")
            cmd = start.call_args.args[0]
            self.assertEqual(cmd[:3], [sys.executable, "-m", "verl.trainer.main_rica"])
            saved = OmegaConf.load(run / "config/resolved.yaml")
            self.assertEqual(saved.ray_init.address, "local")
            self.assertTrue(Path(saved.ray_init._temp_dir).is_dir())
            agent_run = root / "agent-run"
            agent_cfg = launcher.build_config("agentopsd", "search", "4b", 0, agent_run, root)
            with patch.object(launcher.subprocess, "Popen", return_value=FailedProcess()) as start:
                self.assertEqual(launcher.run_training(agent_cfg, agent_run, "agentopsd"), 7)
            self.assertEqual(start.call_args.args[0][2], "verl.trainer.main_agentopsd")


if __name__ == "__main__":
    unittest.main()
