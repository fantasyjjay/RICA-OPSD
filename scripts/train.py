"""Portable Qwen3 launchers for RICA and the paper baselines."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
PROFILES = REPO / "configs" / "training"


def build_config(method, dataset, size, seed, run, data_root, model_path=None,
                 train_data=None, val_data=None, search_urls=None, overrides=()):
    if method not in ('rica', 'sdar', 'agentopsd', 'grpo', 'opsd', 'grpo_opsd', 'skillsd', 'rlsd') or dataset not in ("alfworld", "search", "webshop") or size not in ("4b", "8b"):
        raise ValueError("Unsupported method/dataset/model profile")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    cfg = OmegaConf.merge(
        OmegaConf.load(PROFILES / "common.yaml"),
        OmegaConf.load(PROFILES / f"{method}_{dataset}_qwen3_{size}.yaml"),
        {"runtime": {"data_root": str(data_root), "run_dir": str(run), "run_name": run.name}},
    )
    for key in ("data.seed", "env.seed"):
        OmegaConf.update(cfg, key, seed)
    for key, value in (
        ("actor_rollout_ref.model.path", model_path),
        ("data.train_files", train_data), ("data.val_files", val_data),
        ("env.search.search_url", search_urls if dataset == "search" else None),
    ):
        if value is not None:
            OmegaConf.update(cfg, key, value)
    # Optional explicit Hydra-style overrides; the shipped profiles remain fixed.
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    OmegaConf.resolve(cfg)
    del cfg.runtime
    return cfg


def preflight(cfg):
    """Check local inputs without importing models, Ray, or GPU libraries."""
    for key in ("train_files", "val_files"):
        values = cfg.data[key]
        paths = [values] if isinstance(values, str) else values
        for value in paths:
            if not Path(value).is_file():
                raise FileNotFoundError(f"Missing {key}: {value}; set TRAIN_DATA / VAL_DATA")
    model = str(cfg.actor_rollout_ref.model.path)
    if (model.startswith(("/", ".", "~")) or Path(model).exists()) and not (Path(model).expanduser() / "config.json").is_file():
        raise FileNotFoundError(f"Missing model config.json: {model}")
    skill_cfg = next((cfg.algorithm[key] for key in ("opsd", "skillsd", "rlsd", "sdar")
                      if key in cfg.algorithm and "skills_dir" in cfg.algorithm[key]), None)
    if skill_cfg is not None and not (REPO / skill_cfg.skills_dir).is_dir():
        raise FileNotFoundError(f"Missing teacher skills: {skill_cfg.skills_dir}")
    if cfg.env.env_name == "search" and not cfg.env.search.search_url:
        raise ValueError("SearchQA requires SEARCH_URLS or --search-url")


def training_environment(run, method="rica"):
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
        WANDB_MODE="offline", WANDB_DIR=str(run / "logs"),
        PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1", TOKENIZERS_PARALLELISM="false",
        CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1", MALLOC_ARENA_MAX="2", NCCL_CUMEM_ENABLE="0",
        VLLM_CUMEM_PAGEABLE_BACKUP="1", VLLM_ALLREDUCE_USE_SYMM_MEM="0",
        TORCH_NCCL_ASYNC_ERROR_HANDLING="1",
    )
    for key in ("WANDB_RUN_ID", "WANDB_RESUME", "WANDB_DISABLED", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        env.pop(key, None)
    # Preserve scheduler CUDA_VISIBLE_DEVICES, including an explicitly empty value.
    env["no_proxy"] = "localhost,127.0.0.1,0.0.0.0" + ("," + env["no_proxy"] if env.get("no_proxy") else "")
    env["NO_PROXY"] = env["no_proxy"]
    if method == "agentopsd":
        env["AGENTOPSD_METHOD_NAME"] = "AgentOPSD"
        for key in ("OC_OPSD", "HCAC_OPSD", "SAVE_CGTD_DEBUG", "SAVE_CGTD_DEBUG_DIR"):
            env.pop(key, None)
    return env


def trainer_module(method):
    modules = {
        "rica": "verl.trainer.main_rica",
        "sdar": "verl.trainer.main_sdar",
        "agentopsd": "verl.trainer.main_agentopsd",
        "grpo": "verl.trainer.main_ppo",
        "opsd": "verl.trainer.main_sdar",
        "grpo_opsd": "verl.trainer.main_sdar",
        "skillsd": "verl.trainer.main_skillsd",
        "rlsd": "verl.trainer.main_rlsd",
    }
    if method not in modules:
        raise ValueError(f"Unsupported training method: {method}")
    return modules[method]


def run_training(cfg, run, method="rica"):
    run.mkdir(parents=True, exist_ok=False)
    for folder in ("config", "logs", "reports"):
        (run / folder).mkdir()
    # Each invocation creates its own Ray cluster; it never stops an existing one.
    cfg.ray_init.address = "local"
    cfg.ray_init._temp_dir = tempfile.mkdtemp(prefix="rica-ray-")
    OmegaConf.save(cfg, run / "config" / "resolved.yaml")
    command = [sys.executable, "-m", trainer_module(method), "--config-path",
               str(run / "config"), "--config-name", "resolved"]
    (run / "config" / "command.txt").write_text(shlex.join(command) + "\n")
    code = 1
    try:
        with (run / "logs" / "train.log").open("w") as log:
            process = subprocess.Popen(command, cwd=REPO, env=training_environment(run, method),
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1)
            try:
                for line in process.stdout:
                    sys.stdout.write(line)
                    log.write(line)
                    log.flush()
                code = process.wait()
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
    finally:
        (run / "reports" / "exit_status.json").write_text(json.dumps({"train_exit_code": code}, indent=2))
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="run", choices=("run", "check", "preflight"))
    parser.add_argument("--method", required=True, choices=('rica', 'sdar', 'agentopsd', 'grpo', 'opsd', 'grpo_opsd', 'skillsd', 'rlsd'))
    parser.add_argument("--dataset", required=True, choices=("alfworld", "search", "webshop"))
    parser.add_argument("--model-size", required=True, choices=("4b", "8b"))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("EXPERIMENT_SEED", "0")))
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("DATA_ROOT", str(REPO / "data"))))
    parser.add_argument("--model-path", default=os.environ.get("MODEL_PATH"))
    parser.add_argument("--train-data", default=os.environ.get("TRAIN_DATA"))
    parser.add_argument("--val-data", default=os.environ.get("VAL_DATA"))
    parser.add_argument("--search-url", action="append")
    parser.add_argument("--output-root", type=Path, default=Path(os.environ.get("OUTPUT_ROOT", str(REPO / "outputs"))))
    parser.add_argument("--config-output", type=Path)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    run = args.output_root.expanduser().resolve() / f"{args.method}-{args.dataset}-qwen3-{args.model_size}-seed{args.seed}-{stamp}"
    urls = args.search_url
    if urls is None and os.environ.get("SEARCH_URLS"):
        urls = [url.strip() for url in os.environ["SEARCH_URLS"].split(",") if url.strip()]
    for name in ("train_data", "val_data"):
        if getattr(args, name):
            setattr(args, name, str(Path(getattr(args, name)).expanduser().resolve()))
    if args.model_path and (args.model_path.startswith(("/", ".", "~")) or Path(args.model_path).exists()):
        args.model_path = str(Path(args.model_path).expanduser().resolve())
    cfg = build_config(args.method, args.dataset, args.model_size, args.seed, run,
                       args.data_root.expanduser().resolve(), args.model_path,
                       args.train_data, args.val_data, urls, args.overrides)
    if args.config_output:
        args.config_output.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, args.config_output)
    print(f"{args.method.upper()} / {args.dataset} / Qwen3-{args.model_size.upper()} / seed {args.seed}")
    print(f"steps={cfg.trainer.total_training_steps}; GPUs={cfg.trainer.n_gpus_per_node}; "
          f"validation frequency={cfg.trainer.test_freq}; W&B=offline")
    if args.mode == "check":
        print("Configuration check passed; no resources or services started")
        return 0
    # Resolve user-supplied relative paths from the caller's working directory.
    preflight(cfg)
    if args.mode == "preflight":
        print("Local input checks passed; model loading, service health and GPUs still require runtime verification")
        return 0
    return run_training(cfg, run, args.method)


if __name__ == "__main__":
    raise SystemExit(main())
