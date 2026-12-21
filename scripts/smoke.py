"""Run RICA checks, optionally followed by one real ALFWorld Qwen3-4B update."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "examples/rica_trainer/run_alfworld_qwen3_4b.sh"
OVERRIDES = [
    "trainer.total_training_steps=1", "trainer.val_before_train=false",
    "trainer.test_freq=-1", "trainer.save_freq=-1",
    "trainer.rica_save_best_only=false", "trainer.logger=[console]",
]


def run(*args, env=None):
    result = subprocess.run(args, env=env, cwd=ROOT)
    if result.returncode:
        raise SystemExit(f"[FAIL] {args[0]} exited with code {result.returncode}")


def check_inputs():
    if not os.environ.get("ALFWORLD_DATA"):
        raise SystemExit("[FAIL] Set ALFWORLD_DATA to the ALFWorld game directory")
    games = Path(os.environ["ALFWORLD_DATA"]).expanduser().resolve()
    for name in ("logic/alfred.pddl", "logic/alfred.twl2",
                 "json_2.1.1/train", "json_2.1.1/valid_seen"):
        path = games / name
        if not (path.is_file() if name.startswith("logic/") else path.is_dir()):
            raise SystemExit(f"[FAIL] Missing ALFWorld input: {path}")
    os.environ["ALFWORLD_DATA"] = str(games)
    run(sys.executable, "-s", "-c", """
import torch
n = torch.cuda.device_count()
print(f'Visible CUDA devices: {n}')
if n < 8:
    raise SystemExit('The ALFWorld 4B profile requires eight visible GPUs')
""")


def verify_update(folder):
    logs = list(folder.glob("*/logs/train.log"))
    if len(logs) != 1:
        raise SystemExit("[FAIL] Expected one training log")
    reports = logs[0].parents[1] / "reports"
    if json.loads((reports / "exit_status.json").read_text())["train_exit_code"] != 0:
        raise SystemExit("[FAIL] Training failed")
    with logs[0].open() as log:
        rows = [line for line in log if "training/global_step:" in line]
    if len(rows) != 1:
        raise SystemExit(f"[FAIL] Expected one training metrics row, found {len(rows)}")
    values = {}
    for key in ("training/global_step", "actor/pg_loss", "actor/grad_norm",
                "rica/multiplier_min", "rica/gate_enabled", "rica_token/enabled",
                "rica_token/weight_min", "rica_token/changed_tokens"):
        match = re.search(re.escape(key) + r":\s*([^\s]+)", rows[0])
        if not match or not math.isfinite(float(match[1])):
            raise SystemExit(f"[FAIL] Missing or non-finite metric: {key}")
        values[key] = float(match[1])
    if values["training/global_step"] != 1 or values["rica_token/enabled"] != 1:
        raise SystemExit("[FAIL] Expected one RICA update with CreditLens enabled")
    if min(values["rica/multiplier_min"], values["rica_token/weight_min"]) <= 0:
        raise SystemExit("[FAIL] Non-positive RICA weights")
    print(json.dumps(values, indent=2))
    print("Cold start: a closed gate and zero changed tokens are expected on step one.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="cpu", choices=["check", "cpu", "gpu"],
                        help="check: launcher tests only; cpu: add RICA tests; gpu: also train one step")
    mode = parser.parse_args().mode
    os.environ.update(PYTHON_BIN=sys.executable, PYTHONDONTWRITEBYTECODE="1",
                      PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    # Keep server overrides out of the public profile regression tests.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    for name in ("MODEL_PATH", "DATA_ROOT", "TRAIN_DATA", "VAL_DATA",
                 "EXPERIMENT_SEED", "SEARCH_URLS", "OUTPUT_ROOT"):
        env.pop(name, None)
    tests = ["tests/test_public_training_launcher.py", "tests/test_vllm_transformers_loader.py"]
    if mode != "check":
        tests.extend(str(p) for p in sorted((ROOT / "tests/trainer/ppo").glob("test_rica_*.py")))
    print("Checking launchers and running CPU tests...", flush=True)
    run(sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs", *tests, env=env)
    options = [item for value in OVERRIDES for item in ("--set", value)]
    run("bash", PROFILE, "preflight" if mode == "gpu" else "check", *options)
    if mode == "gpu":
        check_inputs()
        root = Path(os.environ.get("OUTPUT_ROOT", ROOT / "outputs")).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="smoke-", dir=root))
        print(f"Running one update. Logs: {folder}/*/logs/train.log", flush=True)
        run("bash", PROFILE, "run", "--output-root", folder, *options)
        verify_update(folder)
    print(f"[PASS] RICA smoke test ({mode})")


if __name__ == "__main__":
    main()
