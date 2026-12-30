# Training

Run commands from the repository root. The profiles use eight GPUs, eight
rollouts per input and 150 updates. Use a separate environment for WebShop
when its Java and Python dependencies require it.

## ALFWorld

Follow the [quick start](../README.md#installation). To use an existing game
installation, set `ALFWORLD_DATA` to the directory containing `logic` and
`json_2.1.1`. The [environment file](../environment.yml) lists the packages
used for ALFWorld training.

## WebShop

Use a separate Python 3.10 environment following SDAR's WebShop setup.

```bash
conda create -n verl-webshop python==3.10 -y
conda activate verl-webshop
(cd agent_system/environments/env_package/webshop/webshop && bash setup.sh -d all)
pip3 install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip3 install flash-attn==2.7.4.post1 --no-build-isolation
pip3 install -e .
pip3 install vllm==0.8.2
python examples/data_preprocess/prepare.py --mode text \
    --local_dir ./data/verl-agent/webshop_paper --train_data_size 16 --val_data_size 128
```

The WebShop profiles use the small catalog. For both ALFWorld and WebShop,
the Parquet files supply episode indices. The environments load the tasks.

## SearchQA

Run the Python installation commands in the [README](../README.md#installation)
before installing the search environment and preparing the dataset.

```bash
conda activate rica
pip install -e ./agent_system/environments/env_package/search/third_party
pip install gym==0.26.2
python examples/data_preprocess/preprocess_search_r1_dataset.py --local_dir ./data/searchR1_processed_direct
```

In a separate terminal at the repository root, create SDAR's retriever
environment and start the local FAISS service. The index and corpus are large.

```bash
conda create -n retriever python=3.10 -y
conda activate retriever
conda install numpy==1.26.4 -y
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install transformers datasets pyserini huggingface_hub
conda install faiss-gpu==1.8.0 -c pytorch -c nvidia -y
pip install uvicorn fastapi
export SEARCH_DATA=./data/searchR1
export E5_MODEL=./models/e5-base-v2
bash examples/search/download_resources.sh
bash examples/search/retriever/retrieval_launch.sh
```

Set `SEARCH_URLS` in the training shell to a comma-separated list of
retriever endpoints if using a different service. The default is
`http://127.0.0.1:8000/retrieve`.

## Running a profile

Choose `alfworld`, `search` or `webshop`, and `4b` or `8b`. The model
defaults to the corresponding Qwen3 model ID. Set `MODEL_PATH` to use local
weights. Set `TRAIN_DATA` and `VAL_DATA` to override the parquet paths.

```bash
export EXPERIMENT_SEED=0
bash examples/rica_trainer/run_alfworld_qwen3_4b.sh preflight
bash examples/rica_trainer/run_alfworld_qwen3_4b.sh run
```

`check` composes the configuration. `preflight` checks local input files,
the model configuration when using a local directory, and the skill directory.
`run` starts training. Each invocation writes its own directory under
`OUTPUT_ROOT` (default `outputs`). Logs and resolved configs are local
artifacts and can contain machine-specific paths.

RICA uses eight history batches, token strength 0.20 and scale floor 0.001.
The teacher scores student tokens with zero auxiliary SDAR loss. RICA
validates at the final update by default. Add
`--set trainer.val_before_train=true --set trainer.test_freq=5` for a curve.

## Reading RICA results

Each invocation trains one seed. Use `--seed N` to set the data and environment
seeds. Record the seed and keep the generated `config/resolved.yaml` with each run.
For a three-seed comparison, compute the arithmetic mean and sample standard
deviation (denominator 2) of three separate final evaluations.

Use the full-precision `Final validation metrics` dictionary in `logs/train.log`
at step 150. The per-step console summary rounds to three decimal places.
Multiply each rate by 100 for the paper tables.

| Benchmark | Metric |
| --- | --- |
| ALFWorld | `val/success_rate` |
| WebShop | `val/webshop_task_score (not success_rate)` for Score and `val/success_rate` for Acc |
| SearchQA | Mean of the seven `val/<subset>_success_rate` values, weighted equally |

The seven subsets are `nq`, `triviaqa`, `popqa`, `hotpotqa`, `2wikimultihopqa`,
`musique` and `bamboogle`. The overall SearchQA success rate weights individual examples.

Within each subset, sum the number of successes and divide by the total number
of evaluated trajectories. For example, the two Bamboogle portions of 124 and 1
questions carry weights 124/125 and 1/125. To recompute older results, use the
per-trajectory outcomes or each subset's per-batch success counts and totals.
If only the old aggregated rates remain, evaluate the saved checkpoints again.

The final checkpoint includes `rica_state.pt`. The 4B and 8B profiles check for
110 and 220 GiB of free space respectively before saving. Per-step CreditLens
diagnostics are in `reports/rica_token_influence.jsonl`. The first batch supplies
the initial history, so its token weights are all one.

## Baselines

Use the matching scripts in `grpo_trainer`, `opsd_trainer`, `grpo_opsd_trainer`,
`sdar_trainer`, `skillsd_trainer`, `rlsd_trainer` and `agentopsd_trainer` under
`examples/`.

### GRPO+OPSD

The shared SDAR configuration defaults to a gate slope of 5. To reproduce
GRPO+OPSD, pass a slope of 0 so the sigmoid gate stays at 0.5. Apply this
override for every dataset and model size.

```bash
bash examples/grpo_opsd_trainer/run_webshop_qwen3_4b.sh run \
    --set algorithm.sdar.gate_beta=0.0
```

### WebShop GRPO

For the longer WebShop GRPO prompt budget, use the following 4B settings.
For 8B, switch the script to `8b` and set the actor microbatch size to 2.

```bash
bash examples/grpo_trainer/run_webshop_qwen3_4b.sh run \
    --set data.max_prompt_length=8192 --set data.max_response_length=1024 \
    --set data.truncation=middle --set actor_rollout_ref.rollout.prompt_length=8192 \
    --set actor_rollout_ref.rollout.response_length=1024 \
    --set actor_rollout_ref.rollout.max_model_len=9216 \
    --set actor_rollout_ref.rollout.max_num_batched_tokens=9216 \
    --set actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    --set actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    --set actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4
```
