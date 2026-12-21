# RICA

**Retrospectively Informed Credit Attribution for Agentic Reinforcement Learning**

RICA learns how much weight to give each turn and token from the outcomes of past trajectories.
It uses recent batches in **RetroBank** to estimate turn credit from teacher and student scores.
**CreditLens** measures how that credit changes when one token’s features are neutralized.
The resulting turn and token weights rescale the GRPO advantage without changing its sign.

## Choose a benchmark

Run all commands from the repository root. Select a benchmark for setup instructions or a method for its Qwen3-4B script.
Each run uses **8 GPUs** for **150 updates**.

| Setup | Training environment | RICA | GRPO |
| --- | --- | --- | --- |
| [ALFWorld](#alfworld) | `rica` | [Train RICA](examples/rica_trainer/run_alfworld_qwen3_4b.sh) | [Train GRPO](examples/grpo_trainer/run_alfworld_qwen3_4b.sh) |
| [WebShop](#webshop) | `verl-webshop` | [Train RICA](examples/rica_trainer/run_webshop_qwen3_4b.sh) | [Train GRPO](examples/grpo_trainer/run_webshop_qwen3_4b.sh) |
| [SearchQA](#searchqa) | `rica` + `retriever` | [Train RICA](examples/rica_trainer/run_search_qwen3_4b.sh) | [Train GRPO](examples/grpo_trainer/run_search_qwen3_4b.sh) |

## Installation

ALFWorld and SearchQA share a Python 3.12 environment. For WebShop, go straight to the
[Python 3.10 setup](#webshop).

```bash
conda create -n rica python=3.12 -y
conda activate rica
python -m pip install vllm==0.11.0
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir
python -m pip install -e .
```

### ALFWorld

Download the games and prepare the episode indices, then choose one of the two training commands below.

```bash
conda activate rica
python -m pip install gymnasium==0.29.1
python -m pip install stable-baselines3==2.6.0
python -m pip install alfworld
alfworld-download -f
python examples/data_preprocess/prepare.py --mode text \
    --local_dir ./data/verl-agent/alfworld_paper --train_data_size 16 --val_data_size 128
```

**RICA**

```bash
bash examples/rica_trainer/run_alfworld_qwen3_4b.sh
```

**GRPO baseline**

```bash
bash examples/grpo_trainer/run_alfworld_qwen3_4b.sh
```

### WebShop

Create a separate environment for WebShop. Its setup script downloads the product catalog
and builds the search indexes.

```bash
conda create -n verl-webshop python=3.10 -y
conda activate verl-webshop
(cd agent_system/environments/env_package/webshop/webshop && bash setup.sh -d all)

python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m pip install -e .
python -m pip install vllm==0.8.2
python examples/data_preprocess/prepare.py --mode text \
    --local_dir ./data/verl-agent/webshop_paper --train_data_size 16 --val_data_size 128
```

### SearchQA

**Terminal 1 · Training**

Install the search environment and prepare the question sets.

```bash
conda activate rica
python -m pip install -e ./agent_system/environments/env_package/search/third_party
python -m pip install gym==0.26.2
python examples/data_preprocess/preprocess_search_r1_dataset.py
```

**Terminal 2 · Retrieval**

Create the GPU retriever environment and download the Wikipedia corpus and FAISS index once.

```bash
conda create -n retriever python=3.10 -y
conda activate retriever
conda install numpy==1.26.4 -y
python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124
python -m pip install transformers datasets pyserini huggingface_hub
conda install faiss-gpu==1.8.0 -c pytorch -c nvidia -y
python -m pip install uvicorn fastapi

local_dir=./data/searchR1
python examples/search/searchr1_download.py --local_dir "$local_dir"
cat "$local_dir"/part_* > "$local_dir/e5_Flat.index"
gzip -dk "$local_dir/wiki-18.jsonl.gz"
```

Start the server in terminal 2. Once it is ready, run the SearchQA training script in terminal 1.

```bash
conda activate retriever
bash examples/search/retriever/retrieval_launch.sh > retrieval_server.log 2>&1
```

## Run options

- Append `preflight` to a training command to check local inputs before launching a GPU job.
- Set `MODEL_PATH` to use local weights. For Qwen3-8B, choose the matching `8b` script.
- Find each run’s configuration and logs under `outputs/`. Weights & Biases runs offline.

See the [training guide](docs/training.md) for additional baselines and configuration options.

## Acknowledgments

Our training code extends [SDAR](https://github.com/ZJU-REAL/SDAR) and uses
[verl-agent](https://github.com/langfengQ/verl-agent) and [veRL](https://github.com/volcengine/verl).
We thank the teams behind [ALFWorld](https://github.com/alfworld/alfworld), WebShop and
[Search-R1](https://github.com/PeterGriffinJin/Search-R1) for the environments and retrieval tools.

[License](LICENSE) · [Third-party notices](Notice.txt)
