# Install RL-uncertainty

Run the commands from the repository root. The tested profile is Linux x86-64 with CPython 3.12. The CUDA wheel requires glibc 2.28 or newer. Install `uv` through its distribution instructions or your package manager.

## RTX PRO 5000 Blackwell

On the server, identify the card, driver and compute capability.

```sh
nvidia-smi --query-gpu=index,name,driver_version,pci.device_id,compute_cap --format=csv
```

The target is **NVIDIA RTX PRO 5000 Blackwell**, compute capability **12.0**. NVIDIA's Linux **575.57.08** supported-device table lists PCI device **2BB3**. Use a current NVIDIA Linux driver that lists your exact device and supports CUDA 12.8. A PyTorch CUDA wheel supplies its CUDA userspace runtime. A separate CUDA toolkit is needed only for workflows that compile CUDA code. The former CUDA 12.1 wheel lacks native Blackwell support.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install -r requirements-cuda.txt -e '.[dev]'
python scripts/gpu_diagnostic.py --gpu 0
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RL_REQUIRE_CUDA=1 RL_TEST_GPU=0 python -m pytest -q
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python examples/smoke_training.py --gpu 0
```

The wheel was verified in the cloud with `python scripts/gpu_diagnostic.py --wheel-only`. The full diagnostic checks device identity, compute capability, native `sm_120` kernels, and an actual CUDA forward/backward operation. It exits with an error if a required check fails. GPU IDs are zero-based and relative to `CUDA_VISIBLE_DEVICES`. Set that variable before starting Python if the server uses device isolation.

The platform files checked in are [the application dependencies](../requirements.txt), [the CUDA wheel requirement](../requirements-cuda.txt), and [the test dependency](../requirements-dev.txt). The package installs the archive's Chemprop implementation. Install this project into a dedicated environment to avoid an import conflict with another Chemprop distribution. The PyG operations in the tested path use PyTorch implementations.

- [NVIDIA supported GPU list](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/575.57.08/README.md)
- [NVIDIA compute capability table](https://developer.nvidia.com/cuda-gpus)
- [CUDA 12.8 driver and toolkit notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)
- [Official PyTorch CUDA 12.8 wheel index](https://download.pytorch.org/whl/cu128/torch/)

## CPU

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install --index https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
uv pip install -e '.[dev]'
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python examples/smoke_training.py --gpu -1
```

To include the original-source comparison, point `RL_ORIGINAL_SOURCE` at the extracted ZIP directory containing `rjt_rl/` and `chemprop-uncertainty/`. The first commit on the migration branch is also a canonical baseline.

```sh
mkdir -p /tmp/rl-original
git archive df124d15fc9bb2d03a6aa91a425e86e8396a25cd | tar -x -C /tmp/rl-original
RL_ORIGINAL_SOURCE=/tmp/rl-original python -m pytest -q
```

## Run research training

`examples/smoke_training.py` creates three small, synthetic aleatoric predictors and runs the original PPO trainer with a mixed uncertainty reward. It checks optimizer state and resumes from step 16 to 32. By default it writes to `results/smoke/`.

For the archived experiments, supply the exact checkpoint files referenced by the YAML. The project includes the fragment vocabulary, expert shards, SA CSV and TADF model assets. The study's Chemprop member weights and pretrained policy file `FORMAT_best_model.pt` must be provided separately.

```sh
export DATASET_DIR="$PWD/data"
export MODEL_DIR="/path/to/your/GNN_finetune_model"
export OUTDIR="$PWD/results/sa"
python scripts/rl/train_ppo.py \
  yaml=examples/RL/config_SA_label1_1000_eqexp_ale_eqk_epi_0314.yaml \
  trainer.gpu=0 trainer.reward.score_until_dup_count=2 trainer.reward.use_final_reward=false
```

The reward inherits the trainer's GPU unless `trainer.reward.gpu` is set explicitly. Use `trainer.gpu=-1` for CPU. A trusted legacy Chemprop checkpoint containing pickled objects can be loaded with `trainer.reward.trusted_legacy_checkpoint=true`, or `--trusted_legacy_checkpoint` for the vendored Chemprop CLI. For an old whole-object PPO snapshot, set `trainer.trusted_legacy_snapshot=true` only after verifying its provenance. Expert pickle shards also require trusted provenance. Current checkpoint formats use tensor state dictionaries and basic metadata.

Use `trainer.resume=/path/to/last_snap.pt` to resume. Weights, Adam state, RNG, episode counter and built-in history restore onto the selected device. PPO starts a new rollout from a reset environment. Maintain the original vocabulary order and model configuration when restoring weights.
