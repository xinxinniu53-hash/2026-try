"""Run a tiny PPO job with synthetic Chemprop checkpoints."""
import argparse
from argparse import Namespace
from pathlib import Path
import subprocess
import sys

import torch
from omegaconf import OmegaConf

from chemprop.data import StandardScaler
from chemprop.models import build_model
from chemprop.utils import save_checkpoint


def predictor_args(epistemic=None):
    return Namespace(
        dataset_type="regression", num_tasks=1, aleatoric=True, epistemic=epistemic,
        cuda=False, hidden_size=16, depth=3, dropout=0.1, activation="ReLU",
        ffn_num_layers=2, ffn_hidden_size=16, bias=False, undirected=False,
        atom_messages=False, features_only=False, use_input_features=False,
        train_data_size=16, regularization_scale=1e-4, no_cache=False,
        features_scaling=False, task_names=["synthetic"],
    )


def make_config(outdir, gpu):
    outdir.mkdir(parents=True, exist_ok=True)
    vocab = outdir / "vocab.csv"
    vocab.write_text(
        ',vocab,count,valence\n'
        '0,CC,1,"[(1, 3), (1, 3)]"\n'
        '1,CO,1,"[(1, 3), (1, 1)]"\n'
        '2,C,1,"[(4,)]"\n',
        encoding="utf-8",
    )
    reward = {
        "class": "MPNNReward_ale_epi", "ALE": 1.0, "EPI": 1.0,
        "lambda_ale": 0.25, "k_epi": 1.1, "invalid_step_reward": -0.1,
        "reuse_step_score": True,
    }
    torch.manual_seed(73)
    for member in range(1, 4):
        args = predictor_args()
        model = build_model(args)
        checkpoint = outdir / f"synthetic-{member}.pt"
        save_checkpoint(checkpoint, model, StandardScaler().fit([[1.0], [4.0]]), args=args)
        reward[f"prop_model{member}"] = str(checkpoint)

    return OmegaConf.create({
        "trainer": {
            "gpu": gpu, "vocab": str(vocab), "outdir": str(outdir),
            "steps": 16, "snap_freq": 16, "seed": 7,
            "model": {"hidden_size": 16},
            "agent": {"update_interval": 8, "batch_size": 4, "epochs": 1},
            "reward": reward,
        },
        "logger": {"level": "warning"},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("results/smoke"))
    parser.add_argument("--gpu", type=int, default=-1, help="Visible CUDA index or -1 for CPU")
    args = parser.parse_args()
    outdir = args.outdir.resolve()
    config = make_config(outdir, args.gpu)
    config_file = outdir / "smoke.yaml"
    OmegaConf.save(config, config_file)

    entry = Path(__file__).resolve().parents[1] / "scripts/rl/train_ppo.py"
    command = [sys.executable, str(entry), f"yaml={config_file}"]
    subprocess.run(command, check=True)
    snapshot = outdir / "last_snap.pt"
    initial = torch.load(snapshot, map_location="cpu", weights_only=True)
    if initial["current_step"] != 16 or not initial["optimizer"]["state"]:
        raise RuntimeError("PPO smoke run did not reach its first checkpoint with optimizer state")
    subprocess.run(
        [*command, "trainer.steps=32", f"trainer.resume={snapshot}"], check=True
    )
    result = torch.load(snapshot, map_location="cpu", weights_only=True)
    first_step = max(state["step"].item() for state in initial["optimizer"]["state"].values())
    final_step = max(state["step"].item() for state in result["optimizer"]["state"].values())
    if result["current_step"] != 32 or final_step <= first_step:
        raise RuntimeError("PPO smoke run did not advance the optimizer after resume")
    print(f"PPO trained and resumed through step {result['current_step']} on gpu={args.gpu}")


if __name__ == "__main__":
    main()
