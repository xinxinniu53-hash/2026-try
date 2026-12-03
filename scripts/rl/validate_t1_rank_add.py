"""Print T1 predictions, KNN risk, and the final reward for supplied SMILES."""
import argparse
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import pandas as pd
from rdkit import Chem

from rjt_rl.rl.envs.states import State
from rjt_rl.rl.rewards.MPNN_reward import MPNNReward0, MPNNReward0Config
from rjt_rl.rl.rewards.rank_add import LATENT_DIM, locate_file


def check_anchors(reward, path, count):
    smiles = pd.read_csv(path, usecols=["SMILES"], encoding="utf-8-sig")["SMILES"]
    source = locate_file(reward.config.rank_add_latent_csv, reference=True)
    reference = pd.read_csv(source, usecols=[f"fp_{i}" for i in range(LATENT_DIM)])
    if len(smiles) != len(reference) or not 1 <= count <= len(reference):
        raise ValueError("Anchor CSV must use the original latent row order and have the same row count")
    indices = np.linspace(0, len(reference) - 1, num=count, dtype=int)
    expected = reference[[f"fp_{i}" for i in range(LATENT_DIM)]].iloc[indices].to_numpy()
    actual = np.asarray([
        reward._t1_predictor(smiles.iloc[i])["fingerprint"] for i in indices
    ])
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=5e-6)
    print(json.dumps({"latent_anchors_checked": count, "max_abs_error": float(np.max(abs(actual - expected)))}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yaml", type=Path, required=True)
    parser.add_argument("--smiles", action="append", required=True)
    parser.add_argument("--ordered-reference-smiles", type=Path)
    parser.add_argument("--anchor-count", type=int, default=16)
    args, overrides = parser.parse_known_args()

    trainer = OmegaConf.merge(OmegaConf.load(args.yaml), OmegaConf.from_dotlist(overrides)).trainer
    reward_config = trainer.reward
    if reward_config.pop("class") != "MPNNReward0":
        parser.error("Expected class MPNNReward0 in trainer.reward")
    config = OmegaConf.merge(OmegaConf.structured(MPNNReward0Config), reward_config)
    if config.gpu is None:
        config.gpu = trainer.gpu
    reward = MPNNReward0(config)
    try:
        if args.ordered_reference_smiles:
            if reward._rank_add is None:
                parser.error("Anchor comparison requires Rank_Add")
            check_anchors(reward, args.ordered_reference_smiles, args.anchor_count)
        for smiles in args.smiles:
            state = State(valid=True)
            state.mol = Chem.MolFromSmiles(smiles)
            if state.mol is None:
                parser.error(f"Invalid SMILES: {smiles}")
            state.smiles = smiles
            score = reward.calc_score(state)
            print(json.dumps({"SMILES": smiles, **state.score_dict, "Final_reward": score}, ensure_ascii=False))
    finally:
        if reward._t1_predictor is not None:
            reward._t1_predictor.close()


if __name__ == "__main__":
    main()
