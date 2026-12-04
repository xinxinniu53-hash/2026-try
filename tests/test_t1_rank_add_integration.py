import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys

import numpy as np
from omegaconf import OmegaConf
import pandas as pd
import pytest
import torch

from rjt_rl.rl.rewards.MPNN_reward import MPNNReward0
from rjt_rl.rl.rewards.chemprop_fingerprint import ChempropFingerprint
from rjt_rl.rl.rewards.chemprop_t1_predictor import ChempropT1Predictor
from rjt_rl.rl.rewards.rank_add import LATENT_DIM, locate_file
from rjt_rl.rl.training.rjt_ppo_trainer import RJTPPOTrainer
from rjt_rl.utils.config_wrapper import validate_config_by_class


@pytest.mark.parametrize("location", ["default", "relative", "absolute"])
def test_launcher_sets_project_root(tmp_path, pytestconfig, location):
    project = tmp_path / "project with spaces"
    script = Path("examples/RL/run_config_T1_rank_add.sh")
    launcher = project / script
    launcher.parent.mkdir(parents=True)
    copyfile(pytestconfig.rootpath / script, launcher)

    trainer = project / "scripts/rl/train_ppo.py"
    trainer.parent.mkdir(parents=True)
    trainer.write_text(
        "import json, os, sys, rjt_rl\n"
        "print(json.dumps([os.getcwd(), sys.argv[1:], rjt_rl.SOURCE]))\n",
        encoding="utf-8",
    )
    stale_source = tmp_path / "installed source"
    for parent, source in ((project, "checkout"), (stale_source, "stale")):
        package = parent / "rjt_rl"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(f"SOURCE = {source!r}\n", encoding="utf-8")

    env = os.environ.copy()
    env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), env.get("PATH", "")))
    env["PYTHONPATH"] = str(stale_source)
    command = ["bash", launcher]
    paths = {
        "default": Path("examples/RL/config_T1_rank_add.yaml"),
        "relative": Path("runs/new experiment.yaml"),
        "absolute": tmp_path / "external experiment.yaml",
    }
    if location != "default":
        command.append(paths[location])
    result = subprocess.run(
        command, cwd=tmp_path, env=env, check=True, capture_output=True, text=True,
    )
    expected = project / paths[location]
    assert json.loads(result.stdout) == [str(project), [f"yaml={expected}"], "checkout"]


@pytest.fixture(scope="module")
def t1_reward_config(pytestconfig):
    config_path = pytestconfig.getoption("--t1-config")
    if config_path is None:
        pytest.skip("Pass --t1-config to check a T1 YAML and run the Chemprop 2 tests")

    config = OmegaConf.load(pytestconfig.rootpath / Path(config_path).expanduser())
    OmegaConf.resolve(config)
    trainer = validate_config_by_class(RJTPPOTrainer, config.trainer)
    reward = trainer.reward.copy()
    assert reward.pop("class") == "MPNNReward0"
    return validate_config_by_class(MPNNReward0, reward)


def test_selected_yaml_rank_add_parameters(t1_reward_config):
    k = t1_reward_config.knn_k
    threshold = t1_reward_config.rank_add_threshold
    assert k is not None and k >= 1
    assert threshold is not None and 0 <= threshold <= 1


@pytest.fixture(scope="module")
def chemprop2_python(t1_reward_config, pytestconfig):
    assert t1_reward_config.rank_add_chemprop_python, "Set trainer.reward.rank_add_chemprop_python"
    path = pytestconfig.rootpath / Path(t1_reward_config.rank_add_chemprop_python).expanduser()
    return locate_file(path)


def write_checkpoints(python, predictor_name, checkpoints):
    source = """
import sys
import torch
from chemprop import featurizers, models, nn

predictor = getattr(nn, sys.argv[1])
atom_size, bond_size = featurizers.SimpleMoleculeMolGraphFeaturizer().shape
for seed, path in enumerate(sys.argv[2:], start=1):
    torch.manual_seed(seed)
    message_passing = nn.BondMessagePassing(d_v=atom_size, d_e=bond_size, d_h=64)
    model = models.MPNN(
        message_passing, nn.MeanAggregation(), predictor(input_dim=64, hidden_dim=300)
    )
    models.save_model(path, model)
"""
    subprocess.run([python, "-I", "-c", source, predictor_name, *checkpoints], check=True)


def fingerprint_cli(python, checkpoint, smiles, directory):
    inputs = directory / "molecules.csv"
    pd.DataFrame({"SMILES": smiles}).to_csv(inputs, index=False)
    subprocess.run(
        [
            python.with_name("chemprop"), "fingerprint", "--test-path", inputs,
            "--model-path", checkpoint, "--smiles-columns", "SMILES", "--ffn-block-index", "-1",
            "--accelerator", "cpu", "--devices", "1", "--batch-size", "64",
            "--output", directory / "fingerprints.csv",
        ],
        check=True,
        cwd=directory,
    )
    return pd.read_csv(directory / "fingerprints_0.csv").to_numpy(dtype=float)


@pytest.mark.parametrize("predictor_name", ["MveFFN", "RegressionFFN"])
def test_t1_predictor_worker_with_chemprop2_regression(tmp_path, predictor_name, chemprop2_python):
    checkpoints = [tmp_path / f"predictor_{i}.pt" for i in range(3)]
    write_checkpoints(chemprop2_python, predictor_name, checkpoints)
    smiles = "CCO"
    expected = fingerprint_cli(chemprop2_python, checkpoints[0], [smiles], tmp_path)[0]

    predictor = ChempropT1Predictor(chemprop2_python, checkpoints, checkpoints[0], "cpu")
    try:
        result = predictor(smiles)
    finally:
        predictor.close()

    assert len(result["predictions"]) == 3
    assert len(result["aleatoric_variances"]) == 3
    assert result["aleatoric_available"] is (predictor_name == "MveFFN")
    if predictor_name == "RegressionFFN":
        assert result["aleatoric_variances"] == [0.0, 0.0, 0.0]
    assert np.isfinite(result["predictions"]).all()
    assert np.isfinite(result["aleatoric_variances"]).all()
    assert (np.asarray(result["aleatoric_variances"]) >= 0).all()
    assert len(result["fingerprint"]) == LATENT_DIM
    np.testing.assert_allclose(result["fingerprint"], expected, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_worker_equals_fingerprint_cli(device, tmp_path, chemprop2_python):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    checkpoint = tmp_path / "model.pt"
    write_checkpoints(chemprop2_python, "RegressionFFN", [checkpoint])
    smiles = ["CCO", "O=Cc1ccccc1", "F/C=C/F"]
    expected = fingerprint_cli(chemprop2_python, checkpoint, smiles, tmp_path)
    fingerprint = ChempropFingerprint(chemprop2_python, checkpoint, device)
    try:
        actual = [fingerprint(smile) for smile in smiles]
    finally:
        fingerprint.close()

    assert np.asarray(actual).shape == (len(smiles), LATENT_DIM)
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=1e-5)
