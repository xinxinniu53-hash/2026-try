import sys

import numpy as np
from omegaconf import OmegaConf
import pandas as pd
import pytest
from rdkit import Chem
import torch

from chemprop.data import StandardScaler
from rjt_rl.rl.envs.states import State
from rjt_rl.rl.rewards import MPNN_reward
from rjt_rl.rl.rewards.rank_add import LATENT_DIM, RankAddCalibration, locate_file
from rjt_rl.utils.config_wrapper import obj_from_config


def write_latent(path, vectors):
    pd.DataFrame(vectors, columns=[f"fp_{i}" for i in range(LATENT_DIM)]).to_csv(path, index=False)


@pytest.fixture
def references(tmp_path):
    vectors = np.zeros((25, LATENT_DIM))
    vectors[:, 0] = [0, 0, *range(1, 24)]
    latent = tmp_path / "reference.csv"
    write_latent(latent, vectors)
    variance = tmp_path / "variance.csv"
    pd.DataFrame({"SMILES": ["CC", "CC", "CO", "CCC"],
                  "Ensemble_Variance": [1, 1, 3, 5]}).to_csv(variance, index=False, encoding="utf-8-sig")
    return latent, variance, vectors


def test_exact_distances_and_right_cdf(references):
    latent, variance, vectors = references
    calibration = RankAddCalibration(latent, variance, k=20, threshold=0.9)
    pairwise = np.linalg.norm(vectors[:, None] - vectors[None, :], axis=-1)
    np.fill_diagonal(pairwise, np.inf)
    expected_loo = np.sort(np.sort(pairwise, axis=1)[:, :20].mean(axis=1))
    np.testing.assert_allclose(calibration.distance_reference, expected_loo)
    np.testing.assert_array_equal(calibration.variance_reference, [1, 1, 3, 5])
    query = np.zeros(LATENT_DIM)
    expected_distance = np.sort(np.linalg.norm(vectors - query, axis=1))[:20].mean()
    result = calibration.score(query, 1)
    assert result["KNN_Distance_K20"] == pytest.approx(expected_distance)
    assert result["Distance_Rank"] == np.mean(expected_loo <= expected_distance)
    assert result["Variance_Rank"] == 0.5
    assert result["Rank_Add"] == (result["Distance_Rank"] + 0.5) / 2
    assert calibration.percentile(calibration.variance_reference, 0) == 0
    assert calibration.percentile(calibration.variance_reference, 5) == 1
    assert calibration.percentile(calibration.variance_reference, 20) == 1
    query[0] = 1000
    assert calibration.score(query, 5)["Rank_Add_Rejected"] is True


def test_invalid_calibration(references, tmp_path):
    latent, variance, vectors = references
    with pytest.raises(FileNotFoundError, match="not_present"):
        locate_file(tmp_path / "not_present.csv")
    with pytest.raises(ValueError, match="knn_k"):
        RankAddCalibration(latent, variance, k=len(vectors), threshold=0.9)
    with pytest.raises(ValueError, match="rank_add_threshold"):
        RankAddCalibration(latent, variance, k=20, threshold=1.1)
    invalid = tmp_path / "invalid.csv"
    pd.DataFrame({"Ensemble_Variance": [-1]}).to_csv(invalid, index=False)
    with pytest.raises(ValueError, match="negative"):
        RankAddCalibration(latent, invalid, k=20, threshold=0.9)
    with pytest.raises(ValueError, match="columns"):
        RankAddCalibration(variance, latent, k=20, threshold=0.9)
    calibration = RankAddCalibration(latent, variance, k=20, threshold=0.9)
    with pytest.raises(ValueError, match="300-dimensional"):
        calibration.score([0], 1)


def molecule(smiles):
    state = State(valid=True)
    state.mol = Chem.MolFromSmiles(smiles)
    state.smiles = smiles
    return state


@pytest.fixture
def reward_factory(monkeypatch):
    class FixedPredictor(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.register_buffer("mean", torch.tensor([[value]], dtype=torch.float32))

        def forward(self, smiles):
            return self.mean, torch.zeros_like(self.mean)

    monkeypatch.setattr(MPNN_reward, "load_checkpoint",
                        lambda path, device, **kw: FixedPredictor(float(path)).to(device))
    monkeypatch.setattr(MPNN_reward, "load_scalers",
                        lambda *a, **kw: (StandardScaler(np.array([5.]), np.array([2.])), None))

    def build(**kwargs):
        options = {"class": "MPNNReward0", "gpu": -1, "prop_model1": "0", "prop_model2": "1", "prop_model3": "2"}
        options.update(kwargs)
        reward, _ = obj_from_config(lambda _: MPNN_reward.MPNNReward0, OmegaConf.create(options))
        return reward

    return build


def test_filter_off_preserves_original_reward(reward_factory):
    for flags in ({}, {"rank_add_enabled": False, "rank_add_fingerprint_checkpoint": "absent.pt"}):
        reward = reward_factory(**flags)
        state = molecule("CC")
        assert reward.calc_score(state) == pytest.approx(7)
        assert state.score_dict == {"avg_preds": 7, "avg_ale_uncs": 4, "avg_epi_uncs": 8 / 3}


def test_legacy_epi_precedes_ale(reward_factory):
    reward = reward_factory(EPI=1.0, ALE=1.0)
    reward.scaler.stds = np.array([8.0])
    # The inverse-transformed ensemble variance is 42.67 and ALE is 64.
    assert reward.calc_score(molecule("CC")) == pytest.approx(13)
    reward.config.EPI = 0.0
    assert reward.calc_score(molecule("CC")) == 0
    reward.config.EPI = 1.0
    reward.model3.mean.fill_(4)
    assert reward.calc_score(molecule("CC")) == 0


@pytest.fixture
def fixed_t1_checkpoint(monkeypatch, tmp_path):
    class FixedT1Predictor:
        def __init__(self, *args):
            self.calls = 0

        def __call__(self, smiles):
            self.calls += 1
            return {
                "predictions": [5.0, 7.0, 9.0],
                "aleatoric_variances": [4.0, 4.0, 4.0],
                "aleatoric_available": True,
                # Outside the entire distance calibration distribution.
                "fingerprint": np.full(LATENT_DIM, 1000.0).tolist(),
            }

    fingerprint_path = tmp_path / "test.pt"
    fingerprint_path.touch()
    monkeypatch.setattr(MPNN_reward, "ChempropT1Predictor", FixedT1Predictor)
    return str(fingerprint_path)


@pytest.mark.parametrize("use_final_reward", [False, True])
def test_rank_threshold_in_step_and_final_reward(
    references, reward_factory, fixed_t1_checkpoint, use_final_reward,
):
    latent, variance, _ = references
    model_paths = dict.fromkeys(("prop_model1", "prop_model2", "prop_model3"), fixed_t1_checkpoint)
    pd.DataFrame({"Ensemble_Variance": [0, 0, 0, 0, 10]}).to_csv(variance, index=False)
    reward = reward_factory(
        rank_add_enabled=True, rank_add_latent_csv=str(latent), rank_add_variance_csv=str(variance),
        rank_add_fingerprint_checkpoint=fixed_t1_checkpoint, rank_add_chemprop_python=sys.executable,
        knn_k=20, rank_add_threshold=0.9,
        use_final_reward=use_final_reward, valid_step_reward=0.4, reuse_step_score=True,
        **model_paths,
    )
    current_state = molecule("C")
    current_state.score = 2
    accepted = molecule("CC")
    assert reward.calc_score(accepted) == pytest.approx(7)
    assert accepted.score_dict["T1_Predictions"] == [5, 7, 9]
    assert accepted.score_dict["T1_Ensemble_Variance"] == pytest.approx(8 / 3)
    assert accepted.score_dict["Rank_Add"] == 0.9
    assert accepted.score_dict["Rank_Add_Rejected"] is False
    expected_step = 0.4 if use_final_reward else 5.4
    assert reward.step_reward(current_state, accepted) == pytest.approx(expected_step)

    # Set up an independent run of the same settings with a calibration
    # entirely below the query variance. No ground-truth vectors are fitted
    # from any generated molecules.
    pd.DataFrame({"Ensemble_Variance": [0, 0, 0, 0, 0]}).to_csv(variance, index=False)
    rejected_reward = reward_factory(
        rank_add_enabled=True, rank_add_latent_csv=str(latent), rank_add_variance_csv=str(variance),
        rank_add_fingerprint_checkpoint=fixed_t1_checkpoint, rank_add_chemprop_python=sys.executable,
        knn_k=20, rank_add_threshold=0.9,
        use_final_reward=use_final_reward, valid_step_reward=0.4, reuse_step_score=True,
        **model_paths,
    )
    variance.unlink()
    latent.unlink()
    for smiles in ("CCO", "CCN"):
        rejected = molecule(smiles)
        assert rejected_reward.step_reward(current_state, rejected) == 0
        assert rejected.score_dict["Rank_Add"] == 1
        assert rejected.score_dict["Rank_Add_Rejected"] is True
        assert rejected_reward.final_reward(rejected) == 0
    assert rejected_reward._t1_predictor.calls == 2


def test_configured_files_use_working_directory_and_preserve_symlinks(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "other").mkdir()
    (tmp_path / "other/model.pt").touch()
    (tmp_path / "model-link.pt").symlink_to("other/model.pt")
    assert locate_file("model-link.pt") == tmp_path / "model-link.pt"
    with pytest.raises(FileNotFoundError, match=str(tmp_path / "model.pt")):
        locate_file("model.pt")


def test_enabled_filter_requires_yaml_parameters(reward_factory):
    with pytest.raises(ValueError, match="knn_k, rank_add_threshold.*trainer.reward"):
        reward_factory(rank_add_enabled=True)


@pytest.mark.parametrize("threshold, rejected", [(0.74, True), (0.75, False)])
def test_yaml_k_and_threshold_reach_reward(
    references, reward_factory, fixed_t1_checkpoint, tmp_path, threshold, rejected,
):
    latent, variance, _ = references
    options = {
        "class": "MPNNReward0",
        "rank_add_enabled": True,
        "knn_k": 5,
        "rank_add_threshold": threshold,
        "rank_add_latent_csv": str(latent), "rank_add_variance_csv": str(variance),
        "rank_add_fingerprint_checkpoint": fixed_t1_checkpoint,
        "rank_add_chemprop_python": sys.executable,
        "prop_model1": fixed_t1_checkpoint, "prop_model2": fixed_t1_checkpoint, "prop_model3": fixed_t1_checkpoint,
    }
    yaml_path = tmp_path / "experiment.yml"
    OmegaConf.save(OmegaConf.create({"trainer": {"reward": options}}), yaml_path)
    reward = reward_factory(**OmegaConf.load(yaml_path).trainer.reward)
    state = molecule("CCO")
    assert reward.calc_score(state) == (0.0 if rejected else 7.0)
    assert state.score_dict["Rank_Add"] == 0.75
    assert state.score_dict["Rank_Add_Rejected"] is rejected
    assert "KNN_Distance_K5" in state.score_dict
