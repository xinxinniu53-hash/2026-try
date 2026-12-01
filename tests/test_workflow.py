import os
from pathlib import Path
from pickle import UnpicklingError
import random
import subprocess
import sys

import numpy as np
from omegaconf import OmegaConf
import pytest
from rdkit import Chem
import torch

from chemprop.data import MoleculeDatapoint, MoleculeDataset, StandardScaler
from chemprop.models import build_model
from chemprop.train.predict import predict
from chemprop.utils import heteroscedastic_loss, load_checkpoint, load_scalers, save_checkpoint
from examples.smoke_training import make_config, predictor_args
from rjt_rl.rjt.chemutils import set_atommap
from rjt_rl.rjt.vocab import load_vocab
from rjt_rl.rl.envs.rjt_mol_env import RJTMolEnv
from rjt_rl.rl.envs.states import State
from rjt_rl.rl.rewards.MPNN_reward import MPNNReward_ale_epi
from rjt_rl.rl.rewards.base_mol_reward import BaseMolRewardConfig
from rjt_rl.rl.rewards.penalized_logp_reward import TADFscoreReward
from rjt_rl.rl.rewards.pre_model.loader import (
    graph_data_obj_to_nx_simple, mol_to_graph_data_obj_simple, nx_to_graph_data_obj_simple,
)
from rjt_rl.rl.rewards.pre_model.model import GNN_graphpred
from rjt_rl.rl.training.rjt_ppo_trainer import RJTPPOTrainer
from rjt_rl.rl.training.snapshot import load_snap_file
from rjt_rl.utils.config_wrapper import validate_config_by_class

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    torch.set_num_threads(1)
    if request.param == "cpu":
        return torch.device("cpu")
    index = int(os.environ.get("RL_TEST_GPU", "0"))
    if index >= torch.cuda.device_count():
        if os.environ.get("RL_REQUIRE_CUDA") == "1":
            pytest.fail(f"CUDA device {index} is required")
        pytest.skip(f"CUDA device {index} is unavailable")
    return torch.device("cuda", index)


@pytest.mark.parametrize("smiles", ["CC", "CCO", "c1ccccc1", "c1ccccc1OC"])
def test_tree_reconstruction(smiles):
    env = RJTMolEnv(init_smiles=smiles)
    env.init(load_vocab(ROOT / "data/FORMAT_vocab.csv"))
    tree = env.reset()
    rebuilt, node_map = env.decode_mol_tree(tree)
    assert node_map
    set_atommap(rebuilt)
    assert Chem.MolToSmiles(rebuilt) == Chem.CanonSmiles(smiles)


@pytest.mark.parametrize("epistemic", [None, "mc_dropout"])
def test_prediction_loss_and_checkpoint(device, tmp_path, epistemic):
    torch.manual_seed(32)
    args = predictor_args(epistemic)
    model = build_model(args).to(device)
    scaler = StandardScaler().fit([[2.0], [6.0]])
    data = MoleculeDataset([MoleculeDatapoint(["CC", "3"]), MoleculeDatapoint(["CO", "5"])])
    means, logvars = model(["CC", "CO"])
    assert means.device == logvars.device == device
    target = torch.tensor([[3.0], [5.0]], device=device)
    loss = heteroscedastic_loss(target, means, logvars).mean()
    if epistemic:
        loss = loss + args.reg_acc.get_sum()
    loss.backward()
    assert model.logvar_layer.weight.grad is not None
    assert model.output_layer.weight.grad.isfinite().all()

    model_path = tmp_path / "model.pt"
    save_checkpoint(model_path, model, scaler, args=args)
    restored = load_checkpoint(model_path, device=device)
    restored_scaler, _ = load_scalers(model_path)
    torch.manual_seed(99)
    expected = predict(model, data, batch_size=2, sampling_size=8, scaler=scaler)
    torch.manual_seed(99)
    actual = predict(restored, data, batch_size=2, sampling_size=8, scaler=restored_scaler)
    for expected_component, actual_component in zip(expected, actual):
        if expected_component is None:
            assert actual_component is None
        else:
            np.testing.assert_array_equal(expected_component, actual_component)
    assert np.min(actual[1]) > 0
    if epistemic:
        assert np.min(actual[2]) > 0


def test_networkx_roundtrip():
    data = mol_to_graph_data_obj_simple(Chem.MolFromSmiles("CCO"))
    graph = graph_data_obj_to_nx_simple(data)
    restored = nx_to_graph_data_obj_simple(graph)
    assert graph.number_of_nodes() == 3 and graph.number_of_edges() == 2
    assert torch.equal(data.x, restored.x)
    assert set(map(tuple, data.edge_index.T.tolist())) == set(map(tuple, restored.edge_index.T.tolist()))


def test_legacy_chemprop_checkpoint_requires_trust(tmp_path):
    args = predictor_args()
    model = build_model(args)
    checkpoint = tmp_path / "legacy.pt"
    torch.save(
        {"args": args, "state_dict": model.state_dict(),
         "data_scaler": {"means": np.array([3.0]), "stds": np.array([2.0])},
         "features_scaler": None},
        checkpoint,
    )
    with pytest.raises(UnpicklingError):
        load_checkpoint(checkpoint, device="cpu")
    restored = load_checkpoint(checkpoint, device="cpu", trusted_legacy=True)
    loaded_scaler, _ = load_scalers(checkpoint, trusted_legacy=True)
    np.testing.assert_array_equal(loaded_scaler.inverse_transform_variance([[1.0]]), [[4.0]])
    for key, val in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], val)


def test_mixed_reward(device, tmp_path):
    gpu = device.index if device.type == "cuda" else -1
    config = make_config(tmp_path, gpu).trainer.reward
    config = OmegaConf.to_container(config)
    config.pop("class")
    reward = MPNNReward_ale_epi(BaseMolRewardConfig(**config, gpu=gpu))
    state = State()
    state.mol = Chem.MolFromSmiles("CCO")

    means = []
    variances = []
    with torch.no_grad():
        for model in [reward.model1, reward.model2, reward.model3]:
            mean, logvar = model(["CCO"])
            means.append(mean.item() * 1.5 + 2.5)
            variances.append(logvar.exp().item() * 1.5**2)
    ale = np.mean(variances)
    epi = np.var(means, ddof=0)
    expected = np.mean(means) * (np.exp(-0.25 * ale) + 1 / (1 + epi**1.1)) / 2
    assert reward.calc_score(state) == pytest.approx(expected)
    assert state.score_dict["avg_ale_uncs"] == pytest.approx(ale)
    assert state.score_dict["avg_epi_uncs"] == pytest.approx(epi)


def test_tadf_and_gnn(device):
    gpu = device.index if device.type == "cuda" else -1
    reward = TADFscoreReward(BaseMolRewardConfig(gpu=gpu))
    state = State()
    state.mol = Chem.MolFromSmiles("CCO")
    assert 0 < reward.calc_score(state) <= 10

    for architecture in ("gin", "gcn", "gat", "graphsage"):
        model = GNN_graphpred(2, 16, 1, gnn_type=architecture).to(device)
        data = mol_to_graph_data_obj_simple(state.mol).to(device)
        value = model(data.x, data.edge_index, data.edge_attr, data.batch)
        assert value.shape == (1, 1) and value.isfinite().all()
        value.sum().backward()
        assert any(p.grad is not None for p in model.parameters())


def test_ppo_update_resume_and_optimizer_identity(device, tmp_path):
    gpu = device.index if device.type == "cuda" else -1
    config = make_config(tmp_path, gpu)
    trainer_config = validate_config_by_class(RJTPPOTrainer, config.trainer)
    trainer = RJTPPOTrainer.from_config(trainer_config)
    torch.manual_seed(7)
    agent, _ = trainer.setup_ppo_agent()
    initial = {k: v.detach().cpu().clone() for k, v in agent.model.state_dict().items()}

    trainer.train()
    snapshot_path = tmp_path / "last_snap.pt"
    first = torch.load(snapshot_path, map_location="cpu", weights_only=True)
    assert first["current_step"] == 16
    assert first["optimizer"]["state"]
    assert any(not torch.equal(initial[k], v) for k, v in first["model"].items())

    resumed, vocab = trainer.setup_ppo_agent()
    env = trainer._create_env_wrapper(0, trainer.seed, vocab)
    assert load_snap_file(env, resumed, snapshot_path) == 16
    assert resumed.optimizer.param_groups[0]["params"][0] is next(resumed.model.parameters())
    for key, value in resumed.model.state_dict().items():
        torch.testing.assert_close(value.cpu(), first["model"][key])
    random_value = random.random()
    numpy_value = np.random.random()
    torch_value = torch.rand(1)
    load_snap_file(env, resumed, snapshot_path)
    assert random.random() == random_value and np.random.random() == numpy_value
    torch.testing.assert_close(torch.rand(1), torch_value)

    trainer_config.steps = 32
    trainer_config.resume = str(snapshot_path)
    RJTPPOTrainer.from_config(trainer_config).train()
    second = torch.load(snapshot_path, map_location="cpu", weights_only=True)
    assert second["current_step"] == 32
    assert max(s["step"].item() for s in second["optimizer"]["state"].values()) > max(
        s["step"].item() for s in first["optimizer"]["state"].values()
    )

    legacy_path = tmp_path / "legacy-ppo.pt"
    torch.save({"model": resumed.model, "optimizer": resumed.optimizer,
                "current_step": 16, "current_episode": env.episode}, legacy_path)
    legacy_target, _ = trainer.setup_ppo_agent()
    with pytest.raises(UnpicklingError):
        load_snap_file(env, legacy_target, legacy_path)
    assert load_snap_file(env, legacy_target, legacy_path, trusted_legacy=True) == 16
    assert legacy_target.optimizer.param_groups[0]["params"][0] is next(
        legacy_target.model.parameters()
    )


def test_archive_regression():
    baseline = os.environ.get("RL_ORIGINAL_SOURCE")
    if not baseline:
        pytest.skip("Set RL_ORIGINAL_SOURCE to the original ZIP extraction")
    runner = ROOT / "tests/compare_archive.py"
    outputs = []
    for project in (Path(baseline), ROOT):
        run_env = {
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join([str(project), str(project / "chemprop-uncertainty")]),
        }
        result = subprocess.run([sys.executable, str(runner)], cwd=project, env=run_env,
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1]
