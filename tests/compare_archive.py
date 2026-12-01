"""Print deterministic science outputs for the selected source on PYTHONPATH."""
import importlib.util
import json
import sys
from types import ModuleType, SimpleNamespace
from pathlib import Path

import numpy as np
from rdkit import Chem
import torch
from torch_geometric.utils import scatter

# Make the fixture builder available to the baseline without shadowing its source.
sys.path.append(str(Path(__file__).resolve().parents[1]))
from examples.smoke_training import predictor_args

# Only the historical import paths need adapters. The test never standardizes
# molecules or invokes the optional graph scatter extension.
if importlib.util.find_spec("torch_scatter") is None:
    module = ModuleType("torch_scatter")
    module.scatter_add = lambda *a, **kw: scatter(*a, **kw, reduce="sum")
    sys.modules["torch_scatter"] = module
for name, attribute in (("charge", "Uncharger"), ("standardize", "Standardizer")):
    path = f"rdkit.Chem.MolStandardize.{name}"
    if importlib.util.find_spec(path) is None:
        module = ModuleType(path)
        def unused():
            raise RuntimeError("Unexpected legacy standardization call")
        setattr(module, attribute, unused)
        sys.modules[path] = module

from chemprop.data import MoleculeDatapoint, MoleculeDataset, StandardScaler
from chemprop.models import build_model
from chemprop.features.features_generators import (
    morgan_binary_features_generator, morgan_counts_features_generator,
)
from chemprop.train.predict import predict
from chemprop.utils import heteroscedastic_loss
from rjt_rl.rjt.chemutils import set_atommap
from rjt_rl.rjt.vocab import Vocab
from rjt_rl.rl.envs.rjt_mol_env import RJTMolEnv
from rjt_rl.rl.datasets.expert_dataset_collator import ListFromMolTree
from rjt_rl.rl.models.rjt_policy_net import RJTPolicyNet, RJTPolicyNetConfig
from rjt_rl.rl.rewards import MPNN_reward
from rjt_rl.rl.rewards.base_mol_reward import BaseMolRewardConfig

torch.set_num_threads(1)
dataset = MoleculeDataset([MoleculeDatapoint(["CC", "1"]), MoleculeDatapoint(["CCO", "2"])])
scaler = StandardScaler().fit([[1.0], [4.0]])
outputs = {
    "fingerprints": [
        [morgan_binary_features_generator(smiles, num_bits=64).tolist(),
         morgan_counts_features_generator(smiles, num_bits=64).tolist()]
        for smiles in ("CCO", "c1ccccc1", "C[C@H](O)CC")
    ],
}
for method in (None, "mc_dropout"):
    torch.manual_seed(17)
    args = predictor_args(method)
    model = build_model(args)
    mean, logvar = model(dataset.smiles())
    loss = heteroscedastic_loss(torch.ones_like(mean), mean, logvar).mean()
    if method is not None:
        loss = loss + args.reg_acc.get_sum()
    loss.backward()
    outputs[str(method)] = {
        "predictions": predict(model, dataset, 2, 8, scaler),
        "loss": loss.item(),
        "logvar_grad": model.logvar_layer.weight.grad.tolist(),
    }


def fixed_predictor(mean, variance):
    def predict_member(_):
        return torch.tensor([[mean]]), torch.tensor([[variance]]).log()
    return predict_member


for name in (
    "MPNNReward0", "MPNNReward", "MPNNReward_ale_epi", "MPNNReward_ale_epi_2",
    "MPNNReward_small_est", "MPNNReward_T2", "MPNNReward_T2_noopt",
):
    reward_class = getattr(MPNN_reward, name)
    reward = reward_class.__new__(reward_class)
    variants = []
    for lam_ale, lam_epi, k_ale, k_epi, eq_exp, eq_k in (
        (0.3, 0.3, 0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 1.2, 1.2, 0.0, 1.0),
        (0.3, 0.0, 0.0, 1.2, 1.0, 0.0),
        (0.0, 0.3, 1.2, 0.0, 0.0, 1.0),
    ):
        if name == "MPNNReward" and (lam_ale != lam_epi or k_ale != k_epi):
            continue
        config = BaseMolRewardConfig()
        for suffix, offset in (("", 1.25), ("_1", 1.5), ("_2", 5.0), ("_3", 0.9)):
            setattr(config, f"ALE{suffix}", 1.0)
            setattr(config, f"EPI{suffix}", 1.0)
            for key, value in (
                ("lambda_ale", lam_ale), ("lambda_epi", lam_epi),
                ("k_ale", k_ale), ("k_epi", k_epi), ("eq_exp", eq_exp), ("eq_k", eq_k),
            ):
                setattr(config, f"{key}{suffix}", value)
            setattr(reward, f"scaler{suffix}", StandardScaler(np.array([offset]), np.array([1.5])))
            for i in range(1, 4):
                setattr(reward, f"model{i}{suffix}", fixed_predictor(0.1 * i, 0.05 * i))
        reward.config = config
        reward.calc_TADF_score = lambda state: 92.0
        state = SimpleNamespace(mol=Chem.MolFromSmiles("CCO"))
        variants.append([float(reward.calc_score(state)), state.score_dict])
    outputs[name] = variants

env = RJTMolEnv(init_smiles="c1ccccc1OC")
env.init(Vocab(
    ["CO", "C1=CC=CC=C1"],
    ["[(3, 1)]", "[(1, 1, 1, 1, 1, 1)]"],
))
tree = env.reset()
mol, _ = env.decode_mol_tree(tree)
set_atommap(mol)
outputs["molecule"] = Chem.MolToSmiles(mol)
torch.manual_seed(11)
policy = RJTPolicyNet(env.vocab, env.action_space, env.observation_space,
                      RJTPolicyNetConfig(hidden_size=16))
distribution, value = policy(ListFromMolTree([tree]))
action = distribution.sample()
log_prob = distribution.log_prob(action)
(value.sum() - log_prob.sum()).backward()
outputs["policy"] = {
    "action": action.tolist(),
    "value": value.detach().tolist(),
    "log_prob": log_prob.detach().tolist(),
    "embedding_grad": policy.embedding.weight.grad.tolist(),
}
print(json.dumps(outputs, sort_keys=True))
