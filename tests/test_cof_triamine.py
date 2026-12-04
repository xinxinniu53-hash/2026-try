import sys

import numpy as np
from omegaconf import OmegaConf
import pandas as pd
import pytest
from rdkit import Chem
import torch

from rjt_rl.rjt.vocab import Vocab
from rjt_rl.rl.envs.rjt_mol_env import RJTMolEnv
from rjt_rl.rl.envs.states import State
from rjt_rl.rl.envs.symmetry_constraints import ALDEHYDE, PRIMARY_AMINE, validate_triamine
from rjt_rl.rl.rewards import MPNN_reward
from rjt_rl.rl.rewards.base_reward import DummyReward
from rjt_rl.rl.rewards.cof_fragment_builder import COFFragmentBuilder
from rjt_rl.rl.rewards.rank_add import LATENT_DIM
from rjt_rl.rl.training.rjt_ppo_trainer import RJTPPOTrainer
from rjt_rl.utils.config_wrapper import obj_from_config, validate_config_by_class

ALDEHYDE_SMILES = "O=CC1=CC(C=O)=CC(C2=CC=C(N=C2)C3=CC=C(C=N3)C4=CC(C=O)=CC(C=O)=C4)=C1"
TEST_TRIAMINE = "Nc1cc(N)cc(N)c1"


@pytest.fixture
def vocab_rows():
    return {
        "vocab": ["CN", "C1=CC=CC=C1", "CC", "CO", "NN", "C=O", "N", "C"],
        "valence": ["[(3,2)]", "[(3,3,3,3,3,3)]", "[(3,3)]", "[(3,1)]",
                    "[(2,2)]", "[(2,0)]", "[(3,)]", "[(4,)]"],
    }


@pytest.fixture
def env(vocab_rows):
    env = RJTMolEnv(reward=DummyReward(), init_smiles=TEST_TRIAMINE, triamine_symmetry=True)
    env.init(Vocab(vocab_rows["vocab"], vocab_rows["valence"]))
    env.reset()
    return env


def test_condensation_preserves_both_reactants_outside_the_single_imine():
    aldehyde = Chem.MolFromSmiles(ALDEHYDE_SMILES)
    assert len(aldehyde.GetSubstructMatches(ALDEHYDE)) == 4
    monomer = "Nc1c(F)c(N)c(F)c(N)c1F"
    amines, maps = validate_triamine(Chem.MolFromSmiles(monomer))
    assert len(amines) == 3 and {mapping[amines[0]] for mapping in maps} == set(amines)

    builder = COFFragmentBuilder(ALDEHYDE_SMILES)
    result = builder.build(monomer)
    assert result == builder.build(monomer)
    assert result.monomer_smiles == monomer
    assert result.before == {"CHO": 4, "NH2": 3, "C=N": 0}
    assert result.after == {"CHO": 3, "NH2": 2, "C=N": 1}
    assert (result.aldehyde_carbon_index, result.aldehyde_oxygen_index) in {
        match[:2] for match in aldehyde.GetSubstructMatches(ALDEHYDE)
    }
    assert result.amine_nitrogen_index in amines

    product = Chem.RWMol(Chem.MolFromSmiles(result.fragment_smiles))
    imines = product.GetSubstructMatches(Chem.MolFromSmarts("[C;X3]=[N;X2]"))
    assert len(imines) == 1
    carbon, nitrogen = imines[0]
    # Undo the single edit to check every other atom, bond and functional group.
    product.RemoveBond(carbon, nitrogen)
    oxygen = product.AddAtom(Chem.Atom("O"))
    product.AddBond(carbon, oxygen, Chem.BondType.DOUBLE)
    product.GetAtomWithIdx(nitrogen).SetNoImplicit(False)
    Chem.SanitizeMol(product)
    assert set(Chem.MolToSmiles(product).split(".")) == {
        Chem.MolToSmiles(aldehyde), Chem.MolToSmiles(Chem.MolFromSmiles(monomer)),
    }


def test_inequivalent_aldehyde_sites_require_explicit_carbon_map():
    aldehyde = "O=[CH:9]c1c(C=O)c(C=O)cc(C=O)c1"
    with pytest.raises(ValueError, match="four CHO groups are not equivalent"):
        COFFragmentBuilder(aldehyde)
    result = COFFragmentBuilder(aldehyde, aldehyde_carbon_atom_map=9).build(TEST_TRIAMINE)
    assert result.aldehyde_carbon_index == 1
    assert result.after["CHO"] == 3
    with pytest.raises(ValueError, match="unique atom map"):
        COFFragmentBuilder(aldehyde, aldehyde_carbon_atom_map=8)


@pytest.mark.parametrize("smiles", ["CC", ALDEHYDE_SMILES, "NCCC(N)CCN"])
def test_invalid_init_fails_before_loading_checkpoints(smiles):
    options = OmegaConf.create({"init_smiles": smiles, "triamine_symmetry": True})
    config = validate_config_by_class(RJTPPOTrainer, options)
    with pytest.raises(ValueError, match="trainer.init_smiles"):
        RJTPPOTrainer(config)


def test_rjt_actions_modify_all_three_equivalent_branches(env):
    original_atoms = env.state.mol.GetNumAtoms()
    original_nodes = env.state.mol_tree.size()
    ring = next(i for i, node in enumerate(env.state.mol_tree.nodes) if node.is_ring())
    for step, target in enumerate((ring, original_nodes, original_nodes), start=1):
        env.step([target, env.vocab.get_index("CC"), 1, 1, 0, 0])
        amines, _ = validate_triamine(env.state.mol)
        assert len(env.state.mol.GetSubstructMatches(PRIMARY_AMINE)) == len(amines) == 3
        assert env.state.mol_tree.size() == original_nodes + step * 3
        assert env.state.mol.GetNumAtoms() == original_atoms + step * 3


def test_ring_fusion_updates_the_full_six_bond_orbit(vocab_rows):
    smiles = "Nc1ccc(-c2cc(-c3ccc(N)cc3)cc(-c3ccc(N)cc3)c2)cc1"
    env = RJTMolEnv(reward=DummyReward(), init_smiles=smiles, triamine_symmetry=True)
    env.init(Vocab(vocab_rows["vocab"], vocab_rows["valence"]))
    env.reset()
    before = env.state
    ring = next(i for i, node in enumerate(before.mol_tree.nodes) if node.is_ring())
    env.step([ring, env.vocab.get_index("C1=CC=CC=C1"), 2, 1, 0, 0])
    assert env.state.mol_tree.size() == before.mol_tree.size() + 6
    assert env.state.mol.GetNumAtoms() == before.mol.GetNumAtoms() + 6 * 4
    validate_triamine(env.state.mol)


def test_protected_amine_and_new_aldehyde_actions_are_rolled_back(env):
    original = env.state
    original_tree = original.mol_tree.dump_str()
    ring = next(i for i, node in enumerate(original.mol_tree.nodes) if node.is_ring())
    env.step([0, env.vocab.get_index("NN"), 1, 0, 0, 0])
    env.step([ring, env.vocab.get_index("C=O"), 1, 1, 0, 0])
    assert env.state is original and env.state.num_decode_fail == 2
    assert env.state.mol_tree.dump_str() == original_tree
    assert env.state.smiles == Chem.CanonSmiles(TEST_TRIAMINE)


def test_mid_transaction_failure_does_not_leak_added_nodes(env, monkeypatch):
    original = env.state
    original_tree = original.mol_tree.dump_str()
    n = original.mol_tree.size()
    ring = next(i for i, node in enumerate(original.mol_tree.nodes) if node.is_ring())
    add_node = env.mtbuild.add_node
    attempted_sizes = []

    def fail_second_copy(action, tree):
        attempted_sizes.append(tree.size())
        if tree.size() == n + 1:
            return False
        return add_node(action, tree)

    monkeypatch.setattr(env.mtbuild, "add_node", fail_second_copy)
    env.step([ring, env.vocab.get_index("CC"), 1, 1, 0, 0])
    assert attempted_sizes == [n, n, n + 1]
    assert env.state is original
    assert env.state.mol_tree.dump_str() == original_tree
    assert env.state.num_decode_fail == 1


@pytest.fixture
def cof_reward_options(tmp_path, monkeypatch):
    latent = tmp_path / "latent.csv"
    variance = tmp_path / "variance.csv"
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    pd.DataFrame(np.eye(25, LATENT_DIM), columns=[f"fp_{i}" for i in range(LATENT_DIM)]).to_csv(latent, index=False)
    pd.DataFrame({"Ensemble_Variance": [0, 10, 10, 10, 10]}).to_csv(variance, index=False)

    class TestPredictor:
        def __init__(self, *args):
            self.inputs = []
            self.fingerprint = np.zeros(LATENT_DIM)

        def __call__(self, smiles):
            self.inputs.append(smiles)
            return {"predictions": [5.0, 7.0, 9.0], "fingerprint": self.fingerprint}

    monkeypatch.setattr(MPNN_reward, "ChempropT1Predictor", TestPredictor)
    return {
        "class": "MPNNReward0",
        "prop_model1": str(checkpoint), "prop_model2": str(checkpoint), "prop_model3": str(checkpoint),
        "fixed_aldehyde_smiles": ALDEHYDE_SMILES,
        "rank_add_enabled": True, "knn_k": 20, "rank_add_threshold": 0.1,
        "rank_add_latent_csv": str(latent), "rank_add_variance_csv": str(variance),
        "rank_add_fingerprint_checkpoint": str(checkpoint), "rank_add_chemprop_python": sys.executable,
        "reuse_step_score": True,
    }


def test_t1_and_knn_share_the_product_and_apply_configured_rank_threshold(cof_reward_options, monkeypatch):
    config = OmegaConf.create({**cof_reward_options, "gpu": -1})
    reward, _ = obj_from_config(lambda _: MPNN_reward.MPNNReward0, config)
    state = State(valid=True)
    state.mol = Chem.MolFromSmiles(TEST_TRIAMINE)
    fragment = COFFragmentBuilder(ALDEHYDE_SMILES).build(TEST_TRIAMINE).fragment_smiles
    score = reward._rank_add.score

    def check_fingerprint(fingerprint, variance):
        assert reward._t1_predictor.inputs[-1] == fragment
        assert fingerprint is reward._t1_predictor.fingerprint and fingerprint.shape == (300,)
        assert variance == pytest.approx(8 / 3)
        return score(fingerprint, variance)

    monkeypatch.setattr(reward._rank_add, "score", check_fingerprint)
    assert reward.calc_score(state) == 7.0
    assert reward._t1_predictor.inputs == [fragment]
    assert state.score_dict == {
        "Monomer_SMILES": TEST_TRIAMINE, "COF_Fragment_SMILES": fragment,
        "T1_Predictions": [5.0, 7.0, 9.0], "avg_preds": 7.0, "avg_epi_uncs": pytest.approx(8 / 3),
        "T1_Ensemble_Variance": pytest.approx(8 / 3), "KNN_Distance_K20": pytest.approx(1.0),
        "Distance_Rank": 0.0, "Variance_Rank": 0.2, "Rank_Add": 0.1, "Rank_Add_Rejected": False,
    }
    reward._t1_predictor.fingerprint = np.full(LATENT_DIM, 100.0)
    assert reward.calc_score(state) == 0.0
    assert state.score_dict["Rank_Add"] == 0.6 and state.score_dict["Rank_Add_Rejected"] is True


def test_cof_yaml_schema_and_environment_wiring(tmp_path, vocab_rows, cof_reward_options):
    yaml_path = tmp_path / "experiment.yaml"
    aldehyde = ALDEHYDE_SMILES.replace("O=CC1", "O=[CH:17]C1", 1)
    config = OmegaConf.create({
        "trainer": {
            "gpu": -1,
            "outdir": str(tmp_path),
            "vocab": str(tmp_path / "vocab.csv"),
            "init_smiles": TEST_TRIAMINE,
            "triamine_symmetry": True,
            "reward": {
                **cof_reward_options,
                "fixed_aldehyde_smiles": aldehyde,
                "aldehyde_carbon_atom_map": 17,
            },
        },
    })
    OmegaConf.save(config, yaml_path)
    trainer_config = validate_config_by_class(RJTPPOTrainer, OmegaConf.load(yaml_path).trainer)
    trainer = RJTPPOTrainer.from_config(trainer_config)
    assert trainer_config.triamine_symmetry is True
    assert trainer.reward.config.fixed_aldehyde_smiles == aldehyde
    assert trainer.reward.config.aldehyde_carbon_atom_map == 17

    env = trainer.create_env(0)
    assert env.triamine_symmetry is True
    env.init(Vocab(vocab_rows["vocab"], vocab_rows["valence"]))
    assert env.mtbuild.triamine_symmetry is True
    env.reset()
    validate_triamine(env.state.mol)


def test_symmetric_cof_ppo_completes_optimizer_update(tmp_path, vocab_rows, cof_reward_options):
    torch.set_num_threads(1)
    vocab = tmp_path / "vocab.csv"
    pd.DataFrame(vocab_rows).to_csv(vocab)
    output = tmp_path / "ppo"
    options = OmegaConf.create({
        "gpu": -1, "vocab": str(vocab), "outdir": str(output), "steps": 16, "snap_freq": 16, "seed": 7,
        "init_smiles": TEST_TRIAMINE, "triamine_symmetry": True,
        "model": {"hidden_size": 16}, "agent": {"update_interval": 8, "batch_size": 4, "epochs": 1},
        "reward": cof_reward_options,
    })
    trainer = RJTPPOTrainer(validate_config_by_class(RJTPPOTrainer, options))
    trainer.train()
    snapshot = torch.load(output / "last_snap.pt", map_location="cpu", weights_only=True)
    assert snapshot["current_step"] == 16 and snapshot["optimizer"]["state"]
    assert trainer.reward._t1_predictor.inputs
