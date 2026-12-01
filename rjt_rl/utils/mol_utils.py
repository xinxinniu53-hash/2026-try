from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize


def uncharge(mol: Chem.Mol) -> Chem.Mol:
    return rdMolStandardize.Uncharger().uncharge(mol)


def standardize(mol: Chem.Mol) -> Chem.Mol:
    return rdMolStandardize.Cleanup(mol)
