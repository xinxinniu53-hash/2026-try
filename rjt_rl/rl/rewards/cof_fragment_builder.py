"""Build one imine bond between a triamine and a fixed tetraaldehyde."""

from dataclasses import dataclass

from rdkit import Chem

from rjt_rl.rl.envs.symmetry_constraints import (
    ALDEHYDE, PRIMARY_AMINE, graph_automorphisms, validate_triamine,
)

_IMINE = Chem.MolFromSmarts("[C;X3]=[N;X2]")


def _group_counts(mol: Chem.Mol) -> dict[str, int]:
    return {
        "CHO": len(mol.GetSubstructMatches(ALDEHYDE)),
        "NH2": len(mol.GetSubstructMatches(PRIMARY_AMINE)),
        "C=N": len(mol.GetSubstructMatches(_IMINE)),
    }


@dataclass(frozen=True)
class COFFragment:
    monomer_smiles: str
    fragment_smiles: str
    aldehyde_carbon_index: int
    aldehyde_oxygen_index: int
    amine_nitrogen_index: int
    before: dict[str, int]
    after: dict[str, int]


class COFFragmentBuilder:
    def __init__(self, fixed_aldehyde_smiles: str, aldehyde_carbon_atom_map: int | None = None):
        aldehyde = Chem.MolFromSmiles(fixed_aldehyde_smiles)
        if aldehyde is None or len(Chem.GetMolFrags(aldehyde)) != 1:
            raise ValueError("fixed_aldehyde_smiles must describe one valid molecule")
        sites = aldehyde.GetSubstructMatches(ALDEHYDE)
        self._aldehyde_counts = _group_counts(aldehyde)
        if len(sites) != 4 or self._aldehyde_counts["NH2"]:
            raise ValueError("The fixed aldehyde must have exactly four CHO groups and no primary NH2")

        if aldehyde_carbon_atom_map is None:
            aldehyde_carbons = {site[0] for site in sites}
            orbit = {mapping[sites[0][0]] for mapping in graph_automorphisms(aldehyde)}
            if orbit != aldehyde_carbons:
                raise ValueError(
                    "The four CHO groups are not equivalent. Label the intended CHO carbon "
                    "with a unique atom map in fixed_aldehyde_smiles and set aldehyde_carbon_atom_map."
                )
            ranks = Chem.CanonicalRankAtoms(aldehyde, includeAtomMaps=False)
            selected = min(sites, key=lambda site: ranks[site[0]])
        else:
            mapped = [atom.GetIdx() for atom in aldehyde.GetAtoms()
                      if atom.GetAtomMapNum() == aldehyde_carbon_atom_map]
            if aldehyde_carbon_atom_map <= 0 or len(mapped) != 1:
                raise ValueError("aldehyde_carbon_atom_map must identify one positive, unique atom map")
            selected = next((site for site in sites if site[0] == mapped[0]), None)
            if selected is None:
                raise ValueError("aldehyde_carbon_atom_map must identify a CHO carbon")

        self._carbon, self._oxygen, _ = selected
        for atom in aldehyde.GetAtoms():
            atom.SetAtomMapNum(0)
        self._aldehyde = aldehyde

    def build(self, monomer_smiles: str) -> COFFragment:
        monomer = Chem.MolFromSmiles(monomer_smiles)
        sites, _ = validate_triamine(monomer)
        ranks = Chem.CanonicalRankAtoms(monomer, includeAtomMaps=False)
        amine = min(sites, key=lambda idx: ranks[idx])
        for atom in monomer.GetAtoms():
            atom.SetAtomMapNum(0)

        nitrogen_idx = self._aldehyde.GetNumAtoms() + amine
        product = Chem.RWMol(Chem.CombineMols(self._aldehyde, monomer))
        nitrogen = product.GetAtomWithIdx(nitrogen_idx)
        nitrogen.SetNumExplicitHs(0)
        nitrogen.SetNoImplicit(True)
        product.AddBond(self._carbon, nitrogen_idx, Chem.BondType.DOUBLE)
        product.RemoveAtom(self._oxygen)
        Chem.SanitizeMol(product)

        monomer_counts = _group_counts(monomer)
        before = {name: count + monomer_counts[name] for name, count in self._aldehyde_counts.items()}
        after = _group_counts(product)
        if after != {"CHO": 3, "NH2": 2, "C=N": before["C=N"] + 1}:
            raise ValueError(f"Single imine condensation yielded unexpected functional groups: {after}")
        return COFFragment(
            monomer_smiles, Chem.MolToSmiles(product), self._carbon, self._oxygen, amine, before, after,
        )
