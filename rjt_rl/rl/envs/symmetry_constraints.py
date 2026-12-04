"""Graph constraints for an RJT triamine monomer."""

from rdkit import Chem

from rjt_rl.rjt.assemble_mol import NodeMap

PRIMARY_AMINE = Chem.MolFromSmarts("[N;X3;H2;+0;!$(NC=[O,S,N])]-[#6]")
ALDEHYDE = Chem.MolFromSmarts("[C;X3;H1;+0](=[O;X1;H0])-[#6]")
_MAX_AUTOMORPHISMS = 4096


def graph_automorphisms(mol: Chem.Mol) -> tuple[tuple[int, ...], ...]:
    """Enumerate full graph mappings, without treating atom-map labels as chemistry."""
    graph = Chem.Mol(mol)
    for atom in graph.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.SanitizeMol(graph)
    matches = graph.GetSubstructMatches(
        graph, uniquify=False, useChirality=True, maxMatches=_MAX_AUTOMORPHISMS + 1,
    )
    if len(matches) > _MAX_AUTOMORPHISMS:
        raise ValueError("Molecular automorphism limit exceeded")
    return matches


def validate_triamine(mol: Chem.Mol) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Require an order-three automorphism that cycles the three amine nitrogens."""
    if mol is None or mol.GetNumAtoms() == 0 or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Expected one connected, valid triamine molecule")
    sites = tuple(site[0] for site in mol.GetSubstructMatches(PRIMARY_AMINE))
    if len(sites) != 3:
        raise ValueError(f"Expected exactly three primary NH2 groups, found {len(sites)}")
    if mol.HasSubstructMatch(ALDEHYDE):
        raise ValueError("Triamine must have no CHO groups so the product retains exactly three")

    mappings = graph_automorphisms(mol)
    first = sites[0]
    orbit = set(sites)
    for mapping in mappings:
        second = mapping[first]
        third = mapping[second]
        if {first, second, third} == orbit and all(
            mapping[mapping[mapping[i]]] == i for i in range(len(mapping))
        ):
            return sites, mappings
    raise ValueError("The three primary NH2 groups must be cycled by an order-three graph automorphism")


def validate_init_smiles(smiles: str) -> None:
    """Give a configuration error before constructing RL models or environments."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles != "random" else None
    try:
        validate_triamine(mol)
    except ValueError as exc:
        raise ValueError(f"Set trainer.init_smiles to your symmetric triamine monomer. {exc}") from exc


def map_retained_atoms(before: Chem.Mol, after: Chem.Mol, old_map: NodeMap, new_map: NodeMap) -> dict[int, int]:
    """Verify that decoding kept the previous molecular graph as an induced subgraph."""
    retained = {}
    for nid, node_atoms in old_map.items():
        for local, old in node_atoms.items():
            new = new_map[nid][local]
            if retained.setdefault(old, new) != new:
                raise ValueError("Decoding moved an existing RJT attachment")
    if len(retained) != before.GetNumAtoms() or len(set(retained.values())) != len(retained):
        raise ValueError("Decoding split or merged existing atoms")

    for old, new in retained.items():
        left = before.GetAtomWithIdx(old)
        right = after.GetAtomWithIdx(new)
        if (left.GetAtomicNum(), left.GetFormalCharge(), left.GetIsotope(), left.GetNumRadicalElectrons()) != (
            right.GetAtomicNum(), right.GetFormalCharge(), right.GetIsotope(), right.GetNumRadicalElectrons(),
        ):
            raise ValueError("Decoding changed an existing atom")

    retained_after = set(retained.values())
    expected = {
        (frozenset((retained[b.GetBeginAtomIdx()], retained[b.GetEndAtomIdx()])), b.GetBondType())
        for b in before.GetBonds()
    }
    actual = {
        (frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())), b.GetBondType())
        for b in after.GetBonds()
        if b.GetBeginAtomIdx() in retained_after and b.GetEndAtomIdx() in retained_after
    }
    if actual != expected:
        raise ValueError("Decoding changed bonds between existing atoms")
    return retained
