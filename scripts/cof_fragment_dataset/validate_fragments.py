"""Validate finite chemical products and annotate canonical molecular records."""
from collections import Counter
from hashlib import sha256

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from assemble_cof_fragments import canonical_mapping, classify, mapped_bonds, product_from_candidate
from build_reaction_library import RULES
from common import REFERENCE, write_json
from extract_reactive_groups import TERMINALS
from generate_monomers import formula_counts

FIELDS = [
    "molecule_id", "smiles", "canonical_smiles", "number_of_building_blocks", "number_of_linkages",
    "building_block_ids", "linker_core_ids", "reaction_template_ids", "reaction_sequence",
    "connection_site_indices", "fragment_topology", "remaining_functional_groups",
    "experimental_or_hypothetical", "source", "molecular_weight", "heavy_atom_count",
    "aromatic_ring_count", "scaffold_id", "rdkit_valid", "heteroatom_composition", "formal_charge",
    "remaining_group_count", "scaffold_smiles", "original_sbu_ids", "precursor_smiles", "generation_stage",
]
WATER_LOSS = {"Imine": 1, "Hydrazone": 1, "Azine": 2, "BoronateEster": 2, "Imide": 1, "Boroxine": 3, "Triazine": 0}
PATTERNS = {name: Chem.MolFromSmarts(smarts) for name, (_, smarts) in TERMINALS.items()}


def check_candidate(candidate, heavy_limit):
    mol, terminals, cross, bonds, removed = product_from_candidate(candidate)
    real = [b for b in candidate.units if not b.junction]
    if len(real) < 2 or not bonds or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Product must be a connected multi-core fragment with a formed bond")
    if mol.GetNumHeavyAtoms() > heavy_limit:
        raise ValueError(f"Heavy atom count exceeds {heavy_limit}")
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ValueError("Product has an unsatisfied valence (radical electrons)")
    if Chem.GetFormalCharge(mol) != sum(Chem.GetFormalCharge(b.mol) for b in candidate.units):
        raise ValueError("Product changed the constituent formal charge")
    count = Counter(t["role"] for t in terminals)
    for group, n in count.items():
        if len(mol.GetSubstructMatches(PATTERNS[group])) < n:
            raise ValueError(f"Restored {group} motif missing from product")
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
    parsed = Chem.MolFromSmiles(canonical)
    if parsed is None or Chem.GetFormalCharge(parsed) != Chem.GetFormalCharge(mol):
        raise ValueError("Canonical isomeric SMILES round trip failed")
    links = sum(b.junction for b in candidate.units) if RULES[candidate.linkage][2] == 3 else len(cross)
    predicted_formula = Counter()
    for block in real:
        predicted_formula.update(block.formula)
    water = WATER_LOSS[candidate.linkage] * links
    predicted_formula.subtract({1: 2 * water, 8: water})
    if candidate.linkage == "Azine":
        predicted_formula.update({7: 2 * links, 1: 4 * links})
    if predicted_formula != formula_counts(parsed):
        raise ValueError("Element and hydrogen counts violate the condensation balance")
    ordering = canonical_mapping(mol, canonical)
    mapped_cross = mapped_bonds(mol, cross, removed, ordering)
    mapped_new = mapped_bonds(mol, bonds, removed, ordering)
    connection_rows = []
    for (i, p, j, q), canonical_bond in zip(candidate.connections, mapped_cross, strict=True):
        connection_rows.append({
            "from_instance": i, "from_sbu_id": candidate.units[i].id,
            "from_site": p, "from_chk_atom": candidate.units[i].ports[p].atom_index,
            "to_instance": j, "to_sbu_id": candidate.units[j].id,
            "to_site": q, "to_chk_atom": candidate.units[j].ports[q].atom_index,
            "canonical_bond": canonical_bond,
        })
    if RULES[candidate.linkage][2] == 3:
        sequence = []
        for i, block in enumerate(candidate.units):
            if block.junction:
                these = [c for c in connection_rows if i in (c["from_instance"], c["to_instance"])]
                sequence.append({"template_id": f"redd:{candidate.linkage}", "junction_instance": i,
                                 "product_junction_sbu_id": block.id, "source_site_joins": these})
    else:
        sequence = [{"template_id": f"redd:{candidate.linkage}", **c} for c in connection_rows]
    for step, edit in enumerate(sequence):
        width = len(mapped_new) // len(sequence)
        edit["canonical_new_bonds"] = mapped_new[width * step:width * (step + 1)]
    return {
        "molecule_id": "cof-" + sha256(canonical.encode()).hexdigest()[:24],
        "smiles": canonical, "canonical_smiles": canonical,
        "number_of_building_blocks": len(real), "number_of_linkages": links,
        "building_block_ids": [f"{b.id}:restored" for b in real],
        "linker_core_ids": [b.record["archive_core_id"] for b in real],
        "reaction_template_ids": [f"redd:{candidate.linkage}"] * links,
        "reaction_sequence": sequence, "connection_site_indices": connection_rows,
        "fragment_topology": classify(candidate.units, candidate.connections),
        "remaining_functional_groups": terminals,
        "experimental_or_hypothetical": "hypothetical",
        "source": real[0].record["source"],
        "heavy_atom_count": mol.GetNumHeavyAtoms(), "formal_charge": Chem.GetFormalCharge(mol),
        "remaining_group_count": len(terminals), "rdkit_valid": True,
        "original_sbu_ids": [b.id for b in candidate.units],
        "precursor_smiles": [b.precursor for b in real],
        "generation_stage": candidate.stage,
    }, parsed


def add_descriptors(row, mol):
    scaffold = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol), isomericSmiles=False)
    row.update({
        "molecular_weight": round(Descriptors.MolWt(mol), 5),
        "aromatic_ring_count": rdMolDescriptors.CalcNumAromaticRings(mol),
        "scaffold_smiles": scaffold,
        "scaffold_id": "murcko-" + sha256(scaffold.encode()).hexdigest()[:20],
        "heteroatom_composition": dict(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() not in (1, 6))),
    })
    return row


def analyze_reference(root):
    import io
    import logging
    from rdkit import rdBase

    messages = io.StringIO()
    handler = logging.StreamHandler(messages)
    logger = logging.getLogger("rdkit")
    logger.addHandler(handler)
    rdBase.LogToPythonLogger()
    try:
        mol = Chem.MolFromSmiles(REFERENCE)
    finally:
        logger.removeHandler(handler)
        rdBase.LogToCppStreams()
    error = "\n".join(line.split("] ", 1)[-1] for line in messages.getvalue().splitlines())
    stack = []
    for position, char in enumerate(REFERENCE, 1):
        if char == "(":
            stack.append(position)
        elif char == ")" and stack:
            stack.pop()
    row = {
        "smiles_as_supplied": REFERENCE, "rdkit_valid": mol is not None, "validation_error": error.strip(),
        "unmatched_open_parentheses_one_based": stack,
        "connected_components": None, "distinct_molecular_cores": None, "aromatic_ring_count": None,
        "nitrogen_atoms": None, "aldehydes": None, "primary_amines": None, "imine_bonds": None,
        "molecular_weight": None, "heavy_atom_count": None, "junction_tree_compatible": None,
    }
    if mol is not None:
        row.update(
            connected_components=len(Chem.GetMolFrags(mol)), aromatic_ring_count=rdMolDescriptors.CalcNumAromaticRings(mol),
            nitrogen_atoms=sum(a.GetAtomicNum() == 7 for a in mol.GetAtoms()),
            aldehydes=len(mol.GetSubstructMatches(PATTERNS["Aldehyde"])),
            primary_amines=len(mol.GetSubstructMatches(PATTERNS["PrimaryAmine"])),
            imine_bonds=len(mol.GetSubstructMatches(Chem.MolFromSmarts("[CX3H1]=[NX2]"))),
            molecular_weight=Descriptors.MolWt(mol), heavy_atom_count=mol.GetNumHeavyAtoms(),
        )
    write_json(root / "reports/reference_validation.json", row)
    return row
