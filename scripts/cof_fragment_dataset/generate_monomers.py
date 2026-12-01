"""Build precursor and cut-SBU molecules from validated source graphs."""
from collections import Counter
from dataclasses import dataclass

from rdkit import Chem

from build_reaction_library import RULES
from common import write_csv
from extract_reactive_groups import make_port


@dataclass
class Block:
    record: dict
    mol: Chem.Mol
    positions: dict
    ports: tuple
    precursor: str = ""
    core_smiles: str = ""
    formula: Counter | None = None

    @property
    def id(self):
        return self.record["sbu_id"]

    @property
    def role(self):
        return self.record["functional_role"]

    @property
    def linkage(self):
        return self.record["source_linkage"]

    @property
    def junction(self):
        return self.record["reaction_product_only"]


def formula_counts(mol):
    counts = Counter(a.GetAtomicNum() for a in mol.GetAtoms())
    counts[1] += sum(a.GetTotalNumHs() for a in mol.GetAtoms())
    return counts


def remove_atoms(mol, indices):
    for idx in sorted(set(indices), reverse=True):
        mol.RemoveAtom(idx)


def finish(mol):
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol


def add_atom(mol, element, parent, order):
    idx = mol.AddAtom(Chem.Atom(element))
    mol.AddBond(parent, idx, getattr(Chem.BondType, order))
    return idx


def restore_port(mol, block, port, offset, removals):
    """Restore one unused precursor port before product sanitization."""
    anchors = [block.positions[i] + offset for i in port.open_anchors]
    edits = port.terminal_atoms
    if port.remove_when_open:
        removals.append(block.positions[port.atom_index] + offset)
    if block.role in ("Catechol", "PrimaryAmine") and not edits:
        for j in anchors:
            mol.GetAtomWithIdx(j).SetNoImplicit(False)
        return
    if block.role == "CarboxylicAnhydride":
        oxygen = add_atom(mol, edits[0][0], anchors[0], edits[0][1])
        mol.AddBond(anchors[1], oxygen, Chem.BondType.SINGLE)
    elif block.role in ("BoronicAcid", "Nitrile"):
        parent = add_atom(mol, edits[0][0], anchors[0], edits[0][1])
        for element, order in edits[1:]:
            add_atom(mol, element, parent, order)
    else:
        for element, order in edits:
            add_atom(mol, element, anchors[0], order)


def terminal_descriptor(block, port):
    return {
        "source_site_index": port.site_index,
        "role": block.role,
        "source_anchor_atom_indices": list(port.open_anchors),
        "reconstructed_atoms": [list(x) for x in port.terminal_atoms],
    }


def prepare_block(record, full):
    internal = set(record["internal_atom_indices"])
    junction = record["reaction_product_only"]
    ports = tuple(make_port(full, site, internal, record["functional_role"],
                            record["source_linkage"], junction) for site in record["connection_sites"])
    base = Chem.RWMol(full)
    # Kekulizing before open-site edits permits RDKit to recompute aromaticity
    # for cases such as replacing imide N with the terminal anhydride O.
    Chem.Kekulize(base, clearAromaticFlags=True)
    base.RemoveAllConformers()
    remove_atoms(base, [a.GetIdx() for a in base.GetAtoms() if a.GetIntProp("source_atom") not in internal])
    positions = {a.GetIntProp("source_atom"): a.GetIdx() for a in base.GetAtoms()}
    if record["source_linkage"] == "Imine":
        # Directions attached to the old C=N force-field caps cannot define
        # the stereochemistry of a double bond between two new SBU instances.
        for port in ports:
            for bond in base.GetAtomWithIdx(positions[port.atom_index]).GetBonds():
                bond.SetBondDir(Chem.BondDir.NONE)
    block = Block(record, Chem.Mol(base), positions, ports)
    if not junction:
        precursor = Chem.RWMol(base)
        removals = []
        for port in ports:
            restore_port(precursor, block, port, 0, removals)
        remove_atoms(precursor, removals)
        finish(precursor)
        if len(Chem.GetMolFrags(precursor)) != 1 or any(a.GetNumRadicalElectrons() for a in precursor.GetAtoms()):
            raise ValueError("Restored precursor is disconnected or contains radicals")
        if Chem.GetFormalCharge(precursor) != Chem.GetFormalCharge(full):
            raise ValueError("Restoration changes formal charge")
        block.precursor = Chem.MolToSmiles(precursor)
        block.formula = formula_counts(precursor)
        core = Chem.RWMol(base)
        removals = []
        for port in ports:
            for index in port.core_anchors:
                dummy = add_atom(core, 0, positions[index], "SINGLE")
                core.GetAtomWithIdx(dummy).SetAtomMapNum(port.site_index + 1)
            removals.extend(positions[i] for i in port.core_atoms)
        remove_atoms(core, removals)
        finish(core)
        if len(Chem.GetMolFrags(core)) != 1:
            raise ValueError("Reconstructed core is disconnected")
        block.core_smiles = Chem.MolToSmiles(core)
    return block


def generate(root, records, molecules):
    blocks, rejected = {}, []
    for record in records:
        if record["source_linkage"] not in RULES or record["sbu_id"] not in molecules:
            continue
        try:
            block = prepare_block(record, molecules[record["sbu_id"]])
            blocks[block.id] = block
        except (ValueError, RuntimeError) as exc:
            rejected.append({"source_sbu_id": record["sbu_id"], "reason": str(exc)})
    fields = ["precursor_id", "source_sbu_id", "linker_core_id", "manuscript_core_id", "smiles",
              "functional_role", "source_linkage", "attachment_sites", "classification"]
    write_csv(root / "intermediate/generated_monomers.csv", fields, ({
        "precursor_id": f"{b.id}:restored", "source_sbu_id": b.id, "linker_core_id": b.record["archive_core_id"],
        "manuscript_core_id": b.record["manuscript_core_id"], "smiles": b.precursor, "functional_role": b.role,
        "source_linkage": b.linkage, "attachment_sites": [terminal_descriptor(b, p) for p in b.ports],
        "classification": "source-derived terminal restoration",
    } for b in blocks.values() if not b.junction))
    write_csv(root / "reports/precursor_rejections.csv", ["source_sbu_id", "reason"], rejected)
    return blocks
