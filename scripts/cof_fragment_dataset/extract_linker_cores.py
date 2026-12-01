"""Parse CHK arrays and SBU extension site records with source indices."""
from collections import defaultdict
import math
from pathlib import Path
import re

from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

from common import LICENSE, MANUSCRIPT_IDS, SBU_PATH, SOURCE_REV, SUPPORT, write_csv

BOHR_TO_ANGSTROM = 0.529177210903


def read_chk(path):
    content = path.read_text(encoding="ascii")
    headers = list(re.finditer(r"^(\w+)\s+kind=(\w+)\s+(\S+)[ \t]*$", content, re.M))
    result = {}
    for i, match in enumerate(headers):
        key, kind, shape = match.groups()
        cast = {"fltar": float, "intar": int, "strar": str}.get(kind)
        if cast is None:
            continue
        end = headers[i + 1].start() if i + 1 < len(headers) else len(content)
        values = [cast(token) for token in content[match.end():end].split()]
        sizes = [int(s) for s in shape.split(",")]
        if len(values) != math.prod(sizes):
            raise ValueError(f"Invalid shape {shape} for {key} in {path.name}")
        result[key] = values if len(sizes) == 1 else [
            values[j:j + sizes[1]] for j in range(0, len(values), sizes[1])
        ]
    return result


def read_sbu(path, sbu_root):
    chk = read_chk(path.with_suffix(".chk"))
    lines = path.read_text(encoding="ascii").splitlines()
    role, linkage = lines[0].strip().split("_")
    center = [float(i) for i in lines[1].split()]
    atom_types = [chk["ffatypes"][i] for i in chk["ffatype_ids"]]
    coords = [[v * BOHR_TO_ANGSTROM for v in xyz] for xyz in chk["pos"]]
    internal = [i for i, name in enumerate(atom_types) if not name.endswith("_term")]
    source_id = path.stem
    core = int(path.parent.parent.name)
    ports = []
    for slot, line in enumerate(lines[3:3 + int(lines[2])]):
        atom_type, *xyz = line.split()
        position = [float(v) for v in xyz]
        atom_index = min((i for i in internal if atom_types[i] == atom_type),
                         key=lambda i: math.dist(coords[i], position))
        ports.append({"site_index": slot, "atom_index": atom_index,
                      "force_field_type": atom_type, "position_angstrom": position,
                      "distance_to_atom_angstrom": math.dist(coords[atom_index], position)})
    if len(ports) != int(lines[2]) or len({p["atom_index"] for p in ports}) != len(ports):
        raise ValueError(f"Unexpected extension-site count in {source_id}")
    return {
        "sbu_id": source_id, "archive_core_id": f"{core:02d}",
        "manuscript_core_id": f"{MANUSCRIPT_IDS.get(core, core):02d}",
        "archive_termination_id": source_id.split("_", 1)[1],
        "manuscript_termination_id": {"03-12": "03-07", "12-12": "09-07"}.get(
            source_id.split("_", 1)[1], source_id.split("_", 1)[1]),
        "functional_role": role, "source_linkage": linkage, "reaction_product_only": source_id.split("_", 1)[1].startswith("11-"),
        "source_sbu": (SBU_PATH / path.relative_to(sbu_root)).as_posix(),
        "source_chk": (SBU_PATH / path.with_suffix(".chk").relative_to(sbu_root)).as_posix(),
        "center_angstrom": center, "connection_sites": ports, "number_of_connection_sites": len(ports),
        "atomic_numbers": chk["numbers"], "atomic_connectivity": chk["bonds"], "coordinates_angstrom": coords,
        "force_field_atom_types": atom_types, "force_field_partial_charges": chk["charges"],
        "internal_atom_indices": internal, "source": SUPPORT + "/tree/" + SOURCE_REV, "license": LICENSE,
    }


def perceive_cluster(record):
    """Use the recorded edges directly. The CHK has no bond orders."""
    mol = Chem.RWMol()
    coords = record["coordinates_angstrom"]
    conformer = Chem.Conformer(len(coords))
    for idx, (number, xyz) in enumerate(zip(record["atomic_numbers"], coords, strict=True)):
        atom = Chem.Atom(number)
        atom.SetIntProp("source_atom", idx)
        mol.AddAtom(atom)
        conformer.SetAtomPosition(idx, xyz)
    mol.AddConformer(conformer)
    for begin, end in record["atomic_connectivity"]:
        mol.AddBond(begin, end, Chem.BondType.SINGLE)
    charge_sum = sum(record["force_field_partial_charges"])
    charge = round(charge_sum)
    if abs(charge_sum - charge) > 0.025:
        raise ValueError(f"Nonintegral cluster charge {charge_sum:.5g}")
    rdDetermineBonds.DetermineBondOrders(mol, charge=charge, embedChiral=False)
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    if mol.GetNumBonds() != len(record["atomic_connectivity"]) or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Perceived cluster connectivity changed or is disconnected")
    if sum(a.GetFormalCharge() for a in mol.GetAtoms()) != charge:
        raise ValueError("Perceived charge does not match the source cluster charge")
    return mol


def extract(root):
    sbu_root = root / "raw/support" / SBU_PATH
    paths = sorted(sbu_root.rglob("*.sbu"))
    if not paths:
        raise RuntimeError(f"No source SBU files in {sbu_root}")
    records = []
    molecules = {}
    for path in paths:
        record = read_sbu(path, sbu_root)
        try:
            mol = perceive_cluster(record)
            heavy = Chem.RemoveHs(mol)
            record.update({
                "inferred_capped_smiles": Chem.MolToSmiles(heavy),
                "inferred_bond_orders": [
                    [b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetBondType())] for b in mol.GetBonds()
                ],
                "inferred_aromatic_atoms": [a.GetIdx() for a in mol.GetAtoms() if a.GetIsAromatic()],
                "inferred_formal_charges": {a.GetIdx(): a.GetFormalCharge() for a in mol.GetAtoms() if a.GetFormalCharge()},
                "perception_error": "",
            })
            molecules[record["sbu_id"]] = heavy
        except (ValueError, RuntimeError) as exc:
            record["perception_error"] = str(exc)
        records.append(record)
    fields = list(dict.fromkeys(key for record in records for key in record))
    write_csv(root / "intermediate/original_sbus.csv", fields, records)
    return records, molecules


def write_core_index(root, records, blocks):
    variants = defaultdict(list)
    for record in records:
        variants[record["archive_core_id"]].append(record)
    rows = []
    for core_id, entries in sorted(variants.items()):
        representative = entries[0]
        supported = [b for b in blocks.values() if b.record["archive_core_id"] == core_id]
        example = supported[0] if supported else None
        geometry = [{
            "sbu_id": r["sbu_id"], "center_angstrom": r["center_angstrom"],
            "sites": r["connection_sites"],
        } for r in entries]
        rows.append({
            "archive_core_id": core_id, "manuscript_core_id": representative["manuscript_core_id"],
            "reaction_product_only": all(r["reaction_product_only"] for r in entries),
            "source_sbu_ids": [r["sbu_id"] for r in entries], "geometry": geometry,
            "number_of_connection_sites": representative["number_of_connection_sites"],
            "representative_annotated_core_smiles": example.core_smiles if example else "",
            "representative_core_sbu_id": example.id if example else "",
            "source_reconstruction": "supported labelled core extraction" if example else "original product SBU graph in original_sbus.csv",
            "source": representative["source"], "license": LICENSE,
        })
    write_csv(root / "intermediate/original_linker_cores.csv", list(rows[0]), rows)
    return rows
