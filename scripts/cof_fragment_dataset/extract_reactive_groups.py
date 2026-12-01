"""Record source-indexed product cuts and their terminal restorations."""
from dataclasses import asdict, dataclass

from rdkit import Chem

from build_reaction_library import RULES
from common import write_csv

TERMINALS = {
    "Aldehyde": ("O=C[*]", "[CX3H1](=[OX1])[#6]"),
    "PrimaryAmine": ("N[*]", "[NX3;H2;!$(N-C=O)]-[#6]"),
    "Hydrazide": ("NNC(=O)[*]", "[CX3](=[OX1])[NX3H1][NX3H2]"),
    "BoronicAcid": ("OB(O)[*]", "[#6][BX3]([OX2H])[OX2H]"),
    "Catechol": ("[*]c1ccc(O)c(O)c1[*]", "[c]([OX2H])[c][OX2H]"),
    "Nitrile": ("N#C[*]", "[#6][CX2]#[NX1]"),
    "CarboxylicAnhydride": ("O=C1OC(=O)c2ccccc12", "[#6](=[#8])[#8X2][#6](=[#8])"),
}


@dataclass(frozen=True)
class Port:
    site_index: int
    atom_index: int
    partner_atomic_number: int
    bond_order: str
    cap_atom_index: int
    remove_when_open: bool = False
    open_anchors: tuple = ()
    terminal_atoms: tuple = ()
    core_atoms: tuple = ()
    core_anchors: tuple = ()
    product_bonds: tuple = ()

    def to_dict(self):
        return asdict(self)


def exact(items, count, description):
    result = tuple(items)
    if len(result) != count:
        raise ValueError(f"Expected {count} {description}, found {len(result)}")
    return result


def make_port(mol, site, internal, role, linkage, is_junction):
    atoms = {a.GetIntProp("source_atom"): a for a in mol.GetAtoms()}
    idx = site["atom_index"]
    atom = atoms[idx]

    def src(a):
        return a.GetIntProp("source_atom")

    def neighbors(a, z=None, order=None):
        return tuple(
            src(n) for n in a.GetNeighbors()
            if src(n) in internal and (z is None or n.GetAtomicNum() == z)
            and (order is None or mol.GetBondBetweenAtoms(a.GetIdx(), n.GetIdx()).GetBondType() == order)
        )

    cap, = exact((n for n in atom.GetNeighbors() if src(n) not in internal), 1, "heavy cap neighbor")
    bond = mol.GetBondBetweenAtoms(atom.GetIdx(), cap.GetIdx())
    restoration = {}
    if not is_junction:
        if role == "Aldehyde":
            if linkage == "Imine":
                carbon = idx
                restoration["product_bonds"] = ()
            else:
                carbon, = exact(neighbors(atom, 6, Chem.BondType.DOUBLE), 1, "imine carbon")
                restoration.update(remove_when_open=True, product_bonds=((carbon, idx),))
            restoration.update(open_anchors=(carbon,), terminal_atoms=((8, "DOUBLE"),),
                               core_atoms=(idx,) if carbon == idx else (idx, carbon),
                               core_anchors=exact((j for j in neighbors(atoms[carbon], 6) if j != idx),
                                                  1, "parent core carbon"))
        elif role == "PrimaryAmine":
            if linkage == "Imine":
                if atom.GetAtomicNum() != 7:
                    raise ValueError("Expected primary amine source N")
                restoration.update(open_anchors=(idx,), core_atoms=(idx,),
                                   core_anchors=exact(neighbors(atom, 6), 1, "parent core carbon"))
            elif linkage == "Imide":
                if atom.GetAtomicNum() != 6 or cap.GetAtomicNum() != 7:
                    raise ValueError("Expected imide C–N split")
                restoration.update(open_anchors=(idx,), terminal_atoms=((7, "SINGLE"),),
                                   core_anchors=(idx,))
        elif role == "Hydrazide":
            carbon, = exact(neighbors(atom, 6), 1, "acyl carbon")
            oxygen, = exact(neighbors(atoms[carbon], 8, Chem.BondType.DOUBLE), 1, "acyl oxygen")
            restoration.update(open_anchors=(idx,), terminal_atoms=((7, "SINGLE"),),
                               core_atoms=(idx, carbon, oxygen), core_anchors=exact(
                                   neighbors(atoms[carbon], 6), 1, "parent core carbon"))
        elif role == "BoronicAcid":
            if atom.GetAtomicNum() != 6 or cap.GetAtomicNum() != 5:
                raise ValueError("Expected boronic acid source C–B cut")
            restoration.update(open_anchors=(idx,), terminal_atoms=((5, "SINGLE"), (8, "SINGLE"), (8, "SINGLE")),
                               core_anchors=(idx,))
        elif role == "Catechol":
            oxygens = exact(neighbors(atom, 8), 2, "boronate oxygen atoms")
            restoration.update(remove_when_open=True, open_anchors=oxygens,
                               core_atoms=(idx, *oxygens), core_anchors=tuple(
                                   exact(neighbors(atoms[i], 6), 1, "catechol aromatic carbon")[0] for i in oxygens),
                               product_bonds=tuple((idx, i) for i in oxygens))
        elif role == "CarboxylicAnhydride":
            carbons = exact(neighbors(atom, 6), 2, "imide carbonyl Cs")
            carbonyl_o = tuple(exact(neighbors(atoms[i], 8, Chem.BondType.DOUBLE), 1, "carbonyl oxygen")[0]
                               for i in carbons)
            aryl = tuple(exact(neighbors(atoms[i], 6), 1, "anhydride parent carbon")[0] for i in carbons)
            restoration.update(remove_when_open=True, open_anchors=carbons, terminal_atoms=((8, "SINGLE"),),
                               core_atoms=(idx, *carbons, *carbonyl_o), core_anchors=aryl,
                               product_bonds=tuple((idx, i) for i in carbons))
        elif role == "Nitrile":
            restoration.update(open_anchors=(idx,), terminal_atoms=((6, "SINGLE"), (7, "TRIPLE")),
                               core_anchors=(idx,))
        if not restoration:
            raise ValueError(f"No terminal restoration for {role} / {linkage}")
    return Port(site["site_index"], idx, cap.GetAtomicNum(), str(bond.GetBondType()), src(cap), **restoration)


def write_group_library(root, records, blocks):
    rows = []
    for record in records:
        block = blocks.get(record["sbu_id"])
        role = record["functional_role"]
        for site in record["connection_sites"]:
            port = block.ports[site["site_index"]] if block else None
            motif, smarts = TERMINALS.get(role, ("", ""))
            rows.append({
                "sbu_id": record["sbu_id"], "archive_core_id": record["archive_core_id"],
                "terminal_role": role, "linkage": record["source_linkage"], "site": site,
                "source_product_cut": port.to_dict() if port else None,
                "representative_motif_smiles": motif if port else None,
                "verification_smarts": smarts if port else None,
                "source": record["source_chk"],
                "status": "junction" if record["reaction_product_only"] else "restored" if port else "source only",
            })
    write_csv(root / "intermediate/reactive_group_library.csv", list(rows[0]), rows)
