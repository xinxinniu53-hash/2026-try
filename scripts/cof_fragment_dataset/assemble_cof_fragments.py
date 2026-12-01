"""Assemble finite, source-indexed trees of COF building blocks."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations_with_replacement, product
import random

from rdkit import Chem

from build_reaction_library import RULES
from generate_monomers import finish, remove_atoms, restore_port, terminal_descriptor


@dataclass(frozen=True)
class Candidate:
    linkage: str
    units: tuple
    connections: tuple  # (left unit, left source site, right unit, right source site)
    stage: str


def compatible(left, lp, right, rp):
    if left.linkage != right.linkage or lp.bond_order != rp.bond_order:
        return False
    rule = RULES[left.linkage]
    if sorted((left.role, right.role)) != sorted(rule[:2]):
        return False
    if rule[2] == 3 and left.junction == right.junction:
        return False
    return (
        left.mol.GetAtomWithIdx(left.positions[lp.atom_index]).GetAtomicNum() == rp.partner_atomic_number
        and right.mol.GetAtomWithIdx(right.positions[rp.atom_index]).GetAtomicNum() == lp.partner_atomic_number
    )


def classify(units, connections):
    if any(b.junction for b in units):
        return "multi-arm"
    degrees = Counter(i for a, _, b, _ in connections for i in (a, b))
    return "branched" if max(degrees.values()) > 2 else "linear"


def choose_connection(units, connections, i, j, rng):
    used = {(a, p) for a, p, b, q in connections} | {(b, q) for a, p, b, q in connections}
    options = [
        (i, lp.site_index, j, rp.site_index)
        for lp in units[i].ports for rp in units[j].ports
        if (i, lp.site_index) not in used and (j, rp.site_index) not in used
        and compatible(units[i], lp, units[j], rp)
    ]
    if not options:
        raise ValueError("No compatible unused source-site pair")
    return rng.choice(options)


def group_blocks(blocks):
    groups = defaultdict(lambda: defaultdict(list))
    for block in sorted(blocks.values(), key=lambda b: b.id):
        groups[block.linkage][block.role].append(block)
    return {link: dict(roles) for link, roles in groups.items() if all(
        role in roles for role in RULES[link][:2]
    )}


def enumerate_dimers(groups):
    for linkage, roles in sorted(groups.items()):
        left, right, arity, *_ = RULES[linkage]
        if arity != 2:
            continue
        pairs = combinations_with_replacement(roles[left], 2) if left == right else product(roles[left], roles[right])
        for a, b in pairs:
            for ap, bp in product(a.ports, b.ports):
                if compatible(a, ap, b, bp):
                    yield Candidate(linkage, (a, b), ((0, ap.site_index, 1, bp.site_index),), "B")


def draw(groups, link, size, want_branch, rng, stage="C"):
    role1, role2, arity, *_ = RULES[link]
    units, edges = [], []
    roles = groups[link]
    if arity == 3:
        if size not in (3, 5):
            raise ValueError("Unsupported core count for complete three-arm junctions")
        units.append(rng.choice(roles[role2]))
        for _ in range(3):
            units.append(rng.choice(roles[role1]))
            edges.append(choose_connection(units, edges, 0, len(units) - 1, rng))
        if size == 5:
            eligible = [i for i in range(1, 4) if len(units[i].ports) > 1]
            parent = rng.choice(eligible)
            new_junction = len(units)
            units.append(rng.choice(roles[role2]))
            edges.append(choose_connection(units, edges, parent, new_junction, rng))
            for _ in range(2):
                units.append(rng.choice(roles[role1]))
                edges.append(choose_connection(units, edges, new_junction, len(units) - 1, rng))
    else:
        root_role = rng.choice((role1, role2))
        options = roles[root_role]
        if want_branch:
            options = [b for b in options if len(b.ports) >= 3]
            if not options:
                raise ValueError(f"No available three-port block for {root_role}")
        units.append(rng.choice(options))
        for j in range(1, size):
            indices = [0] if want_branch and j <= 3 else [j - 1]
            if want_branch and j > 3:
                counts = Counter(i for a, _, b, _ in edges for i in (a, b))
                indices = [i for i in range(1, j) if counts[i] < len(units[i].ports)]
                rng.shuffle(indices)
            for i in indices:
                partner_role = role2 if units[i].role == role1 else role1
                units.append(rng.choice(roles[partner_role]))
                try:
                    edges.append(choose_connection(units, edges, i, j, rng))
                    break
                except ValueError:
                    units.pop()
            else:
                raise ValueError("Unable to extend source topology")
    return Candidate(link, tuple(units), tuple(edges), stage)


def junction_new_bonds(block):
    """A fixed source-index ordering assigns one retained bond per ring precursor."""
    graph = defaultdict(list)
    for bond in block.mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        graph[a].append(b)
        graph[b].append(a)
    if len(graph) != 6 or any(len(neighbors) != 2 for neighbors in graph.values()):
        raise ValueError("Expected six-membered product junction")
    first = min(block.positions[p.atom_index] for p in block.ports)
    ring = [first, min(graph[first])]
    while len(ring) != 6:
        ring.append(next(v for v in graph[ring[-1]] if v != ring[-2]))
    return [(ring[i], ring[(i + 1) % 6]) for i in (1, 3, 5)]


def product_from_candidate(candidate):
    units, edges = candidate.units, candidate.connections
    mol = Chem.RWMol()
    offsets = []
    for b in units:
        offsets.append(mol.GetNumAtoms())
        mol.InsertMol(b.mol)
    available = {(i, p.site_index) for i, b in enumerate(units) for p in b.ports}
    terminal, cross, internal_new, removed = [], [], [], []
    reactive = tuple(tuple(b.ports) for b in units)
    for a, p, b, q in edges:
        left, right = reactive[a][p], reactive[b][q]
        if not compatible(units[a], left, units[b], right):
            raise ValueError("Incompatible original cap cuts")
        available.remove((a, p))
        available.remove((b, q))
        x = offsets[a] + units[a].positions[left.atom_index]
        y = offsets[b] + units[b].positions[right.atom_index]
        mol.AddBond(x, y, getattr(Chem.BondType, left.bond_order))
        cross.append((x, y, left.bond_order))
        if candidate.linkage == "Imine":
            internal_new.append((x, y))
        for unit, port in ((a, left), (b, right)):
            internal_new.extend((offsets[unit] + units[unit].positions[u],
                                 offsets[unit] + units[unit].positions[v]) for u, v in port.product_bonds)
    for i, block in enumerate(units):
        if block.junction:
            internal_new.extend((offsets[i] + u, offsets[i] + v) for u, v in junction_new_bonds(block))
    for i, j in sorted(available):
        block = units[i]
        if block.junction:
            raise ValueError("Product junction has an unfilled arm")
        port = block.ports[j]
        restore_port(mol, block, port, offsets[i], removed)
        terminal.append({"building_block_instance": i, **terminal_descriptor(block, port)})
    if not terminal:
        raise ValueError("No retained precursor functional groups")
    removed = sorted(set(removed))
    remove_atoms(mol, removed)
    finish(mol)
    return mol, terminal, cross, internal_new, removed


def canonical_mapping(mol, smiles):
    if not smiles or not mol.HasProp("_smilesAtomOutputOrder"):
        raise ValueError("Missing canonical atom order")
    indices = [int(i) for i in mol.GetProp("_smilesAtomOutputOrder").strip("[]").split(",") if i.strip()]
    if sorted(indices) != list(range(mol.GetNumAtoms())):
        raise ValueError("Invalid canonical atom permutation")
    return {idx: i for i, idx in enumerate(indices)}


def mapped_bonds(mol, bonds, removed, ordering):
    def new_index(i):
        if i in removed:
            raise ValueError("Reported linkage lost a bond endpoint")
        return i - sum(j < i for j in removed)
    result = []
    for a, b, *_ in bonds:
        i, j = new_index(a), new_index(b)
        bond = mol.GetBondBetweenAtoms(i, j)
        if bond is None:
            raise ValueError("Reported linkage bond missing in product")
        result.append([ordering[i], ordering[j], str(bond.GetBondType())])
    return result


def spec(candidate):
    return {"linkage": candidate.linkage, "units": [b.id for b in candidate.units],
            "connections": candidate.connections, "stage": candidate.stage}


def sampler(groups, seed, attempt, pilot=False):
    linkage = sorted(groups)
    rng = random.Random((seed << 40) + attempt)
    link = linkage[attempt % len(linkage)]
    size_cycle = (2, 3, 4, 4, 5) if pilot else (3, 3, 4, 4, 4, 4, 5, 5, 5, 5)
    size = size_cycle[(attempt // len(linkage)) % len(size_cycle)]
    if RULES[link][2] == 3:
        size = 3 if size <= 3 else 5
    return draw(groups, link, size, size >= 4 and rng.random() < 0.45, rng,
                stage="B" if size == 2 else "C")
