"""Add exact modeled cap graphs for every source reactive-site record."""
from collections import defaultdict
import json

from common import read_csv, write_csv


def annotate(root):
    intermediate = root / "intermediate"
    rows = list(read_csv(intermediate / "reactive_group_library.csv"))
    records = {r["sbu_id"]: r for r in read_csv(intermediate / "original_sbus.csv")}
    cap_data = {}
    for source_id, record in records.items():
        internal = set(json.loads(record["internal_atom_indices"]))
        elements = json.loads(record["atomic_numbers"])
        types = json.loads(record["force_field_atom_types"])
        charges = json.loads(record["inferred_formal_charges"] or "{}")
        adjacency = defaultdict(list)
        bonds = json.loads(record["inferred_bond_orders"] or "[]")
        for a, b, order in bonds:
            adjacency[a].append((b, order))
            adjacency[b].append((a, order))
        for site in json.loads(record["connection_sites"]):
            index = site["atom_index"]
            boundary = [(index, j, order) for j, order in adjacency[index] if j not in internal]
            cap = set()
            frontier = [j for _, j, _ in boundary]
            while frontier:
                atom = frontier.pop()
                if atom in cap:
                    continue
                cap.add(atom)
                frontier.extend(j for j, _ in adjacency[atom] if j not in internal and j not in cap)
            cap_data[source_id, site["site_index"]] = {
                "boundary_bonds": boundary,
                "atomic_connectivity": [(a, b, order) for a, b, order in bonds if a in cap and b in cap],
                "atoms": [{"chk_atom": i, "atomic_number": elements[i], "force_field_type": types[i],
                           "inferred_formal_charge": charges.get(str(i), 0)} for i in sorted(cap)],
            }
    for row in rows:
        row["original_modeled_cap_graph"] = cap_data[row["sbu_id"], json.loads(row["site"])["site_index"]]
    write_csv(intermediate / "reactive_group_library.csv", list(rows[0]), rows)
    return len(rows)
