"""Render and export a compact, auditable panel of pilot fragments."""
import argparse
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Draw

from common import DATA, read_csv, read_json, write_csv, write_json
from validate_fragments import FIELDS

EXAMPLES = (
    ("Imine", 2, "linear"), ("Hydrazone", 3, "linear"), ("Azine", 3, "linear"),
    ("BoronateEster", 4, "branched"), ("Imide", 2, "linear"), ("Triazine", 3, "multi-arm"),
    ("Boroxine", 5, "multi-arm"), ("Imine", 5, "branched"),
)


def make_panel(root, out):
    all_rows = list(read_csv(root / "processed/cof_unique_pretraining_100k_150k.csv"))
    out.mkdir(parents=True, exist_ok=True)
    chosen = []
    legends = []
    for name, size, topology in EXAMPLES:
        rows = [r for r in all_rows if f"redd:{name}" in r["reaction_template_ids"]
                and int(r["number_of_building_blocks"]) == size and r["fragment_topology"] == topology]
        if not rows:
            raise ValueError(f"No example for {name}, {size} cores, {topology}")
        row = min(rows, key=lambda value: int(value["heavy_atom_count"]))
        chosen.append(row)
        legends.append(f"{name} | {size} cores | {row['remaining_group_count']} open sites")
    write_csv(out / "inspected_representatives.csv", FIELDS, chosen)
    write_csv(out / "pilot_fragments.csv", FIELDS, all_rows)
    write_json(out / "pilot_metrics.json", read_json(root / "reports/dataset_statistics.json"))
    Draw.MolsToGridImage([Chem.MolFromSmiles(r["canonical_smiles"]) for r in chosen],
                        molsPerRow=2, subImgSize=(480, 300), legends=legends).save(
        out / "inspected_representatives.png"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=DATA / "pilot")
    args = parser.parse_args()
    make_panel(args.root, args.out)
