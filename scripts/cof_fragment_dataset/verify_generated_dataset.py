"""Verify the exported schema and a seeded sample of mapped product bonds."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from rdkit import Chem

from common import DATA, read_csv, write_json


def verify(root, seed, sample_size):
    main = root / "processed/cof_unique_pretraining_100k_150k.csv"
    molecules = set()
    sample = []
    rng = random.Random(seed)
    for i, row in enumerate(read_csv(main)):
        smiles = row["canonical_smiles"]
        if smiles in molecules:
            raise ValueError(f"Duplicate canonical identity at row {i + 2}")
        molecules.add(smiles)
        expected = "cof-" + hashlib.sha256(smiles.encode()).hexdigest()[:24]
        if row["molecule_id"] != expected or row["smiles"] != smiles:
            raise ValueError("Inconsistent molecule identity")
        if int(row["number_of_building_blocks"]) < 2 or int(row["number_of_linkages"]) < 1:
            raise ValueError("Monomer or unlinked structure in final dataset")
        if int(row["remaining_group_count"]) < 1 or row["rdkit_valid"] != "True":
            raise ValueError("Unvalidated product or product missing a terminal site")
        count = i + 1
        if count > 150000:
            raise ValueError("Exceeded 150000 structures")
        j = i if i < sample_size else rng.randrange(count)
        if j < sample_size:
            if i < sample_size:
                sample.append(row)
            else:
                sample[j] = row
    if not molecules:
        raise ValueError("Empty primary dataset")
    labels = Counter()
    for row in sample:
        smiles = row["canonical_smiles"]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.MolToSmiles(mol) != smiles:
            raise ValueError(f"Invalid round trip for {row['molecule_id']}")
        labels.update(json.loads(row["reaction_template_ids"]))
        sequence = json.loads(row["reaction_sequence"])
        new_bonds = [bond for step in sequence for bond in step["canonical_new_bonds"]]
        source_bonds = [step["canonical_bond"] for step in json.loads(row["connection_site_indices"])]
        if not new_bonds or not source_bonds:
            raise ValueError("Missing newly formed bond or original extension site mapping")
        for left, right, order in new_bonds + source_bonds:
            bond = mol.GetBondBetweenAtoms(left, right)
            if bond is None or str(bond.GetBondType()) != order:
                raise ValueError(f"Wrong canonical atom pair for {row['molecule_id']}")
    result = {
        "unique_primary_rows_verified": len(molecules),
        "sampled_structures_verified_against_rdkit": len(sample),
        "sampled_linkage_events": dict(sorted(labels.items())),
        "seed": seed,
    }
    write_json(root / "reports/independent_export_verification.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--sample-size", type=int, default=2048)
    args = parser.parse_args()
    print(verify(args.root, args.seed, args.sample_size))
