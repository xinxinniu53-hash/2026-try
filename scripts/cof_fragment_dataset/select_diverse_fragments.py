"""Select a reproducible scaffold- and topology-stratified subset."""
from collections import Counter, defaultdict
import math
import random

from rdkit import DataStructs


def select(db, target, seed):
    groups = defaultdict(list)
    for molecule, fp, size, topology, link, scaffold, cores, rings, heavy, weight, hetero, remaining in db.execute("""
        SELECT molecule_id, fingerprint, json_extract(row,'$.number_of_building_blocks'),
            json_extract(row,'$.fragment_topology'), json_extract(row,'$.reaction_template_ids[0]'),
            json_extract(row,'$.scaffold_id'), json_extract(row,'$.linker_core_ids'),
            json_extract(row,'$.aromatic_ring_count'), json_extract(row,'$.heavy_atom_count'),
            json_extract(row,'$.molecular_weight'), json_extract(row,'$.heteroatom_composition'),
            json_extract(row,'$.remaining_group_count')
        FROM molecules ORDER BY first_attempt
    """):
        import json
        composition = tuple(sorted(json.loads(hetero)))
        signature = tuple(sorted(json.loads(cores)))
        structure_bin = (rings // 3, heavy // 20, int(weight) // 200, composition, remaining // 2)
        groups[(size, topology, link)].append((molecule, fp, scaffold, signature, structure_bin))
    dimers = [i for k, group in groups.items() if k[0] == 2 for i, *_ in group]
    rng = random.Random(seed)
    rng.shuffle(dimers)
    ids = dimers[:target]
    remaining = target - len(ids)
    eligible = {key: values for key, values in groups.items() if key[0] != 2}
    available = sum(map(len, eligible.values()))
    if remaining and available:
        desired = min(remaining, available)
        exact = {key: desired * len(values) / available for key, values in eligible.items()}
        quotas = {key: math.floor(value) for key, value in exact.items()}
        missing = desired - sum(quotas.values())
        for key in sorted(quotas, key=lambda k: (-(exact[k] - quotas[k]), k))[:missing]:
            quotas[key] += 1
        for key, group in sorted(eligible.items()):
            quota = quotas[key]
            if quota == len(group):
                ids.extend(i for i, *_ in group)
                continue
            scaffolds = Counter(row[2] for row in group)
            core_counts = Counter(row[3] for row in group)
            shape_counts = Counter(row[4] for row in group)
            anchors = [DataStructs.CreateFromBinaryText(row[1]) for row in rng.sample(group, min(48, len(group)))]

            def score(row):
                molecule, bits, scaffold, core, shape = row
                max_sim = max(DataStructs.BulkTanimotoSimilarity(DataStructs.CreateFromBinaryText(bits), anchors))
                return (math.log1p(scaffolds[scaffold]) + math.log1p(core_counts[core])
                        + 0.35 * math.log1p(shape_counts[shape]) + 2 * max_sim, molecule)

            best = sorted(group, key=score)[:quota]
            ids.extend(i for i, *_ in best)
    with db:
        db.execute("DELETE FROM selection")
        db.executemany("INSERT INTO selection VALUES (?)", ((i,) for i in ids))
    return len(ids)
