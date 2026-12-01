"""Summarize chemical, scaffold, and RJT diversity reproducibly."""
from collections import Counter
import json
import random

from rdkit import DataStructs

from common import write_csv, write_json


def summarize(root, db, seed, target, minimum):
    counters = {key: Counter() for key in (
        "building_blocks", "formed_linkages", "remaining_groups", "terminal_roles", "aromatic_rings",
        "topology", "linkage_families", "heteroatoms", "scaffolds", "cores", "stages", "evidence",
        "mw_bin_100_da", "heavy_atom_bin_10", "rl_status",
    )}
    descriptors = {"molecular_weight": [], "heavy_atom_count": []}
    fps = []
    for fp, row, rl in db.execute("""
        SELECT fingerprint, row, result FROM molecules JOIN selection USING(molecule_id)
        LEFT JOIN rl_checks USING(molecule_id) ORDER BY first_attempt
    """):
        row = json.loads(row)
        counters["building_blocks"][row["number_of_building_blocks"]] += 1
        counters["formed_linkages"][row["number_of_linkages"]] += 1
        counters["remaining_groups"][row["remaining_group_count"]] += 1
        counters["terminal_roles"].update(t["role"] for t in row["remaining_functional_groups"])
        counters["aromatic_rings"][row["aromatic_ring_count"]] += 1
        counters["topology"][row["fragment_topology"]] += 1
        counters["linkage_families"][row["reaction_template_ids"][0]] += 1
        counters["heteroatoms"].update(row["heteroatom_composition"])
        counters["scaffolds"][row["scaffold_id"]] += 1
        counters["cores"].update(row["linker_core_ids"])
        counters["stages"][row["generation_stage"]] += 1
        counters["evidence"][row["experimental_or_hypothetical"]] += 1
        counters["mw_bin_100_da"][int(row["molecular_weight"]) // 100 * 100] += 1
        counters["heavy_atom_bin_10"][row["heavy_atom_count"] // 10 * 10] += 1
        counters["rl_status"]["unrun" if rl is None else json.loads(rl)["status"]] += 1
        for key in descriptors:
            descriptors[key].append(row[key])
        fps.append(fp)
    count = len(fps)
    rng = random.Random(seed)
    tanimoto = Counter()
    similarities = []
    if count > 1:
        for _ in range(min(20000, count * 10)):
            a, b = (DataStructs.CreateFromBinaryText(fps[i]) for i in rng.sample(range(count), 2))
            value = DataStructs.TanimotoSimilarity(a, b)
            tanimoto[min(int(20 * value), 20)] += 1
            similarities.append(value)
    def quantiles(numbers):
        if not numbers:
            return {}
        values = sorted(numbers)
        return {p: values[round((len(values) - 1) * q)] for p, q in (
            ("min", 0), ("p05", .05), ("median", .5), ("p95", .95), ("max", 1)
        )}
    flat_counts = {key: dict(value) for key, value in counters.items() if key != "scaffolds"}
    stats = {
        "selected": count, "target": target, "minimum": minimum, "meets_minimum": count >= minimum,
        "unique_pool": db.execute("SELECT count(*) FROM molecules").fetchone()[0],
        "attempts": db.execute("SELECT count(*) FROM attempts").fetchone()[0],
        "duplicates": db.execute("SELECT count(*) FROM attempts WHERE duplicate").fetchone()[0],
        "rejected": dict(db.execute("SELECT reason, count(*) FROM attempts WHERE reason IS NOT NULL GROUP BY reason")),
        "scaffold_count": len(counters["scaffolds"]), "scaffolds_seen_once": sum(n == 1 for n in counters["scaffolds"].values()),
        "mean_pairwise_tanimoto": sum(similarities) / len(similarities) if similarities else None,
        "tanimoto_pairwise_quantiles": quantiles(similarities), "sampled_tanimoto_pairs": len(similarities),
        "descriptor_quantiles": {key: quantiles(values) for key, values in descriptors.items()},
        "distributions": flat_counts,
    }
    # Independent issue counts are mutually nonexclusive.
    names = ("tested", "fully_compatible", "unsupported_ring_systems", "unsupported_functional_groups",
             "decomposition_failures", "exceed_model_limits")
    values = db.execute("""
        SELECT count(*), sum(json_extract(result,'$.fully_compatible')),
          sum(CASE WHEN json_type(result,'$.unsupported_ring_systems')='array'
                   THEN json_array_length(result,'$.unsupported_ring_systems') > 0 ELSE 0 END),
          sum(CASE WHEN json_type(result,'$.unsupported_functional_groups')='array'
                   THEN json_array_length(result,'$.unsupported_functional_groups') > 0 ELSE 0 END),
          sum(json_extract(result,'$.decomposition_failed')), sum(json_extract(result,'$.exceeds_model_limits'))
        FROM rl_checks
    """).fetchone()
    stats["rl_scope"] = {key: n or 0 for key, n in zip(names, values, strict=True)}
    unsupported, atom_total = 0, Counter()
    problematic_groups, problematic_rings, outcomes, statuses = Counter(), Counter(), Counter(), Counter()
    for payload, in db.execute("SELECT result FROM rl_checks"):
        row = json.loads(payload)
        if row["unsupported_atoms"]:
            unsupported += 1
            atom_total.update(row["unsupported_atoms"])
        problematic_groups.update(row["unsupported_functional_groups"] or [])
        problematic_rings.update(row["unsupported_ring_systems"] or [])
        outcomes[row["preprocessing_outcome"]] += 1
        statuses[row["status"]] += 1
    stats["rl_scope"].update(
        fragments_with_unsupported_atoms=unsupported, unsupported_atoms=dict(atom_total),
        unsupported_groups_by_name=dict(problematic_groups), unsupported_rings_by_token=dict(problematic_rings),
        statuses=dict(statuses), exact_check_outcomes=dict(outcomes),
    )
    write_json(root / "reports/dataset_statistics.json", stats)
    write_csv(root / "reports/tanimoto_distribution.csv", ["bin_lower", "count"],
              ({"bin_lower": i / 20, "count": tanimoto[i]} for i in range(21)))
    write_csv(root / "reports/scaffold_distribution.csv", ["scaffold_id", "count"], (
        {"scaffold_id": i, "count": n} for i, n in counters["scaffolds"].most_common()
    ))
    write_csv(root / "reports/distributions.csv", ["metric", "bin", "count"], (
        {"metric": metric, "bin": name, "count": n}
        for metric, values in flat_counts.items() for name, n in sorted(values.items())
    ))
    return stats
