"""Curate finite graph edits against the authors' capped SBU cuts."""
from collections import defaultdict
from pathlib import Path

from common import SOURCE_REV, SUPPORT, write_json

# Linkage labels are from *.sbu. Precursor restoration is distinct from
# splitting the documented product graph at the authors' extension sites.
RULES = {
    "Imine": ("Aldehyde", "PrimaryAmine", 2, "C=N", "H2O",
              "Aldehyde O and two primary-amine H"),
    "Hydrazone": ("Aldehyde", "Hydrazide", 2, "C=N-N-C(=O)", "H2O",
                  "Aldehyde O and two terminal acylhydrazide N-H"),
    "Azine": ("Aldehyde", "Aldehyde", 2, "C=N-N=C", "2 H2O",
              "Two aldehyde O and four hydrazine H"),
    "BoronateEster": ("BoronicAcid", "Catechol", 2, "B-O-C-C-O ring", "2 H2O",
                      "Two boronic acid OH and two catechol H"),
    "Imide": ("PrimaryAmine", "CarboxylicAnhydride", 2, "O=C-N-C=O ring", "H2O",
              "Anhydride bridge O and two primary-amine H"),
    "Boroxine": ("BoronicAcid", "None", 3, "B-O-B-O-B-O ring", "3 H2O",
                 "One boronic acid OH and one additional OH H per consumed site"),
    "Triazine": ("Nitrile", "Phenyl", 3, "1,3,5-triazine ring", "none",
                 "None, three nitriles supply the ring C and N atoms"),
}
UNRESOLVED = {
    "Benzobisoxazole": "Cyanohydrine label and fused ring require independent precursor confirmation",
    "Borosilicate": "Silicate reactant identity and finite terminal restoration are unverified",
    "Borazine": "Amine-borane precursor formal charge and terminal representation are unverified",
    "Ketoenamine": "The exact unreacted carbonyl precursor and tautomer rule are unverified",
}


def build(root, records, blocks):
    groups = defaultdict(lambda: defaultdict(list))
    for record in records:
        groups[record["source_linkage"]][record["functional_role"]].append(record["sbu_id"])
    result = {}
    for linkage, groups_by_role in sorted(groups.items()):
        row = {
            "template_id": f"redd:{linkage}", "source_linkage": linkage,
            "original_roles_and_sbu_ids": groups_by_role,
            "source_reference": (
                f"{SUPPORT}/blob/{SOURCE_REV}/DatabaseGeneration/StructureAssembly/scripts/SBU.py"
            ),
            "literature_reference": "De Vos et al., J. Mater. Chem. A, 2023, DOI 10.1039/D3TA00470H",
        }
        if linkage in RULES:
            first, second, arity, motif, byproduct, removed = RULES[linkage]
            row.update({
                "enabled": True, "roles": [first, second], "arity": arity,
                "product_linkage": motif, "idealized_byproduct": byproduct,
                "condensation_atoms_removed": removed, "formal_charge_change": 0,
                "required_valence": "Sanitize product with RDKit and enforce original cap-cut atoms and bond order",
                "geometry": "Use original typed nearest-atom extension sites without reuse. Three-arm product junctions use all three ports. Finite embedded geometry is not validated.",
                "additional_reagent": "hydrazine (azine linker precursor; no standalone SBU ID)" if linkage == "Azine" else None,
                "source_cuts_and_restoration": [
                    {"sbu_id": b.id, "role": b.role, "sites": [p.to_dict() for p in b.ports]}
                    for b in blocks.values() if b.linkage == linkage
                ],
            })
        else:
            row.update(enabled=False, reason=UNRESOLVED[linkage])
        result[linkage] = row
    write_json(root / "intermediate/reaction_templates.json", result)
    return result
