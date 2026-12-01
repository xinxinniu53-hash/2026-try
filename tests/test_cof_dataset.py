import csv
import json
from pathlib import Path

import pytest
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/cof_fragment_dataset"))


def test_reference_is_rejected_without_repair(tmp_path, pipeline):
    from validate_fragments import analyze_reference

    (tmp_path / "reports").mkdir()
    result = analyze_reference(tmp_path)
    assert result["rdkit_valid"] is False
    assert result["unmatched_open_parentheses_one_based"] == [7]
    assert "extra open parentheses" in result["validation_error"]


def test_representative_pilot_reactions_are_connected_and_source_indexed(pipeline):
    from validate_fragments import PATTERNS

    path = ROOT / "data/cof_fragment_pretraining/pilot/inspected_representatives.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        examples = list(csv.DictReader(stream))
    assert {int(row["number_of_building_blocks"]) for row in examples} == {2, 3, 4, 5}
    assert {row["fragment_topology"] for row in examples} == {"linear", "branched", "multi-arm"}
    assert len({json.loads(row["reaction_template_ids"])[0] for row in examples}) == 7
    for row in examples:
        mol = Chem.MolFromSmiles(row["canonical_smiles"])
        assert len(Chem.GetMolFrags(mol)) == 1
        assert monomer_count(row) == int(row["number_of_building_blocks"])
        for terminal in json.loads(row["remaining_functional_groups"]):
            assert mol.HasSubstructMatch(PATTERNS[terminal["role"]])
        for step in json.loads(row["reaction_sequence"]):
            assert step["canonical_new_bonds"]
            for a, b, order in step["canonical_new_bonds"]:
                assert str(mol.GetBondBetweenAtoms(a, b).GetBondType()) == order
        assert row["experimental_or_hypothetical"] == "hypothetical"


def monomer_count(row):
    ids = json.loads(row["building_block_ids"])
    assert all(":restored" in value and "_11-" not in value for value in ids)
    return len(ids)


def test_dedup_retains_alternative_provenance_and_resume(tmp_path, pipeline):
    from deduplicate_fragments import add_result, open_database

    database = tmp_path / "test.sqlite3"
    db = open_database(database, {"seed": 2026})
    row = {
        "building_block_ids": ["a", "b"], "linker_core_ids": ["01", "02"],
        "original_sbu_ids": ["source-a", "source-b"], "precursor_smiles": ["CC", "CO"],
        "reaction_sequence": [{"source": "first"}], "connection_site_indices": [],
        "remaining_functional_groups": [], "canonical_smiles": "CCOC", "molecule_id": "test",
    }
    with db:
        assert add_result(db, 0, {"a": 1}, row, b"fingerprint", None)
        assert not add_result(db, 1, {"a": 2}, {**row, "reaction_sequence": [{"source": "second"}]},
                              b"fingerprint", None)
    db.close()

    db = open_database(database, {"seed": 2026})
    provenance = [json.loads(value) for value, in db.execute("SELECT provenance FROM attempts ORDER BY attempt")]
    assert db.execute("SELECT count(*) FROM molecules").fetchone()[0] == 1
    assert [r["reaction_sequence"][0]["source"] for r in provenance] == ["first", "second"]
    db.close()
    with pytest.raises(ValueError, match="settings or chemistry changed"):
        open_database(database, {"seed": 8})
