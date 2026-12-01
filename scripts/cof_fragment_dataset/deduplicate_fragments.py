"""Persist canonical product identities and separate attempts and provenance."""
from hashlib import sha256
import json
import sqlite3

from common import encode, write_csv, read_json, sha256 as file_hash
from validate_fragments import FIELDS


def identity(root, settings):
    manifest = read_json(root / "raw/source_manifest.json")
    paths = ("assemble_cof_fragments.py", "build_reaction_library.py", "extract_linker_cores.py",
             "extract_reactive_groups.py", "generate_monomers.py", "validate_fragments.py")
    from pathlib import Path
    return {
        **settings,
        "source_revision": manifest["git_revision"],
        "source_content": sha256(encode([(f["filename"], f["sha256"]) for f in manifest["files"]]).encode()).hexdigest(),
        "chemistry_source_sha256": {p: file_hash(Path(__file__).with_name(p)) for p in paths},
    }


def open_database(path, settings):
    db = sqlite3.connect(path)
    db.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY CHECK (id=1), value TEXT);
        CREATE TABLE IF NOT EXISTS molecules (
            first_attempt INTEGER PRIMARY KEY, molecule_id TEXT UNIQUE NOT NULL,
            canonical_smiles TEXT UNIQUE NOT NULL, row TEXT NOT NULL, fingerprint BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS attempts (
            attempt INTEGER PRIMARY KEY, spec TEXT NOT NULL, molecule_id TEXT, reason TEXT, provenance TEXT,
            duplicate INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS selection (molecule_id TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS rl_checks (molecule_id TEXT PRIMARY KEY, result TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS rl_signature (value TEXT PRIMARY KEY);
    """)
    current = db.execute("SELECT value FROM settings").fetchone()
    payload = encode(settings)
    if current is not None and current[0] != payload:
        db.close()
        raise ValueError("Dataset settings or chemistry changed. Use a different --root to preserve the checkpoint.")
    if current is None:
        with db:
            db.execute("INSERT INTO settings VALUES (1, ?)", (payload,))
    return db


def add_result(db, attempt, candidate, row, fingerprint, rejection):
    if row is None:
        db.execute("INSERT INTO attempts VALUES (?, ?, NULL, ?, NULL, 0)",
                   (attempt, encode(candidate), rejection))
        return False
    cursor = db.execute(
        "INSERT INTO molecules VALUES (?, ?, ?, ?, ?) ON CONFLICT(canonical_smiles) DO NOTHING",
        (attempt, row["molecule_id"], row["canonical_smiles"], encode(row), fingerprint),
    )
    distinct = cursor.rowcount == 1
    provenance = {key: row[key] for key in (
        "building_block_ids", "linker_core_ids", "original_sbu_ids", "precursor_smiles",
        "reaction_sequence", "connection_site_indices", "remaining_functional_groups",
    )}
    db.execute("INSERT INTO attempts VALUES (?, ?, ?, NULL, ?, ?)",
               (attempt, encode(candidate), row["molecule_id"], encode(provenance), int(not distinct)))
    return distinct


def unique_rows(db, selection=False, where="1"):
    join = "JOIN selection USING(molecule_id)" if selection else ""
    return (json.loads(row) for row, in db.execute(
        f"SELECT row FROM molecules {join} WHERE {where} ORDER BY first_attempt"
    ))


def export(root, db):
    processed, intermediate = root / "processed", root / "intermediate"
    write_csv(processed / "cof_all_fragments.csv", FIELDS, unique_rows(db))
    write_csv(processed / "cof_unique_pretraining_100k_150k.csv", FIELDS, unique_rows(db, True))
    for name, op in (("dimers", "= 2"), ("trimers", "= 3"), ("oligomers", ">= 4")):
        write_csv(processed / f"cof_{name}.csv", FIELDS, unique_rows(
            db, True, f"json_extract(row, '$.number_of_building_blocks') {op}"
        ))
    write_csv(intermediate / "generated_fragment_candidates.csv",
              ["attempt_id", "source_candidate", "molecule_id", "status", "reason"],
              (dict(attempt_id=i, source_candidate=json.loads(spec), molecule_id=molecule,
                    status="rejected" if reason else "duplicate" if duplicate else "unique", reason=reason)
               for i, spec, molecule, reason, duplicate in db.execute(
                  "SELECT attempt, spec, molecule_id, reason, duplicate FROM attempts ORDER BY attempt"
              )))
    write_csv(processed / "cof_rejected_fragments.csv", ["attempt_id", "reason", "source_candidate"],
              (dict(attempt_id=i, reason=reason, source_candidate=json.loads(spec)) for i, reason, spec in db.execute(
                  "SELECT attempt, reason, spec FROM attempts WHERE reason IS NOT NULL ORDER BY attempt"
              )))
    write_csv(processed / "cof_duplicate_mapping.csv", ["attempt_id", "molecule_id", "first_attempt"],
              (dict(attempt_id=i, molecule_id=m, first_attempt=first) for i, m, first in db.execute(
                  "SELECT attempt, molecule_id, first_attempt FROM attempts JOIN molecules USING(molecule_id) "
                  "WHERE duplicate=1 ORDER BY attempt"
              )))
    write_csv(intermediate / "fragment_reaction_history.csv", [
        "attempt_id", "molecule_id", "building_block_ids", "linker_core_ids", "original_sbu_ids",
        "precursor_smiles", "reaction_sequence", "remaining_functional_groups",
    ], (dict(attempt_id=i, molecule_id=m, **json.loads(row)) for i, m, row in db.execute(
        "SELECT attempt, molecule_id, provenance FROM attempts WHERE molecule_id IS NOT NULL ORDER BY attempt"
    )))
    write_csv(intermediate / "fragment_connection_mapping.csv", [
        "attempt_id", "molecule_id", "from_instance", "from_sbu_id", "from_site", "from_chk_atom",
        "to_instance", "to_sbu_id", "to_site", "to_chk_atom", "canonical_bond",
    ], (dict(attempt_id=i, molecule_id=m, **connection) for i, m, row in db.execute(
        "SELECT attempt, molecule_id, provenance FROM attempts WHERE molecule_id IS NOT NULL ORDER BY attempt"
    ) for connection in json.loads(row)["connection_site_indices"]))
