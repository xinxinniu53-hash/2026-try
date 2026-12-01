"""Shared I/O and fixed source identifiers for the COF dataset."""
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/cof_fragment_pretraining"
SUPPORT = "https://github.com/jsdvos/SupportingInformation_ReDD-COFFEE_2023"
SOURCE_REV = "b4fe65bd4c9ab140450e5e61a8a7d81eed0135eb"
ASSEMBLY = Path("DatabaseGeneration/StructureAssembly")
SBU_PATH = ASSEMBLY / "data/SBUs"
LICENSE = "CC BY-SA 4.0"
SOURCE_LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
MANUSCRIPT_IDS = dict(zip(range(28, 37), (26, 27, 28, 29, 30, 31, 32, 34, 33)))
REFERENCE = "Nc1ccc(c2cc(c3ccc(/N=C/c4cc(c5cnc(c6ncc(c7cc(C=O)cc(C=O)c7)cc6)cc5)cc3)cc(c8ccc(N)cc8)c2)cc1"


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def prepare(root):
    for sub in ("raw", "intermediate", "processed", "reports"):
        (root / sub).mkdir(parents=True, exist_ok=True)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, fields, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: encode(v) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})
    os.replace(tmp, path)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)
