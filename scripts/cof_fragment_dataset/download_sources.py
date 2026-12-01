"""Preserve exact inputs from a pinned authors' checkout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen
import subprocess
from zoneinfo import ZoneInfo

from common import ASSEMBLY, DATA, LICENSE, SOURCE_LICENSE_URL, SOURCE_REV, SBU_PATH, SUPPORT, prepare, read_json, sha256, write_json


def git(checkout, *args):
    return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()


def verify_sources(root):
    manifest = read_json(root / "raw/source_manifest.json")
    if manifest["git_revision"] != SOURCE_REV:
        raise ValueError("Wrong supporting information revision")
    if not manifest["files"]:
        raise ValueError("Empty source manifest")
    for entry in manifest["files"]:
        path = root / "raw" / entry["filename"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Source SHA256 mismatch for {path}")
    return manifest


def collect_sources(root, checkout=None):
    prepare(root)
    if (root / "raw/source_manifest.json").exists():
        return verify_sources(root)
    if checkout is not None and git(checkout, "rev-parse", "HEAD") != SOURCE_REV:
        raise ValueError(f"Pass a supporting checkout at {SOURCE_REV}")
    sbu_paths = Path(__file__).with_name("support_sbu_paths.txt").read_text().splitlines()
    paths = [str(SBU_PATH / f"{name}.{ext}") for name in sbu_paths for ext in ("chk", "sbu")]
    paths += ["README.md"] + [str(ASSEMBLY / "scripts" / file) for file in (
        "Construct.py", "Database.py", "ParametersCombination.py", "SBU.py", "Topology.py", "build_database.py",
    )]
    collected = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()

    def collect(name):
        relative = Path(name)
        output = root / "raw/support" / relative
        url = f"https://raw.githubusercontent.com/jsdvos/SupportingInformation_ReDD-COFFEE_2023/{SOURCE_REV}/{name}"
        output.parent.mkdir(parents=True, exist_ok=True)
        if checkout is not None:
            original = checkout / relative
            if git(checkout, "hash-object", "--no-filters", name) != git(checkout, "rev-parse", f"HEAD:{name}"):
                raise ValueError(f"Local source differs from the published Git object: {name}")
            raw = original.read_bytes()
        else:
            with urlopen(url, timeout=45) as source:
                raw = source.read()
        if output.exists() and output.read_bytes() != raw:
            raise ValueError(f"Existing source file differs: {output}")
        if not output.exists():
            output.write_bytes(raw)
        return {
            "url": url, "filename": f"support/{name}", "download_date": collected,
            "sha256": sha256(output), "license": LICENSE, "license_url": SOURCE_LICENSE_URL,
            "source_identifier": relative.stem if relative.is_relative_to(SBU_PATH) else name,
        }

    with ThreadPoolExecutor(max_workers=12) as pool:
        files = list(pool.map(collect, paths))
    manifest = {"git_revision": SOURCE_REV, "source": SUPPORT, "files": files}
    write_json(root / "raw/source_manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--support-checkout", type=Path)
    args = parser.parse_args()
    print(f"Verified {len(collect_sources(args.root, args.support_checkout)['files'])} original source files")
