"""Build and resume the source-derived COF fragment dataset."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from math import ceil
from multiprocessing import get_context
from pathlib import Path

from rdkit import DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

from analyze_fragments import summarize
from annotate_source_caps import annotate
from assemble_cof_fragments import enumerate_dimers, group_blocks, sampler, spec
from build_reaction_library import build
from common import DATA, ROOT, prepare, read_json, write_json
from deduplicate_fragments import add_result, export, identity, open_database
from download_sources import collect_sources, verify_sources
from extract_linker_cores import extract, write_core_index
from extract_reactive_groups import write_group_library
from generate_monomers import generate
from select_diverse_fragments import select
from validate_fragments import add_descriptors, analyze_reference, check_candidate
from validate_rl_vocabulary import check_dataset


def initialize(groups, settings):
    global GROUPS, SETTINGS, DIMERS, FP
    GROUPS, SETTINGS = groups, settings
    DIMERS = [] if settings["pilot"] else list(enumerate_dimers(groups))
    FP = rdFingerprintGenerator.GetMorganGenerator(
        radius=settings["fingerprint_radius"], fpSize=settings["fingerprint_bits"]
    )


def generate_attempt(attempt):
    candidate_spec = None
    try:
        if attempt < len(DIMERS):
            candidate = DIMERS[attempt]
        else:
            candidate = sampler(GROUPS, SETTINGS["random_seed"], attempt - len(DIMERS), SETTINGS["pilot"])
        candidate_spec = spec(candidate)
        row, mol = check_candidate(candidate, SETTINGS["heavy_atom_limit"])
        add_descriptors(row, mol)
        return attempt, candidate_spec, row, DataStructs.BitVectToBinaryText(FP.GetFingerprint(mol)), None
    except (ValueError, RuntimeError) as exc:
        return attempt, candidate_spec or {"attempt": attempt}, None, None, str(exc)


def generate_pool(db, groups, settings, workers):
    pool_size = min(settings["maximum_size"], ceil(settings["target_size"] * (1 if settings["pilot"] else 1.10)))
    attempts, = db.execute("SELECT coalesce(max(attempt)+1,0) FROM attempts").fetchone()
    current, = db.execute("SELECT count(*) FROM molecules").fetchone()
    next_notice = (current // 10000 + 1) * 10000
    if current >= pool_size:
        return
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=initialize,
                             initargs=(groups, settings)) as pool:
        while current < pool_size and attempts < settings["attempt_limit"]:
            end = min(attempts + 384, settings["attempt_limit"])
            results = list(pool.map(generate_attempt, range(attempts, end), chunksize=24))
            with db:
                for result in results:
                    attempts = result[0] + 1
                    current += add_result(db, *result)
                    if current >= pool_size:
                        break
            if current >= next_notice:
                print(f"{current:,} unique fragments after {attempts:,} attempts", flush=True)
                next_notice += 10000
    print(f"Generation ended with {current:,} unique fragments after {attempts:,} attempts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--support-checkout", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--target-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--attempt-limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--rl-only", action="store_true", help="Resume compatibility checks for an exported run.")
    parser.add_argument("--skip-rl", action="store_true", help="Stop after chemical outputs. Rerun for RJT analysis.")
    parser.add_argument("--rl-max-aromatic-rings", type=int, default=8)
    parser.add_argument("--vocab", type=Path, default=ROOT / "data/FORMAT_vocab.csv")
    args = parser.parse_args()
    root = args.root.resolve()
    prepare(root)
    settings = read_json(Path(__file__).with_name("defaults.json"))
    settings.update(pilot=args.pilot, rdkit_version=rdBase.rdkitVersion)
    if args.pilot:
        settings.update(target_size=210, attempt_limit=5000)
    if args.target_size is not None:
        settings["target_size"] = args.target_size
    if args.seed is not None:
        settings["random_seed"] = args.seed
    if args.attempt_limit is not None:
        settings["attempt_limit"] = args.attempt_limit
    if not 1 <= settings["target_size"] <= settings["maximum_size"] <= 150000:
        parser.error("Target must be positive and cannot exceed 150000")
    if args.workers < 1 or settings["attempt_limit"] < 1:
        parser.error("Workers and attempt limit must be positive")
    if args.rl_only and args.skip_rl:
        parser.error("--rl-only and --skip-rl are mutually exclusive")
    if args.offline or args.rl_only:
        verify_sources(root)
    else:
        collect_sources(root, args.support_checkout)
    build_identity = identity(root, settings)
    checkpoint = root / "intermediate/build.sqlite3"
    if args.rl_only and not checkpoint.is_file():
        parser.error("--rl-only requires a previously exported chemical run")
    db = open_database(checkpoint, build_identity)
    try:
        if args.rl_only:
            published = root / "processed/cof_unique_pretraining_100k_150k.csv"
            if not published.is_file() or not db.execute("SELECT 1 FROM selection LIMIT 1").fetchone():
                raise RuntimeError("--rl-only requires a previously exported chemical run")
        else:
            analyze_reference(root)
            records, molecules = extract(root)
            blocks = generate(root, records, molecules)
            write_core_index(root, records, blocks)
            write_group_library(root, records, blocks)
            annotate(root)
            build(root, records, blocks)
            groups = group_blocks(blocks)
            if not groups:
                raise RuntimeError("No verified source reaction pairs")
            write_json(root / "reports/run_configuration.json", build_identity)
            generate_pool(db, groups, settings, args.workers)
            n = select(db, settings["target_size"], settings["random_seed"])
            print(f"Exporting {n:,} selected fragments and complete provenance", flush=True)
            export(root, db)
        if not args.skip_rl:
            done = check_dataset(root, db, args.vocab.resolve(), args.workers, args.rl_max_aromatic_rings)
            print(f"RJT checked {done:,} fragments in total", flush=True)
        stats = summarize(root, db, settings["random_seed"], settings["target_size"], settings["minimum_size"])
        print(f"Selected {stats['selected']:,}; pool {stats['unique_pool']:,}; "
              f"RJT compatible {stats['rl_scope']['fully_compatible']:,}", flush=True)
    finally:
        db.close()


if __name__ == "__main__":
    main()
