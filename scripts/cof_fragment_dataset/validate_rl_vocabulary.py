"""Evaluate the unchanged RJT decomposition, vocabulary and reconstruction."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import contextlib
import io
import json

from rdkit import Chem

from common import ROOT, encode, sha256 as file_hash, write_csv
from validate_fragments import FIELDS, PATTERNS

RL_FIELDS = [
    "molecule_id", "status", "rdkit_valid", "fully_compatible", "unsupported_atoms",
    "unsupported_functional_groups", "unsupported_nonring_tokens", "unsupported_ring_systems",
    "decomposition_failed", "exceeds_model_limits", "tree_nodes", "maximum_neighbors",
    "preprocessing_outcome", "reason",
]
RJT_ERRORS = (ValueError, RuntimeError, AssertionError, IndexError, KeyError, TypeError, AttributeError)


def initialize(vocab_file, max_aromatic_rings=8):
    from rjt_rl.rjt.vocab import load_vocab
    global VOCAB, MAX_AROMATIC_RINGS
    VOCAB = load_vocab(vocab_file)
    MAX_AROMATIC_RINGS = max_aromatic_rings


@lru_cache(maxsize=8192)
def tokenize(fragment_smiles):
    # Same normalization used by RDKitUtils2020.get_clique_mol and
    # MolTreeNode. Cache the result by the exact raw fragment SMILES.
    from rjt_rl.rjt.rdkit_utils import RDKitUtils2020
    fragment = Chem.MolFromSmiles(fragment_smiles, sanitize=False)
    cleaned = RDKitUtils2020.sanitize(RDKitUtils2020.copy_edit_mol(fragment).GetMol())
    if cleaned is None:
        raise ValueError(f"RJT could not sanitize clique {fragment_smiles}")
    return RDKitUtils2020.get_kekule_smiles(cleaned), cleaned.GetRingInfo().NumRings()


def verify_unchanged(send, smiles):
    from rjt_rl.rjt.assemble_mol import decode_mol
    from rjt_rl.rjt.chemutils import set_atommap
    from rjt_rl.rjt.mol_tree import MolTree
    from rjt_rl.utils.make_dataset import process_mol
    try:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                tree = MolTree(smiles)
                process_mol(tree.mol, no_brg_rings=True)
                tree.set_wid_and_valences(VOCAB)
                tree.setup_attach_sites()
        except RJT_ERRORS as exc:
            send.send(("rjt_preprocessing_failed", f"{type(exc).__name__}: {str(exc)[:600]}"))
            return
        try:
            decoded, _ = decode_mol(tree, strict_site_match=False, raise_all=True, require_nodemap=True)
            if decoded is None:
                send.send(("reconstruction_failed", "RJT decode returned no structure"))
                return
            set_atommap(decoded)
            if Chem.MolToSmiles(decoded, isomericSmiles=True) == smiles:
                send.send(("compatible", ""))
            else:
                send.send(("reconstruction_mismatch", "Decoded isomeric structure differs"))
        except RJT_ERRORS as exc:
            send.send(("reconstruction_failed", f"{type(exc).__name__}: {str(exc)[:600]}"))
    finally:
        send.close()


def exact_check(smiles):
    # A Python signal cannot interrupt RDKit's C++ resonance enumeration.
    # Isolate only screen-passing cases so an actual deadline is enforceable.
    ctx = get_context("fork")
    receive, send = ctx.Pipe(duplex=False)
    process = ctx.Process(target=verify_unchanged, args=(send, smiles))
    process.start()
    send.close()
    try:
        if not receive.poll(0.25):
            return "rjt_inconclusive", "timeout", "Unchanged RJT preprocessor exhausted the 250 ms check budget"
        try:
            status, reason = receive.recv()
        except EOFError:
            return "rjt_inconclusive", "worker_exit", "Exact checker exited without completing"
        return status, "completed", reason
    finally:
        receive.close()
        process.join(timeout=0.02)
        if process.is_alive():
            process.kill()
        process.join()
        process.close()


def check(item):
    from rjt_rl.rjt.consts import MAX_NB, MAX_SITES
    from rjt_rl.rjt.tree_decomp import tree_decomp
    from rjt_rl.rl.consts import MAX_ACTIONS
    from rjt_rl.utils.make_dataset import allowed_elems

    molecule_id, smiles = item
    row = dict.fromkeys(RL_FIELDS, "")
    row.update(molecule_id=molecule_id, rdkit_valid=True, fully_compatible=False,
               decomposition_failed=False, exceeds_model_limits=False, unsupported_atoms={},
               preprocessing_outcome="screened")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        row.update(status="invalid_smiles", rdkit_valid=False, reason="RDKit parse failed")
        return row
    try:
        row["unsupported_atoms"] = dict(Counter(a.GetSymbol() for a in mol.GetAtoms()
                                                  if a.GetSymbol() not in allowed_elems))
        Chem.Kekulize(mol)
        cliques, edges = tree_decomp(mol)
        limits = []
        row["tree_nodes"] = len(cliques)
        degrees = Counter(i for edge in edges for i in edge)
        row["maximum_neighbors"] = max(degrees.values(), default=0)
        if row["tree_nodes"] > MAX_ACTIONS:
            limits.append(f"more than {MAX_ACTIONS} tree nodes")
        if row["maximum_neighbors"] > MAX_NB:
            limits.append(f"more than {MAX_NB} neighbors")
        if any(len(clique) > MAX_SITES for clique in cliques):
            limits.append(f"token exceeds {MAX_SITES} attachable atom indices")
        if any(len(r) >= 8 for r in mol.GetRingInfo().AtomRings()):
            limits.append("pretraining ring size at least 8")
        row["exceeds_model_limits"] = bool(limits)
        missing = []
        for clique in cliques:
            frag = Chem.MolFragmentToSmiles(mol, clique, kekuleSmiles=True)
            token, rings = tokenize(frag)
            if token not in VOCAB.vmap:
                missing.append((token, rings, clique))
        row["unsupported_ring_systems"] = sorted({token for token, rings, _ in missing if rings})
        row["unsupported_nonring_tokens"] = sorted({token for token, rings, _ in missing if not rings})
        missing_atoms = {i for _, _, clique in missing for i in clique}
        row["unsupported_functional_groups"] = [
            name for name, pattern in PATTERNS.items()
            if missing_atoms and any(len(set(indices) & missing_atoms) >= 2
                                     for indices in mol.GetSubstructMatches(pattern))
        ]
        if row["unsupported_atoms"] or limits or missing:
            row["status"] = "unsupported"
            row["reason"] = "; ".join(limits + (["tokens absent from current vocabulary"] if missing else [])
                                      + (["elements excluded by current preprocessor"] if row["unsupported_atoms"] else []))
            return row
        aromatic = sum(all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
                       for ring in mol.GetRingInfo().AtomRings())
        if aromatic > MAX_AROMATIC_RINGS:
            row.update(status="rjt_inconclusive", preprocessing_outcome="resonance_budget",
                       reason=f"{aromatic} aromatic rings exceed exact checker budget {MAX_AROMATIC_RINGS}")
            return row
        status, outcome, reason = exact_check(smiles)
        row.update(status=status, preprocessing_outcome=outcome, reason=reason,
                   fully_compatible=status == "compatible", decomposition_failed=status == "decomposition_failed")
    except RJT_ERRORS as exc:
        message = str(exc)[:600]
        row.update(status="decomposition_failed", decomposition_failed=True,
                   exceeds_model_limits="Too many ring members" in message,
                   reason=f"{type(exc).__name__}: {message}")
    return row


def check_dataset(root, db, vocab, workers, max_aromatic_rings=8):
    dependency_paths = [Path(__file__), vocab, ROOT / "rjt_rl/rjt/tree_decomp.py",
                        ROOT / "rjt_rl/rjt/rdkit_utils.py", ROOT / "rjt_rl/utils/make_dataset.py",
                        ROOT / "rjt_rl/rjt/assemble_mol.py", ROOT / "rjt_rl/rjt/mol_tree_node.py"]
    signature = sha256(("".join(file_hash(path) for path in dependency_paths) + str(max_aromatic_rings)).encode()).hexdigest()
    current = db.execute("SELECT value FROM rl_signature").fetchone()
    if current is not None and current[0] != signature:
        with db:
            db.execute("DELETE FROM rl_checks")
            db.execute("DELETE FROM rl_signature")
    with db:
        db.execute("INSERT OR IGNORE INTO rl_signature VALUES (?)", (signature,))
    query = ("SELECT molecule_id, canonical_smiles FROM molecules LEFT JOIN rl_checks USING(molecule_id) "
             "WHERE rl_checks.molecule_id IS NULL ORDER BY first_attempt LIMIT 512")
    done = db.execute("SELECT count(*) FROM rl_checks").fetchone()[0]
    if db.execute(query).fetchone() is not None:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                                 initializer=initialize, initargs=(vocab, max_aromatic_rings)) as pool:
            while items := db.execute(query).fetchall():
                results = list(pool.map(check, items, chunksize=8))
                with db:
                    db.executemany("INSERT INTO rl_checks VALUES (?, ?)",
                                   ((row["molecule_id"], encode(row)) for row in results))
                done += len(results)
                if done % 8192 == 0:
                    print(f"RJT checked {done:,} fragments", flush=True)
    write_csv(root / "reports/rl_vocabulary_compatibility.csv", RL_FIELDS, (
        json.loads(r[0]) for r in db.execute(
            "SELECT result FROM rl_checks JOIN molecules USING(molecule_id) ORDER BY first_attempt"
        )
    ))
    write_csv(root / "processed/cof_rl_compatible_fragments.csv", FIELDS, (
        json.loads(r[0]) for r in db.execute("""
            SELECT row FROM molecules JOIN rl_checks USING(molecule_id) JOIN selection USING(molecule_id)
            WHERE json_extract(result,'$.fully_compatible') ORDER BY first_attempt
        """)
    ))
    return done
