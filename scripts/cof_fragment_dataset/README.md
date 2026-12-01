# Reproduce the ReDD-COFFEE fragment dataset

Use the branch's CPU Python 3.12 environment and RDKit 2024.3.2. Run from the repository root. [Installation](../../docs/INSTALL.md)

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/cof_fragment_dataset/build_full_dataset.py
python scripts/cof_fragment_dataset/verify_generated_dataset.py
```

The first command downloads 565 pinned source files to `data/cof_fragment_pretraining/raw`, checks their manifest, extracts source structures, then generates, curates and grades finite products. The authors' supporting archive supplies original capped SBU graphs and extension sites. The parser uses those arrays and the authors' cap and site conventions. It reconstructs a precursor only for a supported terminal restoration. Materials Cloud and the publisher PDF were unavailable during the cloud build. [Source revision](https://github.com/jsdvos/SupportingInformation_ReDD-COFFEE_2023/tree/b4fe65bd4c9ab140450e5e61a8a7d81eed0135eb)

To repeat offline, extract the delivered `raw/` directory into the desired dataset root, keep its source manifest, and use `--offline`. Reinvoking the same command resumes committed batches in `intermediate/build.sqlite3`. Molecule and attempt order are independent of worker scheduling. Use a separate `--root` for changed chemistry or generation settings. Set `--workers` to match available CPU and memory. The checker uses disposable Linux child processes for the bounded exact RJT tests. `--skip-rl` can isolate the chemistry. Use `--rl-only` with the same generation settings to resume compatibility on a completed chemical export without rewriting its CSVs.

```sh
python scripts/cof_fragment_dataset/build_full_dataset.py --offline
python scripts/cof_fragment_dataset/build_full_dataset.py \
  --root /path/to/pilot --pilot --target-size 327 --attempt-limit 350
python scripts/cof_fragment_dataset/pilot_examples.py /path/to/pilot
```

The default cutoff is 120,000 selected canonical, isomeric SMILES from up to 132,000 validated unique candidates. Set `--target-size` for a different run. Both the pool and selection have a hard cap of 150,000. The default seed is 2026. All accepted products contain at least two original core instances, at least one modeled linkage, one connected component, and a source-site-derived open terminal group. The 160-heavy-atom size cap is applied before selection. An experimental collection would require separate evidence linking finite molecular products to synthesis. All generated records are labeled hypothetical.

The `cof_all_fragments.csv` file is the full unique pool. The `cof_unique_pretraining_100k_150k.csv` file is the selected chemical dataset, partitioned by core count in the dimers, trimers and oligomers tables. `cof_rl_compatible_fragments.csv` contains the exactly checked subset of that selection. The compatibility report also covers pool records outside the selection. Its inconclusive cases passed structural screening but exceeded the separate exact RJT budget. `--rl-max-aromatic-rings` changes the ring-count gate and rechecks compatibility without regenerating molecules.

For every accepted attempt, the reaction history and connection mapping tables link provenance to the unique molecule ID, including duplicate occurrences. Source site and CHK indices are zero-based. The canonical bond endpoints use parse atom order in the exported isomeric SMILES. Cross-SBU cuts and chemically new bonds are recorded separately. For example, the source boronate ester is split at C–B, whereas condensation makes B–O bonds. For symmetric three-arm rings, a fixed ordering gives one representative atom correspondence. Newly formed imines have unspecified E/Z geometry. Stereochemistry inferred within retained cores from source coordinates is preserved where the graph supports it.

Data derived from the supporting repository is shared under **CC BY-SA 4.0**. Keep its attribution and original source manifest. The pilot, reports and source metadata are checked into Git. The complete data archive and exact raw source bytes are distributed separately. [Authors and license](https://github.com/jsdvos/SupportingInformation_ReDD-COFFEE_2023/blob/b4fe65bd4c9ab140450e5e61a8a7d81eed0135eb/README.md) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

The CSV distributions are part of every build. For a summary plot, install the optional plotting dependency alongside the pinned NumPy and use `python scripts/cof_fragment_dataset/plot_distributions.py`.

```sh
uv pip install 'numpy==1.26.4' 'matplotlib==3.10.8'
python scripts/cof_fragment_dataset/plot_distributions.py
```
