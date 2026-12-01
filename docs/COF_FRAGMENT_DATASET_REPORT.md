# ReDD-COFFEE finite fragment dataset

The chemical selection contains **120,000 unique finite fragments** from a pool of **132,000** RDKit-validated products. It includes 1,444 dimers, 15,841 trimers, 40,045 tetramers and 62,670 pentamers. The products include 57,982 linear, 32,654 branched and 29,364 multi-arm structures. All retain at least one terminal reactive group.

## Source and feasibility

The build uses 565 exact files from the authors' GitHub deposit at `b4fe65bd4c9ab140450e5e61a8a7d81eed0135eb`. The raw bytes were checked against the corresponding Git blob identifiers and recorded with SHA-256, source URL, record ID, acquisition date and CC BY-SA 4.0 attribution. The inputs include 279 original SBU pairs, 30 ordinary cores, four reaction-product-only junctions, 825 typed extension sites and the original assembly source. File names, cap flags, archive and manuscript IDs, Cartesian geometry and force-field partial charges remain traceable. [Source manifest](COF_SOURCE_MANIFEST.json) · [Feasibility report](COF_FRAGMENT_FEASIBILITY.md)

The CHK connectivity arrays supply the original graph edges. RDKit recovers bond order, aromaticity and formal charge on the explicit-H capped graphs using each cluster's integral net charge. Those properties are marked as inferred. Each generated join matches two source extension atoms identified by the authors' nearest-matching-type rule and agrees with the atomic number and bond order at both observed cap cuts. The raw library includes modeled cap graphs for all extension sites. Source design geometry is retained, and no periodic tiling or fully relaxed three-dimensional geometry is asserted for the finite products.

Materials Cloud and the publisher's PDF returned proxy denials. Figures S1–S3 and archive-specific metadata could not be checked. The user authorized continuing with the GitHub inputs. The available records are modeled SBU clusters and periodic assembly inputs. Every proposed finite product is labeled **hypothetical**. Stage A supplied zero documented synthesized finite products from the accessible material. [Authors' supporting repository](https://github.com/jsdvos/SupportingInformation_ReDD-COFFEE_2023/tree/b4fe65bd4c9ab140450e5e61a8a7d81eed0135eb)

RDKit rejected the supplied reference with `SMILES Parse Error: extra open parentheses`. The unmatched opening parenthesis is character 7, using one-based indexing. The string was preserved as supplied. Component, core, ring, atom, functional-group, mass and junction-tree metrics remain unavailable for that string. Its written description guided the use of connected aromatic or heteroaromatic cores and free terminal sites.

## Chemistry and provenance

The seven enabled rules are imine, acylhydrazone (`Hydrazone` in the source), azine, boronate ester, imide, boroxine and triazine. There were 178 valid reconstructed precursor variants and two source reaction-product junctions used only as complete three-arm linkage structures. Borosilicate, borazine, ketoenamine and benzobisoxazole records are retained in the source extracts. Their finite generation was held out because the terminal precursor definitions could not be independently established from the accessible source.

An unconsumed site is restored to its original precursor role, including aldehyde, primary amine, acylhydrazide, boronic acid, catechol, nitrile or anhydride. The validator checks stoichiometric element and hydrogen balance including condensation water or hydrazine, formal charge, absence of radicals, connectedness, terminal motif counts and canonical isomeric SMILES. It uses a 160-heavy-atom limit. It keeps atom types and formal charge through assembly. New imine double bonds have unspecified E/Z, since geometry on the original force-field cap does not establish stereochemistry between new core instances.

Stage B enumerates compatible source-derived dimer joins. Stage C samples connected three- to five-core arrangements within one documented linkage family at a time, with different core identities and site selections. A complete boroxine or triazine junction contributes one formed linkage and zero precursor cores. All alternative source reaction histories encountered during generation remain in the sidecars after canonical deduplication. Cross-SBU bonds are distinguished from chemically new bonds, since the force-field source may cut through a bond already present in a precursor. The symmetric three-arm atom mappings use one deterministic source-index correspondence. Molecular candidates can be screened for chemical graph consistency through these checks. Synthetic yields and three-dimensional feasibility require separate study.

## Pilot and reproducibility

The pilot evaluated 350 attempts and retained 327 distinct molecules. Eight representative dimers, trimers and larger fragments were inspected as RDKit drawings. The panel shows retained terminal groups, branching and complete product junctions. An independent check reparsed all 327 pilot rows and verified the reported new and inter-SBU canonical bond indices. A separate pilot rebuild using a different worker count produced byte-identical chemistry, reaction-history and connection-index CSV files. Three targeted tests covered the invalid reference, representative linkage and terminal mapping, and deduplication with multiple provenance records. [Pilot structures](../data/cof_fragment_pretraining/pilot/inspected_representatives.png)

The full run recovered from interruption at a committed SQLite batch boundary. Seed 2026 drives generation, diversity selection and the random-pair analysis. Stage C derives the per-attempt seed as `(2026 << 40) + attempt`, where `attempt` counts candidates after the dimer stage. Morgan fingerprints use radius 2 and 2048 bits. Selection retains dimers and allocates remaining slots by largest remainder across core-count/topology/linkage strata. Within a stratum it favors rare Murcko scaffolds, core signatures and combinations of size, mass, ring count, heteroatom types and remaining groups. It penalizes closeness to up to 48 seeded Tanimoto anchors. This procedure is an approximation to diversity selection across the full pairwise space.

An independent export check examined all 120,000 selected identities and revalidated canonical round trips and bond-index provenance on a seeded sample of 2,048 structures. More detailed distributions are supplied as CSVs. [Pipeline and reproduction](../scripts/cof_fragment_dataset/README.md)

## Chemical distribution

| Linkage family | Selected fragments |
| --- | ---: |
| Imine | 20,207 |
| Acylhydrazone | 18,115 |
| Azine | 18,153 |
| Boronate ester | 17,706 |
| Imide | 16,455 |
| Boroxine | 14,407 |
| Triazine | 14,957 |

Across 180,379 attempts, 18,601 exceeded the heavy-atom limit, 29,778 reproduced an earlier canonical structure and 132,000 were unique. The selection has 107,795 distinct Bemis–Murcko scaffolds. Median molecular weight is 1,529.727 Da and median heavy-atom count is 116. The heavy-atom range is 17–160. The 5th–95th percentile range is 66–154 heavy atoms. Among 20,000 seeded pairs, median Morgan Tanimoto similarity is 0.163, with 5th and 95th percentiles of 0.061 and 0.456. These statistics describe the chemical selection, whose larger members can exceed the existing policy's representation limits. [Distribution figure](COF_FRAGMENT_DISTRIBUTIONS.png)

## Compatibility with the existing RJT model

The unchanged RJT decomposition and vocabulary screened all **132,000** distinct products. The exact stage uses the current preprocessor, assigns source vocabulary IDs and valences, builds attachment slots, decodes the junction tree and compares canonical isomeric structures. The scan confirmed **82** compatible products in the pool, including **76** in the 120,000-molecule selection. The shipped pretraining subset contains those 76 selected products.

| Exclusive outcome | Full chemical pool | Selected dataset |
| --- | ---: | ---: |
| Exact RJT-compatible | 82 | 76 |
| Unsupported vocabulary, element or model limit | 55,917 | 51,246 |
| Junction-tree decomposition or clique construction failed | 66,025 | 60,103 |
| Exact RJT preprocessing failed | 330 | 268 |
| Inconclusive under the exact-check budget | 9,646 | 8,307 |
| **Total** | **132,000** | **120,000** |

The following independent flags can overlap. The current element allowlist excluded F and Si in 48,875 fragments, representing 121,664 fluorine atoms and 28,878 silicon atoms. There were 91,349 fragments with a model ring, site, neighbor or node limit flag and 18,979 with missing ring-system tokens. The overlap test between missing clique atoms and the seven known terminal SMARTS flagged zero unsupported terminal-group matches. It does not measure reaction coverage for molecules that fail decomposition.

For 7,450 screen-passing products, the exact checker deferred whole-molecule resonance enumeration above eight aromatic rings. Another 2,196 exact checks exhausted the 250 ms per-molecule process budget. These are inconclusive. The current RJT source can enumerate resonance combinations repeatedly during attachment processing. The checker enforces a hard child-process deadline so one structure cannot stall the pool. The measured boundary between completed and timed-out exact checks can vary with CPU and load. The reports preserve the separate reasons for each record. A tokenization regression also compared the cached screening path with the existing MolTree implementation on the pilot and obtained identical tokens for all 178 pilot structures that decomposed.

The full selection meets the chemical-corpus size target. The small exact-checked subset establishes the current RJT limit for this run. Compatibility was tested through reconstruction. Training performance is unmeasured. [Verified RJT subset](../data/cof_fragment_pretraining/published/cof_rl_compatible_fragments.csv) · [Machine-readable metrics](../data/cof_fragment_pretraining/published/dataset_statistics.json)

The complete archive contains the raw inputs, selected and full-pool chemistry, rejects, duplicate mappings, provenance, and molecule-level RJT outcomes. The SQLite checkpoint remains in the build directory. The archive's raw files support an offline rebuild with the scripts.
