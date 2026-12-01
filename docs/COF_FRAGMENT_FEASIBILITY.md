# COF fragment feasibility

## Reference

RDKit 2024.03.2 rejects the reference as supplied with `SMILES Parse Error: extra open parentheses`. A scan of the original 92-character string locates the unmatched opening parenthesis at position 7 (one-based). There is no validated graph for reporting component, core, atom, functional-group, mass or junction-tree counts. The design target remains a connected aromatic and heteroaromatic oligomer with at least one COF linkage and reactive terminal positions.

## Evidence available before the pilot

The authors' supporting repository contains the original `*.chk` atom and connectivity arrays, corresponding `*.sbu` point-of-extension records, and the periodic assembly source. The extension record gives the force-field type and Cartesian coordinates. The authors match it to the nearest internal atom with the stated type and remove the force-field cap atoms whose labels end in `_term`. The connectivity arrays omit bond order and formal charge. An RDKit valence perception step on the full H-explicit capped graph can recover those fields for chemically consistent records. This inference must be labeled separately from the source arrays and rejected when perception or a source-edge check fails.

The published supplementary repository contains 34 archive identifiers, of which 30 are ordinary cores and four are reaction-product junctions. Preserve the archive identifiers and the README's mapping to manuscript identifiers. The source pairs equal linkage labels with complementary roles, except for azine, which joins two aldehyde-derived sides. Test matching both exported cap cuts for each finite join. Preserve all source site positions and distinguish graph site compatibility from periodic geometry optimization.

| Linkage | Feasibility based on sample source records |
| --- | --- |
| Imine | Aldehyde-side C and amine-side N are the original extension atoms. The CHK cap cuts give the same double bond on both sides. Restore a carbonyl O or the original primary amine on unused sites. |
| Acylhydrazone | The cap cuts place a single bond between the source imine-like terminal N and the source acyl NH. Unused sides require reversing this split to aldehyde and acylhydrazide respectively. |
| Azine | Both sides are aldehyde-derived and the capped CHK places the split at the central N–N bond. Restore aldehydes on unused sites. |
| Boronate ester | The boronic-acid SBU cuts at aryl C–B, leaving the cyclic boronate on its complementary product side. Verify both sides and reverse the B-containing split at unused sites. |
| Boroxine, triazine | The special `None_*` SBU is a product-only junction. Its arms need a complete set of three real cores before use. |
| Imide | The anhydride source PoE is N on the imide product, whereas the primary-amine source PoE is aryl C. The retained precursor is reconstructed by replacing the uncoupled imide N with an O bridge. |
| Ketoenamine, benzobisoxazole, borosilicate, borazine | Preserve raw records and source definitions. Generation is withheld because the unreacted terminal chemistry could not be established from the accessible evidence. |

The pinned repository has 279 SBU variants. All 279 capped CHK graphs were perceived and sanitized without error. Terminal restoration and product-cut checks admitted 180 variants across seven linkages, including two junction-only records. Imine and acylhydrazone each have 17 × 17 role-compatible core pairs before port symmetry. Boronate ester and imide have 17 × 13. Azine has 17 roles on each side with self-pairing. Boroxine and triazine have 17 and 16 original core options respectively for complete three-arm junctions. Stage B enumerates source-compatible dimers, and hundreds of thousands of four- and five-core choices are expected from these options before deduplication. An actual count depends on the number of recovered source variants and canonical symmetry. The pilot should contain dimers, trimers, linear oligomers and branched oligomers wherever the relevant roles are available. A target mix should reserve capacity for larger trees and lower-frequency linkages within a reasonable heavy-atom budget.

The current RJT vocabulary has 907 fragment tokens and limits of seven sites, eight neighbors and 50 nodes/actions. Aromatic or fused systems, nitrogens in new local environments, and boron-containing ring structures can be valid in RDKit and fail the current vocabulary or action space. Check decomposition, exact token membership, slot assignment, valence and reconstruction separately.

Materials Cloud and the RSC supplement returned HTTP proxy denials. The authors' supporting GitHub repository serves the SBU input records and source mappings under CC BY-SA 4.0. The available records describe optimized model clusters and periodic graph construction. They do not provide a finite, experimentally synthesized fragment collection. Derived finite products will be labeled hypothetical. Figures S1–S3 and the Materials Cloud archive metadata remain unavailable pending access.

- [Authors' supporting repository at the inspected commit](https://github.com/jsdvos/SupportingInformation_ReDD-COFFEE_2023/tree/b4fe65bd4c9ab140450e5e61a8a7d81eed0135eb)
- [Materials Cloud record](https://archive.materialscloud.org/record/2023.13)
- [RSC supplementary figures](https://www.rsc.org/suppdata/d3/ta/d3ta00470h/d3ta00470h1.pdf)
