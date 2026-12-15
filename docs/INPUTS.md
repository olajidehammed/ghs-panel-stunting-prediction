# Restricted input preparation

Keep all inputs locally in a private working copy. The code archive is not an unrestricted raw-data release. The original filenames below are required by the unmodified archived scripts.

| Relative path | Source or assembly |
| --- | --- |
| `NGA_2010_GHSP-W1_v03_M_CSV.zip` | Original Wave 1 CSV download |
| `files/GHSP_W2_W3_bundle.zip` | Original private bundle with the W2 and W3 CSV ZIPs as members; member names contain W2 and W3 |
| `GHS_Phase11_Results.zip` | Original private Phase 11 results archive, including WHO daily tables, hash manifest, corrected z-scores and primary outcome labels |
| `GHS_Phase11_Execution_Package.zip` | Original private Phase 11 execution archive, including baseline source extract |
| `GHS_Phase9_Adjudication.csv` | Extract this file from the original GHS_Phase9_Adjudication_Package.zip; restricted child-level data |
| `phase14/frozen_region_model.csv` | Extract from the original Phase 14 internal validation package; historical model input for Phase 15 |
| `phase16/make_reference.py` | Original private script containing transcribed WHO 2007 reference coefficients; not redistributed in this release pending confirmation of reference reuse terms |

Do not substitute unrelated survey versions. Archive contents must match those used for the submitted analysis. The code-only release does not reconstruct the earlier Phase 9–14 intermediate files from raw data; full upstream reconstruction would require separate recovery and audit of those pipelines. The original private archives must be retained securely. A third party cannot run the complete workflow from this repository and the public survey downloads alone.

WHO reference sources: [Child Growth Standards](https://www.who.int/tools/child-growth-standards), [2007 height-for-age](https://www.who.int/tools/growth-reference-data-for-5to19-years/indicators/height-for-age), [2007 weight-for-age](https://www.who.int/tools/growth-reference-data-for-5to19-years/indicators/weight-for-age-5to10-years). The archived Phase 11 helper specifies the exact WHO daily-table URLs. The original Phase 11 results archive includes the reference manifest and hashes checked by later scripts. The omitted Phase 16 reference script creates a local 96-row table with indicator, sex, month, L, M and S fields for ages 61–84 months and validates it against archived Phase 11 scores. Its original SHA-256 is 3ab76b5238c2cac29d383c848c2013af8bf2df5aac746b6a24969f65b63374fa.

The private runner checks that the omitted script matches the original checksum before using it. It writes individual-level data and predictions into phase15/ and phase16/. Keep these outputs private; never force-add ignored files. The audit script takes the Phase 16 directory and a separate output directory as arguments; the bootstrap may take time. It checks archived or newly generated predictions and is not a substitute for full reconstruction.
