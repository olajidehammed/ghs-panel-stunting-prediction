# Nigeria GHS-Panel | Longitudinal childhood stunting prediction

**Public research code archive | December 2026**

A retrospective longitudinal prediction-modelling study of the Nigeria General Household Survey Panel (GHS-Panel), using Waves 1–3. The study compares geographical benchmarks with child anthropometry and household contextual predictors using penalised logistic regression and shallow random forests. It evaluates discrimination, calibration, grouped cross-validation, sensitivity analyses and earlier-period transportability.

**Author:** Olajide Hammed Abolade, Department of Human Nutrition and Dietetics, University of Ibadan. [ORCID 0009-0008-9834-7358](https://orcid.org/0009-0008-9834-7358).

## Research status and scope

- The associated manuscript is under journal consideration. This is a research code archive, not a published paper or clinical screening tool.
- Phase 16 is the final expanded development analysis. Phase 15 constructs the earlier-period ledger; its historical model evaluation is retained for provenance and does not represent the final model.
- Seven original analysis scripts are preserved byte-for-byte; source integrity can be checked against the archived SHA-256 hashes.
- The original WHO 2007 reference preparation script is withheld because it embeds third-party reference-table coefficients. Its expected checksum and source are documented in [input preparation](docs/INPUTS.md).
- No participant-level data, individual predictions, fitted model artifacts, or unpublished manuscript files are distributed.
- Full reproduction requires private upstream research intermediates and the omitted reference script. This repository alone is not a complete raw-data-to-results release.

## Repository structure

| Path | Purpose |
| --- | --- |
| `phase11/` | WHO daily LMS reader and scoring helper |
| `phase15/` | Earlier-period cohort reconstruction and historical evaluation |
| `phase16/` | Final cohort reconstruction, nested grouped modelling, fixed-penalty sensitivities and frozen benchmark assessment |
| `audit/` | Outcome, metric and conditional bootstrap verification |
| `docs/` | Data dependencies, workflow, interpretation and provenance |
| `SOURCE_SHA256.txt` | Archived source checksums |
| `preflight.py` | Source integrity and private input presence checks |

## Source verification

Run the following from the repository root. The code-only integrity check uses Python's standard library and does not need survey data.

```bash
python preflight.py --code-only
```

The original December 2 audit reported reproduction of 17 output files. During December 15 packaging, archived outcome flags and predictions were rechecked (22 nested-CV metric rows and 18 earlier-period rows); a fresh full raw-data-to-model run was not performed. These are computational checks, not independent human statistical certification.

## Reproduction in a private local workspace

Use Python 3.13.5 and install the recorded package versions:

```bash
python -m pip install -r requirements.txt
```

Requests is required by the Phase 11 helper; its original version was not recorded. Prepare the authorized private inputs and original reference script described in [docs/INPUTS.md](docs/INPUTS.md), then run:

```bash
python preflight.py
bash run_private.sh
```

The scripts generate participant-level intermediate files and predictions; keep all outputs private. The restrictive .gitignore is a safeguard, not permission to share any restricted material.

## Data sources

Obtain survey data directly from the World Bank Microdata Library under applicable access and confidentiality conditions:

- [Wave 1](https://microdata.worldbank.org/catalog/1002)
- [Wave 2](https://microdata.worldbank.org/catalog/1952)
- [Wave 3](https://microdata.worldbank.org/catalog/2734)

WHO reference sources and the local input requirements are documented in [docs/INPUTS.md](docs/INPUTS.md). Access does not imply redistribution permission.

## Limitations and responsible use

The analysis is retrospective, unweighted and conditional on selected eligible cohorts. Later survey information contributes to retrospective age/sex eligibility, although predictors are baseline-only. Grouped validation and conditional resampling do not remove selection bias, measurement uncertainty or all model-fitting uncertainty. Earlier-period evaluation concerns the geographical benchmark only and is not independent prospective external validation. No clinical deployment, causal inference, nationally representative incidence or fairness claims are supported. See [docs/METHODS.md](docs/METHODS.md).

## Citation, license and disclosure

Use [CITATION.cff](CITATION.cff) to cite the research code. The MIT license applies to original code and documentation in this repository, not to third-party survey data, WHO reference material or private inputs.

ChatGPT assisted with statistical coding, debugging, analysis, interpretation and manuscript drafting during November–December 2026. The author is responsible for the accuracy and integrity of the research.
