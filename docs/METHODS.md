# Methods and interpretation

## Final workflow

1. Reconstruct the earlier-period cohort (Phase 15). The historical model in this script predates Phase 16 and is not the final benchmark.
2. Prepare the WHO monthly reference and compare with archived Phase 11 scores. This step requires the original private reference script, not redistributed here.
3. Rebuild the final W2–W3 development cohort from raw health modules and roster/tracking evidence; reconstruct baseline predictors and outcome-specific at-risk sets.
4. Compare intercept-only, geographical, anthropometric and contextual models using five outer and four inner stratified group folds by state–enumeration area. Imputation, scaling, encoding and tuning are fitted within training folds. Use ridge logistic regression and shallow random forest, with inner-fold log loss for model selection.
5. Apply fixed-C sensitivity analyses for operational eligibility and height-loss assumptions.
6. Fit and freeze a geographical benchmark in the primary development cohort and assess it in the earlier period, with recorded-ID disjointness sensitivities. Do not describe this as independent prospective validation.
7. Use the archived independent computational audit to check outcome flags, stored predictions and conditional uncertainty.

## Provenance and limits

Phase 16 supersedes the original selected-extract model. The methods include chronological DOB and sex adjudication, age-appropriate WHO scoring, endpoint classification and distinct risk sets. Household interview dates proxy measurement dates; age and anthropometry are uncertain. Near-concordance eligibility is retrospective, and the operational sensitivity does not remove that conditioning. Conditional cluster resampling uses fixed predictions and is not a complete model-fitting or complex survey variance estimate. No thresholds or clinical utility assessment were performed. No additional analysis or model search was undertaken for this packaging exercise.
