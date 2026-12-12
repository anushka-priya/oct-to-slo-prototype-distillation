# Results guide

Each row in the run table summarizes a checkpoint. All runs used the same test eyes. Student summaries give equal weight to the five seeds. E5 appears once, so its seed standard deviation is blank.

| File | Contents |
|---|---|
| [Means](oct-slo-means.csv) | Table 1, calibration, selective error and between-seed AUROC SD |
| [Runs](oct-slo-runs.csv) | The 25 students and one OCT reference, including the values for Table 2, selected epochs, temperatures and thresholds |
| [Paired intervals](oct-slo-paired-intervals.csv) | Nine paired contrasts, point estimates and 95% percentile limits |
| [Subgroups](oct-slo-subgroups.csv) | Test AUROC by checkpoint and dataset group |
| [Subgroup means](oct-slo-subgroup-means.csv) | Means and signed differences by model |
| [Validation history](oct-slo-e0-e4-seeds-42-44-history.csv) | Ten logged epochs for each of the first 15 student runs. Values are rounded in the logs. |
| [Validation metrics](oct-slo-e0-e5-seeds-42-44-validation.csv) | Validation results for the first 16 selected checkpoints, including E5 |

The archived histories cover seeds 42–44 only. The full E5 history and detailed validation histories for seeds 45–46 are absent from the public inputs. Selected epochs and calibration parameters are available for all 26 checkpoints. Some exported metrics for seeds 45–46 were rounded to eight or nine decimal places.

## Reading the columns

- **auc, ap, sens, spec** denote AUROC, average precision, sensitivity and specificity. Rates are fractions. Multiply by 100 to obtain percentages. The two operating-point metrics use the validation threshold on the positive minus negative logit.
- **raw_ece, scaled_ece** use 15 equal-width bins before and after temperature scaling. Lower values indicate smaller calibration error. Eight student fits approached the upper temperature bound. All are included.
- **risk50** is classification error on the half of test eyes with unscaled probabilities farthest from 0.5. **aurc** averages error across all retained counts. Both use a 0.5 decision cutoff.
- **race_es, gender_es** divide overall AUROC by one plus the sum of absolute deviations of subgroup AUROCs from overall AUROC for that attribute.
- **white_black, female_male** are signed AUROC gaps. A contrast subtracts the second model's gap from the first model's gap. For example, E3-E0 compares the gap under E3 to the gap under E0. The subgroup intervals are exploratory and unadjusted for multiplicity.
- **delta, low, high** give the mean paired difference and the two percentile limits. Differences are calculated before rounding. Small discrepancies can arise when subtracting rounded table entries.

The test set contains 233 Asian eyes (16 positive), 452 Black eyes (59 positive) and 2,315 White eyes (186 positive), using the dataset labels. Small positive counts limit precision. Group averages alone cannot establish fairness.
