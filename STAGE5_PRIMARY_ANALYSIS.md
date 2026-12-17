# Stage 5 — Frozen primary analysis and split-stratified reanalysis

**Status: statistical reanalysis completed for the 4F and 4G primary contrasts; source-package cleanup and clean-environment reproduction remain open.**

## Frozen analysis choices

- Inferential unit: independently trained model. Candidate directions and repeated selection draws are averaged within model before inference.
- Split handling: resample models separately within each of the two existing split strata and combine the two split means with equal weight. This is conditional on the two observed partitions; it does not estimate variability over a population of possible partitions.
- Primary family: 12 paired contrasts: six 4F contrasts (K=128 minus K=1 held-out score) and six 4G contrasts (full-calibration minus n=8 held-out score at K=128).
- Effect scale: arithmetic difference in held-out mean squared output drift. Negative favors the larger candidate pool or calibration sample. Arithmetic differences are preferred over ratios because exact-zero ReLU outcomes occur.
- Intervals: percentile 95% intervals from 20,000 split-stratified model-bootstrap draws. Bootstrap sign-tail p-values are approximate and secondary; Holm correction is applied jointly across all 12 contrasts. Interpret intervals and effect sizes before p-values, given only 10 models per split/condition.
- Calibration/test rank correlations are descriptive secondary outcomes.

## Primary paired contrasts

| family              | dataset       | activation   | contrast                          |   n_models |     estimate |       ci_low |      ci_high |      p_raw |     p_holm | direction                               |
|:--------------------|:--------------|:-------------|:----------------------------------|-----------:|-------------:|-------------:|-------------:|-----------:|-----------:|:----------------------------------------|
| 4F candidate-pool   | breast_cancer | gelu         | K128 minus K1 test score          |         20 | -1.17214e-05 | -1.50155e-05 | -8.67359e-06 | 9.9995e-05 | 0.00119994 | larger/full setting lower test drift    |
| 4F candidate-pool   | breast_cancer | relu         | K128 minus K1 test score          |         20 | -1.18778e-05 | -1.54183e-05 | -8.25618e-06 | 9.9995e-05 | 0.00119994 | larger/full setting lower test drift    |
| 4F candidate-pool   | breast_cancer | tanh         | K128 minus K1 test score          |         20 |  2.20787e-07 | -1.28153e-06 |  2.04428e-06 | 0.745663   | 1          | smaller setting lower test drift or tie |
| 4F candidate-pool   | digits        | gelu         | K128 minus K1 test score          |         20 | -5.25172e-05 | -0.000241425 |  0.000136959 | 0.583171   | 1          | larger/full setting lower test drift    |
| 4F candidate-pool   | digits        | relu         | K128 minus K1 test score          |         20 | -0.000157876 | -0.000352112 |  2.228e-05   | 0.0864957  | 0.691965   | larger/full setting lower test drift    |
| 4F candidate-pool   | digits        | tanh         | K128 minus K1 test score          |         20 | -2.03274e-06 | -8.83978e-05 |  0.000100856 | 0.920754   | 1          | larger/full setting lower test drift    |
| 4G calibration size | breast_cancer | gelu         | full minus n=8 test score (K=128) |         20 | -9.96281e-06 | -1.49392e-05 | -5.7624e-06  | 9.9995e-05 | 0.00119994 | larger/full setting lower test drift    |
| 4G calibration size | breast_cancer | relu         | full minus n=8 test score (K=128) |         20 | -8.0055e-06  | -1.16233e-05 | -4.23437e-06 | 0.00019999 | 0.00179991 | larger/full setting lower test drift    |
| 4G calibration size | breast_cancer | tanh         | full minus n=8 test score (K=128) |         20 |  1.16532e-06 | -4.06423e-07 |  3.06552e-06 | 0.180491   | 1          | smaller setting lower test drift or tie |
| 4G calibration size | digits        | gelu         | full minus n=8 test score (K=128) |         20 | -3.61486e-05 | -0.000235871 |  0.000164029 | 0.695665   | 1          | larger/full setting lower test drift    |
| 4G calibration size | digits        | relu         | full minus n=8 test score (K=128) |         20 | -0.0001744   | -0.000444773 |  4.76679e-05 | 0.140793   | 0.985551   | larger/full setting lower test drift    |
| 4G calibration size | digits        | tanh         | full minus n=8 test score (K=128) |         20 |  5.28781e-07 | -7.67613e-05 |  0.000103128 | 0.912754   | 1          | smaller setting lower test drift or tie |

## Split-specific direction checks

These are descriptive checks, not additional hypothesis tests.

| study   |   split | dataset       | activation   |   mean_difference |   models_favoring_larger |   n_models |
|:--------|--------:|:--------------|:-------------|------------------:|-------------------------:|-----------:|
| 4F      |       0 | breast_cancer | gelu         |      -1.12185e-05 |                        9 |         10 |
| 4F      |       0 | breast_cancer | relu         |      -1.48271e-05 |                        9 |         10 |
| 4F      |       0 | breast_cancer | tanh         |       4.70152e-07 |                        7 |         10 |
| 4F      |       0 | digits        | gelu         |      -0.000104874 |                        9 |         10 |
| 4F      |       0 | digits        | relu         |      -0.000276416 |                       10 |         10 |
| 4F      |       0 | digits        | tanh         |      -5.11605e-05 |                        8 |         10 |
| 4F      |       1 | breast_cancer | gelu         |      -1.22242e-05 |                       10 |         10 |
| 4F      |       1 | breast_cancer | relu         |      -8.9285e-06  |                        9 |         10 |
| 4F      |       1 | breast_cancer | tanh         |      -2.85772e-08 |                        6 |         10 |
| 4F      |       1 | digits        | gelu         |      -1.6086e-07  |                        6 |         10 |
| 4F      |       1 | digits        | relu         |      -3.93347e-05 |                        7 |         10 |
| 4F      |       1 | digits        | tanh         |       4.7095e-05  |                        6 |         10 |
| 4G      |       0 | breast_cancer | gelu         |      -1.1745e-05  |                        9 |         10 |
| 4G      |       0 | breast_cancer | relu         |      -1.06777e-05 |                        9 |         10 |
| 4G      |       0 | breast_cancer | tanh         |       2.14325e-06 |                        5 |         10 |
| 4G      |       0 | digits        | gelu         |      -0.000100383 |                        8 |         10 |
| 4G      |       0 | digits        | relu         |      -0.000333421 |                       10 |         10 |
| 4G      |       0 | digits        | tanh         |      -4.59676e-05 |                        8 |         10 |
| 4G      |       1 | breast_cancer | gelu         |      -8.18063e-06 |                       10 |         10 |
| 4G      |       1 | breast_cancer | relu         |      -5.33328e-06 |                        9 |         10 |
| 4G      |       1 | breast_cancer | tanh         |       1.87388e-07 |                        5 |         10 |
| 4G      |       1 | digits        | gelu         |       2.80859e-05 |                        7 |         10 |
| 4G      |       1 | digits        | relu         |      -1.53783e-05 |                        6 |         10 |
| 4G      |       1 | digits        | tanh         |       4.70252e-05 |                        6 |         10 |

## Calibration-to-test ranking (descriptive)

| dataset       | activation   |   mean_model_spearman |   median_model_spearman |   models |
|:--------------|:-------------|----------------------:|------------------------:|---------:|
| breast_cancer | gelu         |                0.4253 |                  0.4675 |       20 |
| breast_cancer | relu         |                0.3896 |                  0.3590 |       20 |
| breast_cancer | tanh         |                0.3454 |                  0.3308 |       20 |
| digits        | gelu         |                0.1879 |                  0.1836 |       20 |
| digits        | relu         |                0.4074 |                  0.4726 |       20 |
| digits        | tanh         |                0.2434 |                  0.2512 |       20 |

## Interpretation

- After joint Holm correction, the clearest results are in Breast Cancer GELU and ReLU: larger candidate pools in 4F and larger calibration samples in 4G are associated with lower held-out drift.
- No corresponding corrected evidence appears for Breast Cancer tanh or any Digits condition. Digits estimates are comparatively uncertain and split-specific effects are heterogeneous.
- Calibration/test rank correlations are positive in all six conditions but modest (mean model-level Spearman approximately 0.19–0.43). This is consistent with partial, imperfect ranking transfer.
- The two studies share the same trained-model cohort. Their results are complementary analyses, not independent replication.

## Limitations and unresolved work

1. Only two data partitions and 10 trained models per condition per partition are available. Split-stratified bootstrap cannot establish generalization over new partitions.
2. The bootstrap resamples models, not raw inputs hierarchically; input-sampling uncertainty is not fully propagated.
3. The 4G subset/full calibration score gap is not an unbiased winner's-curse estimate because the full calibration set contains the subset. Retain the label “subset-to-full-calibration score gap” or “optimism proxy.”
4. The 4E archive still needs a single end-to-end command that regenerates its additive contrast files.
5. The 4G finalizer should be made self-contained and stale sign-language removed from embedded draft text.
6. This analysis does not retrain models or constitute clean-environment reproduction.
7. The 12-contrast family was frozen for this reanalysis; all other observed summaries remain exploratory.

## Reproducibility checks completed here

The 4E, 4F, and 4G ZIP archives each passed ZIP CRC checks. All listed SHA-256 manifest entries matched: 9/9 for 4E, 9/9 for 4F, and 8/8 for 4G. These checks verify artifact integrity only.
