# Med-AGCNet V2 — Statistical analysis and publication figures

## Scope and reproducibility

Source: `Med_AGCNet_V2_Research_Results.zip` (61 files). The analysis independently recomputes 408 scalar values (including confusion counts and thresholds) from 7,488 saved prediction rows. Archive CRC, frozen plan/manifest hashes, prediction alignment, selected threshold consistency, and checkpoint hash metadata were checked. Raw images, model weights, training code and formal validation predictions are not included; this is not an independent checkpoint replay or patient-level audit.

The original 100-run, five-seed plan was curtailed for computational resource constraints after validation results were available. Twelve completed models (seed 42) were evaluated; one run (A11) was interrupted and 87 runs were unexecuted. A12 and the remaining formal baseline runs were not completed. No model was trained, inferred, selected or recalibrated during this analysis. The official test contains 624 images (234 normal, 390 pneumonia); the secondary deduplicated test contains 621 (234 normal, 387 pneumonia). All test thresholds were selected on validation and frozen before V2 test inference. V1 had previously used the benchmark test set; therefore this is held out from V2 training/threshold selection, not untouched at the research-program level.

## Methods

- Wilson two-sided 95% confidence intervals for accuracy, sensitivity and specificity.
- Stratified percentile bootstrap (10,000 replicates per split, RNG seed 20261201), resampling images independently within each class; shared draws across models preserve pairing. AUC uses weighted Mann–Whitney comparisons with half-credit for ties.
- Two-sided exact McNemar tests on discordant correctness outcomes at frozen thresholds. Paired DeLong tests on AUC using positive and negative placement covariance.
- Holm adjustment across 22 tests (11 McNemar and 11 DeLong) separately within each split; separate 11-test family corrections also provided. The deduplicated analysis is a sensitivity check, not an independent replication.
- Paired bootstrap percentile intervals for differences in accuracy, balanced accuracy, AUC and F1 are pointwise, unadjusted exploratory intervals.
- Brier score, negative log likelihood (probabilities clipped to [1e-12, 1-1e-12] for numerical stability), and ECE with 10 equal-width probability bins. Empty bins excluded from ECE sum. No calibration fitting on test.
- All inference assumes image-level sampling; official duplicates and possible repeated patients limit independence. Intervals do not include training-seed variability. All new hypothesis tests are exploratory, conducted after seeing test results. No equivalence or noninferiority claim is supported.

## Official test results

| ID | Architecture | Accuracy (%) | Balanced accuracy (%) | AUC (%) | F1 (%) | Sensitivity (%) | Specificity (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| A00 | Simple CNN | 90.8654 | 88.1624 | 97.5104 | 93.1242 | 98.9744 | 77.3504 |
| A01 | Local only | 92.9487 | 91.2821 | 97.4140 | 94.5545 | 97.9487 | 84.6154 |
| A02 | Without local | 88.4615 | 85.0427 | 97.3636 | 91.4489 | 98.7179 | 71.3675 |
| A03 | Without large RF | 92.9487 | 91.4530 | 97.6277 | 94.5274 | 97.4359 | 85.4701 |
| A04 | Without global context | 91.5064 | 89.0171 | 97.9542 | 93.5758 | 98.9744 | 79.0598 |
| A05 | Mean fusion | 92.3077 | 90.2564 | 97.7230 | 94.1176 | 98.4615 | 82.0513 |
| A06 | Sigmoid fusion | 89.5833 | 86.4530 | 96.9855 | 92.2342 | 98.9744 | 73.9316 |
| A07 | Softmax fusion | 89.4231 | 86.2393 | 96.9724 | 92.1241 | 98.9744 | 73.5043 |
| A08 | Without pairwise interaction | 92.7885 | 91.3248 | 97.4781 | 94.3960 | 97.1795 | 85.4701 |
| A09 | Parameter-matched independent fusion | 92.9487 | 91.2821 | 97.4321 | 94.5545 | 97.9487 | 84.6154 |
| A10 | Without cosine descriptor | 92.7885 | 91.0684 | 97.4578 | 94.4376 | 97.9487 | 84.1880 |
| A13 | Full Med-AGCNet V2 | 92.6282 | 90.8547 | 97.4589 | 94.3210 | 97.9487 | 83.7607 |

## A13 uncertainty

| Metric | Estimate (%) | 95% interval (%) | Method |
|---|---:|---:|---|
| accuracy | 92.6282 | 90.3068–94.4280 | Wilson |
| balanced_accuracy | 90.8547 | 88.3761–93.2051 | stratified_percentile_bootstrap |
| roc_auc | 97.4589 | 96.1451–98.5437 | stratified_percentile_bootstrap |
| f1 | 94.3210 | 92.8747–95.7503 | stratified_percentile_bootstrap |
| sensitivity | 97.9487 | 96.0051–98.9570 | Wilson |
| specificity | 83.7607 | 78.4966–87.9342 | Wilson |

## Paired hypothesis tests (official test)

| Comparator | A13 only correct | Comparator only correct | Accuracy delta (pp) | McNemar p | Holm (22) | AUC delta (pp) | DeLong p | Holm (22) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A00 | 22 | 11 | +1.7628 | 0.0801433 | 1 | -0.0515 | 0.885422 | 1 |
| A01 | 6 | 8 | -0.3205 | 0.790527 | 1 | +0.0449 | 0.871548 | 1 |
| A02 | 30 | 4 | +4.1667 | 6.16489e-06 | 0.000135628 | +0.0953 | 0.740514 | 1 |
| A03 | 8 | 10 | -0.3205 | 0.814529 | 1 | -0.1687 | 0.317456 | 1 |
| A04 | 13 | 6 | +1.1218 | 0.167068 | 1 | -0.4953 | 0.0357354 | 0.678972 |
| A05 | 9 | 7 | +0.3205 | 0.803619 | 1 | -0.2641 | 0.189816 | 1 |
| A06 | 26 | 7 | +3.0449 | 0.00131873 | 0.0263745 | +0.4734 | 0.0621828 | 1 |
| A07 | 27 | 7 | +3.2051 | 0.000821395 | 0.0172493 | +0.4865 | 0.0627997 | 1 |
| A08 | 3 | 4 | -0.1603 | 1 | 1 | -0.0192 | 0.217248 | 1 |
| A09 | 0 | 2 | -0.3205 | 0.5 | 1 | +0.0268 | 0.236494 | 1 |
| A10 | 0 | 1 | -0.1603 | 1 | 1 | +0.0011 | 0.4795 | 1 |

A13 has higher fixed-threshold accuracy than A02 (+4.17 pp), A06 (+3.04 pp) and A07 (+3.21 pp), with Holm-adjusted p < 0.05. The same three comparisons remain significant on the deduplicated set. No AUC difference survives correction. A13 vs A04 is nominally significant before correction (p=0.035735, favoring A04), not after correction. The A13 vs A00 accuracy difference (+1.76 pp) is not significant (exact p=0.080143); A13 vs A05 and A09 likewise not significant. A09 correctly classifies two images misclassified by A13 and misclassifies none that A13 correctly classifies; the difference is not significant. A10 differs from A13 in one binary prediction. These results do not prove equivalence or establish a benefit from pairwise interaction.

## Calibration and generalization

| Model | Brier | ECE (10 bins) | NLL |
|---|---:|---:|---:|
| A00 | 0.061694 | 0.054815 | 0.253845 |
| A01 | 0.061380 | 0.061221 | 0.268327 |
| A02 | 0.068611 | 0.055544 | 0.249828 |
| A03 | 0.056987 | 0.046667 | 0.239032 |
| A04 | 0.056598 | 0.051273 | 0.206979 |
| A05 | 0.057567 | 0.043743 | 0.233312 |
| A06 | 0.064586 | 0.044328 | 0.236072 |
| A07 | 0.065057 | 0.045244 | 0.239682 |
| A08 | 0.087135 | 0.105649 | 0.396781 |
| A09 | 0.086961 | 0.103611 | 0.391938 |
| A10 | 0.086539 | 0.104371 | 0.394663 |
| A13 | 0.086554 | 0.104384 | 0.394743 |

A13 mean positive probability is 0.729384 versus observed prevalence 0.625. Its Brier score (0.086554), ECE (0.104384) and NLL (0.394743) are worse than A00 and A05. This indicates calibration limitations despite strong discrimination; the frozen decision threshold is 0.830842. A13 validation accuracy 97.3282% falls to 92.6282% (−4.70 pp); AUC decreases from 99.7334% to 97.4589% (−2.2745 pp), and specificity declines from 99.2593% to 83.7607% (−15.4986 pp). This is a descriptive generalization gap, not proof of any particular cause.

## Computational and mechanism findings

A13 has 571,286 trainable parameters, 20.101416 million Conv/Linear MACs, 40.760496 million profiler-supported estimated FLOPs, and 2.190361 MiB model state. Against A00 it has 51.36% fewer parameters and 62.44% fewer MACs, but slower single-image CPU inference (7.55 vs 1.95 ms). A01 has fewer parameters and higher observed test accuracy. Therefore A13 is compact relative to A00 and some larger baselines, not universally optimal or fastest. Complexity results are from synthetic FP32 inputs at 64×64 and four CPU threads.

Pilot validation (not formal test) showed input-dependent fusion weights and a stage-4 emphasis on the large receptive-field branch; the fixed uniform-weight intervention reduced A13 validation accuracy by 0.3817 pp. Gradient and intervention analyses are implementation/behavior evidence, not proof of superiority; pilot training used the original overlapping split. The formal split removed 26 training samples, including ten copies overlapping validation and 16 additional within-training duplicate copies. Patient-level separation and independent external validation remain unverified.

## Suggested manuscript wording

> In the resource-limited single-seed evaluation, Med-AGCNet V2 achieved 92.63% accuracy (95% Wilson CI: 90.31–94.43%) and an ROC-AUC of 0.9746 (95% stratified bootstrap CI: 0.9615–0.9854) on the official PneumoniaMNIST test split. Exploratory paired comparisons showed higher fixed-threshold accuracy than three ablation variants after Holm correction, but no significant ROC-AUC advantage over any evaluated variant. In particular, the comparisons with mean fusion and the parameter-matched independent fusion control did not establish superiority of the proposed interaction-aware mechanism. The full model was parameter-efficient relative to the simple CNN, although single-image inference was slower. These findings support feasibility and motivate further investigation, rather than a claim of state-of-the-art or clinical readiness.

## Figure captions and files

All figures are supplied as editable/vector SVG and 300-dpi PNG. Selected curves are plotted for legibility; full curve coordinates are retained in the private analysis archive.

1. ROC curves: selected architectures, official test (624 images). Legend gives ROC-AUC.
2. Precision–recall curves: selected architectures, official test. Legend gives average precision, not trapezoidal PR-AUC.
3. Reliability diagram: raw model probabilities, ten equal-width bins; empty bins omitted.
4. ROC-AUC and pointwise 95% stratified bootstrap intervals for all twelve formal models.
5. Paired A13-minus-comparator ROC-AUC differences and unadjusted 95% bootstrap intervals; use the Holm-adjusted tests, not the interval alone, for multiplicity-aware conclusions.
6. Parameter–accuracy trade-off for twelve formal models.
7. Validation and official test accuracy across models; lines guide the eye, not a time series.
8. Mean branch weights across four stages of A13, pilot validation only.
9. Confusion matrix of A13 on official test, rows actual and columns predicted.


## Public release scope

This directory contains curated aggregate results and figures. The source archive, sample-level predictions, raw images, checkpoints, and machine-specific experiment plans are not distributed. Reproduction of paired analyses requires the original private prediction archive.
