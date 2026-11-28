# v0.2 — Experiment 01: Harmonic Features

## 1. Objective and Experimental Setup

### Objective

This experiment investigates whether incorporating radial symmetry harmonics into the geometric feature representation improves fine-grained discrimination between visually similar motif classes.

The primary motivation is the **point-counting problem** observed in the v0.2 development baseline, where five-, six-, and eight-pointed stars are frequently confused despite their distinct geometric structures.

### Experimental Hypothesis

Explicit radial harmonic features may provide complementary geometric information that helps distinguish motifs with different rotational symmetry patterns, potentially improving retrieval ranking and class discrimination.

The experiment evaluates whether these features improve:

- **Retrieval performance:** Hit@1, Hit@5, and Mean Reciprocal Rank (MRR).
- **Multi-class discrimination:** Precision, recall, and F1, particularly for star-shaped motifs.
- **Neighborhood voting:** Accuracy and macro F1 under majority and similarity-weighted voting.

### Feature Modification

The experiment extends the existing OpenCV geometric representation with three harmonic descriptors:

- `harmonic_5`
- `harmonic_6`
- `harmonic_8`

These features are intended to capture radial periodicity associated with five-fold, six-fold, and eight-fold geometric structures.

**Representation comparison:**

| Configuration | Geometric Features |
|---|---|
| v0.2 Development Baseline | Original geometric feature set |
| exp01_harmonics | Original geometric features + harmonic_5, harmonic_6, harmonic_8 |

DINOv2 embeddings remain unchanged. The harmonic descriptors are evaluated through the existing geometric similarity and hybrid retrieval framework.

### Evaluation Protocol

The experiment follows the same evaluation protocol as the [v0.2 Development Baseline](../../v0.2_dev_baseline/evaluation.md):

- **Dataset:** Expanded v0.2 related-motif dataset.
- **Development partition:** 251 source artifacts, with 287 successfully extracted crops.
- **Queries:** 237 motif crops across six target classes.
- **Cross-validation:** Five stratified, artifact-grouped folds to prevent source-artifact leakage.
- **Held-out test:** 74 crops remain excluded from development evaluation.
- **Retrieval configurations:** DINOv2 ($\alpha=0.0$), Hybrid ($\alpha \in \{0.25, 0.50, 0.75\}$), and geometry-only ($\alpha=1.0$).
- **Class voting:** Top-1 ($K=1$), majority voting, and similarity-weighted voting ($K \in \{3,5,7\}$), with artifact deduplication.

All comparisons are conducted against the frozen v0.2 development baseline to isolate the effect of adding harmonic features.

## 2. Retrieval Performance Comparison

Results are reported as **mean ± standard deviation across five cross-validation folds**. Δ represents experiment − baseline, calculated from unrounded means; positive values indicate improvement.

### 2.1 Overall Multi-Class Retrieval

| α | Metric | Baseline (Mean ± SD) | Harmonics (Mean ± SD) | Δ |
|---|---|---:|---:|---:|
| 0.00  | Hit@1 | 0.628 ± 0.035 | 0.628 ± 0.035 | +0.0000 |
| | Hit@5 | 0.882 ± 0.044 | 0.882 ± 0.044 | +0.0000 |
| | MRR | 0.734 ± 0.033 | 0.734 ± 0.033 | +0.0000 |
| 0.25  | Hit@1 | 0.618 ± 0.052 | 0.598 ± 0.047 | -0.0207 |
| | Hit@5 | 0.907 ± 0.040 | 0.894 ± 0.037 | -0.0130 |
| | MRR | 0.738 ± 0.031 | 0.728 ± 0.035 | -0.0104 |
| 0.50  | Hit@1 | 0.497 ± 0.033 | 0.523 ± 0.035 | +0.0256 |
| | Hit@5 | 0.894 ± 0.032 | 0.903 ± 0.010 | +0.0089 |
| | MRR | 0.659 ± 0.032 | 0.674 ± 0.025 | +0.0151 |
| 0.75  | Hit@1 | 0.341 ± 0.054 | 0.350 ± 0.062 | +0.0090 |
| | Hit@5 | 0.780 ± 0.048 | 0.775 ± 0.041 | -0.0046 |
| | MRR | 0.534 ± 0.051 | 0.538 ± 0.046 | +0.0039 |
| 1.00  | Hit@1 | 0.253 ± 0.035 | 0.266 ± 0.035 | +0.0125 |
| | Hit@5 | 0.646 ± 0.052 | 0.625 ± 0.042 | -0.0210 |
| | MRR | 0.429 ± 0.031 | 0.435 ± 0.033 | +0.0056 |

*Δ values are computed from unrounded means.*

**Observations:**

- **DINOv2 (α=0.0):** Results are identical, as expected, because the embedding representation is unchanged.
- **Hybrid (α=0.25):** Hit@1 decreases by 0.0207, Hit@5 by 0.0130, and MRR by 0.0104. Harmonics do not improve overall retrieval at the primary hybrid weight.
- **Hybrid (α=0.50):** Small improvements appear in Hit@1 (+0.0256), Hit@5 (+0.0089), and MRR (+0.0151), but absolute top-rank performance remains below α=0.25.
- **Hybrid (α=0.75):** Hit@1 and MRR improve slightly; Hit@5 declines.
- **Geometry-only (α=1.0):** Hit@1 increases slightly (+0.0125), but Hit@5 decreases (−0.0210), showing mixed effects rather than a consistent geometry-only gain.

### 2.2 Target-Class Retrieval: `eight_pointed_star` (54 Queries)

| α | Metric | Baseline (Mean ± SD) | Harmonics (Mean ± SD) | Δ |
|---|---|---:|---:|---:|
| 0.00  | Hit@1 | 0.763 ± 0.125 | 0.763 ± 0.125 | +0.0000 |
| | Hit@5 | 0.945 ± 0.045 | 0.945 ± 0.045 | +0.0000 |
| | MRR | 0.830 ± 0.091 | 0.830 ± 0.091 | +0.0000 |
| 0.25  | Hit@1 | 0.708 ± 0.152 | 0.764 ± 0.098 | +0.0564 |
| | Hit@5 | 0.982 ± 0.036 | 0.982 ± 0.036 | +0.0000 |
| | MRR | 0.822 ± 0.095 | 0.859 ± 0.065 | +0.0365 |
| 0.50  | Hit@1 | 0.575 ± 0.085 | 0.631 ± 0.104 | +0.0564 |
| | Hit@5 | 0.912 ± 0.092 | 0.950 ± 0.100 | +0.0382 |
| | MRR | 0.719 ± 0.073 | 0.755 ± 0.080 | +0.0356 |
| 0.75  | Hit@1 | 0.388 ± 0.063 | 0.365 ± 0.177 | -0.0236 |
| | Hit@5 | 0.802 ± 0.148 | 0.857 ± 0.114 | +0.0548 |
| | MRR | 0.571 ± 0.078 | 0.580 ± 0.126 | +0.0094 |
| 1.00  | Hit@1 | 0.315 ± 0.096 | 0.312 ± 0.146 | -0.0036 |
| | Hit@5 | 0.669 ± 0.137 | 0.688 ± 0.149 | +0.0182 |
| | MRR | 0.472 ± 0.085 | 0.486 ± 0.111 | +0.0142 |

*Δ values are computed from unrounded means.*

**Observations:**

- **Hybrid (α=0.25):** Harmonics improve target Hit@1 from 0.708 to 0.764 (+0.0564) and MRR from 0.822 to 0.859 (+0.0365); Hit@5 remains at 0.982. This is a class-specific retrieval gain, despite worse overall performance.
- **Hybrid (α=0.50):** Hit@1 (+0.0564), Hit@5 (+0.0382), and MRR (+0.0356) improve, although α=0.25 remains stronger in absolute target retrieval.
- **Hybrid (α=0.75):** Hit@5 improves (+0.0548) while Hit@1 declines (−0.0236).
- **Geometry-only (α=1.0):** Hit@5 and MRR improve modestly, but Hit@1 is nearly unchanged and below the embedding-based configurations.

### 2.3 Fold-Level Consistency and Retrieval Assessment

To assess whether the observed retrieval changes are consistent across cross-validation folds, paired fold-level differences were examined for overall Hit@1.

| α | Improved folds | Worsened folds | Unchanged folds | Mean Δ Hit@1 |
|---|---:|---:|---:|---:|
| 0.00 | 0 | 0 | 5 | +0.0000 |
| 0.25 | 1 | 3 | 1 | -0.0207 |
| 0.50 | 4 | 1 | 0 | +0.0256 |
| 0.75 | 1 | 1 | 3 | +0.0090 |
| 1.00 | 2 | 0 | 3 | +0.0125 |

**Key observations:**

- **Hybrid α=0.25:** Hit@1 improves in one fold, worsens in three, and remains unchanged in one, consistent with the negative mean difference (−0.0207).
- **Hybrid α=0.50:** Four of five folds improve, supporting a more consistent, although modest, gain at this weight.
- **Geometry-only α=1.00:** Two folds improve and three are unchanged; the small mean increase does not imply broadly stronger retrieval.

Overall, harmonic augmentation produces **mixed retrieval effects rather than a consistent improvement**. Its strongest finding is a target-specific improvement for `eight_pointed_star` at α=0.25, which does not translate into better overall multi-class retrieval.

These findings motivate further examination of per-class discrimination and confusion patterns. The differences are descriptive development-set observations and have not been established as statistically significant.

## 3. Multi-Class Discrimination Analysis

This section evaluates whether harmonic features improve Top-1 classification across the six motif classes.

Unlike the cross-validation retrieval metrics in Section 2, precision, recall, and F1 are calculated from **pooled predictions across all five cross-validation folds (237 queries)**.

Since DINOv2 embeddings remain unchanged, the analysis focuses on the Hybrid representation (α=0.25).

### 3.1 Per-Class Performance Comparison

| Motif class | Support | Baseline P | Baseline R | Baseline F1 | Harmonics P | Harmonics R | Harmonics F1 | Δ F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| eight_petal_rosette | 34 | 0.618 | 0.618 | 0.618 | 0.594 | 0.559 | 0.576 | -0.0419 |
| eight_pointed_star | 54 | 0.613 | 0.704 | 0.655 | 0.603 | 0.759 | 0.672 | +0.0170 |
| five_pointed_star | 40 | 0.610 | 0.625 | 0.617 | 0.595 | 0.625 | 0.610 | -0.0075 |
| rosette_other | 31 | 0.667 | 0.645 | 0.656 | 0.545 | 0.581 | 0.562 | -0.0932 |
| six_pointed_star | 41 | 0.583 | 0.512 | 0.545 | 0.633 | 0.463 | 0.535 | -0.0102 |
| sunburst | 37 | 0.880 | 0.595 | 0.710 | 0.833 | 0.541 | 0.656 | -0.0539 |
| **Micro avg** | 237 | 0.645 | 0.620 | 0.632 | 0.620 | 0.599 | 0.609 | -0.0228 |
| **Macro avg** | 237 | 0.662 | 0.616 | 0.633 | 0.634 | 0.588 | 0.602 | -0.0316 |
| **Weighted avg** | 237 | 0.657 | 0.620 | 0.633 | 0.634 | 0.599 | 0.607 | -0.0258 |

*P = Precision, R = Recall. Δ F1 = Harmonics − Baseline, calculated from unrounded values.*

**Observations:**

- **Overall discrimination:** Pooled Macro F1 declines from 0.6335 to 0.6018 (−0.0316); harmonic augmentation does not improve Hybrid Top-1 classification overall.
- **Star motifs:** `eight_pointed_star` improves slightly (F1 0.655 → 0.672), while `five_pointed_star` (0.617 → 0.610) and `six_pointed_star` (0.545 → 0.535) decline.
- **Rosette motifs:** Both `eight_petal_rosette` (0.618 → 0.576) and `rosette_other` (0.656 → 0.563) show lower F1.
- **Sunburst:** F1 declines from 0.710 to 0.656, reflecting reduced recall and precision.

### 3.2 Star-Class Discrimination: The Point-Counting Problem

To assess whether harmonics improve discrimination between five-, six-, and eight-pointed stars, we examine changes in precision, recall, and F1 independently.

| Star class | Δ Precision | Δ Recall | Δ F1 |
|---|---:|---:|---:|
| five_pointed_star | -0.0145 | +0.0000 | -0.0075 |
| six_pointed_star | +0.0500 | -0.0488 | -0.0102 |
| eight_pointed_star | -0.0100 | +0.0556 | +0.0170 |

**Key observations:**

- **`five_pointed_star`:** Recall remains at 62.5%, but precision decreases slightly; harmonics do not improve identification of this class.
- **`six_pointed_star`:** Precision improves (58.3% → 63.3%), but recall falls (51.2% → 46.3%), yielding a small F1 decline.
- **`eight_pointed_star`:** Recall improves from 70.4% to 75.9%, with a modest increase in F1 (0.655 → 0.672), although precision declines slightly.

Thus harmonics benefit `eight_pointed_star` recognition locally, but **do not resolve point-count confusion across the star family**.

## 4. Confusion Pattern Analysis

The confusion-matrix difference is **Harmonics − Baseline** for Hybrid Top-1 (α=0.25). Positive diagonal values indicate more correct predictions; negative off-diagonal values indicate fewer misclassifications of the corresponding type.

### 4.1 Confusion Matrix Difference

![Confusion Matrix Delta — Harmonics vs Baseline](figures/confusion_delta_hybrid.png)

### 4.2 Star-Class Confusion Changes

| True class | Baseline correct | Harmonics correct | Δ |
|---|---:|---:|---:|
| `five_pointed_star` | 25 / 40 | 25 / 40 | +0 |
| `six_pointed_star` | 21 / 41 | 19 / 41 | -2 |
| `eight_pointed_star` | 38 / 54 | 41 / 54 | +3 |

Harmonics redistribute star-class errors rather than consistently reducing them:

- **`eight_pointed_star`:** Correct predictions increase by three, while confusion with `six_pointed_star` decreases by three. One additional prediction goes to `five_pointed_star`.
- **`five_pointed_star`:** The number of correct predictions is unchanged; one fewer query is predicted as `six_pointed_star`, while one more is predicted as `rosette_other`.
- **`six_pointed_star`:** Correct predictions decrease by two; one additional query is assigned to each of `eight_pointed_star`, `five_pointed_star`, and `rosette_other`.

**Harmonics produce a class-specific gain for eight-pointed stars, but do not consistently improve star point-count discrimination under Hybrid Top-1 classification.**

### 4.3 Other Motif Classes and Negative Controls

- **`eight_petal_rosette`:** Correct predictions decrease from 21 to 19 / 34.
- **`rosette_other`:** Correct predictions decrease from 20 to 18 / 31.
- **`sunburst`:** Correct predictions decrease from 22 to 20 / 37.
- **Negative-control assignments:** There is no uniform increase across star classes: assignments decrease by one for `eight_pointed_star` and remain unchanged for `five_pointed_star` and `six_pointed_star`.

Negative controls are retrieval candidates but not evaluation queries, explaining the all-zero `negative_control` row.

## 5. Class Voting Performance Comparison

This section compares baseline and feature-augmented class voting using artifact-deduplicated Top-K retrieval. The primary analysis focuses on Hybrid α=0.25.
Results are reported as **mean ± standard deviation across five cross-validation folds**. Δ values represent experiment − baseline.

### 5.1 Hybrid Voting Performance (α=0.25)

| Strategy | K | Baseline Accuracy | Experiment Accuracy | Δ Accuracy | Baseline Macro F1 | Experiment Macro F1 | Δ Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Top-1** | 1 | 0.6183 ± 0.0522 | 0.5977 ± 0.0470 | -0.0207 | 0.6227 ± 0.0426 | 0.5979 ± 0.0497 | -0.0247 |
| Majority | 3 | 0.6196 ± 0.0355 | 0.6158 ± 0.0308 | -0.0038 | 0.6151 ± 0.0294 | 0.6120 ± 0.0403 | -0.0030 |
| Majority | 5 | 0.6117 ± 0.0525 | 0.6160 ± 0.0561 | +0.0043 | 0.6065 ± 0.0457 | 0.6120 ± 0.0560 | +0.0055 |
| **Majority** | **7** | 0.6415 ± 0.0339 | 0.6246 ± 0.0381 | -0.0170 | 0.6364 ± 0.0341 | 0.6143 ± 0.0390 | -0.0221 |
| Weighted | 3 | 0.6196 ± 0.0355 | 0.6158 ± 0.0308 | -0.0038 | 0.6151 ± 0.0294 | 0.6120 ± 0.0403 | -0.0030 |
| Weighted | 5 | 0.6117 ± 0.0525 | 0.6117 ± 0.0573 | -0.0001 | 0.6075 ± 0.0463 | 0.6099 ± 0.0563 | +0.0024 |
| Weighted | 7 | 0.6334 ± 0.0364 | 0.6203 ± 0.0463 | -0.0131 | 0.6284 ± 0.0364 | 0.6112 ± 0.0427 | -0.0173 |

**Key observations:**
- **Top-1 performance:** Harmonic augmentation decreases accuracy (0.6183 → 0.5977) and macro F1 (0.6227 → 0.5979).
- **Neighborhood voting:** Relative to the corrected baseline, most majority and weighted configurations decline. Only Majority K=5 shows small gains in both accuracy and macro F1; Weighted K=5 improves macro F1 slightly while accuracy remains essentially unchanged.
- **Best-performing harmonics configuration:** Majority K=7 has the highest experiment accuracy (0.6246) and macro F1 (0.6143) among the tested voting configurations, but underperforms its matching baseline (0.6415 accuracy; 0.6364 macro F1).
- **Neighborhood size:** Within the harmonics representation, K=7 improves over Top-1, but larger neighborhoods do not recover the corresponding baseline performance.
- **Weighting strategy:** Majority exceeds weighted voting at K=7 (macro F1 0.6143 vs. 0.6112). Weighting provides no consistent advantage.

### 5.2 Per-Class Voting Performance

Per-class values below are **pooled across all five folds**, not fold-averaged macro F1. Results correspond to Hybrid α=0.25, Weighted K=7.

| Motif class | Δ Precision | Δ Recall | Δ F1 |
|---|---:|---:|---:|
| `eight_pointed_star` | -0.0543 | +0.0000 | -0.0341 |
| `five_pointed_star` | +0.0049 | -0.0250 | -0.0135 |
| `six_pointed_star` | +0.0207 | -0.0732 | -0.0383 |
| `eight_petal_rosette` | -0.0233 | -0.0294 | -0.0260 |
| `rosette_other` | -0.0071 | +0.0323 | +0.0139 |
| `sunburst` | -0.0294 | +0.0270 | +0.0066 |

**Only two of six motif classes improve in F1 under Weighted K=7 voting:** `rosette_other` and `sunburst`. All three star classes decline.

- **Star classes:** `eight_pointed_star` recall is unchanged but precision decreases; `five_pointed_star` recall falls by 0.0250 (one fewer correct prediction); `six_pointed_star` recall falls by 0.0732 (three fewer correct predictions).
- **Non-star classes:** `eight_petal_rosette` declines in F1; `rosette_other` improves modestly through higher recall; `sunburst` improves slightly through higher recall despite lower precision.

These pooled per-class results are consistent with the decrease in fold-averaged macro F1 from 0.6284 to 0.6112.

### 5.3 Per-Query Prediction Transitions

To examine how harmonic features affect individual voting predictions, baseline and harmonics predictions were compared across 237 identical queries using Hybrid α=0.25, Weighted K=7.

| Transition | Query crops |
|---|---:|
| Both correct | 142 |
| Both wrong | 82 |
| Rescued | 5 |
| Regressed | 8 |

Of the 237 queries, **21 changed their predicted class**: five were corrected, eight regressed, and eight remained incorrect but switched to another class. The net change was **three fewer correctly classified crops**.

**Prediction transitions by true motif class:**

| Motif class | Rescued | Regressed | Net change |
|---|---:|---:|---:|
| `eight_pointed_star` | 2 | 2 | 0 |
| `five_pointed_star` | 0 | 1 | −1 |
| `six_pointed_star` | 0 | 3 | −3 |
| `eight_petal_rosette` | 0 | 1 | −1 |
| `rosette_other` | 1 | 0 | +1 |
| `sunburst` | 2 | 1 | +1 |

**Key finding:** Star classes lose four net correct predictions, while non-star classes gain one. Two previously incorrect star-to-star predictions are corrected, but three previously correct star predictions regress to another star class. The overall changes are consistent with the decrease in voting accuracy and macro F1.

### 5.4 Artifact-Grouped Transition Analysis

To determine whether prediction changes are concentrated within individual artifacts, crop-level transitions were grouped by source artifact and true motif class.

Among 13 artifact-class groups with changes in prediction correctness:

- **5** show a net improvement.
- **8** show a net regression.
- **0** exhibit mixed outcomes.

All 21 changed crop-level predictions correspond to distinct source artifacts, indicating that the observed changes are not driven by repeated crops of a single artifact.

The five rescued and eight regressed predictions therefore span 13 distinct artifacts, with a net loss of three correctly classified crops.

**Assessment:** Harmonic augmentation produces mixed effects across independent source artifacts, with regressions outnumbering improvements. The results do not support a consistent classification benefit from adding harmonic features.

These summaries describe crop-level prediction changes grouped by artifact; they do not represent independently computed artifact-level classification accuracy.

### 5.5 Voting Performance Assessment

Harmonic augmentation does **not** improve neighborhood voting compared with the corrected baseline. Hybrid Majority K=7 is the strongest harmonic voting configuration (macro F1 0.6143), but is below its baseline counterpart (0.6364). Hybrid Weighted K=7 also declines (0.6284 → 0.6112), with F1 decreases in four of six motif classes.

Per-query analysis shows five rescued and eight regressed predictions (net −3 correct crops). Although voting improves the harmonic representation compared with harmonic Top-1, this does not demonstrate a gain from adding harmonics relative to the baseline representation.

**Harmonics do not provide a consistent neighborhood-voting advantage in this corrected development evaluation.**

## 6. Key Findings and Interpretation

1. **Retrieval improvements are inconsistent.** Overall Hybrid α=0.25 Hit@1 decreases from 0.6183 to 0.5977, whereas the `eight_pointed_star` target Hit@1 increases from 0.7079 to 0.7642. Geometry-only overall Hit@1 rises slightly from 0.2531 to 0.2656, without an accompanying Hit@5 gain.

2. **Top-1 point-count discrimination remains unresolved.** Under Hybrid α=0.25, `eight_pointed_star` F1 rises modestly (0.6552 → 0.6721), while `five_pointed_star` and `six_pointed_star` F1 decline. Six-pointed-star recall falls from 0.5122 to 0.4634. The confusion matrix shows error redistribution rather than systematic resolution of star-class ambiguity.

3. **Neighborhood voting does not benefit consistently from harmonics.** The strongest harmonic voting result is Majority K=7 (macro F1 0.6143), below the corresponding corrected baseline (0.6364). Weighted K=7 likewise declines from 0.6284 to 0.6112.

4. **Weighted K=7 shows class-specific regressions.** Pooled per-class F1 improves for `rosette_other` and `sunburst`, but declines for the three star classes and `eight_petal_rosette`. Across 237 queries, five predictions are rescued and eight regress, for a net loss of three correct crops. Artifact-level concentration remains to be verified.

5. **The mechanism behind voting changes remains unverified.** Prediction transitions show which outputs improve or regress, but a Top-K neighbor comparison would be required to attribute them to changes in neighbor composition, rankings, or score distributions.

### Limitations

These findings are exploratory development-set results from five artifact-grouped cross-validation folds. Multiple configurations were examined, and the observed differences have not been established as statistically significant. The held-out test partition remains untouched.

**Overall assessment:** Harmonic features show a target-specific eight-pointed-star retrieval gain but do not consistently improve aggregate retrieval, Top-1 discrimination, or neighborhood voting over the corrected v0.2 baseline. They remain an exploratory feature for Phase B combinations, rather than a demonstrated standalone improvement.

**Decision**: Retain harmonics as a prioritized candidate for Phase B feature-combination experiments due to measurable improvements in eight-pointed-star retrieval and recall. However, substantial regressions in overall multi-class performance and neighborhood voting require controlled ablations to determine whether these target-specific gains can be preserved without degrading other motif classes.
