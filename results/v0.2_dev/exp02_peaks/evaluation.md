# v0.2 — Experiment 02: Radial Peak Features

## 1. Objective and Experimental Setup

### Objective

This experiment investigates whether adding **radial peak descriptors** to the original geometric representation improves fine-grained motif retrieval and discrimination, particularly the **point-counting problem** involving five-, six-, and eight-pointed stars.

### Experimental Hypothesis

Explicit information about radial maxima may help distinguish motifs with different numbers of prominent points. The hypothesis is evaluated at three levels: retrieval ranking (Hit@1, Hit@5, MRR), Top-1 multi-class discrimination (precision, recall, F1), and artifact-deduplicated class voting (accuracy and macro F1).

### Feature Modification

| Configuration | Geometric representation |
|---|---|
| Frozen v0.2 development baseline | Original geometric feature set |
| `exp02_peaks` | Original geometric features + radial peak descriptors |

**This is an independent feature-augmentation experiment:** harmonics and the other new feature groups are **not** cumulatively enabled. DINOv2 embeddings are unchanged.

### Evaluation Protocol

The experiment follows the same evaluation protocol as the [v0.2 Development Baseline](../../v0.2_dev_baseline/evaluation.md):

- **Dataset:** Expanded v0.2 related-motif dataset.
- **Development partition:** 251 source artifacts, with 287 successfully extracted crops.
- **Queries:** 237 motif crops across six target classes.
- **Cross-validation:** Five stratified, artifact-grouped folds to prevent source-artifact leakage.
- **Held-out test:** 74 crops remain excluded from development evaluation.
- **Retrieval configurations:** DINOv2 ($\alpha=0.0$), Hybrid ($\alpha \in \{0.25, 0.50, 0.75\}$), and geometry-only ($\alpha=1.0$).
- **Class voting:** Top-1 ($K=1$), majority voting, and similarity-weighted voting ($K \in \{3,5,7\}$), with artifact deduplication.

All comparisons are conducted against the frozen v0.2 development baseline to isolate the effect of adding radial peak features.

## 2. Retrieval Performance Comparison

Results are reported as **mean ± standard deviation across five cross-validation folds**. Δ represents experiment − baseline, calculated from unrounded means; positive values indicate improvement.

### 2.1 Overall Multi-Class Retrieval

| α | Metric | Baseline (Mean ± SD) | Peaks (Mean ± SD) | Δ |
|---:|---|---:|---:|---:|
| 0.00 | Hit@1 | 0.6279 ± 0.0347 | 0.6279 ± 0.0347 | +0.0000 |
| | Hit@5 | 0.8817 ± 0.0442 | 0.8817 ± 0.0442 | +0.0000 |
| | MRR | 0.7339 ± 0.0334 | 0.7339 ± 0.0334 | +0.0000 |
| 0.25 | Hit@1 | 0.6183 ± 0.0522 | 0.6056 ± 0.0530 | −0.0127 |
| | Hit@5 | 0.9069 ± 0.0396 | 0.8980 ± 0.0409 | −0.0089 |
| | MRR | 0.7383 ± 0.0309 | 0.7272 ± 0.0368 | −0.0111 |
| 0.50 | Hit@1 | 0.4973 ± 0.0333 | 0.4925 ± 0.0398 | −0.0048 |
| | Hit@5 | 0.8941 ± 0.0317 | 0.9070 ± 0.0496 | +0.0129 |
| | MRR | 0.6586 ± 0.0315 | 0.6704 ± 0.0318 | +0.0117 |
| 0.75 | Hit@1 | 0.3412 ± 0.0541 | 0.3452 ± 0.0575 | +0.0040 |
| | Hit@5 | 0.7801 ± 0.0477 | 0.8022 ± 0.0523 | +0.0221 |
| | MRR | 0.5341 ± 0.0507 | 0.5425 ± 0.0508 | +0.0084 |
| 1.00 | Hit@1 | 0.2531 ± 0.0350 | 0.2316 ± 0.0592 | −0.0215 |
| | Hit@5 | 0.6460 ± 0.0517 | 0.6490 ± 0.0626 | +0.0031 |
| | MRR | 0.4294 ± 0.0311 | 0.4191 ± 0.0534 | −0.0103 |

**Observations.** DINOv2-only results remain unchanged, as expected. For the primary Hybrid setting (α=0.25), all three retrieval metrics decline slightly after adding radial peaks. At α=0.50, Hit@5 and MRR improve, but Hit@1 declines marginally; at α=0.75, all three metrics increase modestly. Geometry-only retrieval shows a decrease in Hit@1 and MRR, with nearly unchanged Hit@5. Overall, radial peaks do not consistently improve first-rank retrieval.

### 2.2 Target-Class Retrieval: `eight_pointed_star` (54 Queries)

| α | Metric | Baseline (Mean ± SD) | Peaks (Mean ± SD) | Δ |
|---:|---|---:|---:|---:|
| 0.00 | Hit@1 | 0.7627 ± 0.1246 | 0.7627 ± 0.1246 | +0.0000 |
| | Hit@5 | 0.9452 ± 0.0451 | 0.9452 ± 0.0451 | +0.0000 |
| | MRR | 0.8298 ± 0.0914 | 0.8298 ± 0.0914 | +0.0000 |
| 0.25 | Hit@1 | 0.7079 ± 0.1517 | 0.7079 ± 0.1144 | +0.0000 |
| | Hit@5 | 0.9818 ± 0.0364 | 0.9652 ± 0.0427 | −0.0167 |
| | MRR | 0.8221 ± 0.0947 | 0.8168 ± 0.0807 | −0.0053 |
| 0.50 | Hit@1 | 0.5745 ± 0.0848 | 0.5945 ± 0.0990 | +0.0200 |
| | Hit@5 | 0.9118 ± 0.0915 | 0.9633 ± 0.0452 | +0.0515 |
| | MRR | 0.7191 ± 0.0726 | 0.7419 ± 0.0718 | +0.0227 |
| 0.75 | Hit@1 | 0.3885 ± 0.0628 | 0.3918 ± 0.1579 | +0.0033 |
| | Hit@5 | 0.8021 ± 0.1478 | 0.8736 ± 0.0885 | +0.0715 |
| | MRR | 0.5706 ± 0.0777 | 0.5832 ± 0.1174 | +0.0126 |
| 1.00 | Hit@1 | 0.3155 ± 0.0958 | 0.2788 ± 0.1343 | −0.0367 |
| | Hit@5 | 0.6694 ± 0.1369 | 0.7258 ± 0.1225 | +0.0564 |
| | MRR | 0.4715 ± 0.0850 | 0.4574 ± 0.1151 | −0.0141 |

**Observations.** For the primary Hybrid setting (α=0.25), target Hit@1 remains unchanged, while Hit@5 and MRR decline slightly. At α=0.50, all three target retrieval metrics improve, especially Hit@5 (+0.0515). At α=0.75 and for geometry-only retrieval, Hit@5 also increases, but first-rank performance remains weak and variable. These changes suggest better candidate coverage at certain geometric weights, not a consistent improvement in top-ranked eight-pointed-star matches.

### 2.3 Fold-Level Consistency and Retrieval Assessment

To assess whether the observed retrieval changes are consistent across cross-validation folds, paired fold-level differences were examined for overall Hit@1.

| α | Improved folds | Worsened folds | Unchanged folds | Mean Δ Hit@1 |
|---|---:|---:|---:|---:|
| 0.00 | 0 | 0 | 5 | +0.0000 |
| 0.25 | 2 | 3 | 0 | −0.0127 |
| 0.50 | 2 | 2 | 1 | −0.0048 |
| 0.75 | 1 | 0 | 4 | +0.0040 |
| 1.00 | 3 | 2 | 0 | −0.0215 |

**Key observations:**

- **Hybrid α=0.25:** Hit@1 improves in two folds but worsens in three. The negative mean difference indicates a small overall decline.
- **Hybrid α=0.50–0.75:** Effects remain limited. At α=0.50, improvements and regressions are balanced, while at α=0.75 only one fold changes positively.
- **Geometry-only α=1.00:** Three folds improve, but two larger regressions outweigh these gains, producing a negative mean difference.
- **Top-5 retrieval:** Improvements at intermediate hybrid weights do not consistently translate into better first-rank matching.

Overall, radial peak augmentation produces **mixed retrieval effects without consistent fold-level improvements**. The results suggest that peak features can alter the ranking of related motifs, but do not reliably improve the first retrieved match.

These differences are descriptive development-set observations and have not been established as statistically significant.

## 3. Multi-Class Discrimination Analysis

This section compares **pooled Top-1 predictions across all five folds (237 queries)** for Hybrid α=0.25. The pooled per-class metrics are distinct from fold-averaged retrieval and voting metrics.

### 3.1 Per-Class Performance Comparison

| Motif class | Support | Baseline P | Peaks P | Baseline R | Peaks R | Baseline F1 | Peaks F1 | Δ F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `eight_petal_rosette` | 34 | 0.6176 | 0.5714 | 0.6176 | 0.5882 | 0.6176 | 0.5797 | −0.0379 |
| `eight_pointed_star` | 54 | 0.6129 | 0.6333 | 0.7037 | 0.7037 | 0.6552 | 0.6667 | +0.0115 |
| `five_pointed_star` | 40 | 0.6098 | 0.6190 | 0.6250 | 0.6500 | 0.6173 | 0.6341 | +0.0169 |
| `rosette_other` | 31 | 0.6667 | 0.6552 | 0.6452 | 0.6129 | 0.6557 | 0.6333 | −0.0224 |
| `six_pointed_star` | 41 | 0.5833 | 0.5882 | 0.5122 | 0.4878 | 0.5455 | 0.5333 | −0.0121 |
| `sunburst` | 37 | 0.8800 | 0.8400 | 0.5946 | 0.5676 | 0.7097 | 0.6774 | −0.0323 |
| **Macro avg** | **237** | **0.6617** | **0.6512** | **0.6164** | **0.6017** | **0.6335** | **0.6208** | **−0.0127** |

*P = precision; R = recall. Macro averages are calculated from the six reported classes. Δ values are calculated from unrounded metrics where available. DINOv2 (α=0.0) results remain unchanged.*

**Key observations:**

- **Overall discrimination:** Pooled macro F1 decreases from approximately 0.6335 to 0.6208, indicating no aggregate improvement in Top-1 classification.
- **Star motifs:** `five_pointed_star` and `eight_pointed_star` show modest F1 improvements, while `six_pointed_star` deteriorates.
- **Rosette motifs:** Both rosette classes lose F1, particularly `eight_petal_rosette` (−0.0379).
- **Sunburst:** F1 decreases from 0.7097 to 0.6774, reflecting reductions in both precision and recall.

### 3.2 Star-Class Discrimination: The Point-Counting Problem

To assess whether radial peak features improve discrimination between five-, six-, and eight-pointed stars, we examine changes in precision, recall, and F1 independently under Hybrid Top-1 classification (α=0.25).

| Star class | Δ Precision | Δ Recall | Δ F1 |
|---|---:|---:|---:|
| `five_pointed_star` | +0.0093 | +0.0250 | +0.0169 |
| `six_pointed_star` | +0.0049 | −0.0244 | −0.0121 |
| `eight_pointed_star` | +0.0204 | +0.0000 | +0.0115 |

**Key observations:**

- **`five_pointed_star`:** Recall increases from 62.5% to 65.0%, corresponding to one additional correct prediction among 40 queries. Precision also increases slightly.
- **`six_pointed_star`:** Recall decreases from 51.2% to 48.8%, corresponding to one fewer correct prediction among 41 queries. The minor precision increase does not compensate for the recall loss.
- **`eight_pointed_star`:** Precision improves from 61.3% to 63.3%, while recall remains unchanged at 70.4%. This indicates fewer false-positive assignments to the class rather than additional correctly classified eight-pointed stars.

**Radial peaks provide selective improvements for five- and eight-pointed stars, but do not consistently resolve the point-counting problem.** The deterioration in six-pointed-star recall and overall macro F1 suggests that these descriptors do not provide a general improvement in fine-grained star discrimination under Hybrid Top-1 classification.

## 4. Confusion Pattern Analysis

The confusion-matrix difference is **Peaks − Baseline** for Hybrid Top-1 (α=0.25). Positive diagonal values indicate more correct predictions; negative off-diagonal values indicate fewer misclassifications of the corresponding type.

### 4.1 Confusion Matrix Analysis

![Confusion Matrix Δ — Peaks vs Baseline (Hybrid α=0.25)](figures/confusion_delta_hybrid.png)

### 4.2 Star-Class Confusion Changes

| True class | Baseline correct | Peaks correct | Δ |
|---|---:|---:|---:|
| `eight_pointed_star` | 38 / 54 | 38 / 54 | 0 |
| `five_pointed_star` | 25 / 40 | 26 / 40 | +1 |
| `six_pointed_star` | 21 / 41 | 20 / 41 | −1 |

Radial peak features slightly redistribute confusion among star classes:

- **`eight_pointed_star`:** One fewer query is misclassified as `six_pointed_star`, but one additional query is assigned to `eight_petal_rosette`.
- **`five_pointed_star`:** One fewer query is misclassified as `eight_pointed_star`, resulting in one additional correct prediction.
- **`six_pointed_star`:** One additional query is misclassified as `five_pointed_star`, while correct predictions decrease by one.

Overall, direct star-to-star misclassifications decrease by one, but the improvement is small and uneven across classes.

**Radial peaks do not consistently resolve the point-counting problem under Hybrid Top-1 classification.**

### 4.3 Other Motif Classes and Negative Controls

- **`eight_petal_rosette`:** Correct predictions decrease from 21 to 20 / 34. Two additional queries are assigned to `negative_control`.
- **`rosette_other`:** Correct predictions decrease from 20 to 19 / 31, with errors redistributed toward `eight_petal_rosette` and `sunburst`.
- **`sunburst`:** Correct predictions decrease from 22 to 21 / 37, with one additional assignment to `negative_control`.
- **Negative-control assignments:** Three additional valid motif queries are incorrectly assigned to `negative_control`.

Negative controls are retrieval candidates but **not evaluation queries**, explaining the all-zero `negative_control` row.

The confusion patterns indicate that radial peak descriptors produce localized improvements in star-class separation, but these are offset by regressions in other motif classes and increased negative-control assignments.

## 5. Class Voting Performance Comparison

This section compares baseline and feature-augmented class voting using artifact-deduplicated Top-K retrieval. The primary analysis focuses on Hybrid α=0.25.

Results are reported as **mean ± standard deviation across five cross-validation folds**. Δ values represent experiment − baseline.

### 5.1 Hybrid Voting Performance (α=0.25)

| Strategy | K | Baseline Accuracy | Peaks Accuracy | Δ Accuracy | Baseline Macro F1 | Peaks Macro F1 | Δ Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Top-1** | 1 | 0.6183 ± 0.0522 | 0.6056 ± 0.0530 | −0.0127 | 0.6227 ± 0.0426 | 0.6125 ± 0.0504 | −0.0102 |
| Majority | 3 | 0.6196 ± 0.0355 | 0.6033 ± 0.0101 | −0.0163 | 0.6151 ± 0.0294 | 0.6005 ± 0.0158 | −0.0146 |
| Majority | 5 | 0.6117 ± 0.0525 | 0.6033 ± 0.0193 | −0.0084 | 0.6065 ± 0.0457 | 0.6031 ± 0.0192 | −0.0034 |
| **Majority** | **7** | **0.6415 ± 0.0339** | **0.6414 ± 0.0309** | **−0.0001** | **0.6364 ± 0.0341** | **0.6382 ± 0.0313** | **+0.0018** |
| Weighted | 3 | 0.6196 ± 0.0355 | 0.6033 ± 0.0101 | −0.0163 | 0.6151 ± 0.0294 | 0.6005 ± 0.0158 | −0.0146 |
| Weighted | 5 | 0.6117 ± 0.0525 | 0.6030 ± 0.0287 | −0.0088 | 0.6075 ± 0.0463 | 0.6012 ± 0.0238 | −0.0063 |
| Weighted | 7 | 0.6334 ± 0.0364 | 0.6330 ± 0.0396 | −0.0005 | 0.6284 ± 0.0364 | 0.6295 ± 0.0382 | +0.0011 |

*Values are reported as mean ± standard deviation across five cross-validation folds. Δ values are calculated from unrounded means.*

**Key observations:**

- **Top-1 performance:** Radial peaks decrease both accuracy and macro F1, consistent with the overall Top-1 discrimination results.
- **Neighborhood voting:** At K=3 and K=5, both voting strategies generally perform worse than their corresponding baselines.
- **Best-performing configuration:** Majority K=7 achieves the highest peaks macro F1 (0.6382), marginally exceeding the baseline Majority K=7 result (0.6364).
- **Neighborhood size:** K=7 produces the strongest voting results, partially recovering the losses observed with smaller neighborhoods.
- **Weighting strategy:** Majority K=7 slightly outperforms Weighted K=7 in both accuracy and macro F1. Similarity weighting offers no consistent advantage.

Overall, radial peaks provide **small, configuration-dependent improvements in voting macro F1**, but no meaningful improvement in aggregate voting accuracy.

### 5.2 Per-Class Voting Performance

Per-class values below are **pooled across all five folds**, not fold-averaged macro F1. Results correspond to Hybrid α=0.25, Weighted K=7.

| Motif class | Δ Precision | Δ Recall | Δ F1 |
|---|---:|---:|---:|
| `eight_pointed_star` | +0.0000 | +0.0000 | +0.0000 |
| `five_pointed_star` | +0.0076 | +0.0500 | **+0.0321** |
| `six_pointed_star` | +0.0176 | +0.0000 | +0.0074 |
| `eight_petal_rosette` | −0.0064 | −0.0588 | **−0.0277** |
| `rosette_other` | −0.0265 | +0.0323 | +0.0044 |
| `sunburst` | +0.0341 | −0.0270 | −0.0071 |

**Key observations:**

- **Star classes:** Five-pointed-star recall improves by 0.0500, corresponding to two additional correct predictions. Six-pointed-star F1 improves slightly through increased precision, while eight-pointed-star performance remains unchanged.
- **Non-star classes:** `eight_petal_rosette` shows the largest regression (−0.0277 F1). `rosette_other` improves slightly, while `sunburst` declines marginally.
- **Class-dependent effects:** Radial peaks improve some star-class discrimination but do not produce uniform gains across motif families.

The improvements in individual star classes are consistent with the small increase in fold-averaged macro F1 under Weighted K=7 (0.6284 → 0.6295).

### 5.3 Per-Query Prediction Transitions

To examine how radial peaks affect individual voting predictions, baseline and peaks predictions were compared across 237 identical queries using Hybrid α=0.25, Weighted K=7.

| Transition | Query crops |
|---|---:|
| Both correct | 143 |
| Both wrong | 80 |
| Rescued | 7 |
| Regressed | 7 |

Of the 237 queries, **17 changed their predicted class**. seven were corrected (rescued), seven regressed, and three remained incorrect but switched to another class. Consequently, there is no net change in the total number of correctly classified query crops.

The number of predictions that changed class while remaining incorrect cannot be established from these transition counts alone.

**Prediction transitions by true motif class:**

| Motif class | Rescued | Regressed | Net change |
|---|---:|---:|---:|
| `eight_pointed_star` | 1 | 1 | 0 |
| `five_pointed_star` | 2 | 0 | +2 |
| `six_pointed_star` | 2 | 2 | 0 |
| `eight_petal_rosette` | 1 | 3 | −2 |
| `rosette_other` | 1 | 0 | +1 |
| `sunburst` | 0 | 1 | −1 |

**Key finding:** Star classes gain two net correct predictions, while non-star classes lose two. Five-pointed stars account for the net improvement among star motifs, whereas eight-petal rosettes account for the largest regression.

These results demonstrate that radial peak features redistribute classification errors rather than consistently improving prediction correctness.

### 5.4 Artifact-Grouped Transition Analysis

To determine whether prediction changes are concentrated within individual artifacts, crop-level transitions were grouped by source artifact and true motif class.

Among 14 artifact-class groups with changes in prediction correctness:

- **7** show a net improvement.
- **7** show a net regression.
- **0** exhibit mixed outcomes.

Overall, **17 predictions changed class across 17 distinct source artifacts**. Of these, 14 changed prediction correctness (seven rescued and seven regressed), while three remained incorrect despite switching to another class.

The seven rescued and seven regressed predictions therefore span 14 distinct artifacts, with no net change in correctly classified crops.

**Assessment:** Radial peak augmentation produces both improvements and regressions across independent source artifacts. The changes are not concentrated within multiply cropped artifacts, but they do not establish a consistent classification benefit.

These summaries describe crop-level prediction changes grouped by artifact; they do not represent independently computed artifact-level classification accuracy.

### 5.5 Voting Performance Assessment

Radial peaks provide **limited, class-dependent voting improvements**. Majority K=7 achieves the highest observed macro F1 (0.6382), marginally exceeding the corresponding baseline (0.6364).

Under Weighted K=7, improvements in five-pointed-star discrimination are offset by regressions in other motif classes. Per-query transitions confirm seven rescued and seven regressed predictions across distinct artifacts, producing no net change in overall classification accuracy.

**Radial peaks show selective promise for star-class voting but do not establish a consistent overall classification benefit.**

## 6. Key Findings and Interpretation

1. **Improved candidate retrieval does not guarantee better Top-1 classification.** At α=0.50 and α=0.75, some retrieval metrics improve, but overall Hit@1 at the primary Hybrid α=0.25 configuration decreases from 0.6183 to 0.6056.

2. **Top-1 point-count discrimination remains unresolved.** Five-pointed-star F1 improves slightly (+0.0169), while six-pointed-star F1 decreases (−0.0121). Overall pooled macro F1 declines from 0.6335 to 0.6208.

3. **Voting improvements depend on configuration.** Majority K=7 achieves the highest observed cross-validation macro F1 (0.6382), marginally exceeding its baseline (0.6364). Improvements are not consistent across neighborhood sizes or voting strategies.

4. **Weighted K=7 reveals class-dependent trade-offs.** Five-pointed-star F1 increases by 0.0321, while eight-petal-rosette F1 decreases by 0.0277. Per-query transitions reveal seven rescued and seven regressed predictions across 14 distinct artifacts, with no net accuracy improvement.

5. **The mechanism behind voting changes remains unverified.** Prediction transitions identify changes in classification outcomes, but further Top-K neighbor analysis would be needed to determine whether they arise from altered neighbor composition, similarity rankings, or score distributions.

### Limitations

These findings are exploratory development-set results from five artifact-grouped cross-validation folds. Multiple configurations were examined, and the observed improvements have not been established as statistically significant. The held-out test partition remains untouched.

**Overall assessment:** Radial peak descriptors produce localized improvements in retrieval and selected star-class classification results, but do not consistently improve overall performance. The initial point-counting hypothesis remains unconfirmed under Hybrid Top-1 classification, with only limited support from selected voting configurations.

**Decision**: Retain radial peaks as a candidate for Phase B feature-combination experiments due to localized improvements in star-class discrimination. However, their standalone contribution remains limited and requires validation through controlled ablations.