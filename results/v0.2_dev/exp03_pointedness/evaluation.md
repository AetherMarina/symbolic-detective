# v0.2 — Experiment 03: Pointedness (Radial Peak Width)

## 1. Objective and Experimental Setup

### Objective

Evaluate whether adding a **radial peak-width descriptor** improves fine-grained retrieval and discrimination of geometrically related motifs, particularly pointed stars, rosettes, and sunbursts.

### Experimental Hypothesis

The angular width of radial peaks provides complementary geometric information that may help distinguish narrow, pointed rays from broader or rounded petals.

### Feature Modification

Introduced `compute_radial_peak_width_features()`, which:

- Maps contour radii to a uniform 360-bin angular signal.
- Applies Gaussian smoothing to reduce contour noise.
- Detects radial peaks using prominence-based filtering.
- Computes the average peak width at half-prominence (`rel_height=0.5`).
- Normalizes the resulting width by 360.

Smaller values represent narrower radial peaks, while larger values indicate broader peaks.

The descriptor is enabled through `FEATURE_SET["pointedness"]`.

### Evaluation Protocol

The experiment follows the same evaluation protocol as the [v0.2 Development Baseline](../../v0.2_dev_baseline/evaluation.md):

- **Dataset:** Expanded v0.2 related-motif dataset.
- **Development partition:** 251 source artifacts, with 287 successfully extracted crops.
- **Queries:** 237 motif crops across six target classes.
- **Cross-validation:** Five stratified, artifact-grouped folds to prevent source-artifact leakage.
- **Held-out test:** 74 crops remain excluded from development evaluation.
- **Retrieval configurations:** DINOv2 (α=0.0), Hybrid (α ∈ {0.25, 0.50, 0.75}), and geometry-only (α=1.0).
- **Class voting:** Top-1 (K=1), majority voting, and similarity-weighted voting (K ∈ {3, 5, 7}), with artifact deduplication.

All comparisons use the frozen v0.2 development baseline to isolate the contribution of radial peak width.

## 2. Retrieval Performance Comparison

Results are reported as **mean ± standard deviation across five cross-validation folds**. Δ represents Pointedness − Baseline; positive values indicate improvement. Differences use the reported rounded results.

### 2.1 Overall Multi-Class Retrieval

| α | Metric | Baseline (Mean ± SD) | Pointedness (Mean ± SD) | Δ |
|---|---|---:|---:|---:|
| 0.00 | Hit@1 | 0.6279 ± 0.0347 | 0.6279 ± 0.0347 | +0.0000 |
| | Hit@5 | 0.8817 ± 0.0442 | 0.8817 ± 0.0442 | +0.0000 |
| | MRR | 0.7339 ± 0.0334 | 0.7339 ± 0.0334 | +0.0000 |
| 0.25 | Hit@1 | 0.6183 ± 0.0522 | 0.6137 ± 0.0597 | −0.0046 |
| | Hit@5 | 0.9069 ± 0.0396 | 0.9109 ± 0.0376 | +0.0040 |
| | MRR | 0.7383 ± 0.0309 | 0.7365 ± 0.0365 | −0.0017 |
| 0.50 | Hit@1 | 0.4973 ± 0.0333 | 0.4972 ± 0.0319 | −0.0001 |
| | Hit@5 | 0.8941 ± 0.0317 | 0.9024 ± 0.0498 | +0.0083 |
| | MRR | 0.6586 ± 0.0315 | 0.6624 ± 0.0300 | +0.0038 |
| 0.75 | Hit@1 | 0.3412 ± 0.0541 | 0.3548 ± 0.0619 | +0.0135 |
| | Hit@5 | 0.7801 ± 0.0477 | 0.7758 ± 0.0345 | −0.0043 |
| | MRR | 0.5341 ± 0.0507 | 0.5399 ± 0.0540 | +0.0058 |
| 1.00 | Hit@1 | 0.2531 ± 0.0350 | 0.2543 ± 0.0512 | +0.0012 |
| | Hit@5 | 0.6460 ± 0.0517 | 0.6412 ± 0.0681 | −0.0048 |
| | MRR | 0.4294 ± 0.0311 | 0.4288 ± 0.0386 | −0.0006 |

**Observations:**

- **DINOv2 (α=0.0):** Results remain unchanged, as expected, since the embedding representation is identical.
- **Hybrid (α=0.25):** Hit@5 improves slightly (+0.0040), whereas Hit@1 (−0.0046) and MRR (−0.0017) decline marginally.
- **Hybrid (α=0.50):** Hit@1 is essentially unchanged, with a small improvement in Hit@5 (+0.0083) and MRR (+0.0038).
- **Hybrid (α=0.75):** Hit@1 improves (+0.0135), but Hit@5 decreases (−0.0043); the effect is mixed.
- **Geometry-only (α=1.00):** Changes are negligible overall, with no consistent improvement across retrieval metrics.

### 2.2 Target-Class Retrieval: `eight_pointed_star` (54 Queries)

| α | Metric | Baseline (Mean ± SD) | Pointedness (Mean ± SD) | Δ |
|---|---|---:|---:|---:|
| 0.00 | Hit@1 | 0.7627 ± 0.1246 | 0.7627 ± 0.1246 | +0.0000 |
| | Hit@5 | 0.9452 ± 0.0451 | 0.9452 ± 0.0451 | +0.0000 |
| | MRR | 0.8298 ± 0.0914 | 0.8298 ± 0.0914 | +0.0000 |
| 0.25 | Hit@1 | 0.7079 ± 0.1517 | 0.6912 ± 0.1596 | −0.0167 |
| | Hit@5 | 0.9818 ± 0.0364 | 0.9818 ± 0.0364 | +0.0000 |
| | MRR | 0.8221 ± 0.0947 | 0.8181 ± 0.0959 | −0.0040 |
| 0.50 | Hit@1 | 0.5745 ± 0.0848 | 0.5745 ± 0.0848 | +0.0000 |
| | Hit@5 | 0.9118 ± 0.0915 | 0.9285 ± 0.0640 | +0.0167 |
| | MRR | 0.7191 ± 0.0726 | 0.7209 ± 0.0710 | +0.0018 |
| 0.75 | Hit@1 | 0.3885 ± 0.0628 | 0.3885 ± 0.0628 | +0.0000 |
| | Hit@5 | 0.8021 ± 0.1478 | 0.8006 ± 0.1170 | −0.0015 |
| | MRR | 0.5706 ± 0.0777 | 0.5781 ± 0.0747 | +0.0075 |
| 1.00 | Hit@1 | 0.3155 ± 0.0958 | 0.3136 ± 0.0889 | −0.0018 |
| | Hit@5 | 0.6694 ± 0.1369 | 0.6694 ± 0.1369 | +0.0000 |
| | MRR | 0.4715 ± 0.0850 | 0.4683 ± 0.0764 | −0.0033 |

**Observations:**

- **Hybrid (α=0.25):** Target-class Hit@1 decreases by 0.0167, while Hit@5 remains unchanged at 0.9818.
- **Hybrid (α=0.50):** Hit@5 increases by 0.0167, but Hit@1 is unchanged.
- **Hybrid (α=0.75):** Hit@1 remains unchanged and other ranking differences are small.
- **Geometry-only (α=1.00):** No meaningful improvement appears for the target class.

These results **do not support an improvement in first-rank eight-pointed-star retrieval** from pointedness alone. The isolated Top-5 gain at α=0.50 is not accompanied by better Hit@1.

### 2.3 Fold-Level Consistency and Retrieval Assessment

Paired fold-level differences were examined for overall Hit@1.

| α | Improved folds | Worsened folds | Unchanged folds | Mean Δ Hit@1 |
|---|---:|---:|---:|---:|
| 0.00 | 0 | 0 | 5 | +0.0000 |
| 0.25 | 1 | 2 | 2 | −0.0046 |
| 0.50 | 1 | 1 | 3 | −0.0001 |
| 0.75 | 3 | 1 | 1 | +0.0135 |
| 1.00 | 2 | 2 | 1 | +0.0012 |

**Key observations:**

- **Hybrid (α=0.25):** Only one fold improves, two worsen and two remain unchanged; the mean Hit@1 change is slightly negative.
- **Hybrid (α=0.50):** Three folds are unchanged; the positive and negative changes nearly cancel.
- **Hybrid (α=0.75):** Three of five folds improve, but the average gain remains small (+0.0135).
- **Geometry-only (α=1.00):** Two folds improve and two worsen, demonstrating variable effects despite a nearly unchanged mean.

Overall, pointedness produces **small and configuration-dependent retrieval changes**, without a consistent benefit for the primary α=0.25 hybrid or the eight-pointed-star target. These descriptive development-set differences have not been established as statistically significant.

## 3. Multi-Class Discrimination Analysis

This section compares **pooled Top-1 predictions across all five folds (237 queries)** for Hybrid α=0.25. The pooled per-class metrics are distinct from the fold-averaged retrieval and voting metrics.

### 3.1 Per-Class Performance Comparison

| Motif class | Support | Baseline F1 | Pointedness F1 | Δ F1 |
|---|---:|---:|---:|---:|
| eight_petal_rosette | 34 | 0.6176 | 0.6176 | +0.0000 |
| eight_pointed_star | 54 | 0.6552 | 0.6379 | −0.0172 |
| five_pointed_star | 40 | 0.6173 | 0.6250 | +0.0077 |
| rosette_other | 31 | 0.6557 | 0.6452 | −0.0106 |
| six_pointed_star | 41 | 0.5455 | 0.5455 | +0.0000 |
| sunburst | 37 | 0.7097 | 0.7097 | +0.0000 |
| **Macro avg** | **237** | **0.6335** | **0.6301** | **−0.0034** |
| **Micro avg** | **237** | **0.6323** | **0.6280** | **−0.0043** |
| **Weighted avg** | **237** | **0.6330** | **0.6290** | **−0.0040** |

*Δ F1 = Pointedness − Baseline, calculated from unrounded values. DINOv2 (α=0.0) per-class results remain unchanged.*

**Observations:**

- **Overall discrimination:** Macro F1 decreases marginally from 0.6335 to 0.6301, indicating no aggregate improvement in Top-1 classification.
- **Eight-pointed star:** F1 decreases by 0.0172, with small reductions in both precision and recall.
- **Five-pointed star:** F1 improves slightly (+0.0077), driven by higher precision while recall remains unchanged.
- **Six-pointed star:** Precision, recall, and F1 remain unchanged.
- **Rosette motifs:** `eight_petal_rosette` remains unchanged, while `rosette_other` shows a small F1 decrease (−0.0106).
- **Sunburst:** No change in Top-1 classification performance.

Overall, pointedness produces **minimal, class-dependent changes**, without a consistent improvement in multi-class discrimination.

## 3.2 Star-Class Discrimination: The Point-Counting Problem

To assess whether radial peak-width features improve discrimination between five-, six-, and eight-pointed stars, we examine changes in precision, recall, and F1 independently under Hybrid Top-1 classification (α=0.25).

| Star class | Δ Precision | Δ Recall | Δ F1 |
|---|---:|---:|---:|
| five_pointed_star | +0.0152 | +0.0000 | +0.0077 |
| six_pointed_star | +0.0000 | +0.0000 | +0.0000 |
| eight_pointed_star | −0.0161 | −0.0185 | −0.0172 |

**Key observations:**

- **`five_pointed_star`:** Precision increases from 0.6098 to 0.6250, while recall remains at 62.5%. The improvement reflects fewer false-positive predictions rather than additional correctly identified five-pointed stars.
- **`six_pointed_star`:** No changes in precision, recall, or F1, indicating that radial peak width does not improve discrimination of six-pointed stars.
- **`eight_pointed_star`:** Recall decreases from 70.4% to 68.5%, corresponding to one fewer correct prediction among 54 queries. Precision also decreases slightly.

**Radial peak width does not resolve the point-counting problem under Hybrid Top-1 classification.** The primary eight-pointed-star class shows a small regression, while improvements for five-pointed stars are limited to precision.

## 4. Confusion Pattern Analysis

The confusion-matrix difference is **Pointedness − Baseline** for Hybrid Top-1 (α=0.25). Positive diagonal values indicate additional correct predictions, while negative off-diagonal values indicate fewer misclassifications of the corresponding type.

### 4.1 Confusion Matrix Difference

![Confusion Matrix Delta — Pointedness vs Baseline](figures/confusion_delta_hybrid.png)

### 4.2 Key Observations

- **Eight-pointed stars:** One previously correct prediction is reassigned to `rosette_other`, reducing recall from 70.4% to 68.5% (38 → 37 correct predictions out of 54).
- **Six-pointed stars:** One incorrect prediction shifts from `five_pointed_star` to `eight_pointed_star`. The number of correctly classified six-pointed stars remains unchanged at 21 / 41.
- **Five-pointed stars:** No changes occur in the confusion-matrix row. The slight increase in precision results from one fewer six-pointed-star query being incorrectly assigned to this class.
- **Other motif classes:** The confusion-matrix rows for `eight_petal_rosette`, `rosette_other`, and `sunburst` remain unchanged.
- **Negative controls:** No changes occur in assignments to `negative_control`.

Negative controls are retrieval candidates but not evaluation queries, explaining the all-zero `negative_control` row.

### 4.3 Confusion Assessment

The confusion-matrix delta shows **one fewer correct Top-1 prediction** across 237 queries.

Only two prediction assignments change, both involving star-shaped motifs. One introduces a new eight-pointed-star misclassification, while the other redistributes an existing error between star classes.

Radial peak width therefore does not improve the separation of closely related star geometries under Hybrid Top-1 classification.

These findings suggest that pointedness contributes little additional discrimination when used independently with the baseline geometric representation. Its potential value as a complementary feature in combined-feature experiments remains an open question.

## 5. Class Voting Performance Comparison

This section compares baseline and pointedness-augmented class voting using artifact-deduplicated Top-K retrieval. The analysis focuses on Hybrid α=0.25.

Results are reported as **mean ± standard deviation across five cross-validation folds**. Δ represents Pointedness − Baseline, calculated from unrounded means.

### 5.1 Hybrid Voting Performance (α=0.25)

| Strategy | K | Baseline Accuracy | Pointedness Accuracy | Δ Accuracy | Baseline Macro F1 | Pointedness Macro F1 | Δ Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Top-1 | 1 | 0.6183 ± 0.0522 | 0.6137 ± 0.0597 | −0.0046 | 0.6227 ± 0.0426 | 0.6190 ± 0.0506 | −0.0037 |
| Majority | 3 | 0.6196 ± 0.0355 | 0.6191 ± 0.0448 | −0.0004 | 0.6151 ± 0.0294 | 0.6163 ± 0.0371 | +0.0012 |
| Majority | 5 | 0.6117 ± 0.0525 | 0.6158 ± 0.0313 | +0.0041 | 0.6065 ± 0.0457 | 0.6086 ± 0.0274 | +0.0020 |
| **Majority** | **7** | **0.6415 ± 0.0339** | **0.6335 ± 0.0418** | **−0.0080** | **0.6364 ± 0.0341** | **0.6228 ± 0.0385** | **−0.0136** |
| Weighted | 3 | 0.6196 ± 0.0355 | 0.6191 ± 0.0448 | −0.0004 | 0.6151 ± 0.0294 | 0.6163 ± 0.0371 | +0.0012 |
| Weighted | 5 | 0.6117 ± 0.0525 | 0.6118 ± 0.0365 | +0.0001 | 0.6075 ± 0.0463 | 0.6061 ± 0.0325 | −0.0014 |
| Weighted | 7 | 0.6334 ± 0.0364 | 0.6213 ± 0.0461 | −0.0121 | 0.6284 ± 0.0364 | 0.6137 ± 0.0420 | −0.0147 |

*Δ values are calculated from unrounded means.*

**Key observations:**

- **Top-1 performance:** Pointedness slightly decreases both accuracy (−0.0046) and macro F1 (−0.0037).
- **Neighborhood voting:** Small macro F1 improvements occur at K=3 and Majority K=5, but they do not translate into substantial performance gains.
- **Best-performing configuration:** Majority K=7 achieves the highest experimental accuracy (0.6335) and macro F1 (0.6228), both below its corresponding baseline.
- **Larger neighborhoods:** At K=7, both majority and weighted voting perform worse than their baseline configurations.
- **Weighting strategy:** Similarity-weighted voting offers no consistent advantage over majority voting.

### 5.2 Voting Performance Assessment

Pointedness produces **small, configuration-dependent changes in voting performance**, without improving the strongest development baseline.

Under Weighted K=7, per-class F1 changes are:

| Motif class | Δ Precision | Δ Recall | Δ F1 |
|---|---:|---:|---:|
| `eight_pointed_star` | −0.0097 | +0.0000 | −0.0059 |
| `five_pointed_star` | −0.0169 | +0.0000 | −0.0070 |
| `six_pointed_star` | +0.0176 | +0.0000 | +0.0074 |
| `eight_petal_rosette` | −0.0338 | −0.0588 | −0.0441 |
| `rosette_other` | −0.0357 | −0.0323 | −0.0339 |
| `sunburst` | +0.0000 | +0.0000 | +0.0000 |

The largest regression occurs for `eight_petal_rosette` (Δ F1 = −0.0441). Six-pointed stars gain a small amount of precision, but recall remains unchanged.

**Per-query prediction transitions (Hybrid α=0.25, Weighted K=7):**

| Transition | Query crops |
|---|---:|
| Both correct | 145 |
| Both wrong | 85 |
| Rescued | 2 |
| Regressed | 5 |

Among the 237 evaluated queries, two previously incorrect predictions are corrected, while five previously correct predictions regress. This produces a **net loss of three correctly classified crops**.

The regressions primarily affect `eight_petal_rosette` (two queries), with one additional regression each for `rosette_other`, `six_pointed_star`, and `sunburst`.

The two rescued queries belong to `six_pointed_star` and `sunburst`, respectively.

These results indicate that pointedness changes a small number of voting outcomes but does not consistently improve classification. The feature remains a candidate for combined-feature evaluation rather than a standalone improvement.

## 6. Key Findings and Interpretation

1. **Retrieval effects are small and configuration-dependent.** At Hybrid α=0.25, overall Hit@1 decreases slightly (0.6183 → 0.6137), while Hit@5 improves marginally (0.9069 → 0.9109). The largest overall Hit@1 improvement occurs at α=0.75 (+0.0135), but the effects are not consistent across retrieval metrics or folds.

2. **Eight-pointed-star discrimination does not improve.** Target-class retrieval Hit@1 decreases from 0.7079 to 0.6912 at α=0.25, while Hit@5 remains unchanged. Under Hybrid Top-1 classification, eight-pointed-star F1 declines from 0.6552 to 0.6379, with one fewer correct prediction among 54 queries.

3. **Multi-class discrimination remains largely unchanged.** Pooled Macro F1 decreases slightly from 0.6335 to 0.6301. Five-pointed-star F1 improves marginally (+0.0077), while `eight_pointed_star` (−0.0172) and `rosette_other` (−0.0106) regress. The confusion-matrix delta shows one fewer correct Top-1 prediction across 237 queries.

4. **Neighborhood voting provides no consistent additional benefit.** Small improvements occur at K=3 and Majority K=5, but both K=7 strategies perform worse than their corresponding baselines. Weighted K=7 Macro F1 declines from 0.6284 to 0.6137 (Δ = −0.0147), with two rescued and five regressed predictions.

### Limitations

These findings are exploratory development-set results from five artifact-grouped cross-validation folds. Multiple configurations were examined, and the observed improvements have not been established as statistically significant. The held-out test partition remains untouched.

**Overall assessment:** Radial peak width introduces limited, potentially complementary geometric information, but its effects on retrieval and classification are small and inconsistent. The initial hypothesis is **not supported for improving Hybrid Top-1 eight-pointed-star discrimination** or neighborhood voting. Marginal Top-5 retrieval gains occur in selected configurations but do not establish a reliable overall improvement.

Unlike a direct tip-curvature descriptor, radial peak width captures the angular breadth of radial peaks and may therefore contribute differently when combined with other geometric features.

**Decision:** Do not prioritize pointedness for Phase B feature combinations. The descriptor shows no consistent standalone benefit and slightly degrades key classification metrics. Retain it only as an optional ablation to investigate potential feature interactions.