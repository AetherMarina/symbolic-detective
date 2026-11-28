# v0.2 — Experiment 04: Radius (Radial Valley Depth)

## 1. Objective and Experimental Setup

### Objective

Evaluate whether adding a **radial radius-ratio descriptor** improves fine-grained retrieval and discrimination of geometrically related motifs, particularly stars, rosettes, and sunbursts with different degrees of radial indentation.

### Experimental Hypothesis

The relative depth of valleys between radial peaks provides complementary geometric information that may help distinguish deeply indented star shapes from motifs with shallower radial structures, such as certain rosettes.

### Feature Modification

Introduced `compute_radius_features()`, which:

- Maps contour radii to a uniform 360-bin angular signal.
- Applies Gaussian smoothing to reduce contour noise.
- Detects radial peaks (outer radii) and valleys (inner radii) using prominence-based filtering.
- Computes the ratio between median valley radius and median peak radius.

The descriptor is defined as:

$
\text{radius ratio} = \frac{\text{median valley radius}}{\text{median peak radius}}
$

Lower values indicate deeper radial indentations, while values closer to 1.0 indicate shallower indentations or approximately circular shapes.

The descriptor is enabled through `FEATURE_SET["radius"]`.

### Evaluation Protocol

The experiment follows the same evaluation protocol as the [v0.2 Development Baseline](../../v0.2_dev_baseline/evaluation.md):

- **Dataset:** Expanded v0.2 related-motif dataset.
- **Development partition:** 251 source artifacts, with 287 successfully extracted crops.
- **Queries:** 237 motif crops across six target classes.
- **Cross-validation:** Five stratified, artifact-grouped folds to prevent source-artifact leakage.
- **Held-out test:** 74 crops remain excluded from development evaluation.
- **Retrieval configurations:** DINOv2 (α=0.0), Hybrid (α ∈ {0.25, 0.50, 0.75}), and geometry-only (α=1.0).
- **Class voting:** Top-1 (K=1), majority voting, and similarity-weighted voting (K ∈ {3, 5, 7}), with artifact deduplication.

All comparisons use the frozen v0.2 development baseline to isolate the contribution of the radial radius-ratio descriptor.

## 2. Retrieval Performance Comparison

Results are reported as **mean ± standard deviation across five cross-validation folds**. Δ represents Radius − Baseline, calculated from unrounded means; positive values indicate improvement.

### 2.1 Overall Multi-Class Retrieval

| α | Metric | Baseline (Mean ± SD) | Radius (Mean ± SD) | Δ |
|---|---|---:|---:|---:|
| 0.00 | Hit@1 | 0.628 ± 0.035 | 0.628 ± 0.035 | +0.0000 |
| | Hit@5 | 0.882 ± 0.044 | 0.882 ± 0.044 | +0.0000 |
| | MRR | 0.734 ± 0.033 | 0.734 ± 0.033 | +0.0000 |
| 0.25 | Hit@1 | 0.618 ± 0.052 | 0.614 ± 0.048 | −0.0042 |
| | Hit@5 | 0.907 ± 0.040 | 0.890 ± 0.038 | −0.0170 |
| | MRR | 0.738 ± 0.031 | 0.736 ± 0.030 | −0.0024 |
| 0.50 | Hit@1 | 0.497 ± 0.033 | 0.480 ± 0.046 | −0.0173 |
| | Hit@5 | 0.894 ± 0.032 | 0.885 ± 0.058 | −0.0086 |
| | MRR | 0.659 ± 0.032 | 0.646 ± 0.039 | −0.0124 |
| 0.75 | Hit@1 | 0.341 ± 0.054 | 0.354 ± 0.073 | +0.0129 |
| | Hit@5 | 0.780 ± 0.048 | 0.784 ± 0.068 | +0.0040 |
| | MRR | 0.534 ± 0.051 | 0.544 ± 0.062 | +0.0098 |
| 1.00 | Hit@1 | 0.253 ± 0.035 | 0.278 ± 0.065 | +0.0247 |
| | Hit@5 | 0.646 ± 0.052 | 0.625 ± 0.060 | −0.0209 |
| | MRR | 0.429 ± 0.031 | 0.445 ± 0.058 | +0.0158 |

*Δ values are computed from unrounded means.*

**Observations:**

- **DINOv2 (α=0.0):** Results remain unchanged, as expected.
- **Hybrid (α=0.25):** All three retrieval metrics decrease slightly, with the largest reduction in Hit@5 (−0.0170).
- **Hybrid (α=0.50):** Performance decreases across Hit@1, Hit@5, and MRR.
- **Hybrid (α=0.75):** Small improvements appear across all three metrics, although absolute performance remains below the lower-α configurations.
- **Geometry-only (α=1.0):** Hit@1 improves by 0.0247 and MRR by 0.0158, while Hit@5 decreases by 0.0209.

Overall, radius augmentation produces **mixed retrieval effects**, with modest improvements at higher geometric weights but no consistent benefit under the primary Hybrid α=0.25 configuration.

### 2.2 Target-Class Retrieval: `eight_pointed_star` (54 Queries)

| α | Metric | Baseline (Mean ± SD) | Radius (Mean ± SD) | Δ |
|---|---|---:|---:|---:|
| 0.00 | Hit@1 | 0.763 ± 0.125 | 0.763 ± 0.125 | +0.0000 |
| | Hit@5 | 0.945 ± 0.045 | 0.945 ± 0.045 | +0.0000 |
| | MRR | 0.830 ± 0.091 | 0.830 ± 0.091 | +0.0000 |
| 0.25 | Hit@1 | 0.708 ± 0.152 | 0.728 ± 0.153 | +0.0197 |
| | Hit@5 | 0.982 ± 0.036 | 0.982 ± 0.036 | +0.0000 |
| | MRR | 0.822 ± 0.095 | 0.839 ± 0.091 | +0.0172 |
| 0.50 | Hit@1 | 0.575 ± 0.085 | 0.558 ± 0.104 | −0.0167 |
| | Hit@5 | 0.912 ± 0.092 | 0.947 ± 0.069 | +0.0348 |
| | MRR | 0.719 ± 0.073 | 0.720 ± 0.079 | +0.0012 |
| 0.75 | Hit@1 | 0.389 ± 0.063 | 0.372 ± 0.101 | −0.0167 |
| | Hit@5 | 0.802 ± 0.148 | 0.870 ± 0.100 | +0.0682 |
| | MRR | 0.571 ± 0.078 | 0.582 ± 0.083 | +0.0111 |
| 1.00 | Hit@1 | 0.315 ± 0.096 | 0.317 ± 0.056 | +0.0018 |
| | Hit@5 | 0.669 ± 0.137 | 0.708 ± 0.128 | +0.0382 |
| | MRR | 0.472 ± 0.085 | 0.495 ± 0.068 | +0.0235 |

*Δ values are computed from unrounded means.*

**Observations:**

- **Hybrid (α=0.25):** Hit@1 improves by 0.0197 and MRR by 0.0172, while Hit@5 remains unchanged.
- **Hybrid (α=0.50):** Hit@5 improves by 0.0348, but Hit@1 decreases by 0.0167.
- **Hybrid (α=0.75):** The largest Hit@5 improvement occurs here (+0.0682), accompanied by a small reduction in Hit@1.
- **Geometry-only (α=1.0):** Hit@5 and MRR improve, while Hit@1 remains nearly unchanged.

For the primary eight-pointed-star class, radius augmentation provides **positive retrieval signals**, particularly at α=0.25, where both Hit@1 and MRR improve. At higher geometric weights, improvements are more pronounced in Hit@5 than Hit@1.

### 2.3 Retrieval Assessment

The radial radius-ratio descriptor produces mixed overall retrieval performance but shows potentially useful improvements for eight-pointed-star retrieval.

At the primary Hybrid α=0.25 configuration, overall Hit@1 decreases slightly (−0.0042), while target-class Hit@1 improves (+0.0197) and MRR increases (+0.0172).

**Fold-level consistency (overall Hit@1):**

| α | Improved folds | Worsened folds | Unchanged folds | Mean Δ Hit@1 |
|---|---:|---:|---:|---:|
| 0.00 | 0 | 0 | 5 | +0.0000 |
| 0.25 | 1 | 2 | 2 | −0.0042 |
| 0.50 | 0 | 3 | 2 | −0.0173 |
| 0.75 | 4 | 1 | 0 | +0.0129 |
| 1.00 | 3 | 2 | 0 | +0.0247 |

**Key observations:**

- **Hybrid α=0.25:** Overall Hit@1 improves in only one fold, with two regressions and two unchanged folds.
- **Hybrid α=0.50:** No folds improve; three worsen and two remain unchanged.
- **Hybrid α=0.75:** Four of five folds improve, providing the most consistent positive direction among the evaluated geometric weights.
- **Geometry-only α=1.0:** Three folds improve, but the variation across folds remains substantial.

The results suggest that radial indentation depth can influence retrieval rankings and may provide useful information for distinguishing eight-pointed stars. However, the effects are configuration-dependent and do not establish a consistent overall retrieval improvement.

These findings are exploratory development-set observations and have not been established as statistically significant.

## 3. Multi-Class Discrimination Analysis

This section compares **pooled Top-1 predictions across all five folds (237 queries)** for Hybrid α=0.25. The pooled per-class metrics are distinct from the fold-averaged retrieval and voting metrics.

### 3.1 Per-Class Performance Comparison

| Motif class | Support | Baseline F1 | Radius F1 | Δ F1 |
|---|---:|---:|---:|---:|
| eight_petal_rosette | 34 | 0.6176 | 0.5970 | −0.0206 |
| eight_pointed_star | 54 | 0.6552 | 0.6667 | +0.0115 |
| five_pointed_star | 40 | 0.6173 | 0.6250 | +0.0077 |
| rosette_other | 31 | 0.6557 | 0.6250 | −0.0307 |
| six_pointed_star | 41 | 0.5455 | 0.5333 | −0.0121 |
| sunburst | 37 | 0.7097 | 0.7097 | +0.0000 |
| **Macro avg** | **237** | **0.6335** | **0.6261** | **−0.0074** |
| **Micro avg** | **237** | **0.6323** | **0.6280** | **−0.0043** |
| **Weighted avg** | **237** | **0.6330** | **0.6278** | **−0.0052** |

*Δ F1 = Radius − Baseline, calculated from unrounded values. DINOv2 (α=0.0) per-class results remain unchanged.*

**Observations:**

- **Overall discrimination:** Macro F1 decreases slightly from 0.6335 to 0.6261, indicating no aggregate improvement in Top-1 classification.
- **Eight-pointed star:** F1 improves by 0.0115, with recall increasing from 70.4% to 72.2%, corresponding to one additional correctly classified query.
- **Five-pointed star:** F1 improves slightly (+0.0077), driven by increased precision while recall remains unchanged.
- **Six-pointed star:** F1 decreases by 0.0121, primarily due to reduced recall (51.2% → 48.8%).
- **Rosette motifs:** Both rosette classes regress, particularly `rosette_other` (−0.0307).
- **Sunburst:** Precision, recall, and F1 remain unchanged.

Overall, radius augmentation produces **class-dependent effects**, with localized improvements for five- and eight-pointed stars but regressions among rosette classes and six-pointed stars.

### 3.2 Star-Class Discrimination: The Point-Counting Problem

To assess whether the radius-ratio descriptor improves discrimination between five-, six-, and eight-pointed stars, we examine changes in precision, recall, and F1 independently under Hybrid Top-1 classification (α=0.25).

| Star class | Δ Precision | Δ Recall | Δ F1 |
|---|---:|---:|---:|
| five_pointed_star | +0.0152 | +0.0000 | +0.0077 |
| six_pointed_star | +0.0049 | −0.0244 | −0.0121 |
| eight_pointed_star | +0.0061 | +0.0185 | +0.0115 |

**Key observations:**

- **`five_pointed_star`:** Precision increases from 0.6098 to 0.6250, while recall remains unchanged at 62.5%. The improvement reflects fewer false-positive assignments to this class.
- **`six_pointed_star`:** Recall decreases from 51.2% to 48.8%, corresponding to one fewer correct prediction among 41 queries.
- **`eight_pointed_star`:** Recall increases from 70.4% to 72.2%, corresponding to one additional correct prediction among 54 queries. Precision also improves slightly.

**Radius provides limited improvements for five- and eight-pointed stars, but does not consistently resolve the point-counting problem.** The regression in six-pointed-star recall and decrease in overall macro F1 indicate that the feature does not provide a general improvement in fine-grained star discrimination under Hybrid Top-1 classification.

## 4. Confusion Pattern Analysis

The confusion-matrix difference is **Radius − Baseline** for Hybrid Top-1 (α=0.25). Positive diagonal values indicate additional correct predictions, while negative off-diagonal values indicate fewer misclassifications of the corresponding type.

### 4.1 Confusion Matrix Difference

![Confusion Matrix Delta — Radius vs Baseline](figures/confusion_delta_hybrid.png)

### 4.2 Key Observations

- **Eight-pointed stars:** Correct predictions increase from 38 to 39 / 54. Misclassifications as `five_pointed_star` and `six_pointed_star` each decrease by one, while assignments to `rosette_other` increase by one. This provides a small positive signal for star-class discrimination.
- **Six-pointed stars:** Correct predictions decrease from 21 to 20 / 41, with one additional query misclassified as `five_pointed_star`.
- **Eight-petal rosettes:** Correct predictions decrease from 21 to 20 / 34. Two additional queries are assigned to `rosette_other`, while assignments to `five_pointed_star` decrease by one.
- **Five-pointed stars:** Correct predictions remain unchanged at 25 / 40. Precision improves slightly because fewer eight-pointed-star queries are incorrectly assigned to this class.
- **Other motif classes:** The confusion-matrix rows for `rosette_other` and `sunburst` remain unchanged.
- **Negative controls:** No changes occur in assignments to `negative_control`.

Negative controls are retrieval candidates but not evaluation queries, explaining the all-zero `negative_control` row.

### 4.3 Confusion Assessment

The confusion-matrix delta shows **one fewer correct Top-1 prediction** across 237 queries.

Radius augmentation reduces some direct star-to-star confusions involving eight-pointed stars, producing one additional correct prediction for the primary target class. However, this improvement is offset by regressions in six-pointed stars and eight-petal rosettes.

The changes indicate **localized benefits for eight-pointed-star discrimination rather than a consistent improvement across motif classes**.

Combined with the target-class retrieval improvements observed in Section 2, these results provide a reason to examine whether radial indentation depth contributes complementary information in Phase B feature-combination experiments. However, its standalone classification benefit remains unconfirmed.

## 5. Class Voting Performance Comparison

This section compares baseline and radius-augmented class voting using artifact-deduplicated Top-K retrieval. The analysis focuses on Hybrid α=0.25.

Results are reported as **mean ± standard deviation across five cross-validation folds**. Δ represents Radius − Baseline, calculated from unrounded means.

### 5.1 Hybrid Voting Performance (α=0.25)

| Strategy | K | Baseline Accuracy | Radius Accuracy | Δ Accuracy | Baseline Macro F1 | Radius Macro F1 | Δ Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Top-1 | 1 | 0.6183 ± 0.0522 | 0.6142 ± 0.0483 | −0.0042 | 0.6227 ± 0.0426 | 0.6134 ± 0.0415 | −0.0093 |
| Majority | 3 | 0.6196 ± 0.0355 | 0.6071 ± 0.0264 | −0.0125 | 0.6151 ± 0.0294 | 0.5980 ± 0.0256 | −0.0170 |
| Majority | 5 | 0.6117 ± 0.0525 | 0.6242 ± 0.0208 | +0.0125 | 0.6065 ± 0.0457 | 0.6170 ± 0.0194 | +0.0105 |
| Majority | 7 | 0.6415 ± 0.0339 | 0.6081 ± 0.0440 | −0.0334 | 0.6364 ± 0.0341 | 0.5973 ± 0.0447 | −0.0392 |
| Weighted | 3 | 0.6196 ± 0.0355 | 0.6071 ± 0.0264 | −0.0125 | 0.6151 ± 0.0294 | 0.5980 ± 0.0256 | −0.0170 |
| Weighted | 5 | 0.6117 ± 0.0525 | 0.6198 ± 0.0315 | +0.0081 | 0.6075 ± 0.0463 | 0.6154 ± 0.0233 | +0.0079 |
| Weighted | 7 | 0.6334 ± 0.0364 | 0.6041 ± 0.0488 | −0.0293 | 0.6284 ± 0.0364 | 0.5939 ± 0.0480 | −0.0345 |

*Δ values are calculated from unrounded means.*

**Key observations:**

- **Top-1 performance:** Accuracy decreases slightly (−0.0042), while macro F1 declines by 0.0093.
- **K=3 voting:** Both majority and weighted voting regress, with macro F1 decreasing by 0.0170.
- **K=5 voting:** Small improvements appear under both strategies, particularly Majority K=5 (Δ Macro F1 = +0.0105).
- **K=7 voting:** Both strategies exhibit substantial regressions. Majority K=7 macro F1 decreases by 0.0392, while Weighted K=7 decreases by 0.0345.
- **Best experimental macro F1:** Majority K=5 achieves 0.6170, remaining below the strongest baseline configuration (Majority K=7, 0.6364).

### 5.2 Voting Performance Assessment

Radius augmentation produces **configuration-dependent voting changes**, with limited improvements at K=5 but substantial regressions at K=7.

Under Weighted K=7, per-class performance changes are:

| Motif class | Δ Precision | Δ Recall | Δ F1 |
|---|---:|---:|---:|
| `eight_pointed_star` | −0.0192 | +0.0000 | −0.0117 |
| `five_pointed_star` | +0.0000 | +0.0000 | +0.0000 |
| `six_pointed_star` | +0.0000 | +0.0000 | +0.0000 |
| `eight_petal_rosette` | −0.0576 | −0.0882 | −0.0704 |
| `rosette_other` | −0.1071 | −0.0645 | −0.0845 |
| `sunburst` | −0.0059 | −0.0541 | −0.0393 |

The largest regressions occur for `rosette_other` (Δ F1 = −0.0845) and `eight_petal_rosette` (−0.0704). Eight-pointed-star F1 also decreases slightly despite unchanged recall.

**Per-query prediction transitions (Hybrid α=0.25, Weighted K=7):**

| Transition | Query crops |
|---|---:|
| Both correct | 143 |
| Both wrong | 87 |
| Rescued | 0 |
| Regressed | 7 |

Among the 237 evaluated queries, **seven previously correct predictions regress, while no previously incorrect predictions are corrected**. This produces a net loss of seven correctly classified crops.

Regressions are distributed across:

- `eight_petal_rosette`: 3 queries
- `rosette_other`: 2 queries
- `sunburst`: 2 queries

No changes in prediction correctness occur for the three star classes under Weighted K=7.

These results indicate that radius augmentation can alter neighborhood voting outcomes, but the observed changes predominantly degrade classification under the strongest baseline neighborhood size.

**Assessment:** Radius shows limited positive effects at K=5, but its substantial K=7 regressions and absence of rescued predictions under Weighted K=7 do not support it as a standalone improvement for neighborhood voting.

## 6. Key Findings and Interpretation

1. **Overall retrieval performance is mixed and configuration-dependent.** At Hybrid α=0.25, overall Hit@1 decreases slightly (0.6183 → 0.6142), while Hit@5 declines by 0.0170. Geometry-only Hit@1 improves by 0.0247, but its absolute performance remains substantially below DINOv2-only retrieval.

2. **Eight-pointed-star retrieval and Top-1 discrimination show localized improvements.** At Hybrid α=0.25, target-class Hit@1 increases from 0.7079 to 0.7276 (+0.0197), while MRR improves by 0.0172. Under pooled Hybrid Top-1 classification, eight-pointed-star F1 increases from 0.6552 to 0.6667 (+0.0115), corresponding to one additional correct prediction among 54 queries. Target Hit@5 also improves at higher geometric weights, with the largest gain at α=0.75 (+0.0682).

3. **Multi-class Top-1 discrimination does not improve overall.** Pooled Macro F1 decreases from 0.6335 to 0.6261 (−0.0074). While `eight_pointed_star` and `five_pointed_star` improve slightly, `rosette_other` (−0.0307), `eight_petal_rosette` (−0.0206), and `six_pointed_star` (−0.0121) regress. The confusion-matrix delta shows one fewer correct Top-1 prediction across 237 queries.

4. **Neighborhood voting shows substantial regressions at K=7.** Although Majority K=5 improves Macro F1 by 0.0105, Majority K=7 decreases by 0.0392 and Weighted K=7 decreases by 0.0345. Under Weighted K=7, seven previously correct predictions regress, with no rescued predictions. Improvements in target-class retrieval and Top-1 classification therefore do not translate into better neighborhood voting performance.

### Limitations

These findings are exploratory development-set results from five artifact-grouped cross-validation folds. Multiple configurations were examined, and the observed improvements have not been established as statistically significant. The held-out test partition remains untouched.

**Overall assessment:** The radial radius-ratio descriptor produces mixed retrieval and classification results, with localized improvements in eight-pointed-star retrieval and Top-1 discrimination but weaker overall multi-class performance and substantial regressions in K=7 neighborhood voting.

The initial hypothesis is **partially supported for eight-pointed-star retrieval and Top-1 discrimination**, but **not supported as a general improvement in fine-grained motif classification or neighborhood voting**.

Radius captures relative radial indentation depth, a geometric property distinct from the angular peak breadth measured by pointedness. Whether this information provides complementary value when combined with other geometric descriptors remains unverified.

**Decision:** Retain radius as a secondary candidate for Phase B combined-feature ablations, prioritizing radial peaks. Evaluate whether radius contributes additional eight-pointed-star discrimination without increasing rosette confusion or degrading neighborhood voting. Do not select it as a standalone improvement for the final v0.2 configuration.
