# v0.2 — Experiment 05: Central Structure (Central Edge Density)

## 1. Objective and Experimental Setup

### Objective

Evaluate whether adding a **central edge-density descriptor** improves fine-grained retrieval and discrimination of geometrically related motifs, particularly stars and rosettes with different internal structures.

### Experimental Hypothesis

The density of internal edges within the central region of a motif provides complementary structural information that may help distinguish rosettes with prominent central rings, disks, or decorative elements from stars with simpler central structures.

### Feature Modification

Introduced `compute_central_structure_features()`, which:

- Defines a circular central region extending to 30% of the motif's maximum contour radius.
- Computes the number of edge pixels within the central region.
- Normalizes the edge count by the total number of pixels in the central region.

The descriptor is defined as:

$
\text{central density} = \frac{\text{edge pixels within central region}}{\text{total pixels within central region}}
$

Higher values indicate greater internal edge density, while lower values indicate fewer detected edges within the central region.

The descriptor is enabled through `FEATURE_SET["central_structure"]`.

### Evaluation Protocol

The experiment follows the same evaluation protocol as the [v0.2 Development Baseline](../../v0.2_dev_baseline/evaluation.md):

- **Dataset:** Expanded v0.2 related-motif dataset.
- **Development partition:** 251 source artifacts, with 287 successfully extracted crops.
- **Queries:** 237 motif crops across six target classes.
- **Cross-validation:** Five stratified, artifact-grouped folds to prevent source-artifact leakage.
- **Held-out test:** 74 crops remain excluded from development evaluation.
- **Retrieval configurations:** DINOv2 (α=0.0), Hybrid (α ∈ {0.25, 0.50, 0.75}), and geometry-only (α=1.0).
- **Class voting:** Top-1 (K=1), majority voting, and similarity-weighted voting (K ∈ {3, 5, 7}), with artifact deduplication.

All comparisons use the frozen v0.2 development baseline to isolate the contribution of the central edge-density descriptor.

## 2. Retrieval Performance Comparison

Results are reported as **mean ± standard deviation across five cross-validation folds**. Δ represents Central Structure − Baseline, calculated from unrounded means; positive values indicate improvement.

### 2.1 Overall Multi-Class Retrieval

| α | Metric | Baseline (Mean ± SD) | Central Structure (Mean ± SD) | Δ |
|---|---|---:|---:|---:|
| 0.00 | Hit@1 | 0.628 ± 0.035 | 0.628 ± 0.035 | +0.0000 |
| | Hit@5 | 0.882 ± 0.044 | 0.882 ± 0.044 | +0.0000 |
| | MRR | 0.734 ± 0.033 | 0.734 ± 0.033 | +0.0000 |
| 0.25 | Hit@1 | 0.618 ± 0.052 | 0.607 ± 0.036 | −0.0113 |
| | Hit@5 | 0.907 ± 0.040 | 0.898 ± 0.035 | −0.0085 |
| | MRR | 0.738 ± 0.031 | 0.727 ± 0.026 | −0.0116 |
| 0.50 | Hit@1 | 0.497 ± 0.033 | 0.497 ± 0.052 | −0.0001 |
| | Hit@5 | 0.894 ± 0.032 | 0.902 ± 0.033 | +0.0078 |
| | MRR | 0.659 ± 0.032 | 0.658 ± 0.039 | −0.0007 |
| 0.75 | Hit@1 | 0.341 ± 0.054 | 0.359 ± 0.070 | +0.0177 |
| | Hit@5 | 0.780 ± 0.048 | 0.788 ± 0.054 | +0.0077 |
| | MRR | 0.534 ± 0.051 | 0.540 ± 0.060 | +0.0058 |
| 1.00 | Hit@1 | 0.253 ± 0.035 | 0.253 ± 0.026 | −0.0001 |
| | Hit@5 | 0.646 ± 0.052 | 0.637 ± 0.065 | −0.0090 |
| | MRR | 0.429 ± 0.031 | 0.421 ± 0.037 | −0.0082 |

*Δ values are computed from unrounded means.*

**Observations:**

- **DINOv2 (α=0.0):** Results remain unchanged, as expected.
- **Hybrid (α=0.25):** All three retrieval metrics decrease, with Hit@1 declining by 0.0113, Hit@5 by 0.0085, and MRR by 0.0116.
- **Hybrid (α=0.50):** Hit@1 and MRR remain nearly unchanged, while Hit@5 improves slightly (+0.0078).
- **Hybrid (α=0.75):** All three metrics improve, with the largest overall Hit@1 gain (+0.0177).
- **Geometry-only (α=1.0):** Hit@1 remains effectively unchanged, while Hit@5 and MRR decrease.

Overall, central edge density produces **mixed retrieval effects**, with modest improvements at higher geometric weights but no benefit under the primary Hybrid α=0.25 configuration.

### 2.2 Target-Class Retrieval: `eight_pointed_star` (54 Queries)

| α | Metric | Baseline (Mean ± SD) | Central Structure (Mean ± SD) | Δ |
|---|---|---:|---:|---:|
| 0.00 | Hit@1 | 0.763 ± 0.125 | 0.763 ± 0.125 | +0.0000 |
| | Hit@5 | 0.945 ± 0.045 | 0.945 ± 0.045 | +0.0000 |
| | MRR | 0.830 ± 0.091 | 0.830 ± 0.091 | +0.0000 |
| 0.25 | Hit@1 | 0.708 ± 0.152 | 0.706 ± 0.133 | −0.0018 |
| | Hit@5 | 0.982 ± 0.036 | 0.982 ± 0.036 | +0.0000 |
| | MRR | 0.822 ± 0.095 | 0.818 ± 0.093 | −0.0041 |
| 0.50 | Hit@1 | 0.575 ± 0.085 | 0.591 ± 0.125 | +0.0164 |
| | Hit@5 | 0.912 ± 0.092 | 0.967 ± 0.067 | +0.0548 |
| | MRR | 0.719 ± 0.073 | 0.738 ± 0.087 | +0.0185 |
| 0.75 | Hit@1 | 0.389 ± 0.063 | 0.405 ± 0.057 | +0.0167 |
| | Hit@5 | 0.802 ± 0.148 | 0.839 ± 0.112 | +0.0367 |
| | MRR | 0.571 ± 0.078 | 0.597 ± 0.059 | +0.0263 |
| 1.00 | Hit@1 | 0.315 ± 0.096 | 0.334 ± 0.108 | +0.0182 |
| | Hit@5 | 0.669 ± 0.137 | 0.708 ± 0.114 | +0.0382 |
| | MRR | 0.472 ± 0.085 | 0.494 ± 0.076 | +0.0225 |

*Δ values are computed from unrounded means.*

**Observations:**

- **Hybrid (α=0.25):** Hit@1 decreases marginally (−0.0018), Hit@5 remains unchanged, and MRR declines slightly (−0.0041).
- **Hybrid (α=0.50):** All three metrics improve, particularly Hit@5 (+0.0548), with smaller gains in Hit@1 (+0.0164) and MRR (+0.0185).
- **Hybrid (α=0.75):** Hit@1, Hit@5, and MRR improve, although absolute Hit@1 remains relatively low (0.4052).
- **Geometry-only (α=1.0):** All three metrics improve modestly, including Hit@5 (+0.0382) and MRR (+0.0225).

For the primary eight-pointed-star class, central structure improves retrieval at α=0.50–1.00, particularly candidate retrieval at α=0.50. However, it provides no meaningful improvement under the primary Hybrid α=0.25 configuration.

### 2.3 Retrieval Assessment

Central edge density produces **limited and configuration-dependent retrieval benefits**, with improvements concentrated in the eight-pointed-star target class at higher geometric weights.

At the primary Hybrid α=0.25 configuration, overall Hit@1 decreases by 0.0113, while target-class Hit@1 decreases marginally (−0.0018) and Hit@5 remains unchanged.

**Fold-level consistency (overall Hit@1):**

| α | Improved folds | Worsened folds | Unchanged folds | Mean Δ Hit@1 |
|---|---:|---:|---:|---:|
| 0.00 | 0 | 0 | 5 | +0.0000 |
| 0.25 | 2 | 2 | 1 | −0.0113 |
| 0.50 | 2 | 2 | 1 | −0.0001 |
| 0.75 | 3 | 1 | 1 | +0.0177 |
| 1.00 | 2 | 2 | 1 | −0.0001 |

**Key observations:**

- **Hybrid α=0.25:** Two folds improve, two worsen, and one remains unchanged. The largest individual regression occurs in Fold 1 (−0.1000).
- **Hybrid α=0.50:** Improvements and regressions are balanced across folds, resulting in a negligible mean change.
- **Hybrid α=0.75:** Three of five folds improve, providing the most favorable overall Hit@1 pattern for this descriptor.
- **Geometry-only α=1.0:** Two folds improve and two worsen, with no meaningful average change.

The results suggest that central edge density can influence retrieval rankings, particularly for eight-pointed stars when geometric information receives greater weight. However, these effects are not consistent across configurations and do not establish a standalone improvement over the baseline.

These findings are exploratory development-set observations and have not been established as statistically significant.

## 3. Multi-Class Discrimination Analysis

This section compares **pooled Top-1 predictions across all five folds (237 queries)** for Hybrid α=0.25. The pooled per-class metrics are distinct from the fold-averaged retrieval and voting metrics.

### 3.1 Per-Class Performance Comparison

| Motif class | Support | Baseline F1 | Central Structure F1 | Δ F1 |
|---|---:|---:|---:|---:|
| eight_petal_rosette | 34 | 0.6176 | 0.6087 | −0.0090 |
| eight_pointed_star | 54 | 0.6552 | 0.6609 | +0.0057 |
| five_pointed_star | 40 | 0.6173 | 0.6353 | +0.0180 |
| rosette_other | 31 | 0.6557 | 0.5667 | −0.0891 |
| six_pointed_star | 41 | 0.5455 | 0.5405 | −0.0049 |
| sunburst | 37 | 0.7097 | 0.7000 | −0.0097 |
| **Macro avg** | **237** | **0.6335** | **0.6187** | **−0.0148** |
| **Micro avg** | **237** | **0.6323** | **0.6220** | **−0.0102** |
| **Weighted avg** | **237** | **0.6330** | **0.6220** | **−0.0110** |

*Δ F1 = Central Structure − Baseline, calculated from unrounded values. DINOv2 (α=0.0) per-class results remain unchanged.*

**Observations:**

- **Overall discrimination:** Macro F1 decreases from 0.6335 to 0.6187, indicating weaker aggregate Top-1 classification performance.
- **Eight-pointed star:** F1 increases slightly (+0.0057), driven by higher precision (+0.0100), while recall remains unchanged at 70.4%.
- **Five-pointed star:** F1 improves by 0.0180, with recall increasing from 62.5% to 67.5%, corresponding to two additional correctly classified queries.
- **Six-pointed star:** F1 decreases slightly (−0.0049), with lower recall partially offset by improved precision.
- **Rosette motifs:** Both classes regress, particularly `rosette_other` (−0.0891), where recall decreases from 64.5% to 54.8%.
- **Sunburst:** Precision improves (+0.0330), but recall decreases (−0.0270), resulting in a small F1 regression.

Overall, central structure produces **class-dependent effects**, with localized improvements for pointed stars but substantial deterioration in `rosette_other` discrimination.

### 3.2 Star-Class Discrimination: The Point-Counting Problem

To assess whether central edge density improves discrimination between five-, six-, and eight-pointed stars, we examine changes in precision, recall, and F1 independently under Hybrid Top-1 classification (α=0.25).

| Star class | Δ Precision | Δ Recall | Δ F1 |
|---|---:|---:|---:|
| five_pointed_star | −0.0098 | +0.0500 | +0.0180 |
| six_pointed_star | +0.0227 | −0.0244 | −0.0049 |
| eight_pointed_star | +0.0100 | +0.0000 | +0.0057 |

**Key observations:**

- **`five_pointed_star`:** Recall increases from 62.5% to 67.5%, corresponding to two additional correct predictions among 40 queries. However, precision decreases slightly, indicating a trade-off between sensitivity and false-positive assignments.
- **`six_pointed_star`:** Recall decreases from 51.2% to 48.8%, corresponding to one fewer correct prediction. Improved precision does not fully compensate for the recall regression.
- **`eight_pointed_star`:** Precision increases from 0.6129 to 0.6230, while recall remains unchanged at 70.4%. The small F1 improvement therefore reflects fewer false-positive assignments rather than additional correctly identified eight-pointed stars.

**Central edge density provides limited improvements for selected star classes but does not consistently resolve the point-counting problem.** The largest star-class gain occurs for five-pointed-star recall, while eight-pointed-star recall remains unchanged.

Furthermore, the substantial regression in `rosette_other` suggests that any benefit for star discrimination must be evaluated against increased confusion among other radial motif categories.

## 4. Confusion Pattern Analysis

The confusion-matrix difference is **Central Structure − Baseline** for Hybrid Top-1 (α=0.25). Positive diagonal values indicate additional correct predictions, while negative off-diagonal values indicate fewer misclassifications of the corresponding type.

### 4.1 Confusion Matrix Difference

![Confusion Matrix Delta — Central Structure vs Baseline](figures/confusion_delta_hybrid.png)

### 4.2 Key Observations

- **Eight-pointed stars:** Correct predictions remain unchanged at 38 / 54. Two fewer queries are misclassified as `six_pointed_star`, but two additional queries are assigned to `five_pointed_star`. The small precision improvement results from fewer false-positive assignments from other classes rather than improved target recall.
- **Five-pointed stars:** Correct predictions increase from 25 to 27 / 40. One fewer query is misclassified as `eight_pointed_star`, and one fewer as `six_pointed_star`.
- **Rosette motifs:** The `eight_petal_rosette` row remains unchanged. However, `rosette_other` loses three correct predictions (20 → 17 / 31), with additional assignments to `eight_petal_rosette`, `six_pointed_star`, and `negative_control`.
- **Six-pointed stars:** Correct predictions decrease from 21 to 20 / 41. One previously correct prediction is reassigned to `rosette_other`, while one fewer query is misclassified as `sunburst`.
- **Sunburst:** Correct predictions decrease from 22 to 21 / 37, with one additional assignment each to `rosette_other` and `negative_control`, and one fewer assignment to `eight_pointed_star`.
- **Negative controls:** Two additional motif queries are assigned to `negative_control`, one from `rosette_other` and one from `sunburst`.

Negative controls are retrieval candidates but not evaluation queries, explaining the all-zero `negative_control` row.

### 4.3 Confusion Assessment

The confusion-matrix delta shows **three fewer correct Top-1 predictions** across 237 queries.

Central structure improves correct classification of five-pointed stars but does not increase correct predictions for the primary eight-pointed-star class. At the same time, it introduces additional errors for `rosette_other`, `six_pointed_star`, and `sunburst`.

The substantial regression in `rosette_other` discrimination is particularly relevant to the experimental hypothesis, which proposes that internal edge density could help distinguish stars from rosettes.

**The observed changes do not support a consistent improvement in star-versus-rosette discrimination.** Instead, central edge density appears to redistribute classification errors and may introduce additional confusion involving rosette structures and negative controls.

These findings suggest limited standalone value for central structure under Hybrid α=0.25. Its potential influence on neighborhood-based classification is examined in Section 5.

## 5. Class Voting Performance Comparison

This section compares baseline and central-structure-augmented class voting using artifact-deduplicated Top-K retrieval. The analysis focuses on Hybrid α=0.25.

Results are reported as **mean ± standard deviation across five cross-validation folds**. Δ represents Central Structure − Baseline, calculated from unrounded means.

### 5.1 Hybrid Voting Performance (α=0.25)

| Strategy | K | Baseline Accuracy | Central Structure Accuracy | Δ Accuracy | Baseline Macro F1 | Central Structure Macro F1 | Δ Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Top-1 | 1 | 0.6183 ± 0.0522 | 0.6070 ± 0.0361 | −0.0113 | 0.6227 ± 0.0426 | 0.6156 ± 0.0294 | −0.0071 |
| Majority | 3 | 0.6196 ± 0.0355 | 0.5950 ± 0.0381 | −0.0246 | 0.6151 ± 0.0294 | 0.5913 ± 0.0358 | −0.0238 |
| Majority | 5 | 0.6117 ± 0.0525 | 0.6076 ± 0.0619 | −0.0041 | 0.6065 ± 0.0457 | 0.6004 ± 0.0552 | −0.0061 |
| Majority | 7 | 0.6415 ± 0.0339 | 0.6075 ± 0.0527 | −0.0340 | 0.6364 ± 0.0341 | 0.5994 ± 0.0556 | −0.0370 |
| Weighted | 3 | 0.6196 ± 0.0355 | 0.5950 ± 0.0381 | −0.0246 | 0.6151 ± 0.0294 | 0.5913 ± 0.0358 | −0.0238 |
| Weighted | 5 | 0.6117 ± 0.0525 | 0.6033 ± 0.0639 | −0.0084 | 0.6075 ± 0.0463 | 0.5984 ± 0.0579 | −0.0091 |
| Weighted | 7 | 0.6334 ± 0.0364 | 0.6034 ± 0.0497 | −0.0300 | 0.6284 ± 0.0364 | 0.5953 ± 0.0525 | −0.0332 |

*Δ values are calculated from unrounded means.*

**Key observations:**

- **Top-1 performance:** Accuracy decreases by 0.0113 and Macro F1 by 0.0071.
- **Neighborhood voting:** All evaluated majority and weighted voting configurations show negative changes in both accuracy and Macro F1.
- **K=3 voting:** Macro F1 decreases by 0.0238 under both voting strategies.
- **K=5 voting:** Regressions are smaller but remain negative, with Majority K=5 decreasing by 0.0061 in Macro F1.
- **K=7 voting:** The largest regressions occur at this neighborhood size. Majority K=7 Macro F1 decreases by 0.0370, while Weighted K=7 decreases by 0.0332.
- **Best experimental Macro F1:** Top-1 achieves 0.6156, remaining below the strongest baseline configuration (Majority K=7, 0.6364).

### 5.2 Voting Performance Assessment

Central structure augmentation **does not improve neighborhood voting** under any evaluated configuration at Hybrid α=0.25.

Under Weighted K=7, per-class changes are:

| Motif class | Δ Precision | Δ Recall | Δ F1 |
|---|---:|---:|---:|
| `eight_pointed_star` | −0.0372 | +0.0000 | −0.0231 |
| `five_pointed_star` | +0.0000 | +0.0000 | +0.0000 |
| `six_pointed_star` | −0.0118 | −0.0244 | −0.0193 |
| `eight_petal_rosette` | −0.0338 | −0.0588 | −0.0441 |
| `rosette_other` | −0.0714 | −0.0645 | −0.0678 |
| `sunburst` | −0.0059 | −0.0541 | −0.0393 |

The largest regressions occur for `rosette_other` (Δ F1 = −0.0678) and `eight_petal_rosette` (−0.0441). Eight-pointed-star F1 also decreases by 0.0231, despite unchanged recall.

**Per-query prediction transitions (Hybrid α=0.25, Weighted K=7):**

| Transition | Query crops |
|---|---:|
| Both correct | 140 |
| Both wrong | 84 |
| Rescued | 3 |
| Regressed | 10 |

Among 237 evaluated queries, **three previously incorrect predictions are corrected, while ten previously correct predictions regress**, producing a net loss of seven correctly classified query crops.

Prediction-correctness changes by true motif class are:

| Motif class | Rescued | Regressed | Net change |
|---|---:|---:|---:|
| `eight_petal_rosette` | 0 | 2 | −2 |
| `eight_pointed_star` | 0 | 0 | 0 |
| `five_pointed_star` | 1 | 1 | 0 |
| `rosette_other` | 0 | 2 | −2 |
| `six_pointed_star` | 2 | 3 | −1 |
| `sunburst` | 0 | 2 | −2 |
| **Total** | **3** | **10** | **−7** |

The transition analysis confirms that regressions affect multiple motif classes, particularly rosettes and sunbursts. For eight-pointed stars, the number of correct predictions remains unchanged, although precision and F1 decline.

These results suggest that central edge density changes neighborhood rankings or composition without improving class aggregation. The underlying mechanism remains unverified without detailed Top-K neighbor analysis.

**Assessment:** Central structure provides no demonstrated benefit for neighborhood voting. Its consistent aggregate regressions and negative effects on rosette discrimination do not support prioritizing it as a standalone feature or for Phase B combinations.

## 6. Key Findings and Interpretation

1. **Overall retrieval performance is inconsistent.** At Hybrid α=0.25, central structure decreases overall Hit@1 by 0.0113, Hit@5 by 0.0085, and MRR by 0.0116. Small improvements occur at higher geometric weights, particularly α=0.75 (Hit@1 +0.0177), but they do not establish a consistent retrieval advantage.

2. **Eight-pointed-star retrieval improves at higher geometric weights, but not at the primary configuration.** At α=0.50–1.00, target Hit@1, Hit@5, and MRR improve, with the largest Hit@5 gain at α=0.50 (+0.0548). At Hybrid α=0.25, target Hit@1 decreases marginally (−0.0018), while Hit@5 remains unchanged. These gains therefore provide limited evidence for improved first-ranked retrieval under the primary configuration.

3. **Fine-grained Top-1 discrimination deteriorates overall.** Pooled Macro F1 decreases from 0.6335 to 0.6187 (−0.0148). Although `five_pointed_star` (+0.0180) and `eight_pointed_star` (+0.0057) show localized F1 improvements, `rosette_other` exhibits a substantial regression (−0.0891). The confusion-matrix delta shows three fewer correct Top-1 predictions across 237 queries, with no increase in correctly classified eight-pointed stars.

4. **Neighborhood voting consistently underperforms the baseline.** All evaluated Hybrid voting configurations show negative changes in both accuracy and Macro F1. Majority K=7 Macro F1 declines by 0.0370, while Weighted K=7 decreases by 0.0332. Under Weighted K=7, ten previously correct predictions regress and only three are rescued, producing a net loss of seven correctly classified queries.

### Limitations

These findings are exploratory development-set results from five artifact-grouped cross-validation folds. Multiple configurations were examined, and the observed improvements have not been established as statistically significant. The held-out test partition remains untouched.

**Overall assessment:** Central edge density provides limited, configuration-dependent retrieval benefits but does not improve overall multi-class classification. Localized improvements for selected star classes are outweighed by regressions in rosette discrimination and neighborhood voting.

The initial hypothesis is **not supported for Hybrid Top-1 star-versus-rosette discrimination or neighborhood voting**. Target-class retrieval improvements at higher geometric weights do not establish a reliable overall benefit.

Central edge density may capture internal engraving, texture, or segmentation artifacts rather than distinctive motif-center geometry, although this explanation has not been empirically verified.

**Decision:** Do not select central structure as a standalone improvement for the final v0.2 configuration. Exclude it from prioritized Phase B feature combinations, retaining it only as an optional control ablation if further investigation of feature interactions is warranted.
