# v0.2 Class Voting Experiment Evaluation

## 1. Objective and Methodology

This evaluation assesses whether aggregating the predicted classes of the Top-K retrieved images yields a more robust motif classification than the standard 1-Nearest-Neighbor (Top-1) baseline. 

**Dataset correction:** Four mislabeled development crops were corrected before rerunning this experiment; the original artifact-disjoint dev/test partition was preserved. The 237 known-class queries are evaluated with `negative_control` crops retained as gallery distractors.

**Experimental Parameters:**
*   **Representations Tested:** Latent Embeddings (DINOv2, $\alpha=0.0$) and Hybrid Ensemble ($\alpha=0.25$).
*   **Voting Strategies:** 
    *   *Top-1:* Baseline classification based on the highest-ranked neighbor.
    *   *Majority:* Most frequent class among the top $K$ neighbors.
    *   *Weighted:* Class with the highest summed similarity scores among the top $K$ neighbors.
* **Neighborhood Sizes ($K$):** $K=1$ for Top-1; $K \in \{3, 5, 7\}$ for Majority and Weighted voting.
*   **Constraint:** Strict artifact deduplication was applied before voting (maximum one vote per source artifact) to prevent multi-crop artifacts from skewing the neighborhood distribution.

### Voting Implementation Details

**Tie-Breaking:** In majority voting, ties are resolved in favor of the class whose highest-ranked neighbor has the greatest similarity score.

**Similarity-Weighted Voting:** Each class receives the sum of similarity scores from its representatives among the Top-K retrieved unique artifacts:

$$Score(c) = \sum_{i \in TopK,\;label_i=c} S_\alpha(i)$$

where $S_\alpha(i)$ is the similarity score for the selected representation ($\alpha=0.0$ for DINOv2 and $\alpha=0.25$ for Hybrid).

**Evaluation Metrics:**
- **Accuracy:** Overall correctness of the final class prediction.
- **Macro F1:** Primary metric for evaluating discrimination across motif classes.
- **Per-Class Precision, Recall, and F1:** Identify class-specific improvements and regressions.
- **Aggregation:** Accuracy and macro F1 are reported as mean ± standard deviation across five cross-validation folds. Per-class metrics are calculated from pooled predictions. Macro F1 is computed over the six known query classes; `negative_control` predictions count as errors, but the distractor class is not included in the macro average.

---

## 2. Overall Performance Comparison

The tables below present mean ± standard deviation across five artifact-disjoint, stratified development folds (237 queries in total).

### DINOv2 Baseline ($\alpha=0.0$)

| Strategy | K | Accuracy (Mean ± SD) | Macro F1 (Mean ± SD) |
| :--- | :--- | :--- | :--- |
| **Top-1** | 1 | 0.6279 ± 0.0347 | 0.6233 ± 0.0411 |
| Majority | 3 | **0.6372 ± 0.0412** | **0.6285 ± 0.0499** |
| Weighted | 3 | **0.6372 ± 0.0412** | **0.6285 ± 0.0499** |
| Majority | 5 | 0.6289 ± 0.0562 | 0.6226 ± 0.0621 |
| Weighted | 5 | 0.6331 ± 0.0606 | 0.6275 ± 0.0682 |
| Majority | 7 | 0.6069 ± 0.0665 | 0.6000 ± 0.0720 |
| Weighted | 7 | 0.6156 ± 0.0714 | 0.6097 ± 0.0786 |

### Hybrid Ensemble ($\alpha=0.25$)

| Strategy | K | Accuracy (Mean ± SD) | Macro F1 (Mean ± SD) |
| :--- | :--- | :--- | :--- |
| **Top-1** | 1 | 0.6183 ± 0.0522 | 0.6227 ± 0.0426 |
| Majority | 3 | 0.6196 ± 0.0355 | 0.6151 ± 0.0294 |
| Weighted | 3 | 0.6196 ± 0.0355 | 0.6151 ± 0.0294 |
| Majority | 5 | 0.6117 ± 0.0525 | 0.6065 ± 0.0457 |
| Weighted | 5 | 0.6117 ± 0.0525 | 0.6075 ± 0.0463 |
| Majority | 7 | **0.6415 ± 0.0339** | **0.6364 ± 0.0341** |
| Weighted | 7 | 0.6334 ± 0.0364 | 0.6284 ± 0.0364 |

---

## 3. Per-Class Discrimination Analysis

**Hybrid α=0.25:**

| Motif class | Top-1 F1 | Weighted K=7 F1 | Change |
|---|---:|---:|---:|
| eight_petal_rosette | 0.618 | 0.649 | +0.032 |
| eight_pointed_star | 0.655 | 0.717 | +0.061 |
| five_pointed_star | 0.617 | 0.521 | −0.097 |
| rosette_other | 0.656 | 0.576 | −0.079 |
| six_pointed_star | 0.545 | 0.553 | +0.007 |
| sunburst | 0.710 | 0.781 | +0.072 |

![Per-class F1 change: Weighted K=7 vs. Top-1](figures/voting_f1_delta.png)

Per-class F1 scores use pooled predictions across all five development folds, whereas the overall performance tables report fold-level mean ± standard deviation.

The impact of neighborhood voting varies across motif families; gains for eight-pointed stars and sunbursts coexist with losses for five-pointed stars and some rosettes.

**Rosette Trade-offs (Hybrid $\alpha=0.25$)**
For `eight_petal_rosette`, weighted voting at K=7 increased recall from **61.8% to 73.5%**, while precision decreased from **61.8% to 58.1%**; F1 consequently rose from **0.618 to 0.649**. In contrast, `rosette_other` F1 declined from **0.656 to 0.576**.

**Star-Class Recall Fluctuations (Hybrid $\alpha=0.25$)**
Star-class recall varies across neighborhood sizes, indicating that voting alone does not consistently resolve closely related star geometries.
* **`eight_pointed_star`:** Recall improved from **70.4%** (Top-1) to **79.6%** (Majority/Weighted K=7).
* **`five_pointed_star`:** Recall fell from **62.5%** (Top-1) to **52.5%** (Majority K=7) and **47.5%** (Weighted K=7).
* **`six_pointed_star`:** Recall was **51.2%** at both Top-1 and K=7, with modest changes for intermediate neighborhood sizes.

---

## 4. Key Insights & Takeaways

1. **Similarity weighting is not consistently beneficial.** At K=3, Majority and Weighted voting yield identical results for both representations. On the corrected development split, **Hybrid Majority K=7 outperforms Hybrid Weighted K=7** in both accuracy (0.6415 vs. 0.6334) and fold-mean Macro F1 (0.6364 vs. 0.6284). Raw similarity weighting does not necessarily improve over class frequency.
2. **Different preferred neighborhood sizes.** For **DINOv2 (α=0.0)**, Majority and Weighted K=3 tie for the best fold-mean Macro F1 (**0.6285**). For the **baseline Hybrid (α=0.25)**, Majority K=7 performs best (**0.6415 accuracy; 0.6364 Macro F1**). These are development-baseline results, not evidence that the separately selected, later Harmonics-based frozen classification configuration should be changed.
3. **Point-count discrimination remains unresolved.** Broader voting improves some star-like classes, particularly eight-pointed stars and sunbursts, but considerably degrades five-pointed-star discrimination. Explicit geometry and subsequent feature-ablation experiments remain relevant for investigating these errors.
