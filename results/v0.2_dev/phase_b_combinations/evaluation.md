# v0.2 — Phase B: Feature Combination Experiments

## 1. Objective and Setup

Evaluate whether combining complementary geometric descriptors improves fine-grained motif discrimination beyond the frozen development baseline and individual-feature ablations.

**Protocol:** Same dataset, five artifact-grouped folds, and retrieval configurations as Phase A.

## 2. Feature Combinations

| ID | Features | Purpose |
|---|---|---|
| B01 | Harmonics + Peaks | Combine frequency and radial peak information |
| B02 | Peaks + Radius | Combine peak information and radial depth |
| B03 | Harmonics + Radius | Evaluate complementary frequency and radial-depth information |
| B04 | Harmonics + Peaks + Radius | Test whether adding peak information improves B03 |

## 3. Results Summary

### 3.1 Consolidated Performance Comparison

All configurations are evaluated at Hybrid α=0.25.

| Experiment | Top-1 Macro F1 (pooled) | Δ F1 | Weighted K=5 CV Macro F1 | Δ Voting F1 |
|---|---:|---:|---:|---:|
| Baseline | **0.6335** | — | 0.6075 | — |
| B01 — Harmonics + Peaks | 0.6001 | −0.0334 | 0.6151 | +0.0075 |
| B02 — Peaks + Radius | **0.6132** | −0.0203 | 0.6061 | −0.0014 |
| B03 — Harmonics + Radius | 0.6058 | −0.0277 | 0.6369 | +0.0294 |
| B04 — Harmonics + Peaks + Radius | 0.5994 | −0.0341 | **0.6387** | **+0.0312** |

Full Phase A and Phase B results are available in [comparison_summary.csv](results/comparison_summary.csv) and [per_class_comparison.csv](results/per_class_comparison.csv).

*Top-1 Macro F1 is pooled across development-fold predictions; voting CV Macro F1 is averaged across five folds. Deltas are relative to the corresponding baseline metric.*

**Key findings:**

- None of the Phase B combinations improves pooled Top-1 Macro F1 over the baseline.
- B03 and B04 improve Weighted K=5 CV Macro F1, with B04 achieving the highest score (0.6387).
- B04 exceeds B03 by only +0.0018 and the strongest baseline voting configuration (Majority K=7, 0.6364) by only +0.0023.
- The additional geometric complexity does not establish a sufficiently clear overall classification advantage.

## 4. Analysis and Key Findings

### 4.1 Fold-Level Consistency — `b04_harmonics_peaks_radius`

Paired fold-level CV Macro F1 was compared against the baseline using Weighted K=5 at α=0.25.

| Fold | Baseline Macro F1 | B04 Macro F1 | Δ |
|---|---:|---:|---:|
| 1 | 0.5449 | 0.6208 | +0.0759 |
| 2 | 0.6833 | 0.6868 | +0.0035 |
| 3 | 0.5845 | 0.6104 | +0.0259 |
| 4 | 0.5972 | 0.6189 | +0.0218 |
| 5 | 0.6277 | 0.6566 | +0.0289 |

**Observations:**

- B04 improves CV Macro F1 in all five folds relative to the same baseline voting strategy.
- Prediction transitions show 12 rescued and 5 regressed queries, yielding 7 additional correct predictions.
- Pooled per-class F1 improves in five of six classes; `eight_petal_rosette` regresses (−0.0356).
- The improvement is encouraging but does not establish statistical significance or superiority over the best baseline configuration.

### 4.2 Final Classification Strategy Comparison

The strongest development candidates were compared using fold-averaged CV Macro F1.

| Configuration | CV Macro F1 |
|---|---:|
| **Baseline, Majority K=7, α=0.25** | **0.6364** |
| B03, Weighted K=5, α=0.25 | 0.6369 |
| B04, Weighted K=5, α=0.25 | **0.6387** |

B04 achieves the highest observed score, but exceeds the best baseline by only +0.0023.

For the primary `eight_pointed_star` class, the baseline Majority K=7 achieves higher pooled F1 (0.7288) than B04 Weighted K=5 (0.6880), with equal recall (0.7963) and higher precision.

**Assessment:** The marginal overall improvement does not justify replacing the simpler baseline classification configuration.

### 4.3 Comparison Against DINOv2-Only Baseline

At α=0, the best evaluated voting strategy is Majority/Weighted K=3.

| Configuration | CV Macro F1 (Mean ± SD) |
|---|---:|
| DINOv2-only (α=0), K=3 | 0.6285 ± 0.0499 |
| **Baseline Hybrid (α=0.25), Majority K=7** | **0.6364 ± 0.0341** |

The selected hybrid configuration improves mean CV Macro F1 by approximately +0.0079.

Voting was evaluated at α ∈ {0, 0.25}. Higher hybrid weights were not evaluated for voting; the selection represents the best justified candidate within the evaluated configuration space, not a guaranteed global optimum.

## 5. Selection Decisions

### 5.1 Retrieval Candidate

- **Feature set:** Frozen baseline
- **Hybrid weight:** α=0.25
- **Selection metrics:**
  - Hit@1 = 0.6183
  - Hit@5 = 0.9069
  - MRR = 0.7383

**Rationale:** Best overall Hit@5 and MRR among the evaluated candidates. DINOv2-only achieves slightly higher Hit@1 (0.6279), while geometric feature additions fail to improve overall retrieval consistently. B03 shows class-specific gains for `eight_pointed_star`, but at the expense of overall retrieval performance.

### 5.2 Classification Candidate

- **Feature set:** Frozen baseline
- **Hybrid weight:** α=0.25
- **Classification strategy:** Majority KNN voting
- **K:** 7
- **Primary metric:** CV Macro F1 = 0.6364 ± 0.0341

**Rationale:**

1. B04's highest observed CV Macro F1 (0.6387) exceeds the baseline by only +0.0023.
2. The baseline achieves better precision and F1 for the primary `eight_pointed_star` class, with equal recall.
3. Additional geometric features do not demonstrate sufficient benefit to justify their complexity.

### 5.3 Evaluation Decision

Retrieval and classification are treated as separate evaluation objectives, although both retain the frozen baseline feature representation with task-specific evaluation settings.

Both configurations are selected using development results, independently of held-out test performance.

**Next step:** Freeze both configurations and evaluate them on the untouched held-out test set. Report retrieval metrics separately from classification metrics.