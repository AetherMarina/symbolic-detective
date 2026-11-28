# v0.2 — Retrieval & Classification Robustness Evaluation

## 1. Objective

Evaluate how synthetic image degradations affect the frozen v0.2 retrieval and classification pipelines, comparing the baseline Hybrid DINOv2 + geometric representation against DINOv2-only.

## 2. Evaluation Setup

- **Dataset:** v0.2 development split, artifact-disjoint 5-fold cross-validation.
- **Queries:** Six known motif classes; clean gallery includes `negative_control` distractors.
- **Retrieval:** Frozen `raw_shape_base` features, α=0.25.
- **Classification:** Frozen `raw_shape_base` features, α=0.25, majority KNN voting (K=7), artifact-deduplicated neighbors.
- **Reference:** DINOv2-only (α=0), using the same classification voting strategy.
- **Degradations:** Rotation 90°, Gaussian blur 5×5 and 11×11, low light, low contrast, and 10% occlusion (five repetitions).
- **Metrics:** Retrieval Hit@1, Hit@5, MRR; classification Accuracy and six-class Macro F1.

Only queries are degraded; the gallery remains clean. Results are averaged across folds, with repetitions averaged within each fold.
Failed Hybrid feature extractions are counted as unsuccessful retrieval and classification predictions; no DINOv2 fallback is applied.

## 3. Results

### Clean Baseline

| Metric | DINOv2 | Hybrid |
|---|---:|---:|
| Retrieval Hit@1 | **0.628** | 0.618 |
| Retrieval Hit@5 | 0.882 | **0.907** |
| Retrieval MRR | 0.734 | **0.738** |
| Classification Accuracy | 0.607 | **0.642** |
| Classification Macro F1 | 0.600 | **0.636** |

### Performance Change Under Degradation

Values represent absolute differences from each method's own clean baseline (Δ = degraded − clean).

| Condition | DINOv2 Δ Hit@1 | Hybrid Δ Hit@1 | DINOv2 Δ Macro F1 | Hybrid Δ Macro F1 |
|---|---:|---:|---:|---:|
| Rotation 90° | −0.025 | −0.028 | +0.018 | −0.008 |
| Blur 5×5 | −0.025 | −0.025 | +0.018 | −0.063 |
| Blur 11×11 | −0.054 | −0.100 | +0.004 | −0.069 |
| Low light | +0.004 | −0.066 | +0.012 | −0.028 |
| Low contrast | −0.017 | −0.009 | +0.007 | +0.005 |
| Occlusion 10% | −0.032 | −0.035 | +0.025 | −0.034 |

## 4. Findings

- **Clean performance:** Hybrid achieves higher Hit@5 (+0.025) and classification Macro F1 (+0.036), while DINOv2-only retains slightly higher Hit@1.
- **Strongest degradation:** Blur 11×11 causes the largest Hybrid retrieval decline (−0.100 Hit@1; −0.077 MRR), with a classification Macro F1 decline of −0.069.
- **Relative robustness:** DINOv2-only exhibits smaller classification declines under most tested degradations, particularly blur and low light.
- **Geometric sensitivity:** The larger Hybrid declines are consistent with contour-based feature sensitivity to image degradation.
- **Low contrast:** Hybrid remains comparatively stable, with small improvements in Hit@5 (+0.013) and classification Macro F1 (+0.005).
- **Feature extraction failures:** Six corrupted-query evaluations resulted in incomplete feature extraction (five under blur 11×11 and one under blur 5×5). These queries were retained and counted as failures rather than excluded. A DINOv2-only fallback is proposed to handle geometric extraction failures, but was not applied in this evaluation.

## 5. Conclusion

The frozen Hybrid configuration improves clean-image Hit@5 and classification Macro F1 but exhibits greater sensitivity to several synthetic degradations, particularly strong blur and low light.

The frozen v0.2 configurations are retained without further optimization. A DINOv2-only fallback is recommended as a graceful degradation mechanism when geometric feature extraction fails, subject to separate validation.

**Limitations:** Development-only evaluation, synthetic rather than real-world degradations, no fallback evaluation, and no robustness testing of the unknown-query rejection mechanism.
