# v0.2 — Robustness Evaluation with DINOv2 Fallback

## 1. Objective

Evaluate whether a DINOv2-only fallback improves the robustness of the frozen v0.2 Hybrid retrieval and classification pipelines when geometric feature extraction fails.

This evaluation extends the original [robustness evaluation](evaluation.md), retaining the same development dataset, five artifact-grouped folds, synthetic degradations, and frozen configurations.

## 2. Evaluation Setup

- **Retrieval:** `raw_shape_base`, α=0.25.
- **Classification:** `raw_shape_base`, α=0.25, Majority KNN voting (K=7).
- **Fallback policy:** When geometric feature extraction fails but the DINOv2 embedding remains available, use DINOv2-only ranking (α=0) for the affected task.
- **Failure handling:** If DINOv2 extraction also fails, count the query as an unsuccessful prediction.
- **Reference:** Original Hybrid pipeline without fallback.

Retrieval and classification fallback decisions are handled independently. No changes were made to the frozen feature set, hybrid weight, or voting strategy.

## 3. Results

### 3.1 Fallback Activation

| Condition | Retrieval fallbacks | Classification fallbacks |
|---|---:|---:|
| Clean | 0/237 | 0/237 |
| Rotation 90° | 0/237 | 0/237 |
| Blur 5×5 | 1/237 | 1/237 |
| Blur 11×11 | 5/237 | 5/237 |
| Low light | 0/237 | 0/237 |
| Low contrast | 0/237 | 0/237 |
| Occlusion 10% | 0/1185 | 0/1185 |

### 3.2 Performance Comparison

Only conditions with activated fallback are shown. All other results remain unchanged.

| Condition | Metric | Without fallback | With fallback | Improvement |
|---|---|---:|---:|---:|
| Blur 5×5 | Hit@1 | 0.593 | 0.597 | +0.004 |
| | Hit@5 | 0.878 | 0.883 | +0.005 |
| | MRR | 0.713 | 0.717 | +0.004 |
| | Classification Accuracy | 0.587 | 0.591 | +0.004 |
| | Classification Macro F1 | 0.574 | 0.578 | +0.004 |
| Blur 11×11 | Hit@1 | 0.519 | 0.531 | +0.012 |
| | Hit@5 | 0.870 | 0.887 | +0.017 |
| | MRR | 0.662 | 0.677 | +0.015 |
| | Classification Accuracy | 0.571 | 0.583 | +0.012 |
| | Classification Macro F1 | 0.568 | 0.576 | +0.008 |

*Differences are calculated from displayed, rounded values.*

## 4. Findings

- **Activation:** Fallback was triggered only under Gaussian blur, affecting six corrupted-query evaluations.
- **Performance:** Fallback improves retrieval and classification metrics under both blur conditions, with the largest gains under blur 11×11.
- **Clean consistency:** All clean metrics remain unchanged, confirming that fallback does not alter normal Hybrid inference.
- **Remaining sensitivity:** Strong blur still causes substantial performance degradation despite fallback. Successfully extracted but degraded geometric features continue to be processed by the Hybrid pipeline.

## 5. Conclusion

DINOv2-only fallback provides a limited but measurable improvement in robustness by allowing retrieval and classification to continue when geometric feature extraction fails.

**Decision:** Retain the frozen Hybrid configuration and adopt DINOv2-only fallback as a failure-handling policy for v0.2. No additional feature optimization is performed.

**Limitations:** Development-only evaluation, six observed fallback activations, synthetic degradations, and no evaluation of unknown-query rejection.

**Next step:** Freeze the fallback policy before evaluating the final pipeline on the untouched held-out test set.