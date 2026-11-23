# v0.2 — Combined Confidence Rejection Evaluation

## 1. Objective

Evaluate whether combining Maximum Similarity and Weighted Vote Confidence improves unknown-motif rejection over independently calibrated confidence methods.

This experiment uses the selected DINOv2-only inference configuration and investigates whether jointly optimized rejection rules provide additional benefit over Maximum Similarity alone.

## 2. Evaluation Configuration

| Component | Configuration |
|---|---|
| Visual representation | DINOv2-only embeddings |
| Similarity weight | α=0.0 |
| Classifier | Majority KNN, K=3 |
| Neighbor selection | Artifact-deduplicated |
| Known classes | Six target motif classes |
| Unknown queries | `negative_control` |
| Evaluation data | Development split only |

The rejection gallery contains known motif classes only. Negative controls are used exclusively as unknown queries.

## 3. Method

Using artifact-grouped five-fold development evaluation, compare four rejection strategies:

- **Maximum Similarity:** Reject when `max_sim` falls below its independently calibrated threshold.
- **Weighted Vote Confidence:** Reject when `weight_conf` falls below its independently calibrated threshold.
- **REJECT_OR:** Reject when either confidence score falls below its corresponding threshold.
- **REJECT_AND:** Reject only when both confidence scores fall below their corresponding thresholds.

For both combined strategies, threshold pairs are jointly optimized to maximize development Balanced Accuracy:

$$
\mathrm{Balanced\ Accuracy}
=
\frac{\mathrm{TRR}+(1-\mathrm{FRR})}{2}
$$

Threshold selection uses only development data. Ties prefer lower false rejection of known queries.

## 4. Development Results

| Strategy | Max Sim Threshold | Vote Threshold | TRR ↑ | FRR ↓ | Balanced Accuracy ↑ |
|---|---:|---:|---:|---:|---:|
| **Maximum Similarity** | **0.8331** | — | **0.9000** | **0.2845** | **0.8077** |
| Weighted Vote Confidence | — | 0.6731 | 0.8000 | 0.5063 | 0.6469 |
| REJECT_OR | 0.8331 | 0.3340 | 0.9000 | 0.2845 | 0.8077 |
| REJECT_AND | 0.8331 | 1.0000 | 0.9000 | 0.2845 | 0.8077 |

Both combined strategies achieved the same development Balanced Accuracy as Maximum Similarity alone.

## 5. Findings

**Maximum Similarity remains the strongest individual rejection method**, achieving Balanced Accuracy of 0.8077.

Joint optimization did not identify an additional benefit from Weighted Vote Confidence:

- `REJECT_OR` selected a low vote-confidence threshold (0.3340), effectively reducing the decision rule to Maximum Similarity.
- `REJECT_AND` selected a vote-confidence threshold of 1.0000, producing the same aggregate rejection metrics as Maximum Similarity.

The combined strategies therefore introduce additional decision parameters without demonstrating improved development performance.

Because both thresholds were optimized on the same development predictions used to assess performance, these results should be interpreted as exploratory rather than independently validated.

## 6. Conclusion

Neither `REJECT_AND` nor `REJECT_OR` improved development rejection performance over Maximum Similarity alone.

**Decision:** Retain Maximum Similarity (`max_sim`) as the primary v0.2 rejection method, with a development-calibrated threshold of **0.8331277370452881**.

The combined strategies are not included in the selected inference pipeline.

**Status:** Development-only exploratory experiment. The combined strategies were not evaluated on the held-out set. The selected Maximum Similarity method was evaluated separately in [`../v0.2_test_rejection/evaluation.md`](../v0.2_test_rejection/evaluation.md).