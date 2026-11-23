# v0.2 — Negative Query Rejection Evaluation

## 1. Objective

Evaluate whether Symbolic Detective can distinguish known motif classes from unknown motifs rather than forcing every query into a known category.

This experiment extends the DINOv2-only inference configuration selected after the v0.2 retrieval and classification held-out evaluation with a confidence-based rejection mechanism.

The underlying DINOv2-only model was selected with knowledge of the earlier held-out results. Rejection thresholds and the primary rejection method were subsequently selected using development data only.

## 2. Evaluation Configuration

| Component | Configuration |
|---|---|
| Visual representation | DINOv2-only embeddings |
| Similarity weight | α=0.0 |
| Classifier | Majority KNN, K=3 |
| Neighbor selection | Artifact-deduplicated |
| Known classes | Six target motif classes |
| Unknown queries | `negative_control` |
| Primary rejection method | Maximum Similarity |
| Primary rejection threshold | 0.8331277370452881 |

Unlike the standard v0.2 classification benchmark, the rejection gallery contains **only known motif classes**. Negative controls are used as unknown queries, not gallery candidates.

## 3. Rejection Methods

Two confidence signals were evaluated.

### Maximum Similarity

The highest DINOv2 similarity score between the query and the known-class gallery.

$$
C_{\mathrm{sim}}=\max_i s_{\mathrm{DINOv2}}(q,g_i)
$$

### Weighted Vote Confidence

The proportion of similarity weight supporting the class predicted by Majority KNN.

$$
C_{\mathrm{vote}}=
\frac{\sum_{i=1}^{K}\mathbb{1}[y_i=\hat{y}]\,w_i}
{\sum_{i=1}^{K}w_i}
$$

where \(K=3\), \(\hat{y}\) is the Majority KNN prediction, and:

$$
w_i=\max(0,s_{\mathrm{DINOv2}}(q,g_i))
$$

The calculation uses the top three artifact-deduplicated neighbors.

Weighted Vote Confidence is a rejection signal only; it does not determine the predicted class.

### Combined Rejection Strategies

Two jointly calibrated combination rules were also investigated:

- **REJECT_OR:** Reject when either confidence score falls below its corresponding threshold.
- **REJECT_AND:** Reject only when both confidence scores fall below their corresponding thresholds.

Both thresholds were optimized jointly on development data for each combination strategy.

## 4. Evaluation Protocol

### Development Calibration

- Use artifact-grouped five-fold cross-validation on development data.
- Assign all crops belonging to the same artifact to a single query fold.
- Construct each fold's gallery exclusively from known-class artifacts outside its query fold.
- Evaluate known-class and `negative_control` queries.
- Calibrate thresholds by maximizing binary Balanced Accuracy.
- Break ties by preferring lower false rejection of known motifs.
- Compare individual and jointly optimized rejection strategies before held-out testing.

### Held-Out Evaluation

- Use the complete valid development known-class gallery.
- Evaluate 61 known-class queries and 13 negative-control queries.
- Apply the selected development-calibrated threshold without modification.
- Report processing failures separately from threshold-based rejection.
- Retain Maximum Similarity as the preselected primary rejection method.

## 5. Metrics

| Metric | Description |
|---|---|
| True Rejection Rate (TRR) | Fraction of unknown queries assigned `unknown` |
| False Rejection Rate (FRR) | Fraction of known queries incorrectly assigned `unknown` |
| Balanced Accuracy | Average of TRR and known acceptance rate |
| Unknown F1 | Precision/recall balance for the `unknown` class |
| Open-set Macro F1 | Macro F1 across six known classes and `unknown` |

$$
\mathrm{Balanced\ Accuracy}=\frac{\mathrm{TRR}+(1-\mathrm{FRR})}{2}
$$

Processing failures are tracked separately to distinguish technical failures from confidence-based rejection.

## 6. Scope and Limitations

- `negative_control` is a proxy for unknown motifs, not a comprehensive representation of real-world out-of-distribution inputs.
- Confidence scores are heuristic similarity and neighbor-agreement measures, not calibrated probabilities.
- Thresholds were calibrated on development data exclusively.
- Five-fold development calibration uses smaller galleries than held-out testing, potentially affecting the distribution of similarity scores.
- The held-out unknown set contains only 13 crops from nine artifacts, limiting the precision of rejection estimates.
- Combined threshold optimization on the same development predictions used for evaluation may produce optimistic estimates.
- Open-set results are not directly comparable to the original v0.2 closed-set classification benchmark because the gallery, query set, and target labels differ.
- DINOv2-only was selected after examining the earlier classification/retrieval held-out results; the entire final inference pipeline has therefore not undergone fully independent model-selection validation.

## 7. Development Threshold Calibration

### 7.1 Independent Confidence Methods

| Method | Threshold | TRR ↑ | FRR ↓ | Balanced Accuracy ↑ |
|---|---:|---:|---:|---:|
| **Maximum Similarity** | **0.8331** | **0.9000** | **0.2845** | **0.8077** |
| Weighted Vote Confidence | 0.6731 | 0.8000 | 0.5063 | 0.6469 |

Maximum Similarity outperformed Weighted Vote Confidence across all three development rejection metrics.

### 7.2 Combined Rejection Exploration

| Strategy | Max Sim Threshold | Weight Conf Threshold | TRR ↑ | FRR ↓ | Balanced Accuracy ↑ |
|---|---:|---:|---:|---:|---:|
| Maximum Similarity | 0.8331 | — | 0.9000 | 0.2845 | 0.8077 |
| REJECT_OR | 0.8331 | 0.3340 | 0.9000 | 0.2845 | 0.8077 |
| REJECT_AND | 0.8331 | 1.0000 | 0.9000 | 0.2845 | 0.8077 |

Joint threshold optimization did not improve development Balanced Accuracy over the standalone Maximum Similarity method.

Both combined strategies produced the same aggregate predictions as the Maximum Similarity baseline at their selected thresholds.

**Selection:** Maximum Similarity was retained as the primary rejection method due to its stronger development performance and simpler decision rule.

The selected threshold was frozen before the held-out rejection evaluation.

## 8. Held-Out Evaluation

### 8.1 Rejection Performance

Both independently calibrated rejection methods were evaluated on the same held-out queries without threshold adjustment.

| Metric | Maximum Similarity (Primary) | Weighted Vote Confidence (Secondary) |
|---|---:|---:|
| Known queries | 61 | 61 |
| Unknown queries | 13 | 13 |
| TRR ↑ | 0.7692 (10/13) | **0.9231 (12/13)** |
| FRR ↓ | **0.2787 (17/61)** | 0.6066 (37/61) |
| Balanced Accuracy ↑ | **0.7453** | 0.6583 |
| Unknown F1 ↑ | **0.5000** | 0.3871 |
| Open-set Macro F1 ↑ | **0.5262** | 0.4895 |
| Processing failures | 0 | 0 |

### 8.2 Primary Method Findings

With the frozen Maximum Similarity threshold of **0.8331**:

- 10 of 13 unknown queries were correctly rejected.
- 3 unknown queries were incorrectly accepted.
- 17 of 61 known queries were incorrectly rejected.
- 44 known queries passed the rejection threshold.
- No DINOv2 feature-extraction failures occurred.

Maximum Similarity achieved a held-out Balanced Accuracy of **0.7453**, compared with **0.8077** during development calibration.

The false rejection rate remained similar between development and held-out evaluation (0.2845 versus 0.2787), while the true rejection rate declined (0.9000 versus 0.7692).

### 8.3 Secondary Method Findings

Weighted Vote Confidence rejected 12 of 13 unknown queries but also rejected 37 of 61 known queries.

Its higher unknown rejection rate therefore came at a substantial cost to known-query acceptance, resulting in lower Balanced Accuracy and lower Open-set Macro F1.

The held-out results support retaining Maximum Similarity as the preferred rejection policy.

## 9. Findings and Final Assessment

The development-selected Maximum Similarity rejection strategy achieved a held-out true rejection rate of **76.92%** and a false rejection rate of **27.87%**, corresponding to a Balanced Accuracy of **74.53%**.

Weighted Vote Confidence achieved stronger unknown rejection but substantially increased false rejections. Jointly optimized AND/OR strategies provided no improvement over Maximum Similarity in development evaluation.

The principal limitation is the relatively high false rejection rate: approximately 28% of known queries were rejected using the selected threshold.

**Final decision:** Retain DINOv2-only Majority K=3 with Maximum Similarity rejection (threshold 0.8331277370452881) as the preferred experimental v0.2 inference pipeline.

In the Streamlit prototype, rejection should be presented as an experimental low-confidence or unknown classification verdict rather than definitive evidence that a motif is historically unknown. Visual retrieval should remain available for rejected queries.

### Next Steps

- Integrate the selected rejection policy into the Streamlit prototype.
- Preserve similarity scores and nearest-neighbor retrieval results for rejected queries.
- Validate the end-to-end prototype behavior.
- Investigate improved confidence calibration and known-query retention on additional independent data in future work.