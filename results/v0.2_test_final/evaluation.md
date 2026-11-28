# v0.2 — Final Held-Out Test Evaluation

## 1. Objective and Evaluation Protocol

Evaluate the generalization of the **frozen v0.2 retrieval and classification configurations**, selected on the development split after annotation corrections, against a DINOv2-only reference. The primary evaluation configuration, including its failure-handling policy, was selected before examining held-out results.

**Frozen configurations:**

- **Retrieval:** `raw_shape_base`, Hybrid α=0.25; rank candidates by similarity and report Hit@1, Hit@5, and MRR.
- **Classification:** `raw_shape_base`, Hybrid α=0.25, artifact-deduplicated majority voting (K=7).
- **Primary inference policy:** Use DINOv2-only ranking (α=0) if the corresponding geometric features cannot be extracted but the DINOv2 embedding is available. Retrieval and classification fallbacks are independent; classification retains K=7.
- **Secondary evaluation:** Identical frozen Hybrid configuration, without fallback. Failed geometric extraction counts as an unsuccessful prediction.
- **DINOv2-only reference:** α=0 for retrieval; majority voting (K=3) for classification.

**Evaluation setup:**

| Property | Value |
|---|---|
| Split | Stratified artifact-grouped 80/20; 251 development and 63 test artifacts |
| Gallery | 287 valid development crops from 249 unique artifacts |
| Held-out queries | 61 crops from 54 unique artifacts across six target classes |
| Negative controls | Included in the development gallery; excluded as held-out queries |
| Feature scaling | Scalers fitted exclusively on the development gallery |
| Test feature-extraction failures | DINOv2: 0; classification geometry: 0; retrieval geometry: 0 |

Two development crops (`173406_primary_occ_01.jpg` and `41417_primary_occ_01.jpg`) were excluded from the gallery after geometric feature extraction failed, leaving two development artifacts unrepresented. The development and held-out partitions are artifact-disjoint.

Artifact `549700` legitimately has separate target-class (five-pointed star) and `negative_control` (omega) crops. Both belong to the same held-out artifact partition; this is not artifact leakage.

Classification Macro F1 is averaged over the six target classes. `negative_control` is a possible predicted class but is not included in Macro F1 averaging because negative-control queries are excluded from this evaluation.

## 2. Held-Out Performance

All three predefined configurations were evaluated on the **same 61 held-out query crops** and against the same development gallery. Retrieval ranking and classification voting are reported separately.

### 2.1 Retrieval

| Configuration | α | Hit@1 | Hit@5 | MRR | Fallbacks |
|---|---:|---:|---:|---:|---:|
| DINOv2-only reference | 0.00 | **0.7213** | **0.9508** | **0.8171** | — |
| Secondary: Frozen Hybrid, no fallback | 0.25 | 0.6230 | 0.9344 | 0.7627 | — |
| **Primary: Frozen Hybrid + DINOv2 fallback** | 0.25 | 0.6230 | 0.9344 | 0.7627 | **0/61** |

Compared with the DINOv2-only reference, the primary Hybrid pipeline has lower Hit@1 (−0.0984), Hit@5 (−0.0164), and MRR (−0.0544). Thus, **DINOv2-only achieves the strongest held-out retrieval performance** across all three metrics.

### 2.2 Classification

| Configuration | α | Voting | Accuracy | Macro F1 | Fallbacks |
|---|---:|---|---:|---:|---:|
| DINOv2-only reference | 0.00 | Majority K=3 | **0.6393** | **0.6265** | — |
| Secondary: Frozen Hybrid, no fallback | 0.25 | Majority K=7 | 0.5902 | 0.5829 | — |
| **Primary: Frozen Hybrid + DINOv2 fallback** | 0.25 | Majority K=7 | 0.5902 | 0.5829 | **0/61** |

The primary Hybrid correctly classifies **36/61** queries, compared with **39/61** for the DINOv2-only reference. Relative to the DINOv2 reference, Hybrid Accuracy is lower by 0.0492 and Macro F1 by 0.0436.

### 2.3 Effect of the Fallback Policy

The **primary and secondary Hybrid results are identical** because there were no geometric or DINOv2 extraction failures among held-out queries, and the DINOv2-only fallback was never activated (0/61 for retrieval and classification). The clean held-out test therefore **does not measure the fallback's benefit under extraction failure**; that question was evaluated separately on degraded development queries.

## 3. Per-Class Classification Analysis

### 3.1 Per-Class F1

| Class | Support (crops) | DINOv2-only F1 | Primary Hybrid F1 | Δ Hybrid − DINOv2 |
|---|---:|---:|---:|---:|
| `eight_petal_rosette` | 9 | 0.4211 | 0.3529 | −0.0681 |
| `eight_pointed_star` | 12 | 0.7586 | 0.6667 | −0.0920 |
| `five_pointed_star` | 11 | 0.6000 | 0.5882 | −0.0118 |
| `rosette_other` | 9 | 0.4706 | **0.4762** | +0.0056 |
| `six_pointed_star` | 9 | 0.6667 | 0.5714 | −0.0952 |
| `sunburst` | 11 | 0.8421 | 0.8421 | +0.0000 |

The primary and secondary Hybrid configurations have identical per-class scores because fallback was not activated.

### 3.2 Class-Specific Findings and Errors

![Held-out confusion matrix — Primary Hybrid](test_confusion_matrix.png)

- **Eight-pointed star (central pilot class):** Hybrid correctly classifies 9/12 queries, versus 11/12 for DINOv2-only; Hybrid F1 is lower by 0.0920.
- **Eight-petal rosette:** Hybrid correctly classifies 3/9, versus 4/9 for DINOv2-only.
- **Six-pointed star:** Both configurations correctly classify 6/9, but Hybrid has lower F1 because its precision is lower (0.5000 versus 0.6667).
- **Rosette other:** Hybrid has a small F1 advantage (+0.0056), with 5/9 correct versus 4/9 for DINOv2-only.
- **Sunburst:** Both achieve F1=0.8421, with 8/11 correct.

The primary Hybrid produces **25 misclassified query crops**. Their predictions and nearest-neighbor evidence are exported in [`test_error_analysis.json`](test_error_analysis.json); the confusion matrix should be used to examine specific class-pair confusions rather than inferring those pairs from F1 alone.

**Assessment:** The frozen Hybrid configuration does not provide a consistent class-specific advantage on the held-out data, including for the central `eight_pointed_star` class.

## 4. Final Assessment and Limitations

### 4.1 Development vs. Held-Out

The frozen Hybrid classification configuration achieved a **development five-fold CV Macro F1 of 0.6364 ± 0.0341** and a **held-out Macro F1 of 0.5829** (numerical difference: −0.0535). The DINOv2-only Majority K=3 reference achieved approximately **0.6285 ± 0.0499** on development CV and **0.6265** on held-out data.

Development CV averages and held-out estimates follow different evaluation protocols and should not be treated as paired measurements. The held-out comparison shows that the small development advantage of frozen Hybrid classification **did not generalize to this test split**.

### 4.2 Conclusions

**Retrieval:** DINOv2-only achieves higher held-out Hit@1, Hit@5, and MRR than the frozen Hybrid retrieval pipeline.

**Classification:** DINOv2-only Majority K=3 achieves higher held-out Accuracy and Macro F1 than the development-selected Hybrid Majority K=7.

**Fallback:** No held-out query required fallback; therefore the primary and secondary Hybrid configurations perform identically. The frozen selection and fallback policy are retained as the **pre-specified v0.2 evaluation protocol**, not reselected based on held-out performance.

These results indicate that the current Hybrid configuration **has not demonstrated a generalization advantage over the DINOv2-only reference** on this held-out set. Because DINOv2-only classification uses K=3 while Hybrid uses K=7, the classification comparison evaluates two frozen pipelines rather than isolating the causal effect of geometric features alone.

### 4.3 Limitations and Next Steps

- **Limited independent test coverage:** 61 query crops represent 54 unique held-out artifacts; some artifacts contribute multiple crops. No statistical significance or uncertainty interval has been established for the observed differences.
- **Gallery completeness:** Two development artifacts are absent because their geometric features could not be extracted. The same valid-crop gallery is used by all configurations, including DINOv2-only.
- **Failure handling:** The held-out set contained no extraction failures; fallback effectiveness under degraded inputs is supported only by the development robustness experiment.
- **Closed-set evaluation:** Negative-control crops are gallery distractors, not held-out rejection queries. Unknown-motif / negative-query rejection requires a separate evaluation with thresholds calibrated exclusively on development data.
- **Qualitative diagnosis:** Review per-query errors and nearest neighbors to characterize confusion patterns, without tuning v0.2 using held-out results.

## 5. Robustness Evaluation

The frozen v0.2 configurations were also evaluated under synthetic query degradations using artifact-disjoint five-fold cross-validation on the development split, with a clean gallery.

Hybrid showed greater sensitivity to strong blur and low light than DINOv2-only. A separate evaluation found that DINOv2-only fallback improved some metrics when geometric extraction failed (six activations across the tested blur conditions), without changing clean performance. The final held-out set required no fallback.

See [Robustness Evaluation](../v0.2_robustness/evaluation.md) and [Robustness Evaluation with Fallback](../v0.2_robustness/evaluation_with_fallback.md) for methods, detailed results, and limitations.
