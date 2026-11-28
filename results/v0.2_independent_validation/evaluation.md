# Symbolic Detective v0.2 — Independent Validation

## 1. Objective

Independently validate the post-evaluation selection of DINOv2-only for retrieval and classification using newly collected artifacts that were not present in the original development or held-out test sets.

## 2. Evaluation Protocol

- **Gallery:** Original development gallery — 287 valid crops from 249 artifacts.
- **Test set:** 88 known-class crops from 76 previously unseen artifacts.
- **Configurations:** DINOv2-only (α=0.0, Majority K=3) and frozen Hybrid (α=0.25, Majority K=7), with and without fallback.
- **Data leakage:** No artifact overlap with the original development or test sets.
- **Extraction failures:** None.
- **Fallback activations:** 0/88.

All configurations and evaluation procedures remained unchanged. Negative-control queries were excluded, as unknown-query rejection was outside the scope of this experiment.

## 3. Results

### Retrieval and Classification

| Metric | DINOv2-only | Hybrid |
|---|---:|---:|
| Hit@1 | **0.5000** | 0.4432 |
| Hit@5 | 0.8295 | 0.8295 |
| MRR | **0.6362** | 0.6145 |
| Accuracy | 0.4432 | **0.5000** |
| Macro F1 | 0.4410 | **0.4988** |

Hybrid configurations with and without fallback produced identical results.

### Per-Class F1

| Class | DINOv2-only | Hybrid |
|---|---:|---:|
| eight_petal_rosette | 0.5000 | 0.5217 |
| eight_pointed_star | 0.3333 | 0.3636 |
| five_pointed_star | 0.3200 | 0.4667 |
| rosette_other | 0.4444 | 0.5385 |
| six_pointed_star | 0.3077 | 0.3333 |
| sunburst | 0.7407 | 0.7692 |

## 4. Statistical Uncertainty

Paired artifact-level bootstrap analysis was performed using 10,000 resamples (seed=42) to estimate 95% confidence intervals for classification performance differences.

| Evaluation Set | Metric | Δ Hybrid − DINOv2 | 95% CI |
|---|---|---:|---|
| Original held-out | Macro F1 | −0.0436 | [−0.1417, +0.0521] |
| Original held-out | Accuracy | −0.0492 | [−0.1475, +0.0484] |
| Independent validation | Macro F1 | +0.0578 | [−0.0224, +0.1421] |
| Independent validation | Accuracy | +0.0568 | [−0.0333, +0.1489] |

All confidence intervals include zero, indicating insufficient statistical evidence for classification superiority of either configuration.

## 5. Key Findings and Limitations

- DINOv2-only consistently outperformed Hybrid in Hit@1 and MRR across both held-out sets.
- Hybrid achieved higher classification F1 across all six classes on the independent set, but its advantage was not statistically conclusive.
- Both configurations performed worse on the independent set, suggesting potential limitations in generalization or gallery coverage.
- Differences in voting neighborhood size (K=3 vs. K=7) prevent isolating the contribution of geometric features.
- Bootstrap results quantify sampling uncertainty but do not establish model equivalence or dataset representativeness.

## 6. Conclusion

Independent validation supported the selection of DINOv2-only for retrieval but did not establish its superiority for classification.

DINOv2-only is retained as the preferred v0.2 inference configuration based on its consistent observed held-out retrieval advantage, robustness under previously evaluated perturbations, lower pipeline complexity, and existing rejection calibration.

This represents a pragmatic engineering decision rather than demonstrated universal classification superiority.