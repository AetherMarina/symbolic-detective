# v0.2 Development Baseline — Expanded Related-Motif Dataset

## 1. Evaluation Methodology & Protocol

This baseline establishes retrieval performance for v0.2, moving from the primarily target-focused v0.1 evaluation to a challenging multi-class discrimination setting involving closely related geometric motifs.

* **Partitioning:** A strict 80/20 development/test split was established using `StratifiedGroupKFold`.

* **Leakage Prevention:** Artifacts were strictly grouped. Multiple crops of the same physical artifact were guaranteed to stay in the same partition. The 20% test partition (74 crops) was explicitly skipped and isolated from feature scaling, index building, and query execution.

* **Stratification Fix:** The internal 5-fold cross-validation loop was upgraded from round-robin allocation to StratifiedGroupKFold, improving class balance across folds. Fold-level variability is reported for the corrected dataset below.

**Dataset Context (Dev Set Only):**
* **Target Classes:** `eight_pointed_star`, `five_pointed_star`, `six_pointed_star`, `eight_petal_rosette`, `rosette_other`, `sunburst`
* **Development Partition:** 251 artifacts
* **Successfully Extracted Dev Crops:** 287
* **Queryable Motif Artifacts:** 212
* **Queries Evaluated:** 237
* **Held-Out Test Crops:** 74
* **Extraction Failures:** 2

## 2. Multi-Class Retrieval Performance (Overall)

The table below represents the average performance across all 5 stratified cross-validation folds.

| **Method** | **Alpha (α)** | **Hit@1** | **Hit@5** | **MRR** | 
| ----- | ----- | ----- | ----- | ----- | 
| Latent Embeddings (DINOv2) | 0.00 | **0.628 ± 0.035** | 0.882 ± 0.044 | 0.734 ± 0.033 |
| Hybrid Ensemble | 0.25 | 0.618 ± 0.052 | **0.907 ± 0.040** | **0.738 ± 0.031** |
| Hybrid Ensemble | 0.50 | 0.497 ± 0.033 | 0.894 ± 0.032 | 0.659 ± 0.032 |
| Hybrid Ensemble | 0.75 | 0.341 ± 0.054 | 0.780 ± 0.048 | 0.534 ± 0.051 |
| OpenCV Geometric Features | 1.00 | 0.253 ± 0.035 | 0.646 ± 0.052 | 0.429 ± 0.031 |

## 3. Target Class Retrieval (`eight_pointed_star`)

| **Method** | **Alpha (α)** | **Hit@1** | **Hit@5** | **MRR** | 
| ----- | ----- | ----- | ----- | ----- | 
| Latent Embeddings (DINOv2) | 0.00 | **0.763 ± 0.125** | 0.945 ± 0.045 | **0.830 ± 0.091** |
| Hybrid Ensemble | 0.25 | 0.708 ± 0.152 | **0.982 ± 0.036** | 0.822 ± 0.095 |
| Hybrid Ensemble | 0.50 | 0.575 ± 0.085 | 0.912 ± 0.092 | 0.719 ± 0.073 |
| Hybrid Ensemble | 0.75 | 0.388 ± 0.063 | 0.802 ± 0.148 | 0.571 ± 0.078 |
| OpenCV Geometric Features | 1.00 | 0.315 ± 0.096 | 0.669 ± 0.137 | 0.472 ± 0.085 |

## 4. Multi-Class Discrimination Performance

| Motif class         | Support |  DINO P  |  DINO R  | DINO F1  | Hybrid P | Hybrid R | Hybrid F1 |
|:--------------------| :---: |:--------:|:--------:|:--------:|:--------:|:--------:| :---: |
| eight_petal_rosette | 34 | 0.54 | 0.56 | 0.55 | 0.62 | 0.62 | 0.62 |
| eight_pointed_star  | 54 | 0.69 | 0.76 | 0.73 | 0.61 | 0.70 | 0.66 |
| five_pointed_star   | 40 | 0.68 | 0.70 | 0.69 | 0.61 | 0.62 | 0.62 |
| rosette_other       | 31 | 0.47 | 0.55 | 0.51 | 0.67 | 0.65 | 0.66 |
| six_pointed_star    | 41 | 0.62 | 0.51 | 0.56 | 0.58 | 0.51 | 0.55 |
| sunburst            | 37 | 0.85 | 0.62 | 0.72 | 0.88 | 0.59 | 0.71 |
| **Micro avg**       | **237** | **0.64** | **0.63** | **0.64** | **0.64** | **0.62** | **0.63** |
| **Macro avg**       | **237** | **0.64** | **0.62** | **0.63** | **0.66** | **0.62** | **0.63** |
| **Weighted avg**       | **237** | **0.65** | **0.63** | **0.64** | **0.66** | **0.62** | **0.63** |

Per-class precision, recall, and F1 are calculated from pooled predictions across all five cross-validation folds (237 queries). These differ from the fold-level mean ± standard deviation reported in Sections 2 and 3. DINOv2 corresponds to α=0.0, and Hybrid to α=0.25.

## 5. Key Behavioral Insights & Error Analysis

The introduction of closely related geometries (rosettes, sunbursts, and highly variable star points) successfully stress-tested the retrieval pipeline.

* **Overall Retrieval:** DINOv2 slightly leads at Hit@1 (0.628 vs. 0.618), while Hybrid α=0.25 has higher Hit@5 (0.907 vs. 0.882) and similar MRR (0.738 vs. 0.734).

* **The Geometry vs. Semantics Trade-off:**

  * **Curved Motifs (Hybrid Advantage):** Adding the geometric signal at α=0.25 improved discrimination for the rosette classes. F1 increased from 0.55 to 0.62 for `eight_petal_rosette` and from 0.51 to 0.66 for `rosette_other`.
  
  * **Angular Motifs (DINOv2 Advantage):** DINOv2 retains a per-class F1 advantage across the star and sunburst classes. For `eight_pointed_star`, DINOv2 also leads on Hit@1 (0.763 vs. 0.708), while Hybrid yields higher Hit@5 (0.982 vs. 0.945).

* **The Point-Counting Problem:** Both architectures still struggle with `six_pointed_star` (approximately 51% recall). The confusion matrices show substantial confusion among the star classes, particularly between eight-pointed and neighboring point-count categories. The system does not reliably distinguish point counts from visually similar angular patterns.

* **Pipeline Vulnerabilities:** Two development crops failed feature extraction (`173406_primary_occ_01.jpg` and `41417_primary_occ_01.jpg`). These cases should be inspected separately to determine whether the failure originates in preprocessing or geometric feature extraction.

## 6. Follow-up Experiment: Multi-Neighbor Class Voting

To investigate whether aggregating multiple retrieved neighbors improves fine-grained motif discrimination, we evaluated majority and similarity-weighted voting against the Top-1 baseline.

The follow-up experiment has been completed. See [Class Voting Experiment Evaluation](../v0.2_dev_baseline/voting_evaluation.md) for methodology, results, and per-class analysis.
