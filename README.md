![Symbolic Detective — Computational Iconography](assets/symbolic-detective-banner.jpg)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![Status: Experimental](https://img.shields.io/badge/status-v0.2--complete-brightgreen.svg)]()

**Symbolic Detective** is an open-source computational iconography project for discovering, comparing, and contextualizing visual motifs across cultural heritage collections. 

**v0.2 — Related Motif Discrimination** extends the original visual retrieval benchmark to classification across six closely related motif classes, robustness testing, and experimental unknown-query rejection. The selected inference pipeline uses **DINOv2-only similarity**, artifact-deduplicated **Majority KNN (K=3)** for classification, and an optional Maximum Similarity rejection rule.

The frozen Hybrid (DINOv2 + OpenCV geometry) remains the primary research configuration evaluated in v0.2. Across two held-out sets, DINOv2-only achieved higher observed Hit@1 and MRR, while classification results were mixed and did not establish statistically conclusive superiority of either configuration.

Higher-level reasoning, knowledge graphs, automatic detection, and claims about historical transmission remain outside the scope of v0.2.

## Motivation: The Enigma of Symbols

Throughout human history, symbols have served as powerful forms of representation, condensing complex ideas, beliefs, identities and experiences into recognizable visual structures.

Across cultures and historical periods, certain geometric forms recur, persist and transform. Why do some patterns emerge repeatedly? What makes particular forms recognizable, memorable or meaningful? And what might these patterns reveal about the human mind?

The central research question behind **Symbolic Detective** is:

> **What can the evolution of human-made symbols reveal about the cognitive processes that generated them?**

A related research question is:

> **Can the visual properties of symbols, their historical and cultural contexts and their evolution over time provide clues about their possible meanings and functions?**

The form of a symbol may reflect not only what humans intended to represent, but also how human perception, memory, abstraction and learning operate. 
Understanding the cognitive processes behind symbolic evolution can be approached as an **inverse problem**:

`Observed symbolic evolution  →  Hypotheses about cognitive processes`

By examining how visual structures persist and transform across materials, cultures, and historical periods, the project's long-term research direction explores five interconnected dimensions:

* **Recurring Structures:** Which geometric and visual patterns recur across historical periods, cultures, and materials?
* **Transformation Rules:** Which visual properties remain stable or change over time? What becomes simpler, more regular, or more complex, and under which conditions?
* **Cognitive Mechanisms:** Can recurring transformation patterns be explained by constraints of human perception, memory, and abstraction?
* **Cultural Evolution:** How do we distinguish shared cognitive constraints from cultural transmission, independent invention, and material limitations?
* **Symbolic Interpretation:** How can visual properties, archaeological context and documented historical uses inform hypotheses about a motif's possible meanings and functions?

Visual resemblance alone, however, cannot establish shared symbolic identity, cultural transmission, or common cognitive origins. Investigating these relationships requires competing hypotheses, contextual evidence, and interdisciplinary research.

## The Core Premise: Investigation Over Assumption

A central methodological risk in computational iconography is treating visual similarity as evidence of historical transmission or shared symbolic identity. Symbolic Detective operates under an explicit investigative framework:

$$\text{Visual Resemblance} \not\equiv \text{Shared Symbol} \not\equiv \text{Historical Transmission} \not\equiv \text{Identical Meaning}$$

The visual benchmarks establish a foundation for two questions to investigate in future releases:
1. **Visual homoplasy** (working term): visually similar motifs that arise independently or represent different symbolic identities.
2. **Symbolic allomorphy** (working term): visually different forms that share a historically supported symbolic identity.


## Featured Investigation: Case 001 — The Eight-Pointed Star

The original investigation focuses on the **Eight-Pointed Star**, expanded in v0.2 to discriminate six related motif classes:
* **Challenge:** Eight-pointed geometries appear across ancient Mesopotamian glyptic art, Babylonian kudurrus, Roman mosaics, Islamic architectural tilework, and modern emblems.
* **Objective:** Evaluate whether deep visual embeddings and interpretable geometric descriptors can retrieve and distinguish related eight-pointed motifs across radically different substrates (weathered stone, glazed ceramic, seal impressions, bronze) while discriminating them from hard negative controls (five-pointed stars, rosettes) and generic negative controls (geometric cross-hatching).


## Pipeline Architecture

The **selected v0.2 inference path** uses DINOv2-only representations. The Hybrid geometry stream remains available for the documented research comparisons; it is not required for the selected inference path.

```mermaid
graph TD
    Input["Input: Cropped Motif"] --> Prep["Aspect-ratio-preserving RGB preprocessing"]
    Prep --> DINO["DINOv2 ViT-S/14 embeddings"]
    DINO --> Rank["Similarity ranking over reference gallery"]
    Rank --> Retrieval["Top-K related artifacts"]
    Rank --> Vote["Artifact-deduplicated Majority KNN, K=3"]
    Vote --> Reject{"Maximum similarity below threshold?"}
    Reject -->|Yes| Unknown["Unknown / low-confidence motif"]
    Reject -->|No| Class["Known motif class"]
    Retrieval --> UI["Streamlit results and artifact provenance"]
    Unknown --> UI
    Class --> UI
```

- **Retrieval:** DINOv2 embedding similarity with artifact-aware ranking.
- **Classification:** Majority KNN over the known motif classes (K=3; artifact-deduplicated).
- **Experimental rejection:** Mark a prediction as `unknown` when maximum similarity to the known-class rejection gallery is below **0.8331277370452881**. Retrieval results remain available even when a classification is rejected.
- **Research comparison:** The frozen Hybrid combines embedding and OpenCV geometric similarity at α=0.25, with a DINOv2 fallback if geometric extraction fails.

The threshold was calibrated on development data; its false rejection rate on the original held-out set was approximately 28%. It is an exploratory rejection heuristic, not a calibrated probability or proof that a motif is historically unknown.

## Research Direction: Toward Neuro-Symbolic Reasoning

Symbolic Detective begins with computer vision, establishing a measurable foundation for comparing visual forms.

In v0.1, the system combines DINOv2 visual embeddings with explicit OpenCV geometric descriptors through hybrid similarity scoring. This enables empirical investigation of how learned visual representations and handcrafted geometric features complement one another.
The Hybrid approach remained a research configuration in v0.2, while DINOv2-only was selected for the final inference pipeline based on evaluation results, robustness and simplicity.

The longer-term research direction explores **Neuro-Symbolic AI** as a framework for investigating possible symbolic meanings and functions through visual properties, historical and cultural context, and patterns of transformation.

This approach aims to connect:

1. **Neural perception:** Recognizing visual patterns and their variations across noisy material conditions.
2. **Structured representation:** Describing geometric properties, motif relationships, and historical context.
3. **Symbolic reasoning:** Formulating and evaluating hypotheses about relationships, transformations, and possible symbolic meanings and functions.
4. **Evidence-based interpretation:** Evaluating hypotheses against archaeological and historical evidence, while distinguishing visual resemblance from historically supported symbolic interpretations.

*Note: These high-level reasoning capabilities remain long-term research objectives and are not implemented in v0.2.*

Ultimately, the goal is to move beyond identifying recurring visual motifs toward evidence-grounded hypotheses about their possible meanings, functions and historical relationships — and, in the longer term, to investigate what their evolution might reveal about human cognition and cultural evolution.

## 📂 Project Structure
<details>
<summary>Expand project structure</summary>

```text

symbolic-detective/
├── data/
│   ├── raw/                              # Downloaded open-access images
│   ├── crops/                            # Curated motif crops
│   │   ├── eight_petal_rosette/
│   │   ├── eight_pointed_star/
│   │   ├── five_pointed_star/
│   │   ├── negative_control/
│   │   ├── rosette_other/
│   │   ├── six_pointed_star/
│   │   ├── sunburst/
│   │   ├── unclassified/                 # Excluded from evaluation
│   │   └── crops.json                    # Crop metadata and source references
│   ├── splits/
│   │   ├── v0.2_split.json               # Original artifact-disjoint development/test split
│   │   └── v0.2_independent_validation_split.json  # New independent test artifacts
│   ├── metadata.json                     # Provenance, period, material, museum IDs
│   ├── index_ret.npz                     # Generated feature retrieval index (not committed)
│   └── index_cls.npz                     # Generated feature classification index (not committed)
│
├── notebooks/
│   ├── v0.2_class_voting_analysis.ipynb
│   └── v0.2_geometry_ablation_analysis.ipynb
│
├── results/
│   ├── v0.1/                             # Frozen v0.1 evaluation
│   │   ├── evaluation.md
│   │   ├── error_analysis.json
│   │   └── figures/
│   │
│   ├── v0.2_baseline/                    # Initial baseline on v0.1 dataset
│   │   ├── evaluation.md
│   │   ├── error_analysis.json
│   │   └── figures/
│   │
│   ├── v0.2_dev_baseline/                # Expanded dataset, initial representation
│   │   ├── evaluation.md
│   │   ├── retrieval_metrics.json
│   │   ├── error_analysis.json
│   │   ├── voting_evaluation.md
│   │   ├── class_voting.json
│   │   ├── voting_error_analysis.json
│   │   └── figures/
│   │
│   ├── v0.2_dev/                         # Feature-improvement experiments
│   │   ├── exp01_harmonics/
│   │   ├── exp02_peaks/
│   │   ├── exp03_pointedness/
│   │   ├── exp04_radius/
│   │   ├── exp05_central_structure/
│   │   └── phase_b_combinations/         # Feature combinations and final selection
│   │
│   ├── v0.2_dev_rejection/               # Development rejection experiments
│   ├── v0.2_combined_rejection/          # Combined confidence strategy analysis
│   ├── v0.2_test_rejection/              # Calibrated rejection + held-out results
│   ├── v0.2_test_final/                  # Original held-out evaluation + bootstrap
│   └── v0.2_independent_validation/      # New-artifact evaluation + bootstrap
│
├── scripts/
│   ├── compare_phase_b.py                # Compare Phase B metrics
│   ├── create_split.py                   # Stratified artifact-grouped splitting
│   ├── create_independent_validation_split.py  # Independent evaluation manifest
│   ├── data_stats.py                     # Dataset and crop statistics
│   ├── crops_update.py                   # Crop class reassignment
│   ├── plot_evaluation.py                # Benchmark visualizations
│   ├── list_restricted_images.py         # Image redistribution checks
│   └── run_experiments.py                # Experiment CLI entry point
│
├── src/
│   └── symbolic_detective/
│       ├── evaluation/                   # Evaluation and benchmarking
│       │   ├── configs.py
│       │   ├── experiment_configs.py
│       │   ├── experiment_common.py
│       │   ├── evaluation_metrics.py     # Hit@K, MRR, confusion matrix
│       │   ├── evaluate.py               # Artifact-grouped retrieval benchmark
│       │   ├── evaluate_rejection.py     # Negative-query rejection benchmark
│       │   ├── evaluate_combined_rejection.py  # Joint confidence strategies
│       │   ├── evaluate_test.py          # Held-out / independent evaluation
│       │   ├── evaluate_statistical_uncertainty.py  # Artifact-level bootstrap
│       │   └── evaluate_robustness.py    # Synthetic degradation experiments
│       │
│       ├── ingestion/                    # Museum API harvesters
│       │   ├── met_api.py                # Metropolitan Museum of Art API
│       │   ├── europeana_api.py          # Europeana REST API
│       │   └── cleveland_api.py          # Cleveland Museum of Art API
│       │
│       ├── pipeline/                     # Feature extraction and retrieval
│       │   ├── preprocess.py             # Image normalization
│       │   ├── shape_features.py         # OpenCV geometric descriptors
│       │   ├── embeddings.py             # DINOv2 embeddings
│       │   ├── hybrid_search.py          # Similarity scoring and retrieval
│       │   └── class_voting.py           # Top-1, majority, weighted voting
│       │
│       └── utils/
│           ├── image_crop.py             # Manual motif cropping
│           └── image_files.py            # Image discovery and collection
│
├── ui/
│   └── app.py                            # Streamlit exploration dashboard
│
├── tests/                                # Automated unit tests
│
├── .github/
│   └── workflows/
│       └── tests.yml                     # Continuous integration
│
├── .gitignore
├── pyproject.toml
├── requirements-lock.txt
├── LICENSE
└── README.md
```

</details>

## 📊 Benchmark & Evaluation

Motif labels are used as ground truth for evaluation, not as input to similarity ranking. The evaluation uses artifact-disjoint splits to prevent the same artifact from appearing in both the development gallery and held-out queries.

### v0.2 — Related Motif Discrimination

The original held-out set contained **61 known-class query crops from 54 artifacts**. An additional independent evaluation used **88 known-class query crops from 76 previously unseen artifacts**, with the same development gallery. Negative controls were excluded from these retrieval/classification queries and evaluated separately for unknown-query rejection.

| Metric | Original: DINOv2 | Original: Hybrid | Independent: DINOv2 | Independent: Hybrid |
|---|---:|---:|---:|---:|
| Retrieval Hit@1 | **0.7213** | 0.6230 | **0.5000** | 0.4432 |
| Retrieval Hit@5 | **0.9508** | 0.9344 | 0.8295 | 0.8295 |
| Retrieval MRR | **0.8171** | 0.7627 | **0.6362** | 0.6145 |
| Classification Accuracy | **0.6393** | 0.5902 | 0.4432 | **0.5000** |
| Classification Macro F1 | **0.6265** | 0.5829 | 0.4410 | **0.4988** |

**Model selection:** DINOv2-only was retained for inference based on its consistently higher observed held-out Hit@1/MRR, simpler pipeline, robustness findings, and existing rejection calibration. Hybrid used α=0.25 and Majority K=7; DINOv2-only used α=0 and Majority K=3, so the classification comparison does not isolate geometry alone.

**Statistical uncertainty:** Paired artifact-level bootstrap (10,000 resamples) found that the 95% confidence intervals for Hybrid − DINOv2 classification Macro F1 included zero on both the original held-out set (**[−0.1417, +0.0521]**) and the independent set (**[−0.0224, +0.1421]**). Neither configuration demonstrated statistically conclusive classification superiority.

**Experimental unknown-query rejection:** Maximum Similarity rejected **10/13** negative-control queries while incorrectly rejecting **17/61** known-class queries on the original held-out set. Rejection was not retested on the independent set.

**Detailed results:** [Original held-out evaluation](results/v0.2_test_final/evaluation.md) · [Independent validation](results/v0.2_independent_validation/evaluation.md) · [Unknown-query rejection](results/v0.2_test_rejection/evaluation.md) 

**Research summary:** [v0.2 Final Research Summary](results/v0.2_final_summary.md)

### v0.1 — Historical Baseline

#### v0.1 Experimental Setup & Results

- **Methodology:** 5-Fold Artifact-Grouped Cross-Validation
- **Dataset:** 127 manually verified motif crops (98 valid distinct artifacts)
- **Queries Evaluated:** 107 total, including 60 `eight_pointed_star` queries
- **Methods:** OpenCV geometric features, DINOv2 embeddings, and weighted hybrid retrieval
- **Metrics:** Hit@1, Hit@5, Mean Reciprocal Rank (MRR)

For Eight-Pointed Star retrieval, the best-performing tested hybrid
configuration (**α = 0.25**) achieves:

- **Hit@1:** 0.877 ± 0.121 (DINOv2: 0.857 ± 0.074)
- **Hit@5:** 0.985 ± 0.031
- **MRR:** 0.925 ± 0.073 (DINOv2: 0.911 ± 0.050)

DINOv2 remains the strongest baseline for overall multi-class retrieval
(Hit@1: 0.760 vs. 0.708 for the hybrid).

Per-query analysis shows that geometric features correct four DINOv2
retrieval errors while introducing three new errors. The net improvement
is modest and does not establish statistically significant superiority.

#### v0.1 Robustness Under Synthetic Degradation

We evaluated DINOv2 (α=0.0) and Hybrid (α=0.25) against synthetic
image degradations using clean reference images and corrupted queries.

Test conditions include:

- Fixed 90° rotation
- Gaussian blur (5×5 and 11×11)
- Reduced brightness and contrast
- Approximately 10% random occlusion

![Retrieval Accuracy Under Synthetic Degradation](results/v0.1/figures/robustness_hit1.png)

**Figure 2.** Hit@1 retrieval accuracy across synthetic degradations.
Bars represent mean performance across five artifact-grouped folds.
Standard deviations are reported in the full evaluation report.

**Key observations:**

- **Rotation:** Hybrid Hit@1 remains nearly unchanged (0.877 → 0.876).
- **Moderate blur:** Hybrid Hit@1 increases slightly to 0.903 under 5×5 Gaussian blur.
- **Severe blur:** Both methods degrade, with the hybrid dropping to 0.774 under 11×11 blur.
- **Lighting and contrast:** Both methods improve under reduced brightness (Hybrid Hit@1: 0.877 → 0.902), while reduced contrast causes a modest decline in hybrid performance (0.877 → 0.855).
- **Partial occlusion:** Hybrid Hit@1 remains close to its clean baseline (0.881).
- **Feature reliability:** Severe blur caused one OpenCV geometric feature-extraction failure. The affected query was counted as an unsuccessful hybrid retrieval (Hit@1 = 0, Hit@5 = 0, MRR = 0), rather than excluded, to avoid survivorship bias. DINOv2 retrieval was evaluated independently.

These findings suggest that geometric features can provide complementary robustness under certain transformations, but their contribution is condition-dependent.

Results are exploratory and limited to the evaluated dataset and synthetic degradation settings.

#### Full v0.1 Evaluation Report

👉 **[v0.1 Benchmark, Error Analysis & Robustness Evaluation](results/v0.1/evaluation.md)**

The report contains the complete alpha sweep, per-query error analysis, robustness metrics (Hit@1, Hit@5, MRR), experimental methodology and limitations.


## Getting Started

### 1. Installation
#### Prerequisites
* Python 3.12+
* [uv](https://docs.astral.sh/uv/getting-started/installation/)
* Europeana API Key ([Get an API key](https://pro.europeana.eu/page/get-api))

```bash
git clone https://github.com/AetherMarina/symbolic-detective.git
cd symbolic-detective
export EUROPEANA_API_KEY="your_api_key"
uv venv
source .venv/bin/activate
uv pip sync requirements-lock.txt
# uv pip compile pyproject.toml --extra test -o requirements-lock.txt
uv pip install -e .
```

### 2. Candidate Ingestion
Harvest candidate artifacts from The Metropolitan Museum of Art Open Access API (using the paginated v1.1 endpoint):
```bash
python -m symbolic_detective.ingestion.met_api --query "star" --department 33 --limit 2
```
Harvest candidate artifacts from the Europeana API:
```bash
python -m symbolic_detective.ingestion.europeana_api --query "star" --limit 2
```


### 3. Run Benchmark Evaluation

The development experiments use artifact-grouped five-fold cross-validation. The original held-out and independent validation sets are evaluated separately; neither is used to tune the frozen research configurations.

#### Development Evaluation

```bash
# Initial v0.2 baseline
python scripts/run_experiments.py --experiment baseline --mode all

# Individual geometric feature ablation
python scripts/run_experiments.py --experiment exp01_harmonics --mode all

# Run all registered ablation experiments
python scripts/run_experiments.py --all --mode all

# Robustness evaluation
python -m symbolic_detective.evaluation.evaluate_robustness --data-dir data/crops/
```

Compare feature configurations and select the final representation
using development results from `phase_b_combinations/`.

#### Rejection Threshold Calibration

Calibrate rejection thresholds using development queries only.

```bash
python -m symbolic_detective.evaluation.evaluate_rejection --mode calibrate

# Evaluate combined rejection strategies REJECT_OR and REJECT_AND
python -m symbolic_detective.evaluation.evaluate_combined_rejection
```

#### Final Held-Out Evaluation

Reproduce the original held-out evaluation, the additional independent validation, and rejection results without tuning on either held-out set.

```bash
# Final retrieval and classification evaluation
python -m symbolic_detective.evaluation.evaluate_test

# Additional retrieval and classification evaluation on second held-out set
python -m symbolic_detective.evaluation.evaluate_test --split-file data/splits/v0.2_independent_validation_split.json --results-dir results/v0.2_independent_validation

# Held-out negative-query rejection evaluation (no threshold tuning)
python -m symbolic_detective.evaluation.evaluate_rejection --mode test

# Paired artifact-level bootstrap on both held-out sets
python -m symbolic_detective.evaluation.evaluate_statistical_uncertainty --results-dir results/v0.2_test_final
python -m symbolic_detective.evaluation.evaluate_statistical_uncertainty --results-dir results/v0.2_independent_validation
```

#### Results

Evaluation outputs are organized under:
- `results/v0.2_dev_baseline/` — Initial development baseline
- `results/v0.2_dev/` — Feature ablations and final representation selection
- `results/v0.2_dev_rejection/` — Development rejection experiments
- `results/v0.2_combined_rejection/` — Combined rejection strategies
- `results/v0.2_test_rejection/` — Threshold calibration and held-out rejection evaluation
- `results/v0.2_test_final/` — Original held-out results and bootstrap uncertainty
- `results/v0.2_independent_validation/` — Independent results and bootstrap uncertainty

For methodology details, see [Evaluation Protocol](docs/research/evaluation_protocol.md).

### 4. Launch the Exploration UI
```bash
streamlit run ui/app.py
```
The Streamlit dashboard supports motif classification, experimental unknown-query rejection, and artifact-aware visual retrieval. It displays related artifacts, similarity scores, metadata, and source provenance; retrieval remains available for rejected queries.

### Cached Feature Index

Symbolic Detective maintains separate cached feature indices for retrieval (`data/index_ret.npz`) and classification (`data/index_cls.npz`). The classification index excludes negative controls to preserve the calibrated rejection configuration.

The cache is validated against the current motif corpus and feature/model configuration. If images are added, removed or modified—or the feature schema changes—the index is rebuilt automatically.

## Developer Utilities

If you are modifying the feature extraction logic, you can test individual components of the pipeline on a single cropped motif.
Replace the path below with a valid crop from your `data/crops/` directory:

```bash
# 1. Test OpenCV normalization (CLAHE + Padding)
python -m symbolic_detective.pipeline.preprocess data/crops/eight_pointed_star/YOUR_IMAGE.jpg

# 2. Extract interpretable geometric features and save an edge debug image
python -m symbolic_detective.pipeline.shape_features data/crops/eight_pointed_star/YOUR_IMAGE.jpg

# 3. Extract the DINOv2 dense latent representation
python -m symbolic_detective.pipeline.embeddings data/crops/eight_pointed_star/YOUR_IMAGE.jpg

# 4. Build the local motif index and retrieve the Top-K matches
python -m symbolic_detective.pipeline.hybrid_search data/crops/eight_pointed_star/IMAGE_1.jpg 0.5
```

## Roadmap

### v0.1 — Unknown Motif Finder ✅ Completed
- Visual similarity retrieval using DINOv2 and OpenCV
- Hybrid retrieval with artifact-grouped 5-fold cross-validation
- Streamlit exploration interface
- Robustness evaluation and published benchmark results

### v0.2 — Related Motif Discrimination ✅ Completed
- [x] Establish baseline confusion matrices on the v0.1 dataset
- [x] Expand and rebalance related motif classes
- [x] Establish artifact-grouped development/test split
- [x] Evaluate fine-grained discrimination across related motifs on the development set
- [x] Analyze incorrect top-1 retrievals and class confusion on the development set
- [x] Investigate improved geometric representations (harmonics, peaks, pointedness, radius)
- [x] Select and freeze the final configuration using development-set results
- [x] Run final evaluation on the untouched held-out test set
- [x] Evaluate on additional independent artifacts and report paired bootstrap uncertainty
- [x] Evaluate negative-query rejection
- [x] Run robustness experiments
- [x] Extend the Streamlit UI with six-class motif classification, related-artifact retrieval, and experimental unknown-query rejection.
- [x] Publish v0.2 evaluation results

## Future Horizons

* **v0.3 — Contextual Identity:** Investigating whether visually different motif forms can share a historically supported symbolic identity.
* **v0.4 — Automatic Detection:** Full artifact → bounding-box localization via fine-tuned models.
* **v0.5 — Unknown Motif Memory:** Unsupervised clustering of recurring, undocumented motifs.
* **v0.6 — Spatiotemporal Graph:** Knowledge graph layer connecting motifs, places, periods, materials, and documented relationships.
* **v0.7 — Evidence & Local RAG:** Grounded synthesis of scholarly sources using local LLMs.
* **v1.0 — Symbolic Detective:** Full-stack computational iconography engine.

### Beyond v1.0 — Cognitive Evolution of Symbols

Investigate whether recurring visual structures and their historical transformations can provide insights into underlying cognitive mechanisms, including perception, memory, abstraction, and learning.
This research direction will explore competing explanations for symbolic evolution, integrating computational motif analysis, cultural-historical evidence and findings from cognitive science.

## License

This project is licensed under the **Apache License 2.0**. See the [LICENSE](LICENSE) file for the full text.
Third-party cultural heritage images and metadata remain subject to the rights and reuse terms specified by their respective source institutions. Source attribution and licensing information are retained in the dataset metadata.