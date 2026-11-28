import argparse
from collections import Counter
import json
import logging
from pathlib import Path
from typing import Dict, List, Set, Tuple
import numpy as np
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score
import matplotlib.pyplot as plt

from symbolic_detective.pipeline.preprocess import preprocess_for_opencv, preprocess_for_dinov2
from symbolic_detective.pipeline.shape_features import compute_shape_features
from symbolic_detective.pipeline.embeddings import extract_visual_embedding
from symbolic_detective.utils.image_files import collect_images, artifact_key_from_path
from symbolic_detective.evaluation.configs import (
    CLASSIFICATION_FROZEN_CONFIG,
    RETRIEVAL_FROZEN_CONFIG,
    INFERENCE_FALLBACK_CONFIG,
    EVALUATION_RETRIEVAL_CONFIGS,
    EVALUATION_CLASSIFICATION_CONFIGS,
    PRIMARY_EVALUATION_CONFIG,
)
from symbolic_detective.evaluation.evaluation_metrics import build_confusion_matrix, calculate_metrics
from symbolic_detective.pipeline.class_voting import predict_class, deduplicate_rankings
from symbolic_detective.evaluation.evaluation_common import (
    load_split_manifest,
    extract_evaluation_features,
    scale_evaluation_features,
    rank_candidates,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data/crops"
DEFAULT_SPLIT_FILE = PROJECT_ROOT / "data/splits/v0.2_split.json"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "v0.2_test_final"


def extract_and_scale_test_queries(
    data_dir: Path,
    test_aids: Set[str],
    feature_configs: Dict[str, dict],
    scalers: Dict[str, object],
    exclude_classes: Set[str] = None,
) -> Tuple[List[dict], Dict[str, int]]:
    """
    Extracts and scales all held-out test queries without dropping samples
    whose DINOv2 or geometric extraction fails, preserving an identical query set
    across all evaluated configurations.
    """
    exclude_classes = exclude_classes or set()
    classes = sorted(
        d for d in data_dir.iterdir()
        if d.is_dir() and d.name not in {"unclassified"} and d.name not in exclude_classes
    )

    queries_scaled = []
    extraction_failures = {"dinov2": 0, **{key: 0 for key in feature_configs}}

    for cls_dir in classes:
        for img in collect_images(cls_dir):
            aid = artifact_key_from_path(img)
            if aid not in test_aids:
                continue

            dino_img = preprocess_for_dinov2(img)
            dino_f = extract_visual_embedding(dino_img) if dino_img is not None else None
            if dino_f is None:
                extraction_failures["dinov2"] += 1
                logger.warning(f"DINOv2 extraction failed for held-out query: {img.name} (aid={aid})")

            cv_img = preprocess_for_opencv(img)
            query_item = {
                "path": str(img),
                "class": cls_dir.name,
                "aid": aid,
                "dino_vec": dino_f,
            }

            for conf_key, conf_dict in feature_configs.items():
                shape_f = compute_shape_features(cv_img, config=conf_dict) if cv_img is not None else None
                if shape_f is None:
                    query_item[conf_key] = None
                    extraction_failures[conf_key] += 1
                    logger.warning(
                        f"Geometric extraction failed ({conf_key}) for held-out query: {img.name} (aid={aid})"
                    )
                else:
                    query_item[conf_key] = scalers[conf_key].transform([shape_f["feature_vector"]])[0]

            queries_scaled.append(query_item)

    return queries_scaled, extraction_failures


def _save_confusion_matrix(
    y_true: List[str],
    y_pred: List[str],
    target_classes: List[str],
    title: str,
    output_path: Path,
) -> None:
    cm, cm_labels = build_confusion_matrix(y_true, y_pred, target_classes)
    fig, ax = plt.subplots(figsize=(11, 9))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=cm_labels)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, values_format="d")
    ax.set_title(f"Test Set Confusion Matrix — {title}")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def evaluate_test_set(
    data_dir: Path = DEFAULT_DATA_DIR,
    split_file: Path = DEFAULT_SPLIT_FILE,
    results_dir: Path = DEFAULT_RESULTS_DIR,
):
    if (
        split_file.resolve() != DEFAULT_SPLIT_FILE.resolve()
        and results_dir.resolve() == DEFAULT_RESULTS_DIR.resolve()
    ):
        raise ValueError(
            "Refusing to write results for a non-default split into the default held-out directory "
            f"({DEFAULT_RESULTS_DIR}). Pass a dedicated --results-dir."
        )

    print("=== Running FINAL HELD-OUT Evaluation (v0.2) ===")
    print(f"Split Manifest:                     {split_file}")
    print(f"Results Directory:                  {results_dir}")
    print(f"Pre-selected Primary Configuration: {PRIMARY_EVALUATION_CONFIG}")

    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Data Splits & Enforce Strict Partition Separation
    dev_aids, test_aids = load_split_manifest(split_file)
    overlap = set(dev_aids) & set(test_aids)
    if overlap:
        raise RuntimeError(
            f"Artifact leakage: {len(overlap)} artifacts "
            "appear in both development and test partitions."
        )

    feature_configs = {
        "shape_cls": CLASSIFICATION_FROZEN_CONFIG["feature_config"],
        "shape_ret": RETRIEVAL_FROZEN_CONFIG["feature_config"],
    }

    # 2. Extract and Scale Gallery (Dev) Split
    print("\nExtracting features for the Gallery (Dev) split...")
    gallery_items, class_names = extract_evaluation_features(data_dir, dev_aids, feature_configs)
    if not gallery_items:
        raise RuntimeError("Missing data for gallery.")

    gallery_scaled, _, scalers = scale_evaluation_features(
        gallery_items, [], list(feature_configs.keys()), return_scalers=True
    )

    # 3. Extract and Scale Queries (Test) Split (retaining extraction-failure queries)
    print("Extracting features for the Queries (Test) split...")
    queries_scaled, extraction_failures = extract_and_scale_test_queries(
        data_dir,
        test_aids,
        feature_configs,
        scalers,
        exclude_classes={"negative_control"},
    )
    if not queries_scaled:
        raise RuntimeError("Missing data for test queries.")

    # Verify extracted items strictly respect the manifest split
    gallery_aids = {g["aid"] for g in gallery_scaled}
    query_aids = {q["aid"] for q in queries_scaled}

    missing_gallery_aids = set(dev_aids) - gallery_aids
    if missing_gallery_aids:
        logger.warning(
            f"{len(missing_gallery_aids)} development artifacts "
            f"are missing from the gallery: {sorted(missing_gallery_aids)}"
        )

    if not gallery_aids.issubset(dev_aids):
        unexpected = gallery_aids - set(dev_aids)
        raise RuntimeError(f"Partition violation: {len(unexpected)} gallery artifacts are not in dev_aids.")

    if not query_aids.issubset(test_aids):
        unexpected = query_aids - set(test_aids)
        raise RuntimeError(f"Partition violation: {len(unexpected)} query artifacts are not in test_aids.")

    extracted_overlap = gallery_aids & query_aids
    if extracted_overlap:
        raise RuntimeError(
            f"Artifact leakage in extracted features: {len(extracted_overlap)} artifacts "
            "appear in both gallery and test queries."
        )

    # Compare unique evaluated test query artifacts against manifest expectations
    neg_dir = data_dir / "negative_control"
    neg_test_aids = (
        {artifact_key_from_path(img) for img in collect_images(neg_dir)} & set(test_aids)
        if neg_dir.exists()
        else set()
    )
    expected_query_aids = {
        artifact_key_from_path(img)
        for cls_dir in data_dir.iterdir()
        if cls_dir.is_dir()
        and cls_dir.name not in {"unclassified", "negative_control"}
        for img in collect_images(cls_dir)
        if artifact_key_from_path(img) in test_aids
    }

    overlapping_aids = neg_test_aids & query_aids
    if overlapping_aids:
        logger.warning(f"Artifacts present in both negative_control and target classes: {sorted(overlapping_aids)}")

    print(f"\nGallery (Dev corpus):        {len(gallery_scaled)} crops ({len(gallery_aids)} unique artifacts)")
    print(f"Queries (Test set):          {len(queries_scaled)} crops")
    print(
        f"Unique test query artifacts: {len(query_aids)} "
        f"(expected non-OOD from manifest: {len(expected_query_aids)})"
    )
    missing_query_aids = expected_query_aids - query_aids
    if missing_query_aids:
        raise RuntimeError(
            f"{len(missing_query_aids)} expected test artifacts "
            f"have no extracted queries: {sorted(missing_query_aids)}"
        )
    print(f"Test extraction failures:    {extraction_failures}\n")
    if extraction_failures["dinov2"] > 0:
        logger.warning(
            f"{extraction_failures['dinov2']} test queries failed DINOv2 extraction "
            "and will count as failures across all configurations."
        )

    # 4. Validate Frozen Fallback Policy
    if INFERENCE_FALLBACK_CONFIG["on_shape_extraction_failure"] != "dinov2_only":
        raise ValueError("Unsupported frozen fallback policy.")
    if INFERENCE_FALLBACK_CONFIG["fallback_alpha"] != 0.0:
        raise ValueError("Expected DINOv2-only fallback (alpha=0.0).")

    fallback_alpha = INFERENCE_FALLBACK_CONFIG["fallback_alpha"]

    # 5A. Retrieval Evaluation Setup (from EVALUATION_RETRIEVAL_CONFIGS)
    retrieval_models = {}
    for mode_name, cfg in EVALUATION_RETRIEVAL_CONFIGS.items():
        retrieval_models[mode_name] = {
            **cfg,
            "h1": [],
            "h5": [],
            "mrr": [],
            "fallback_count": 0,
        }

    # 5B. Classification Evaluation Setup (from EVALUATION_CLASSIFICATION_CONFIGS)
    classification_models = {}
    for mode_name, cfg in EVALUATION_CLASSIFICATION_CONFIGS.items():
        classification_models[mode_name] = {
            **cfg,
            "y_pred": [],
            "fallback_count": 0,
        }

    logged_modes = [PRIMARY_EVALUATION_CONFIG]
    if "dinov2_only" in classification_models and "dinov2_only" not in logged_modes:
        logged_modes.append("dinov2_only")

    y_true = []
    predictions_logs = {m: [] for m in logged_modes}
    error_analyses = {m: [] for m in logged_modes}

    # 6. Single-Pass Evaluation Loop over identical held-out queries
    for q in queries_scaled:
        y_true.append(q["class"])

        # --- Independent Retrieval Evaluation ---
        for mode_name, r_data in retrieval_models.items():
            if q["dino_vec"] is None:
                h1, h5, mrr = 0, 0.0, 0.0
            elif r_data["alpha"] == 0.0:
                sorted_ret = rank_candidates(q, gallery_scaled, 0.0, "shape_ret")
                h1, h5, mrr = calculate_metrics(sorted_ret, q["class"])
            elif q["shape_ret"] is not None:
                sorted_ret = rank_candidates(q, gallery_scaled, r_data["alpha"], "shape_ret")
                h1, h5, mrr = calculate_metrics(sorted_ret, q["class"])
            elif r_data["fallback"]:
                r_data["fallback_count"] += 1
                sorted_ret = rank_candidates(q, gallery_scaled, fallback_alpha, "shape_ret")
                h1, h5, mrr = calculate_metrics(sorted_ret, q["class"])
            else:
                h1, h5, mrr = 0, 0.0, 0.0

            r_data["h1"].append(h1)
            r_data["h5"].append(h5)
            r_data["mrr"].append(mrr)

        # --- Classification Evaluation ---
        for mode_name, c_data in classification_models.items():
            fallback_used = False

            if q["dino_vec"] is None:
                sorted_cls = []
                predicted_class = "unknown"
            elif c_data["alpha"] == 0.0:
                sorted_cls = rank_candidates(q, gallery_scaled, 0.0, "shape_cls")
                predicted_class = predict_class(
                    sorted_cls,
                    k=c_data["k"],
                    strategy=c_data["strategy"],
                    score_key="s_hybrid",
                    dedup=True,
                )
            elif q["shape_cls"] is not None:
                sorted_cls = rank_candidates(q, gallery_scaled, c_data["alpha"], "shape_cls")
                predicted_class = predict_class(
                    sorted_cls,
                    k=c_data["k"],
                    strategy=c_data["strategy"],
                    score_key="s_hybrid",
                    dedup=True,
                )
            elif c_data["fallback"]:
                fallback_used = True
                c_data["fallback_count"] += 1
                sorted_cls = rank_candidates(q, gallery_scaled, fallback_alpha, "shape_cls")
                predicted_class = predict_class(
                    sorted_cls,
                    k=c_data["k"],
                    strategy=c_data["strategy"],
                    score_key="s_hybrid",
                    dedup=True,
                )
            else:
                sorted_cls = []
                predicted_class = "unknown"

            c_data["y_pred"].append(predicted_class)

            if mode_name in logged_modes:
                deduped = deduplicate_rankings(sorted_cls)
                top_neighbors = [
                    {"aid": n["aid"], "class": n["class"], "sim": float(n["s_hybrid"])}
                    for n in deduped[:c_data["k"]]
                ]
                query_rel_path = str(Path(q["path"]).relative_to(data_dir))
                predictions_logs[mode_name].append({
                    "query_id": query_rel_path,
                    "artifact_id": q["aid"],
                    "true_class": q["class"],
                    "predicted_class": predicted_class,
                    "dino_failed": q["dino_vec"] is None,
                    "fallback_used": fallback_used,
                    "neighbors": top_neighbors,
                })
                if q["class"] != predicted_class:
                    error_analyses[mode_name].append({
                        "query": query_rel_path,
                        "artifact_id": q["aid"],
                        "true_class": q["class"],
                        "predicted_class": predicted_class,
                        "dino_failed": q["dino_vec"] is None,
                        "fallback_used": fallback_used,
                        "neighbors": top_neighbors,
                    })

    # 7. Compute Classification Metrics exclusively across the 6 target classes
    target_classes = [c for c in class_names if c != "negative_control"]
    query_class_counts = Counter(y_true)
    missing_target_classes = [c for c in target_classes if query_class_counts.get(c, 0) == 0]
    if missing_target_classes:
        logger.warning(
            f"Target classes with 0 test queries in {split_file.name}: {missing_target_classes}. "
            "Macro F1 across all target_classes includes 0.0 for these classes."
        )

    for mode_name, c_data in classification_models.items():
        report = classification_report(
            y_true, c_data["y_pred"], labels=target_classes, output_dict=True, zero_division=0
        )
        c_data["macro_f1"] = report["macro avg"]["f1-score"]
        c_data["acc"] = accuracy_score(y_true, c_data["y_pred"])
        c_data["per_class"] = {c: report[c] for c in target_classes}

    # 8. Print Reports
    total_queries = len(queries_scaled)

    print("--- 1. Held-out Retrieval Performance (Independent Ranking) ---")
    print(f"{'Configuration':<46} | {'Alpha':<5} | {'Hit@1':<8} | {'Hit@5':<8} | {'MRR':<8} | {'Fallbacks':<10}")
    print("-" * 98)
    for mode_name in EVALUATION_RETRIEVAL_CONFIGS:
        r = retrieval_models[mode_name]
        fb_str = f"{r['fallback_count']}/{total_queries}" if r["fallback"] else "-"
        print(
            f"{r['title']:<46} | {r['alpha']:<5.2f} | {np.mean(r['h1']):.4f}   | "
            f"{np.mean(r['h5']):.4f}   | {np.mean(r['mrr']):.4f}   | {fb_str:<10}"
        )
    print("-" * 98)

    print("\n--- 2. Held-out Classification Performance (Voting) ---")
    print(f"{'Configuration':<46} | {'Alpha':<5} | {'K':<3} | {'Accuracy':<8} | {'Macro F1':<8} | {'Fallbacks':<10}")
    print("-" * 94)
    for mode_name in EVALUATION_CLASSIFICATION_CONFIGS:
        c = classification_models[mode_name]
        fb_str = f"{c['fallback_count']}/{total_queries}" if c["fallback"] else "-"
        print(
            f"{c['title']:<46} | {c['alpha']:<5.2f} | {c['k']:<3} | "
            f"{c['acc']:.4f}   | {c['macro_f1']:.4f}   | {fb_str:<10}"
        )
    print("-" * 94)

    # Primary-based v0.2 Conclusion Summary
    base_cls = classification_models["dinov2_only"]
    sec_cls = classification_models["hybrid_without_fallback"]
    pri_cls = classification_models[PRIMARY_EVALUATION_CONFIG]

    base_ret = retrieval_models["dinov2_only"]
    sec_ret = retrieval_models["hybrid_without_fallback"]
    pri_ret = retrieval_models[PRIMARY_EVALUATION_CONFIG]

    print(f"\n=== v0.2 Held-Out Conclusion (Based on Primary: {PRIMARY_EVALUATION_CONFIG}) ===")
    print(
        f"- Primary Classification: Accuracy = {pri_cls['acc']:.4f} ({pri_cls['acc'] - base_cls['acc']:+.4f} vs DINOv2), "
        f"Macro F1 = {pri_cls['macro_f1']:.4f} ({pri_cls['macro_f1'] - base_cls['macro_f1']:+.4f} vs DINOv2)"
    )
    print(
        f"- Secondary Classification (No Fallback): Accuracy = {sec_cls['acc']:.4f}, "
        f"Macro F1 = {sec_cls['macro_f1']:.4f} (Delta Primary vs Secondary: {pri_cls['macro_f1'] - sec_cls['macro_f1']:+.4f} Macro F1)"
    )
    print(
        f"- Primary Retrieval: Hit@1 = {np.mean(pri_ret['h1']):.4f} ({np.mean(pri_ret['h1']) - np.mean(base_ret['h1']):+.4f} vs DINOv2), "
        f"MRR = {np.mean(pri_ret['mrr']):.4f} ({np.mean(pri_ret['mrr']) - np.mean(base_ret['mrr']):+.4f} vs DINOv2)"
    )
    print(
        f"- Secondary Retrieval (No Fallback): Hit@1 = {np.mean(sec_ret['h1']):.4f}, "
        f"MRR = {np.mean(sec_ret['mrr']):.4f} (Delta Primary vs Secondary: {np.mean(pri_ret['mrr']) - np.mean(sec_ret['mrr']):+.4f} MRR)"
    )

    # 9. Confusion Matrices (Primary + DINOv2-only)
    _save_confusion_matrix(
        y_true,
        pri_cls["y_pred"],
        target_classes,
        pri_cls["title"],
        results_dir / "test_confusion_matrix.png",
    )
    if "dinov2_only" in logged_modes and PRIMARY_EVALUATION_CONFIG != "dinov2_only":
        _save_confusion_matrix(
            y_true,
            base_cls["y_pred"],
            target_classes,
            base_cls["title"],
            results_dir / "dinov2_only_confusion_matrix.png",
        )

    # 10. Export Structured JSON Artifacts
    final_metrics = {
        "split_file": split_file.name,
        "primary_configuration": PRIMARY_EVALUATION_CONFIG,
        "secondary_configuration": "hybrid_without_fallback",
        "total_test_queries": total_queries,
        "unique_test_query_artifacts": len(query_aids),
        "expected_non_ood_test_artifacts": len(expected_query_aids),
        "query_class_distribution": {c: query_class_counts.get(c, 0) for c in target_classes},
        "extraction_failures": extraction_failures,
        "retrieval_metrics": {
            mode_name: {
                "alpha": r["alpha"],
                "fallback": r["fallback"],
                "fallback_count": r["fallback_count"],
                "hit_at_1": float(np.mean(r["h1"])),
                "hit_at_5": float(np.mean(r["h5"])),
                "mrr": float(np.mean(r["mrr"])),
            }
            for mode_name, r in retrieval_models.items()
        },
        "classification_metrics": {
            mode_name: {
                "alpha": c["alpha"],
                "strategy": c["strategy"],
                "k": c["k"],
                "fallback": c["fallback"],
                "fallback_count": c["fallback_count"],
                "accuracy": float(c["acc"]),
                "macro_f1": float(c["macro_f1"]),
                "per_class": c["per_class"],
            }
            for mode_name, c in classification_models.items()
        },
    }

    with open(results_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    with open(results_dir / "test_predictions.json", "w", encoding="utf-8") as f:
        json.dump(predictions_logs[PRIMARY_EVALUATION_CONFIG], f, indent=2)

    with open(results_dir / "test_error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(error_analyses[PRIMARY_EVALUATION_CONFIG], f, indent=2)

    print(
        f"\nSaved {len(error_analyses[PRIMARY_EVALUATION_CONFIG])} misclassified queries ({PRIMARY_EVALUATION_CONFIG}) "
        f"to {results_dir / 'test_error_analysis.json'}"
    )

    if "dinov2_only" in logged_modes and PRIMARY_EVALUATION_CONFIG != "dinov2_only":
        with open(results_dir / "dinov2_only_predictions.json", "w", encoding="utf-8") as f:
            json.dump(predictions_logs["dinov2_only"], f, indent=2)

        with open(results_dir / "dinov2_only_error_analysis.json", "w", encoding="utf-8") as f:
            json.dump(error_analyses["dinov2_only"], f, indent=2)

        print(
            f"Saved {len(error_analyses['dinov2_only'])} misclassified queries (dinov2_only) "
            f"to {results_dir / 'dinov2_only_error_analysis.json'}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Symbolic Detective on a held-out split.")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR), help="Path to cropped images directory")
    parser.add_argument("--split-file", type=str, default=str(DEFAULT_SPLIT_FILE), help="Path to split manifest JSON")
    parser.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR), help="Directory to export evaluation results")
    args = parser.parse_args()

    evaluate_test_set(
        data_dir=Path(args.data_dir),
        split_file=Path(args.split_file),
        results_dir=Path(args.results_dir),
    )