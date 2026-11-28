"""Calibrate and evaluate unknown-motif rejection without test-set tuning.

Save as src/symbolic_detective/evaluation/evaluate_rejection.py.

The rejection gallery contains known motif classes only. This is intentionally
an open-set protocol, distinct from the closed-set v0.2 benchmark where
negative_control crops were retained as gallery distractors.
"""
import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedGroupKFold

from symbolic_detective.evaluation.configs import REJECTION_CONFIG, THRESHOLDS_FILE
from symbolic_detective.evaluation.evaluation_common import (
    load_split_manifest,
    rank_candidates,
    scale_evaluation_features,
)
from symbolic_detective.pipeline.class_voting import deduplicate_rankings, predict_class
from symbolic_detective.pipeline.embeddings import extract_visual_embedding
from symbolic_detective.pipeline.preprocess import preprocess_for_dinov2, preprocess_for_opencv
from symbolic_detective.pipeline.shape_features import compute_shape_features
from symbolic_detective.utils.image_files import artifact_key_from_path, collect_images

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data/crops"
DEFAULT_SPLIT_FILE = PROJECT_ROOT / "data/splits/v0.2_split.json"
RESULTS_DIR = PROJECT_ROOT / "results" / "v0.2_test_rejection"


def extract_rejection_features(
    data_dir: Path,
    allowed_aids: Set[str],
    use_shape: bool,
    feature_config: Optional[Dict] = None,
    keep_shape_failures: bool = False,
) -> Tuple[List[Dict], Dict[str, int]]:
    """Extracts features for rejection evaluation.

    When use_shape is False (DINOv2-only), only visual embeddings are extracted
    and OpenCV geometric extraction is skipped completely.
    Queries with failed DINOv2 extraction are retained with dino_vec=None so
    they are explicitly tracked and accounted for rather than silently dropped.
    """
    classes = sorted(
        d for d in data_dir.iterdir()
        if d.is_dir() and d.name not in {"unclassified"}
    )

    items = []
    failed_counts = {"dinov2": 0, "shape": 0}

    for cls_dir in classes:
        for img in collect_images(cls_dir):
            aid = artifact_key_from_path(img)
            if aid not in allowed_aids:
                continue

            dino_img = preprocess_for_dinov2(img)
            dino_f = extract_visual_embedding(dino_img) if dino_img is not None else None
            if dino_f is None:
                failed_counts["dinov2"] += 1
                logger.warning(f"DINOv2 extraction failed for {img.name} (aid={aid})")
                items.append({
                    "path": str(img),
                    "class": cls_dir.name,
                    "aid": aid,
                    "dino_vec": None,
                    "shape_vec": None,
                })
                continue

            shape_vec = None
            if use_shape:
                cv_img = preprocess_for_opencv(img)
                shape_f = (
                    compute_shape_features(cv_img, config=feature_config)
                    if cv_img is not None
                    else None
                )
                if shape_f is None:
                    failed_counts["shape"] += 1
                    if not keep_shape_failures:
                        continue
                else:
                    shape_vec = shape_f["feature_vector"]

            items.append({
                "path": str(img),
                "class": cls_dir.name,
                "aid": aid,
                "dino_vec": dino_f,
                "shape_vec": shape_vec,
            })

    if any(failed_counts.values()):
        logger.info(f"Extraction failure summary: {failed_counts}")

    return items, failed_counts


def calculate_rejection_confidence(sorted_scores: List[Dict], predicted_class: str, k: int):
    """Computes rejection confidence scores (max_sim and weight_conf)
    independently of class prediction.
    """
    deduped = deduplicate_rankings(sorted_scores)
    top_k = deduped[:k]

    if not top_k or predicted_class == "unknown":
        return 0.0, 0.0

    max_sim = float(top_k[0]["s_hybrid"])

    class_weights = {}
    total_weight = 0.0
    for neighbor in top_k:
        # Ensure weights are non-negative so weight_conf lies in [0, 1]
        w = max(0.0, float(neighbor["s_hybrid"]))
        cls = neighbor["class"]
        class_weights[cls] = class_weights.get(cls, 0.0) + w
        total_weight += w

    weight_conf = class_weights.get(predicted_class, 0.0) / total_weight if total_weight > 0 else 0.0
    return max_sim, weight_conf


def scale_and_score(
    gallery_raw: List[Dict],
    queries_raw: List[Dict],
    alpha: float,
    fallback: bool = False,
    fallback_alpha: float = 0.0,
    conf_key: str = "shape_vec",
):
    use_shape = alpha > 0.0

    if use_shape:
        valid_gallery = [
            g for g in gallery_raw
            if g.get("dino_vec") is not None and g.get(conf_key) is not None
        ]
        if not valid_gallery:
            raise RuntimeError("No gallery items with valid geometric features.")
        gal_scaled, _, scalers = scale_evaluation_features(
            valid_gallery, [], [conf_key], return_scalers=True
        )
    else:
        gal_scaled = [g for g in gallery_raw if g.get("dino_vec") is not None]
        if not gal_scaled:
            raise RuntimeError("No gallery items with valid DINOv2 embeddings.")
        scalers = {}

    results = []
    for q in queries_raw:
        dino_failed = q.get("dino_vec") is None

        if dino_failed:
            sorted_scores = []
        elif not use_shape:
            sorted_scores = rank_candidates(q, gal_scaled, 0.0, conf_key)
        elif q.get(conf_key) is not None:
            q_scaled = {
                **q,
                conf_key: scalers[conf_key].transform([q[conf_key]])[0],
            }
            sorted_scores = rank_candidates(q_scaled, gal_scaled, alpha, conf_key)
        elif fallback:
            sorted_scores = rank_candidates(q, gal_scaled, fallback_alpha, conf_key)
        else:
            sorted_scores = []

        if sorted_scores:
            pred_cls = predict_class(
                sorted_scores,
                k=REJECTION_CONFIG["k"],
                strategy=REJECTION_CONFIG["strategy"],
                score_key="s_hybrid",
                dedup=True,
            )
            max_sim, w_conf = calculate_rejection_confidence(
                sorted_scores,
                predicted_class=pred_cls,
                k=REJECTION_CONFIG["k"],
            )
        else:
            pred_cls, max_sim, w_conf = "unknown", 0.0, 0.0

        results.append({
            "query_path": q["path"],
            "artifact_id": q["aid"],
            "true_class": q["class"],
            "pred_class": pred_cls,
            "is_known": q["class"] != "negative_control",
            "dino_failed": dino_failed,
            "max_sim": max_sim,
            "weight_conf": w_conf,
        })
    return results


def find_optimal_threshold(results, score_key):
    """Pick a threshold using ONLY dev data, maximizing balanced accuracy.

    Balanced accuracy = 0.5 * (known acceptance rate + OOD rejection rate).
    Ties prefer a smaller false-rejection rate for known motifs.
    """
    if not any(r["is_known"] for r in results):
        raise ValueError("Calibration has no known queries.")
    if not any(not r["is_known"] for r in results):
        raise ValueError("Calibration has no unknown queries.")

    values = np.asarray([r[score_key] for r in results], dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Non-finite confidence scores for {score_key}.")

    # Exact observed-score boundaries, rather than assuming all scores in [0, 1].
    thresholds = np.concatenate((
        [np.nextafter(values.min(), -np.inf)],
        np.unique(values),
        [np.nextafter(values.max(), np.inf)],
    ))
    known = np.asarray([r["is_known"] for r in results], dtype=bool)
    best = None

    for threshold in thresholds:
        accepted = values >= threshold
        known_acceptance = float(accepted[known].mean())
        ood_rejection = float((~accepted[~known]).mean())
        balanced_accuracy = (known_acceptance + ood_rejection) / 2
        # Lexicographic tie-break: higher balanced accuracy, then lower FRR.
        ranking = (balanced_accuracy, known_acceptance)
        if best is None or ranking > best[0]:
            best = (ranking, float(threshold))

    return best[1], {
        "calibration_balanced_accuracy": best[0][0],
        "calibration_known_acceptance": best[0][1],
        "calibration_ood_rejection": 2 * best[0][0] - best[0][1],
    }


def build_calibration_results(
    dev_known: List[Dict],
    dev_ood: List[Dict],
    alpha: float,
    fallback: bool,
    fallback_alpha: float,
    conf_key: str,
):
    """Cross-validated calibration: each unique dev artifact ID is assigned to a
    single fold, and all of its crops (both known and OOD) are used as queries
    in that fold.
    """
    aid_to_label: Dict[str, str] = {}
    for item in dev_known:
        aid_to_label.setdefault(item["aid"], item["class"])
    for item in dev_ood:
        aid_to_label.setdefault(item["aid"], "negative_control")

    unique_aids = sorted(aid_to_label.keys())
    aid_labels = [aid_to_label[aid] for aid in unique_aids]

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    seen_query_aids: Set[str] = set()

    for fold, (gallery_idx, query_idx) in enumerate(
        splitter.split(unique_aids, aid_labels, groups=unique_aids)
    ):
        gallery_aids = {unique_aids[i] for i in gallery_idx}
        query_aids = {unique_aids[i] for i in query_idx}

        if gallery_aids & query_aids:
            raise RuntimeError(f"Calibration fold {fold + 1}: artifact overlap between gallery and queries.")
        if seen_query_aids & query_aids:
            raise RuntimeError(f"Calibration fold {fold + 1}: artifact evaluated across multiple folds.")
        seen_query_aids.update(query_aids)

        gallery_raw = [item for item in dev_known if item["aid"] in gallery_aids]
        queries_raw = [
            item for item in dev_known if item["aid"] in query_aids
        ] + [
            item for item in dev_ood if item["aid"] in query_aids
        ]
        results.extend(
            scale_and_score(
                gallery_raw,
                queries_raw,
                alpha,
                fallback=fallback,
                fallback_alpha=fallback_alpha,
                conf_key=conf_key,
            )
        )

    return results


def evaluate_rejection(data_dir: Path = DEFAULT_DATA_DIR, split_file: Path = DEFAULT_SPLIT_FILE,
                       mode: str = "calibrate", method: str = "both"):
    print("=== Running Out-Of-Distribution Rejection Evaluation ===")
    print(f"Active Rejection Config: {REJECTION_CONFIG['title']}")
    print(
        f"Parameters: alpha={REJECTION_CONFIG['alpha']}, strategy={REJECTION_CONFIG['strategy']}, "
        f"k={REJECTION_CONFIG['k']}, fallback={REJECTION_CONFIG.get('fallback', False)}"
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_aids, test_aids = load_split_manifest(split_file)
    overlap = set(dev_aids) & set(test_aids)
    if overlap:
        raise RuntimeError(f"Artifact leakage detected in split manifest: {sorted(overlap)}")

    conf_key = "shape_vec"
    alpha = REJECTION_CONFIG["alpha"]
    fallback = REJECTION_CONFIG.get("fallback", False)
    fallback_alpha = REJECTION_CONFIG.get("fallback_alpha", 0.0)
    feature_config = REJECTION_CONFIG.get("feature_config")
    use_shape = alpha > 0.0

    if use_shape and feature_config is None:
        raise ValueError("REJECTION_CONFIG must define 'feature_config' when alpha > 0.")

    # 1. Calibration Phase
    if mode == "calibrate":
        print("\n--- Calibration Phase (Dev Data) ---")
        all_dev, dev_failures = extract_rejection_features(
            data_dir,
            dev_aids,
            use_shape=use_shape,
            feature_config=feature_config,
            keep_shape_failures=fallback,
        )
        valid_dev = [i for i in all_dev if i["dino_vec"] is not None]
        dev_known = [i for i in valid_dev if i["class"] != "negative_control"]
        dev_ood = [i for i in valid_dev if i["class"] == "negative_control"]

        calib_results = build_calibration_results(
            dev_known, dev_ood, alpha, fallback, fallback_alpha, conf_key
        )

        t_max_sim, max_diag = find_optimal_threshold(calib_results, "max_sim")
        t_weight, vote_diag = find_optimal_threshold(calib_results, "weight_conf")

        print(f"Optimal Maximum Similarity Threshold: {t_max_sim:.4f}")
        print(f"Optimal Weighted Vote Threshold:    {t_weight:.4f}")

        print("\n--- Calibration Metrics (Dev) ---")
        for name, diag in [("max_sim", max_diag), ("weight_conf", vote_diag)]:
            print(f"\n{name.upper()}")
            print(f"TRR: {diag['calibration_ood_rejection']:.4f}")
            print(f"FRR: {1 - diag['calibration_known_acceptance']:.4f}")
            print(f"Balanced Accuracy: {diag['calibration_balanced_accuracy']:.4f}")

        with open(THRESHOLDS_FILE, "w", encoding="utf-8") as f:
            json.dump({
                "rejection_config": REJECTION_CONFIG,
                "dev_extraction_failures": dev_failures,
                "max_sim": {
                    "threshold": t_max_sim,
                    "calibration_trr": max_diag["calibration_ood_rejection"],
                    "calibration_frr": 1.0 - max_diag["calibration_known_acceptance"],
                    "calibration_balanced_accuracy": max_diag["calibration_balanced_accuracy"],
                },
                "weight_conf": {
                    "threshold": t_weight,
                    "calibration_trr": vote_diag["calibration_ood_rejection"],
                    "calibration_frr": 1.0 - vote_diag["calibration_known_acceptance"],
                    "calibration_balanced_accuracy": vote_diag["calibration_balanced_accuracy"],
                },
            }, f, indent=2)
        print(f"Saved calibrated thresholds and metrics to {THRESHOLDS_FILE}")
    else:
        if not THRESHOLDS_FILE.exists():
            raise FileNotFoundError(
                f"Calibrated thresholds file not found at {THRESHOLDS_FILE}. "
                "Run with --mode calibrate."
            )
        with open(THRESHOLDS_FILE, "r", encoding="utf-8") as f:
            saved_thresholds = json.load(f)

        if "rejection_config" not in saved_thresholds:
            raise ValueError(
                f"Calibrated thresholds file at {THRESHOLDS_FILE} is missing 'rejection_config'. "
                "Re-run with --mode calibrate to generate compatible thresholds."
            )

        cal_cfg = saved_thresholds["rejection_config"]
        for key in ("alpha", "k", "strategy"):
            if cal_cfg.get(key) != REJECTION_CONFIG.get(key):
                raise ValueError(
                    f"Threshold config mismatch on '{key}': calibrated with {cal_cfg.get(key)}, "
                    f"but active REJECTION_CONFIG has {REJECTION_CONFIG.get(key)}. "
                    "Re-run with --mode calibrate."
                )
        if cal_cfg.get("fallback", False) != REJECTION_CONFIG.get("fallback", False):
            raise ValueError(
                f"Threshold config mismatch on 'fallback': calibrated with {cal_cfg.get('fallback', False)}, "
                f"but active REJECTION_CONFIG has {REJECTION_CONFIG.get('fallback', False)}. "
                "Re-run with --mode calibrate."
            )

        t_max_sim = saved_thresholds["max_sim"]["threshold"]
        t_weight = saved_thresholds["weight_conf"]["threshold"]
        print(f"Loaded calibrated thresholds: max_sim={t_max_sim:.4f}, weight_conf={t_weight:.4f}")

    # 2. Test Phase
    if mode == "test":
        print("\n--- Testing Phase (Held-out Data) ---")
        all_dev, _ = extract_rejection_features(
            data_dir,
            dev_aids,
            use_shape=use_shape,
            feature_config=feature_config,
            keep_shape_failures=False,
        )
        dev_known = [i for i in all_dev if i["dino_vec"] is not None and i["class"] != "negative_control"]

        all_test, test_failures = extract_rejection_features(
            data_dir,
            test_aids,
            use_shape=use_shape,
            feature_config=feature_config,
            keep_shape_failures=fallback,
        )
        if test_failures["dinov2"] > 0:
            logger.warning(
                f"{test_failures['dinov2']} held-out test queries failed DINOv2 extraction "
                "and will be tracked separately as processing failures."
            )

        test_known = [i for i in all_test if i["class"] != "negative_control"]
        test_ood = [i for i in all_test if i["class"] == "negative_control"]

        test_results = scale_and_score(
            dev_known,
            test_known + test_ood,
            alpha,
            fallback=fallback,
            fallback_alpha=fallback_alpha,
            conf_key=conf_key,
        )

        metrics_export = {
            "frozen_config": REJECTION_CONFIG,
            "thresholds": {"max_sim": t_max_sim, "weight_conf": t_weight},
            "test_extraction_failures": test_failures,
            "results": {},
        }

        configured_methods = REJECTION_CONFIG.get("rejection_methods", ["max_sim", "weight_conf"])
        threshold_map = {"max_sim": t_max_sim, "weight_conf": t_weight}

        if method == "both":
            selected_methods = configured_methods
        else:
            if method not in configured_methods:
                raise ValueError(
                    f"Method '{method}' is not enabled in REJECTION_CONFIG['rejection_methods']: {configured_methods}"
                )
            selected_methods = [method]

        methods_to_test = [(m, threshold_map[m]) for m in selected_methods]

        predictions_export = []
        for score_type, t_val in methods_to_test:
            y_true, y_pred = [], []
            total_ood, total_known = 0, 0
            ood_threshold_rejections, ood_processing_failures = 0, 0
            known_threshold_rejections, known_processing_failures = 0, 0

            for r in test_results:
                processing_failed = r["dino_failed"]
                threshold_rejected = (not processing_failed) and (r[score_type] < t_val)
                is_rejected = processing_failed or threshold_rejected
                final_pred = "unknown" if is_rejected else r["pred_class"]

                if processing_failed:
                    rejection_reason = "processing_failure"
                elif threshold_rejected:
                    rejection_reason = "threshold"
                else:
                    rejection_reason = None

                y_true.append(r["true_class"] if r["is_known"] else "unknown")
                y_pred.append(final_pred)

                predictions_export.append({
                    "query_path": r["query_path"],
                    "artifact_id": r["artifact_id"],
                    "true_class": r["true_class"],
                    "pred_class": r["pred_class"],
                    "dino_failed": processing_failed,
                    "max_sim": r["max_sim"],
                    "weight_conf": r["weight_conf"],
                    "method": score_type,
                    "threshold": t_val,
                    "threshold_rejected": threshold_rejected,
                    "processing_failed": processing_failed,
                    "rejection_reason": rejection_reason,
                    "rejected": is_rejected,
                    "final_prediction": final_pred,
                })

                if not r["is_known"]:
                    total_ood += 1
                    if processing_failed:
                        ood_processing_failures += 1
                    elif threshold_rejected:
                        ood_threshold_rejections += 1
                else:
                    total_known += 1
                    if processing_failed:
                        known_processing_failures += 1
                    elif threshold_rejected:
                        known_threshold_rejections += 1

            true_rejects = ood_threshold_rejections + ood_processing_failures
            false_rejects = known_threshold_rejections + known_processing_failures
            threshold_rejection_count = ood_threshold_rejections + known_threshold_rejections
            processing_failure_count = ood_processing_failures + known_processing_failures

            trr = true_rejects / total_ood if total_ood > 0 else 0.0
            frr = false_rejects / total_known if total_known > 0 else 0.0

            valid_ood = total_ood - ood_processing_failures
            valid_known = total_known - known_processing_failures
            threshold_only_trr = ood_threshold_rejections / valid_ood if valid_ood > 0 else 0.0
            threshold_only_frr = known_threshold_rejections / valid_known if valid_known > 0 else 0.0

            target_classes = sorted(list({r["true_class"] for r in test_results if r["is_known"]}))
            report = classification_report(
                y_true, y_pred, labels=target_classes + ["unknown"], output_dict=True, zero_division=0
            )
            unknown_f1 = report["unknown"]["f1-score"]

            print(f"\nMethod: {score_type.upper()} (Threshold = {t_val:.4f})")
            print(
                f"True Rejection Rate (TRR) : {trr:.4f} ({true_rejects}/{total_ood} OOD assigned 'unknown' | "
                f"threshold={ood_threshold_rejections}, processing_failure={ood_processing_failures})"
            )
            print(
                f"False Rejection Rate (FRR): {frr:.4f} ({false_rejects}/{total_known} Knowns assigned 'unknown' | "
                f"threshold={known_threshold_rejections}, processing_failure={known_processing_failures})"
            )
            print(
                f"Rejection Breakdown (All) : threshold_rejection_count={threshold_rejection_count}, "
                f"processing_failure_count={processing_failure_count}"
            )
            print(f"Macro F1 (Classification) : {report['macro avg']['f1-score']:.4f}")
            print(f"Unknown F1: {unknown_f1:.4f}")

            metrics_export["results"][score_type] = {
                "trr": float(trr),
                "trr_definition": (
                    "Fraction of all OOD queries assigned 'unknown' "
                    "(includes both threshold rejections and processing failures)."
                ),
                "threshold_only_trr": float(threshold_only_trr),
                "frr": float(frr),
                "frr_definition": (
                    "Fraction of all Known queries assigned 'unknown' "
                    "(includes both threshold rejections and processing failures)."
                ),
                "threshold_only_frr": float(threshold_only_frr),
                "threshold_rejection_count": threshold_rejection_count,
                "processing_failure_count": processing_failure_count,
                "ood_breakdown": {
                    "total": total_ood,
                    "threshold_rejection_count": ood_threshold_rejections,
                    "processing_failure_count": ood_processing_failures,
                },
                "known_breakdown": {
                    "total": total_known,
                    "threshold_rejection_count": known_threshold_rejections,
                    "processing_failure_count": known_processing_failures,
                },
                "open_set_macro_f1": float(report["macro avg"]["f1-score"]),
                "unknown_f1": float(unknown_f1),
                "classification_report": report,
            }

        with open(RESULTS_DIR / "rejection_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics_export, f, indent=2)

        with open(RESULTS_DIR / "rejection_predictions.json", "w", encoding="utf-8") as f:
            json.dump(predictions_export, f, indent=2)

        print(f"\nResults exported to {RESULTS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate OOD Negative Query Rejection.")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR, help="Path to cropped images directory")
    parser.add_argument("--split-file", type=str, default=DEFAULT_SPLIT_FILE, help="Path to split manifest JSON")
    parser.add_argument("--mode", choices=["calibrate", "test"], default="calibrate",
                        help="Execution mode: 'calibrate' threshold on dev, 'test' on held-out.")
    parser.add_argument("--method", choices=["max_sim", "weight_conf", "both"],
                        default="both", help="Which rejection method to evaluate in test mode")
    args = parser.parse_args()

    evaluate_rejection(Path(args.data_dir), Path(args.split_file), mode=args.mode, method=args.method)