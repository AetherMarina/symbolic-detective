from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Dict

from symbolic_detective.evaluation.configs import REJECTION_CONFIG, THRESHOLDS_FILE
from symbolic_detective.pipeline.class_voting import deduplicate_rankings, predict_class


@lru_cache(maxsize=1)
def load_calibrated_threshold() -> float:
    """Loads and validates the calibrated OOD rejection threshold matching REJECTION_CONFIG."""
    if not THRESHOLDS_FILE.exists():
        raise FileNotFoundError(
            f"Calibrated thresholds file not found at {THRESHOLDS_FILE}. "
            "Run evaluate_rejection.py --mode calibrate first."
        )

    with open(THRESHOLDS_FILE, "r", encoding="utf-8") as f:
        saved = json.load(f)

    if "rejection_config" not in saved:
        raise ValueError(
            f"Thresholds file {THRESHOLDS_FILE} is missing 'rejection_config' metadata. "
            "Re-run calibration to generate compatible thresholds."
        )

    cal_cfg = saved["rejection_config"]
    for key in ("alpha", "k", "strategy"):
        if cal_cfg.get(key) != REJECTION_CONFIG.get(key):
            raise ValueError(
                f"Threshold mismatch on '{key}': calibrated with {cal_cfg.get(key)}, "
                f"but active REJECTION_CONFIG has {REJECTION_CONFIG.get(key)}."
            )

    method = REJECTION_CONFIG.get("primary_rejection_method", "max_sim")
    if method not in saved or "threshold" not in saved[method]:
        raise KeyError(f"Threshold for method '{method}' not found in {THRESHOLDS_FILE}.")

    return float(saved[method]["threshold"])


def classify_motif(query_path: Path, classification_index) -> Dict[str, Any]:
    """
    Classifies a query motif using the active inference configuration (REJECTION_CONFIG)
    and applies the calibrated similarity threshold for OOD rejection.
    """
    config = REJECTION_CONFIG
    method = config.get("primary_rejection_method", "max_sim")
    threshold = load_calibrated_threshold()

    # Ensure the classification gallery contains only known classes
    assert all(item["class"] != "negative_control" for item in classification_index.corpus)

    # Retrieve all candidates for artifact-deduplicated voting
    ranked = classification_index.search(query_path, alpha=config["alpha"], top_k=None)

    if not ranked:
        raise ValueError("Classification index returned no candidates.")

    # Classify using active voting configuration (DINOv2-only Majority K=3)
    predicted = predict_class(
        ranked,
        k=config["k"],
        strategy=config["strategy"],
        score_key="s_hybrid",
        dedup=True,
    )

    # Calculate confidence scores independently of predicted class
    deduped = deduplicate_rankings(ranked)
    top_k = deduped[:config["k"]]

    max_sim = 0.0
    weight_conf = 0.0

    if top_k:
        max_sim = float(deduped[0]["s_hybrid"])

        class_weights: Dict[str, float] = {}
        total_weight = 0.0
        for neighbor in top_k:
            w = max(0.0, float(neighbor["s_hybrid"]))
            cls = neighbor["class"]
            class_weights[cls] = class_weights.get(cls, 0.0) + w
            total_weight += w

        if total_weight > 0:
            weight_conf = class_weights.get(predicted, 0.0) / total_weight

    confidence_scores = {
        "max_sim": max_sim,
        "weight_conf": weight_conf,
    }
    rejected = confidence_scores[method] < threshold

    return {
        "predicted_class": "unknown" if rejected else predicted,
        "raw_prediction": predicted,
        "max_sim": max_sim,
        "weight_conf": weight_conf,
        "rejected": rejected,
        "rejection_method": method,
        "threshold_used": threshold,
    }
