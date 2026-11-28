from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
THRESHOLDS_FILE = PROJECT_ROOT / "results" / "v0.2_test_rejection" / "calibrated_thresholds.json"

FEATURE_CONFIGS = {
    "raw_shape_base": {
        "harmonics": False, "peaks": False, "pointedness": False,
        "radius": False, "central_structure": False
    }
}

CLASSIFICATION_FROZEN_CONFIG = {
    "feature_config": FEATURE_CONFIGS["raw_shape_base"],
    "alpha": 0.25,
    "strategy": "majority",
    "k": 7,
}

RETRIEVAL_FROZEN_CONFIG = {
    "feature_config": FEATURE_CONFIGS["raw_shape_base"],
    "alpha": 0.25,
    "strategy": "top1",
}

INFERENCE_FALLBACK_CONFIG = {
    "on_shape_extraction_failure": "dinov2_only",
    "fallback_alpha": 0.0,
}

PRIMARY_EVALUATION_CONFIG = "hybrid_with_fallback"

EVALUATION_CLASSIFICATION_CONFIGS = {
    "dinov2_only": {
        "title": "Baseline (DINOv2 Only, Maj K=3)",
        "alpha": 0.0,
        "strategy": "majority",
        "k": 3,
        "fallback": False,
    },
    "hybrid_without_fallback": {
        "title": "Secondary: Hybrid (No Fallback, Maj K=7)",
        "alpha": CLASSIFICATION_FROZEN_CONFIG["alpha"],
        "strategy": CLASSIFICATION_FROZEN_CONFIG["strategy"],
        "k": CLASSIFICATION_FROZEN_CONFIG["k"],
        "fallback": False,
    },
    "hybrid_with_fallback": {
        "title": "Primary: Hybrid (+ DINOv2 Fallback, Maj K=7)",
        "alpha": CLASSIFICATION_FROZEN_CONFIG["alpha"],
        "strategy": CLASSIFICATION_FROZEN_CONFIG["strategy"],
        "k": CLASSIFICATION_FROZEN_CONFIG["k"],
        "fallback": True,
    },
}

EVALUATION_RETRIEVAL_CONFIGS = {
    "dinov2_only": {
        "title": "Retrieval Baseline (DINOv2 Only)",
        "alpha": 0.0,
        "fallback": False,
    },
    "hybrid_without_fallback": {
        "title": "Secondary: Hybrid Retrieval (No Fallback)",
        "alpha": RETRIEVAL_FROZEN_CONFIG["alpha"],
        "fallback": False,
    },
    "hybrid_with_fallback": {
        "title": "Primary: Hybrid Retrieval (+ DINOv2 Fallback)",
        "alpha": RETRIEVAL_FROZEN_CONFIG["alpha"],
        "fallback": True,
    },
}

# Post-evaluation engineering selection.
# The original frozen Hybrid configuration remains unchanged for reproducibility of the v0.2 held-out experiment.
SELECTED_INFERENCE_CONFIG = "dinov2_only"

REJECTION_CONFIG = {
    **EVALUATION_CLASSIFICATION_CONFIGS[SELECTED_INFERENCE_CONFIG],
    "rejection_methods": ["max_sim", "weight_conf"],
    "primary_rejection_method": "max_sim",
}
