"""
Paired artifact-level bootstrap analysis comparing Hybrid vs. DINOv2-only
classification performance on held-out evaluation outputs.
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _extract_query_id(record: Dict) -> str:
    qid = record.get("query_id") or record.get("query")
    if not qid:
        raise ValueError(f"Record is missing 'query_id'/'query' field: {record}")
    return str(qid)


def _load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_full_predictions(path: Path) -> Dict[str, Dict]:
    raw = _load_json(path)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Expected a non-empty list of predictions in {path}")

    by_qid: Dict[str, Dict] = {}
    for row in raw:
        qid = _extract_query_id(row)
        if qid in by_qid:
            raise ValueError(f"Duplicate query_id '{qid}' found in {path}")
        by_qid[qid] = {
            "query_id": qid,
            "artifact_id": str(row["artifact_id"]),
            "true_class": str(row["true_class"]),
            "predicted_class": str(row["predicted_class"]),
        }
    return by_qid


def _align_predictions(hybrid_by_qid: Dict[str, Dict], dinov2_by_qid: Dict[str, Dict]) -> List[Dict]:
    if set(hybrid_by_qid.keys()) != set(dinov2_by_qid.keys()):
        only_h = sorted(set(hybrid_by_qid.keys()) - set(dinov2_by_qid.keys()))
        only_d = sorted(set(dinov2_by_qid.keys()) - set(hybrid_by_qid.keys()))
        raise ValueError(
            f"Query mismatch between Hybrid and DINOv2 predictions. "
            f"Only in Hybrid ({len(only_h)}): {only_h[:5]} | "
            f"Only in DINOv2 ({len(only_d)}): {only_d[:5]}"
        )

    paired: List[Dict] = []
    for qid in sorted(hybrid_by_qid.keys()):
        h = hybrid_by_qid[qid]
        d = dinov2_by_qid[qid]
        if h["artifact_id"] != d["artifact_id"]:
            raise ValueError(f"artifact_id mismatch for '{qid}': {h['artifact_id']} vs {d['artifact_id']}")
        if h["true_class"] != d["true_class"]:
            raise ValueError(f"true_class mismatch for '{qid}': {h['true_class']} vs {d['true_class']}")
        paired.append({
            "query_id": qid,
            "artifact_id": h["artifact_id"],
            "true_class": h["true_class"],
            "hybrid_prediction": h["predicted_class"],
            "dinov2_prediction": d["predicted_class"],
        })
    return paired


def load_paired_records(
    results_dir: Optional[Path] = None,
    hybrid_predictions_path: Optional[Path] = None,
    dinov2_predictions_path: Optional[Path] = None,
) -> Tuple[List[Dict], Dict[str, str]]:
    """Loads and aligns paired per-crop predictions for Hybrid and DINOv2-only."""
    if results_dir is not None:
        if hybrid_predictions_path is None:
            hybrid_predictions_path = results_dir / "test_predictions.json"
        if dinov2_predictions_path is None:
            dinov2_predictions_path = results_dir / "dinov2_only_predictions.json"

    if hybrid_predictions_path is None or not hybrid_predictions_path.exists():
        raise FileNotFoundError(f"Missing Hybrid predictions file: {hybrid_predictions_path}")
    if dinov2_predictions_path is None or not dinov2_predictions_path.exists():
        raise FileNotFoundError(f"Missing DINOv2 predictions file: {dinov2_predictions_path}")

    hybrid_by_qid = _load_full_predictions(hybrid_predictions_path)
    dinov2_by_qid = _load_full_predictions(dinov2_predictions_path)

    sources = {
        "hybrid": str(hybrid_predictions_path),
        "dinov2": str(dinov2_predictions_path),
    }
    return _align_predictions(hybrid_by_qid, dinov2_by_qid), sources


def _resolve_target_classes(paired_records: List[Dict], metrics_json: Optional[Dict]) -> List[str]:
    if metrics_json is not None:
        cls_metrics = metrics_json.get("classification_metrics", {})
        for key in ("dinov2_only", metrics_json.get("primary_configuration", "")):
            if key in cls_metrics and "per_class" in cls_metrics[key]:
                return sorted(cls_metrics[key]["per_class"].keys())
    return sorted({r["true_class"] for r in paired_records})


def _interpret_ci(ci_low: float, ci_high: float) -> str:
    if ci_low > 0.0:
        return "hybrid_advantage"
    if ci_high < 0.0:
        return "dinov2_advantage"
    return "inconclusive_includes_zero"


def _summarize_delta(observed_hyb: float, observed_dino: float, boot_hyb: np.ndarray, boot_dino: np.ndarray) -> Dict:
    observed_delta = float(observed_hyb - observed_dino)
    boot_delta = boot_hyb - boot_dino

    ci_low, ci_high = np.percentile(boot_delta, [2.5, 97.5])
    hyb_low, hyb_high = np.percentile(boot_hyb, [2.5, 97.5])
    dino_low, dino_high = np.percentile(boot_dino, [2.5, 97.5])

    return {
        "hybrid_observed": float(observed_hyb),
        "hybrid_ci_95": [float(hyb_low), float(hyb_high)],
        "dinov2_observed": float(observed_dino),
        "dinov2_ci_95": [float(dino_low), float(dino_high)],
        "delta_observed": observed_delta,
        "delta_bootstrap_mean": float(np.mean(boot_delta)),
        "delta_bootstrap_std": float(np.std(boot_delta, ddof=1)),
        "delta_ci_95": [float(ci_low), float(ci_high)],
        "bootstrap_fraction_hybrid_better": float(np.mean(boot_delta > 0.0)),
        "bootstrap_fraction_tie": float(np.mean(boot_delta == 0.0)),
        "bootstrap_fraction_dinov2_better": float(np.mean(boot_delta < 0.0)),
        "interpretation": _interpret_ci(float(ci_low), float(ci_high)),
    }


def run_paired_artifact_bootstrap(
    paired_records: List[Dict],
    target_classes: List[str],
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> Dict:
    """Performs a paired artifact-level bootstrap over unique artifact IDs.

    In each bootstrap iteration, N_artifacts artifact IDs are sampled with replacement,
    all known-class crops belonging to the sampled artifacts are aggregated for both
    Hybrid and DINOv2 predictions, and paired deltas (Hybrid - DINOv2) are recorded.
    """
    class_to_idx = {c: i for i, c in enumerate(target_classes)}
    num_classes = len(target_classes)

    by_aid: Dict[str, List[Dict]] = {}
    for rec in paired_records:
        if rec["true_class"] not in class_to_idx:
            raise ValueError(
                f"Unexpected true_class '{rec['true_class']}' not in target_classes={target_classes}"
            )
        by_aid.setdefault(rec["artifact_id"], []).append(rec)

    artifact_ids = sorted(by_aid.keys())
    n_artifacts = len(artifact_ids)
    n_crops_total = len(paired_records)

    n_crops = np.zeros(n_artifacts, dtype=np.int64)
    support_by_aid = np.zeros((n_artifacts, num_classes), dtype=np.int64)

    corr_h = np.zeros(n_artifacts, dtype=np.int64)
    tp_h = np.zeros((n_artifacts, num_classes), dtype=np.int64)
    fp_h = np.zeros((n_artifacts, num_classes), dtype=np.int64)
    fn_h = np.zeros((n_artifacts, num_classes), dtype=np.int64)

    corr_d = np.zeros(n_artifacts, dtype=np.int64)
    tp_d = np.zeros((n_artifacts, num_classes), dtype=np.int64)
    fp_d = np.zeros((n_artifacts, num_classes), dtype=np.int64)
    fn_d = np.zeros((n_artifacts, num_classes), dtype=np.int64)

    for i, aid in enumerate(artifact_ids):
        recs = by_aid[aid]
        n_crops[i] = len(recs)
        for r in recs:
            ti = class_to_idx[r["true_class"]]
            support_by_aid[i, ti] += 1

            hi = class_to_idx.get(r["hybrid_prediction"], -1)
            if hi == ti:
                corr_h[i] += 1
                tp_h[i, ti] += 1
            else:
                fn_h[i, ti] += 1
                if hi != -1:
                    fp_h[i, hi] += 1

            di = class_to_idx.get(r["dinov2_prediction"], -1)
            if di == ti:
                corr_d[i] += 1
                tp_d[i, ti] += 1
            else:
                fn_d[i, ti] += 1
                if di != -1:
                    fp_d[i, di] += 1

    # Observed point estimates (verified directly against sklearn)
    y_true = [r["true_class"] for r in paired_records]
    y_hyb = [r["hybrid_prediction"] for r in paired_records]
    y_dino = [r["dinov2_prediction"] for r in paired_records]

    obs_acc_h = float(accuracy_score(y_true, y_hyb))
    obs_acc_d = float(accuracy_score(y_true, y_dino))
    obs_f1_h = float(f1_score(y_true, y_hyb, labels=target_classes, average="macro", zero_division=0))
    obs_f1_d = float(f1_score(y_true, y_dino, labels=target_classes, average="macro", zero_division=0))
    obs_per_class_h = f1_score(y_true, y_hyb, labels=target_classes, average=None, zero_division=0)
    obs_per_class_d = f1_score(y_true, y_dino, labels=target_classes, average=None, zero_division=0)

    # Sanity check: vectorized formulation matches sklearn identically on observed data
    ones = np.ones((1, n_artifacts), dtype=np.int64)
    denom_h_obs = 2 * (ones @ tp_h) + (ones @ fp_h) + (ones @ fn_h)
    vec_f1_h_obs = float(np.mean(np.where(denom_h_obs > 0, (2 * (ones @ tp_h)) / np.where(denom_h_obs > 0, denom_h_obs, 1), 0.0)))
    assert np.isclose(obs_f1_h, vec_f1_h_obs, atol=1e-12), "Vectorized Macro F1 mismatch with sklearn."

    # Paired bootstrap sampling at artifact level:
    # Sampling N_artifacts uniformly with replacement yields Multinomial(N_artifacts, 1/N_artifacts) weights.
    rng = np.random.default_rng(seed)
    probs = np.full(n_artifacts, 1.0 / n_artifacts, dtype=np.float64)
    weights = rng.multinomial(n_artifacts, probs, size=n_bootstrap)

    total_crops_b = weights @ n_crops  # (B,)
    acc_h_b = (weights @ corr_h) / total_crops_b
    acc_d_b = (weights @ corr_d) / total_crops_b

    tp_h_b = weights @ tp_h
    fp_h_b = weights @ fp_h
    fn_h_b = weights @ fn_h
    denom_h_b = 2 * tp_h_b + fp_h_b + fn_h_b
    per_class_f1_h_b = np.where(denom_h_b > 0, (2.0 * tp_h_b) / np.where(denom_h_b > 0, denom_h_b, 1), 0.0)
    macro_f1_h_b = np.mean(per_class_f1_h_b, axis=1)

    tp_d_b = weights @ tp_d
    fp_d_b = weights @ fp_d
    fn_d_b = weights @ fn_d
    denom_d_b = 2 * tp_d_b + fp_d_b + fn_d_b
    per_class_f1_d_b = np.where(denom_d_b > 0, (2.0 * tp_d_b) / np.where(denom_d_b > 0, denom_d_b, 1), 0.0)
    macro_f1_d_b = np.mean(per_class_f1_d_b, axis=1)

    support_b = weights @ support_by_aid  # (B, C)
    resamples_with_missing_class = int(np.sum(np.any(support_b == 0, axis=1)))

    per_class_summary = {}
    for c_idx, cls_name in enumerate(target_classes):
        per_class_summary[cls_name] = _summarize_delta(
            float(obs_per_class_h[c_idx]),
            float(obs_per_class_d[c_idx]),
            per_class_f1_h_b[:, c_idx],
            per_class_f1_d_b[:, c_idx],
        )

    return {
        "n_artifacts": n_artifacts,
        "n_crops": n_crops_total,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "target_classes": target_classes,
        "resamples_with_missing_class": resamples_with_missing_class,
        "macro_f1": _summarize_delta(obs_f1_h, obs_f1_d, macro_f1_h_b, macro_f1_d_b),
        "accuracy": _summarize_delta(obs_acc_h, obs_acc_d, acc_h_b, acc_d_b),
        "per_class_f1": per_class_summary,
    }


def _verify_against_test_metrics(summary: Dict, metrics_json: Dict, tol: float = 1e-6) -> None:
    # Verify evaluation dataset completeness
    if summary["n_crops"] != metrics_json["total_test_queries"]:
        raise ValueError("Query count mismatch.")

    if summary["n_artifacts"] != metrics_json["unique_test_query_artifacts"]:
        raise ValueError("Artifact count mismatch.")

    cls_metrics = metrics_json.get("classification_metrics", {})
    primary_key = metrics_json.get("primary_configuration", "hybrid_with_fallback")

    checks = [
        ("Hybrid Macro F1", summary["macro_f1"]["hybrid_observed"], cls_metrics.get(primary_key, {}).get("macro_f1")),
        ("Hybrid Accuracy", summary["accuracy"]["hybrid_observed"], cls_metrics.get(primary_key, {}).get("accuracy")),
        ("DINOv2 Macro F1", summary["macro_f1"]["dinov2_observed"], cls_metrics.get("dinov2_only", {}).get("macro_f1")),
        ("DINOv2 Accuracy", summary["accuracy"]["dinov2_observed"], cls_metrics.get("dinov2_only", {}).get("accuracy")),
    ]
    for label, computed, expected in checks:
        if expected is None:
            continue
        if not np.isclose(computed, float(expected), atol=tol):
            raise ValueError(
                f"Metric mismatch against test_metrics.json for {label}: "
                f"computed={computed:.6f} vs saved={float(expected):.6f}."
            )


def evaluate_statistical_uncertainty(
    results_dir: Optional[Path] = None,
    hybrid_predictions_path: Optional[Path] = None,
    dinov2_predictions_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    n_bootstrap: int = 10000,
    seed: int = 42,
    skip_metrics_check: bool = False,
) -> Dict:
    paired_records, sources = load_paired_records(
        results_dir=results_dir,
        hybrid_predictions_path=hybrid_predictions_path,
        dinov2_predictions_path=dinov2_predictions_path
    )

    metrics_json = None
    if results_dir is not None and (results_dir / "test_metrics.json").exists():
        metrics_json = _load_json(results_dir / "test_metrics.json")

    target_classes = _resolve_target_classes(paired_records, metrics_json)

    summary = run_paired_artifact_bootstrap(
        paired_records=paired_records,
        target_classes=target_classes,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    summary["sources"] = sources
    if metrics_json is not None and "split_file" in metrics_json:
        summary["split_file"] = metrics_json["split_file"]

    if metrics_json is not None and not skip_metrics_check:
        _verify_against_test_metrics(summary, metrics_json)
        print("Verified observed Hybrid and DINOv2 metrics against test_metrics.json.")

    # Console Report
    print("\n=== Paired Artifact-Level Bootstrap (Hybrid - DINOv2) ===")
    print(f"Unique artifacts: {summary['n_artifacts']} | Crops: {summary['n_crops']}")
    print(f"Bootstrap iterations: {summary['n_bootstrap']} (seed={summary['seed']})")
    if summary["resamples_with_missing_class"] > 0:
        print(f"Note: {summary['resamples_with_missing_class']}/{n_bootstrap} resamples omitted >=1 class.")

    print(
        f"\n{'Metric':<12} | {'Hybrid':<8} | {'DINOv2':<8} | {'Delta':<9} | "
        f"{'95% CI (Delta)':<21} | {'P(Δ>0)':<8} | {'Interpretation'}"
    )
    print("-" * 102)
    for key, label in [("macro_f1", "Macro F1"), ("accuracy", "Accuracy")]:
        m = summary[key]
        ci_str = f"[{m['delta_ci_95'][0]:+.4f}, {m['delta_ci_95'][1]:+.4f}]"
        print(
            f"{label:<12} | {m['hybrid_observed']:.4f}   | {m['dinov2_observed']:.4f}   | "
            f"{m['delta_observed']:+.4f}   | {ci_str:<21} | {m['bootstrap_fraction_hybrid_better']:.4f}   | "
            f"{m['interpretation']}"
        )
    print("-" * 102)

    print("\nPer-Class F1 Bootstrap Deltas (Hybrid - DINOv2):")
    print(f"{'Class':<24} | {'Hybrid':<8} | {'DINOv2':<8} | {'Delta':<9} | {'95% CI (Delta)':<21} | {'P(Δ>0)':<8}")
    print("-" * 88)
    for cls_name in target_classes:
        c = summary["per_class_f1"][cls_name]
        ci_str = f"[{c['delta_ci_95'][0]:+.4f}, {c['delta_ci_95'][1]:+.4f}]"
        print(
            f"{cls_name:<24} | {c['hybrid_observed']:.4f}   | {c['dinov2_observed']:.4f}   | "
            f"{c['delta_observed']:+.4f}   | {ci_str:<21} | {c['bootstrap_fraction_hybrid_better']:.4f}"
        )

    if output_path is None and results_dir is not None:
        output_path = results_dir / "statistical_uncertainty.json"

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nExported bootstrap results to {output_path}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Paired artifact-level bootstrap comparing Hybrid vs. DINOv2-only predictions."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Evaluation results directory (e.g. results/v0.2_independent_validation).",
    )
    parser.add_argument("--hybrid-predictions", type=str, default=None, help="Path to Hybrid predictions JSON.")
    parser.add_argument("--dinov2-predictions", type=str, default=None, help="Path to DINOv2 predictions JSON.")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path (defaults to <results-dir>/statistical_uncertainty.json).",
    )
    parser.add_argument("--n-bootstrap", type=int, default=10000, help="Number of bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--skip-metrics-check",
        action="store_true",
        help="Skip cross-checking observed metrics against test_metrics.json.",
    )
    args = parser.parse_args()

    evaluate_statistical_uncertainty(
        results_dir=Path(args.results_dir) if args.results_dir else None,
        hybrid_predictions_path=Path(args.hybrid_predictions) if args.hybrid_predictions else None,
        dinov2_predictions_path=Path(args.dinov2_predictions) if args.dinov2_predictions else None,
        output_path=Path(args.output) if args.output else None,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        skip_metrics_check=args.skip_metrics_check
    )
