"""
Creates an independent validation split manifest reusing the exact original
development artifacts while assigning exclusively new artifacts to the test partition.
Original held-out test artifacts are excluded from both partitions.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Optional

from symbolic_detective.utils.image_files import artifact_key_from_path, collect_images

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "crops"
DEFAULT_ORIGINAL_SPLIT = PROJECT_ROOT / "data" / "splits" / "v0.2_split.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "splits" / "v0.2_independent_validation_split.json"


def verify_independent_split(
    original_split: dict,
    new_split: dict,
    expected_dev: int = 251,
    expected_test: int = 105,
) -> None:
    original_dev = set(original_split["partitions"]["dev"])
    original_test = set(original_split["partitions"]["test"])
    new_dev = set(new_split["partitions"]["dev"])
    new_test = set(new_split["partitions"]["test"])

    assert new_dev == original_dev, "Development partition does not match the original split."
    assert not (new_test & original_dev), f"Overlap with original dev: {sorted(new_test & original_dev)}"
    assert not (new_test & original_test), f"Overlap with original test: {sorted(new_test & original_test)}"
    assert not (new_dev & new_test), f"Overlap between new dev and new test: {sorted(new_dev & new_test)}"
    assert len(new_dev) == expected_dev, f"Expected {expected_dev} dev artifacts, got {len(new_dev)}."
    assert len(new_test) == expected_test, f"Expected {expected_test} test artifacts, got {len(new_test)}."


def _scan_crops(root_dir: Path):
    classes = sorted(
        d for d in root_dir.iterdir()
        if d.is_dir() and d.name != "unclassified"
    )
    records = []
    for cls_dir in classes:
        for crop_file in collect_images(cls_dir):
            records.append((cls_dir.name, crop_file, artifact_key_from_path(crop_file)))
    return classes, records


def _clean_counts(counts: dict) -> dict:
    return {k: int(v) for k, v in counts.items() if int(v) > 0}


def create_independent_validation_split(
    data_dir: Path,
    original_split_path: Path,
    output_path: Path,
    new_data_dir: Optional[Path] = None,
):
    if not original_split_path.exists():
        raise FileNotFoundError(f"Original split manifest not found: {original_split_path}")

    with open(original_split_path, "r", encoding="utf-8") as f:
        orig_manifest = json.load(f)

    orig_dev_aids = list(orig_manifest["partitions"]["dev"])
    orig_test_aids = list(orig_manifest["partitions"]["test"])
    orig_dev_set = set(orig_dev_aids)
    orig_test_set = set(orig_test_aids)
    orig_all_set = orig_dev_set | orig_test_set

    if not orig_dev_set.isdisjoint(orig_test_set):
        raise ValueError("Original split manifest itself contains dev/test artifact overlap!")

    classes, all_records = _scan_crops(data_dir)

    dev_artifact_to_class = {}
    new_artifact_to_class = {}
    dev_crop_counts = defaultdict(int)
    orig_test_crop_counts = defaultdict(int)
    new_test_crop_counts = defaultdict(int)

    if new_data_dir is not None:
        # Mode A: New crops live in a separate directory
        _, new_records = _scan_crops(new_data_dir)
        new_test_set = {aid for _, _, aid in new_records}

        overlap_dev = new_test_set & orig_dev_set
        overlap_test = new_test_set & orig_test_set
        if overlap_dev or overlap_test:
            raise ValueError(
                f"Overlap detected between new artifacts and original dataset! "
                f"With original dev: {sorted(overlap_dev)} | With original test: {sorted(overlap_test)}"
            )

        for cls_name, _, aid in all_records:
            if aid in orig_dev_set:
                dev_crop_counts[cls_name] += 1
                dev_artifact_to_class.setdefault(aid, cls_name)

        for cls_name, _, aid in new_records:
            new_test_crop_counts[cls_name] += 1
            new_artifact_to_class.setdefault(aid, cls_name)
    else:
        # Mode B: New crops are already placed inside data_dir alongside original crops
        new_test_set = set()
        for cls_name, _, aid in all_records:
            if aid in orig_dev_set:
                dev_crop_counts[cls_name] += 1
                dev_artifact_to_class.setdefault(aid, cls_name)
            elif aid in orig_test_set:
                orig_test_crop_counts[cls_name] += 1
            else:
                new_test_set.add(aid)
                new_test_crop_counts[cls_name] += 1
                new_artifact_to_class.setdefault(aid, cls_name)

        # Verify no new crop accidentally collided with an original dev or test artifact ID
        orig_crop_dist = orig_manifest.get("crop_class_distribution", {})
        if "dev" in orig_crop_dist:
            expected_dev = _clean_counts(orig_crop_dist["dev"])
            actual_dev = _clean_counts(dev_crop_counts)
            if actual_dev != expected_dev:
                raise ValueError(
                    f"Original dev crop counts changed! A new crop may share an artifact ID with dev.\n"
                    f"Expected: {expected_dev}\nActual:   {actual_dev}"
                )
        if "test" in orig_crop_dist:
            expected_orig_test = _clean_counts(orig_crop_dist["test"])
            actual_orig_test = _clean_counts(orig_test_crop_counts)
            if actual_orig_test != expected_orig_test:
                raise ValueError(
                    f"Original test crop counts changed! A new crop may share an artifact ID with original test.\n"
                    f"Expected: {expected_orig_test}\nActual:   {actual_orig_test}"
                )

    # Strict validation checks
    missing_dev = orig_dev_set - set(dev_artifact_to_class.keys())
    if missing_dev:
        raise ValueError(f"{len(missing_dev)} original dev artifacts not found in {data_dir}: {sorted(missing_dev)}")

    if not new_test_set:
        raise ValueError("No new artifacts found for the independent validation test partition.")

    if not new_test_set.isdisjoint(orig_all_set):
        raise ValueError(f"Leakage detected: {sorted(new_test_set & orig_all_set)}")

    if not orig_dev_set.isdisjoint(orig_test_set) or not new_test_set.isdisjoint(orig_test_set):
        raise ValueError("Original test artifacts must not appear in either partition.")

    dev_class_counts = defaultdict(int)
    for aid in orig_dev_aids:
        dev_class_counts[dev_artifact_to_class[aid]] += 1

    new_test_aids = sorted(new_test_set)
    test_class_counts = defaultdict(int)
    for aid in new_test_aids:
        test_class_counts[new_artifact_to_class[aid]] += 1

    manifest = {
        "metadata": {
            "description": (
                "Independent validation split: reuses original v0.2 development artifacts "
                "and evaluates exclusively on newly collected artifacts (original held-out test excluded)."
            ),
            "source_split": original_split_path.name,
            "excluded_original_test_artifacts": len(orig_test_aids),
            "total_artifacts": len(orig_dev_aids) + len(new_test_aids),
            "dev_artifacts": len(orig_dev_aids),
            "test_artifacts": len(new_test_aids),
            "dev_crops": sum(dev_crop_counts.values()),
            "test_crops": sum(new_test_crop_counts.values()),
        },
        "partitions": {
            "dev": sorted(orig_dev_aids),
            "test": new_test_aids,
        },
        "artifact_class_distribution": {
            "dev": dict(dev_class_counts),
            "test": dict(test_class_counts),
        },
        "crop_class_distribution": {
            "dev": dict(dev_crop_counts),
            "test": dict(new_test_crop_counts),
        },
    }

    verify_independent_split(orig_manifest, manifest, expected_dev=251, expected_test=105)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Independent validation split saved to: {output_path}")
    print(f"Dev partition (original):         {len(orig_dev_aids)} artifacts ({sum(dev_crop_counts.values())} crops)")
    print(f"Test partition (new only):        {len(new_test_aids)} artifacts ({sum(new_test_crop_counts.values())} crops)")
    print(f"Excluded original test artifacts: {len(orig_test_aids)}")

    all_class_names = sorted(
        set(dev_class_counts.keys())
        | set(test_class_counts.keys())
        | set(dev_crop_counts.keys())
        | set(new_test_crop_counts.keys())
    )

    print("\nClass distribution (by Artifact ID):")
    for c in all_class_names:
        print(f"  - {c.ljust(25)}: Dev={dev_class_counts.get(c, 0)}, Test={test_class_counts.get(c, 0)}")

    print("\nClass distribution (by Crop):")
    for c in all_class_names:
        print(f"  - {c.ljust(25)}: Dev={dev_crop_counts.get(c, 0)}, Test={new_test_crop_counts.get(c, 0)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create independent validation split manifest.")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR, help="Path to crops directory.")
    parser.add_argument("--original-split", type=str, default=DEFAULT_ORIGINAL_SPLIT, help="Path to original v0.2 split JSON.")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_PATH, help="Path to save the new split JSON.")
    parser.add_argument(
        "--new-data-dir",
        type=str,
        default=None,
        help="Optional separate directory containing only the newly added crops.",
    )
    args = parser.parse_args()

    create_independent_validation_split(
        data_dir=Path(args.data_dir),
        original_split_path=Path(args.original_split),
        output_path=Path(args.output),
        new_data_dir=Path(args.new_data_dir) if args.new_data_dir else None,
    )
