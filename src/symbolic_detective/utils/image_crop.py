import json
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector

from symbolic_detective.utils.image_files import artifact_key_from_path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
CROPS_MANIFEST = DEFAULT_DATA_DIR / "crops" / "crops.json"
METADATA_FILE = DEFAULT_DATA_DIR / "metadata.json"


def load_metadata_cache() -> dict:
    if METADATA_FILE.exists():
        try:
            with open(METADATA_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {}
    return {}


def get_image_metadata(img_file: Path, artifact_key: str, metadata_cache: dict) -> dict:
    # 1. Direct key match (e.g., "324608" or "europeana_714_item_...")
    if artifact_key in metadata_cache:
        return metadata_cache[artifact_key]

    # 2. Match by filename / path in case the artifact key format varies
    for _, meta in metadata_cache.items():
        if isinstance(meta, dict):
            local_path = meta.get("local_image_path")
            if local_path and Path(local_path).name == img_file.name:
                return meta
    return {}


def format_metadata_display(metadata: dict) -> str:
    if not metadata:
        return "No metadata found."

    lines = []
    # Prioritize key human-readable fields first
    preferred_order = [
        "title",
        "culture",
        "period",
        "objectDate",
        "date",
        "medium",
        "country",
        "repository",
        "data_provider",
        "provider",
        "creator",
        "source",
        "source_id",
        "objectID",
    ]

    seen_keys = set()
    for key in preferred_order:
        if key in metadata:
            seen_keys.add(key)
            val = metadata[key]
            if val not in [None, ""]:
                lines.append(f"{key}: {val}")

    # Add remaining fields, skipping heavy/noisy URLs
    skip_keys = {"local_image_path", "image_url", "objectURL", "source_url", "rights"}
    for k, v in metadata.items():
        if k not in seen_keys and k not in skip_keys and v not in [None, ""]:
            lines.append(f"{k}: {v}")

    return "\n".join(lines)


def record_crop(crop_id: str, artifact_key: str, motif_class: str, filename: str, bbox: list) -> None:
    manifest = {}
    if CROPS_MANIFEST.exists():
        with open(CROPS_MANIFEST, "r", encoding="utf-8") as f:
            try:
                manifest = json.load(f)
            except json.JSONDecodeError:
                manifest = {}

    manifest[crop_id] = {
        "crop_id": crop_id,
        "artifact_key": artifact_key,
        "motif_class": motif_class,
        "filename": filename,
        "crop_box": bbox,
    }

    CROPS_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(CROPS_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def get_unprocessed_images(raw_dir, base_crop_dir):
    raw_path = Path(raw_dir)
    crop_path = Path(base_crop_dir)

    processed_keys = set()

    if crop_path.exists():
        for crop_file in crop_path.rglob("*.*"):
            if crop_file.name.startswith("."):
                continue
            artifact_key = artifact_key_from_path(crop_file)
            processed_keys.add(artifact_key)

    unprocessed = []
    if raw_path.exists():
        for img_file in raw_path.glob("*.*"):
            if img_file.name.startswith("."):
                continue
            raw_key = artifact_key_from_path(img_file)
            if raw_key not in processed_keys:
                unprocessed.append(img_file)

    return unprocessed


def rapid_crop(
        raw_dir=DEFAULT_DATA_DIR / "raw",
        crop_dir=DEFAULT_DATA_DIR / "crops" / "unclassified",
        base_crop_dir=DEFAULT_DATA_DIR / "crops",
        single_image_path=None
):
    crop_path = Path(crop_dir)
    crop_path.mkdir(parents=True, exist_ok=True)
    motif_class = crop_path.name
    metadata_cache = load_metadata_cache()

    if single_image_path:
        img_path = Path(single_image_path)
        if not img_path.exists():
            print(f"Error: Could not find {img_path}")
            return
        images_to_process = [img_path]
        print(f"Processing single image: {img_path.name}")
    else:
        images_to_process = get_unprocessed_images(raw_dir, base_crop_dir)
        print(f"Found {len(images_to_process)} images left to process.")

    for img_file in images_to_process:
        img = cv2.imread(str(img_file))
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        artifact_key = artifact_key_from_path(img_file)
        meta_dict = get_image_metadata(img_file, artifact_key, metadata_cache)
        meta_text = format_metadata_display(meta_dict)
        occurrence = 1

        while True:
            # 2-column layout: left column for image, right column for metadata text panel
            fig, (ax_img, ax_meta) = plt.subplots(
                1, 2, figsize=(16, 9), gridspec_kw={'width_ratios': [3.5, 1.2]}
            )
            fig.subplots_adjust(left=0.04, right=0.96, top=0.90, bottom=0.05, wspace=0.1)

            ax_img.imshow(img_rgb)
            ax_img.set_title(
                f"Motif {occurrence} on {img_file.name}\n"
                f"1. Draw crop box | 2. Press 'Enter' to save | 3. Press 'Esc' / 'q' to move to next image",
                fontsize=11
            )

            # Metadata display side panel
            ax_meta.axis('off')
            ax_meta.text(
                0.0,
                0.98,
                f"Artifact Key: {artifact_key}\n\n{meta_text}",
                transform=ax_meta.transAxes,
                fontsize=9.5,
                family='monospace',
                verticalalignment='top',
                wrap=True,
                bbox=dict(boxstyle='round,pad=0.6', facecolor='#f8fafc', edgecolor='#cbd5e1')
            )

            crop_coords = []

            def on_key(event):
                if event.key == 'enter':
                    plt.close()
                elif event.key in ['escape', 'q']:
                    crop_coords.clear()
                    plt.close()

            fig.canvas.mpl_connect('key_press_event', on_key)

            def onselect(eclick, erelease):
                x1, y1 = int(eclick.xdata), int(eclick.ydata)
                x2, y2 = int(erelease.xdata), int(erelease.ydata)
                crop_coords.clear()
                crop_coords.extend([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])

            selector = RectangleSelector(
                ax_img,
                onselect,
                useblit=True,
                button=[1],
                interactive=True,
            )

            manager = plt.get_current_fig_manager()
            try:
                manager.window.showMaximized()
            except AttributeError:
                try:
                    manager.resize(*manager.window.maxsize())
                except AttributeError:
                    manager.full_screen_toggle()

            plt.show()

            if not crop_coords:
                print(f"Moving to next image. Total saved: {occurrence - 1}")
                break

            x1, y1, x2, y2 = crop_coords
            h, w = img.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            cropped_motif = img[y1:y2, x1:x2]
            if cropped_motif.size == 0:
                print("Invalid crop, trying again...")
                continue

            crop_stem = f"{img_file.stem}_occ_{occurrence:02d}"
            crop_filename = f"{crop_stem}{img_file.suffix}"
            save_name = crop_path / crop_filename
            cv2.imwrite(str(save_name), cropped_motif)

            record_crop(
                crop_id=crop_stem,
                artifact_key=artifact_key,
                motif_class=motif_class,
                filename=crop_filename,
                bbox=[x1, y1, x2, y2],
            )

            print(f"Saved: {save_name}")
            occurrence += 1


if __name__ == "__main__":
    for p in ["europeana", "met"]:
        rapid_crop(
            raw_dir=DEFAULT_DATA_DIR / "raw" / p,
            crop_dir=DEFAULT_DATA_DIR / "crops" / "unclassified")
