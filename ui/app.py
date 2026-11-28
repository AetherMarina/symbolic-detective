import base64
import html
from io import BytesIO
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# Import the centralized search engine
from symbolic_detective.pipeline.hybrid_search import MotifIndex
from symbolic_detective.pipeline.preprocess import preprocess_for_opencv
from symbolic_detective.pipeline.shape_features import compute_shape_features
from symbolic_detective.utils.image_files import SUPPORTED_UPLOAD_TYPES, collect_images
from symbolic_detective.evaluation.configs import (
    RETRIEVAL_FROZEN_CONFIG,
    EVALUATION_RETRIEVAL_CONFIGS,
    SELECTED_INFERENCE_CONFIG,
    REJECTION_CONFIG,
    FEATURE_CONFIGS
)
from symbolic_detective.pipeline.motif_classifier import classify_motif, load_calibrated_threshold
from formatters import format_class_name

# --- Configuration & Paths ---
st.set_page_config(
    page_title="Symbolic Detective",
    page_icon="assets/rosette.jpg" if Path("assets/rosette.jpg").exists() else "✴️",
    layout="wide",
)

DATA_DIR = Path("data")
CROPS_DIR = DATA_DIR / "crops"
METADATA_FILE = DATA_DIR / "metadata.json"
INDEX_RET_FILE = DATA_DIR / "index_ret.npz"
INDEX_CLS_FILE = DATA_DIR / "index_cls.npz"
ROSETTE_PATH = Path("assets/rosette.jpg")
HEADER_PATH = Path("assets/sd_logo.jpg") if Path("assets/sd_logo.jpg").exists() else Path("sd_logo.jpg")


def get_base64_image(image_path: Path) -> str:
    """Reads a local image and encodes it to base64 for HTML embedding."""
    if image_path.exists():
        mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
        with open(image_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
            return f"data:{mime};base64,{encoded}"
    return ""


def pil_to_base64(img: Image.Image) -> str:
    """Encodes a PIL Image to base64 PNG data URI for aligned HTML rendering."""
    buf = BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{encoded}"


@st.cache_data(show_spinner=False)
def get_card_image_b64(path_str: str) -> str:
    """Encodes a corpus crop image to base64 for crisp 1:1 HTML card rendering."""
    p = Path(path_str)
    if not p.exists():
        return ""
    ext = p.suffix.lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    if ext in mime_map:
        encoded = base64.b64encode(p.read_bytes()).decode()
        return f"data:{mime_map[ext]};base64,{encoded}"
    with Image.open(p) as img:
        return pil_to_base64(img)


rosette_b64 = get_base64_image(ROSETTE_PATH)
header_b64 = get_base64_image(HEADER_PATH)

# --- Custom Styling (Cyan Neon & Amber Palette) ---
st.markdown(
    """
    <style>
    :root {
        --accent-primary: #72c7e5;     /* Class names, classification scores, index numbers */
        --accent-interactive: #06b6d4; /* Slider, upload, hover, border */
        --accent-retrieval: #f6a724;   /* Hybrid Similarity and similarity bar */
        --status-success: #10b981;     /* Accepted classification and system status */
        --text-secondary: #94a3b8;     /* Caption, metadata, disclaimer */
    }

    .stApp { background-color: #0b131f; color: #e2e8f0; }
    section[data-testid="stSidebar"] { background-color: #080d15; border-right: 1px solid rgba(6, 182, 212, 0.2); }

    /* Sidebar Custom Layout */
    section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
        height: 1.2rem !important;
        min-height: 1.2rem !important;
        padding: 0.25rem 0.75rem 0 0.75rem !important;
    }
    section[data-testid="stSidebar"] .block-container,
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        padding-top: 0.2rem !important;
        padding-left: 1.25rem !important;
        padding-right: 1.25rem !important;
    }

    /* Sidebar Logo (~13% smaller for hierarchy) */
    .sidebar-banner {
        width: 100%;
        max-width: 200px;
        height: auto;
        object-fit: contain;
        display: block;
        margin: -4px auto 8px auto;
        -webkit-mask-image:
            linear-gradient(to right, transparent 0%, black 8%, black 92%, transparent 100%),
            linear-gradient(to bottom, transparent 0%, black 28%, black 72%, transparent 100%);
        -webkit-mask-composite: source-in;
        mask-image:
            linear-gradient(to right, transparent 0%, black 8%, black 92%, transparent 100%),
            linear-gradient(to bottom, transparent 0%, black 28%, black 72%, transparent 100%);
        mask-composite: intersect;
    }
    .sidebar-version {
        color: var(--text-secondary) !important;
        font-size: 0.9rem !important;
        margin: 0 !important;
        line-height: 1.4;
        text-align: center !important;
    }
    .sidebar-divider {
        border: none;
        border-top: 1px solid rgba(6, 182, 212, 0.16);
        margin: 16px 0 30px 0 !important;
    }
    .sidebar-section-label {
        color: var(--text-secondary);
        font-size: 0.76rem;
        font-weight: 400;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin: 0 0 10px 0;
    }
    .sidebar-indices-card {
        background-color: #0b1829;
        border: 1px solid rgba(6, 182, 212, 0.22);
        border-radius: 10px;
        padding: 16px 18px;
    }
    .sidebar-index-block + .sidebar-index-block {
        margin-top: 14px;
        padding-top: 14px;
        border-top: 1px solid rgba(6, 182, 212, 0.14);
    }
    .sidebar-index-title {
        color: #cbd5e1;
        font-size: 0.92rem;
        font-weight: 400;
        margin-bottom: 4px;
        line-height: 1.3;
    }
    .sidebar-index-metric {
        display: flex;
        align-items: baseline;
        gap: 8px;
    }
    .sidebar-index-number {
        color: var(--accent-primary);
        font-size: 1.25rem;
        font-weight: 400;
        line-height: 1.1;
        font-variant-numeric: tabular-nums;
    }
    .sidebar-index-unit {
        color: var(--text-secondary);
        font-size: 0.92rem;
        font-weight: 400;
    }
    .sidebar-status-loaded {
        display: flex;
        align-items: center;
        gap: 8px;
        color: var(--text-secondary);
        font-size: 0.88rem;
        margin-top: 22px;
    }

    /* Tighter Page Edge & Top Spacing */
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2rem !important;
    }
    [data-testid="stMainBlockContainer"],
    .block-container {
        padding-top: 1.15rem !important;
        padding-left: 2.25rem !important;
        padding-right: 2.25rem !important;
        padding-bottom: 2rem !important;
    }

    /* Compact Left-Aligned Stacked Header */
    .brand-header {
        display: flex;
        flex-direction: column;
        align-items: flex-start;
        justify-content: flex-start;
        gap: 6px;
        margin-bottom: 0.65rem;
    }
    /* Main Logo (~17% larger for clear visual hierarchy) */
    .brand-banner {
        height: 90px;
        width: auto;
        max-width: 350px;
        object-fit: contain;
        border-radius: 1px;
        display: block;
        -webkit-mask-image:
            linear-gradient(to right, transparent 0%, black 5%, black 95%, transparent 100%),
            linear-gradient(to bottom, transparent 0%, black 16%, black 84%, transparent 100%);
        -webkit-mask-composite: source-in;
        mask-image:
            linear-gradient(to right, transparent 0%, black 5%, black 95%, transparent 100%),
            linear-gradient(to bottom, transparent 0%, black 16%, black 84%, transparent 100%);
        mask-composite: intersect;
    }
    .brand-title {
        font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 2.45rem;
        font-weight: 700;
        color: var(--accent-interactive);
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1.2;
    }
    .brand-subtitle {
        color: #cbd5e1;
        font-size: 1.36rem !important;
        font-weight: 400;
        margin: 2px 0 0 0 !important;
        padding: 0 !important;
        line-height: 1.3;
    }
    .hero-description {
        color: #8594a8;
        font-size: 0.95rem;
        margin: 0 0 1.1rem 0;
        line-height: 1.5;
    }
    .sub-brand { color: var(--text-secondary); font-size: 0.95rem; margin-bottom: 1.5rem; letter-spacing: 0.02em; }
    .accent-amber { color: var(--accent-interactive); }

    /* Result Cards & Controls */
    [data-testid="stHorizontalBlock"] {
        align-items: stretch !important;
    }
    div[data-testid="stColumn"]:has(.element-container) {
        background-color: #0b1829;
        border: 1px solid rgba(6, 182, 212, 0.22);
        border-radius: 10px;
        padding: 14px 16px;
        transition: border-color 0.2s ease, box-shadow 0.2s ease, background-color 0.2s ease;
    }
    div[data-testid="stColumn"]:has(.element-container):hover {
        background-color: rgba(6, 182, 212, 0.06);
        border-color: rgba(6, 182, 212, 0.65);
        box-shadow: 0 0 18px rgba(6, 182, 212, 0.14);
    }
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] span { color: var(--text-secondary) !important; font-weight: 600 !important; letter-spacing: 0.02em; }
    .stSlider > div [data-baseweb="slider"] { accent-color: var(--accent-interactive); }
    code { color: var(--accent-retrieval) !important; background-color: rgba(251, 146, 60, 0.08) !important; border: 1px solid rgba(251, 146, 60, 0.2) !important; }
    hr { border-color: rgba(6, 182, 212, 0.2) !important; }

    /* Full-Width, Shorter Custom Centered Upload Dropzone */
    [data-testid="stFileUploader"] {
        width: 100% !important;
    }
    [data-testid="stFileUploaderDropzone"],
    [data-testid="stFileUploadDropzone"] {
        position: relative !important;
        background-color: #0b1829 !important;
        border: 1.5px dashed rgba(6, 182, 212, 0.6) !important;
        border-radius: 10px !important;
        padding: 16px 20px !important;
        min-height: 98px !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
        cursor: pointer !important;
        transition: all 0.2s ease !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover,
    [data-testid="stFileUploadDropzone"]:hover {
        background-color: rgba(6, 182, 212, 0.09) !important;
        border-color: var(--accent-interactive) !important;
        box-shadow: 0 0 18px rgba(6, 182, 212, 0.14) !important;
    }
    [data-testid="stFileUploaderDropzone"] > *:not(input),
    [data-testid="stFileUploadDropzone"] > *:not(input) {
        display: none !important;
    }
    [data-testid="stFileUploaderDropzone"]::before,
    [data-testid="stFileUploadDropzone"]::before {
        content: "Drag and drop a cropped motif image";
        display: block;
        padding-top: 34px;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='28' height='28' viewBox='0 0 24 24' fill='none' stroke='%2372c7e5' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242'/%3E%3Cpath d='M12 12v9'/%3E%3Cpath d='m16 16-4-4-4 4'/%3E%3C/svg%3E");
        background-repeat: no-repeat;
        background-position: top center;
        background-size: 28px 28px;
        font-size: 1rem;
        font-weight: 700;
        color: #cbd5e1;
        line-height: 1.3;
        margin-bottom: 2px;
    }
    [data-testid="stFileUploaderFile"] {
        background-color: rgba(15, 23, 42, 0.75) !important;
        border: 1px solid rgba(6, 182, 212, 0.2) !important;
        border-radius: 8px !important;
        color: #cbd5e1 !important;
    }

    /* Prediction Status Banners */
    .status-known {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 13px 16px;
        background-color: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.28);
        border-radius: 8px;
        color: var(--status-success);
        font-size: 0.98rem;
        font-weight: 500;
        margin-top: 14px;
        margin-bottom: 18px;
    }
    .status-unknown {
        display: flex;
        align-items: flex-start;
        gap: 10px;
        padding: 13px 16px;
        background-color: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.28);
        border-radius: 8px;
        color: #f59e0b;
        font-size: 0.98rem;
        margin-top: 14px;
        margin-bottom: 18px;
    }

    /* Aligned 1:1 Containers for Input Motif & Extracted Edge Structure */
    .query-card {
        display: flex;
        flex-direction: column;
        width: 100%;
        padding-bottom: 6px;
    }
    .query-img-box {
        width: 100%;
        aspect-ratio: 1 / 1;
        background-color: #0b1829;
        border-radius: 8px;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 10px;
    }
    .query-img-box img {
        width: auto;
        height: auto;
        max-width: 100%;
        max-height: 100%;
        object-fit: contain;
        border-radius: 8px;
        display: block;
    }
    .query-img-caption {
        color: var(--text-secondary);
        font-size: 0.85rem;
        text-align: center;
        line-height: 1.3;
        min-height: 1.3em;
        margin: 0 0 4px 0 !important;
    }

    /* Classification Scores Card */
    .scores-panel {
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        padding: 4px 2px;
    }
    .scores-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #dfe7f0;
        margin: 0 0 18px 0;
        line-height: 1.25;
    }
    .scores-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 24px;
        margin-bottom: 8px;
    }
    .score-item-label {
        font-size: 0.95rem;
        font-weight: 400;
        color: #cbd5e1;
        margin-bottom: 6px;
    }
    .score-item-value {
        font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 1.45rem;
        font-weight: 500;
        color: var(--accent-primary);
        line-height: 1.1;
        letter-spacing: -0.01em;
    }
    .scores-threshold {
        font-size: 0.86rem;
        color: var(--text-secondary);
        margin: 8px 0 0 0 !important;
        line-height: 1.3;
    }
    .disclaimer-text {
        font-size: 0.83rem;
        color: var(--text-secondary);
        font-style: italic;
        margin: 10px 0 0 0 !important;
        line-height: 1.4;
    }

    /* Visually Similar Artifacts Header & Aligned 1:1 Cards */
    .results-section-header {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-top: 26px;
        margin-bottom: 16px;
        padding-bottom: 6px;
        border-bottom: 1px solid rgba(6, 182, 212, 0.22);
    }
    .results-section-title {
        font-family: inherit;
        font-size: 1.36rem !important;
        font-weight: 400;
        color: #cbd5e1;
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1.2;
    }
    .results-section-count {
        font-size: 0.9rem;
        color: var(--text-secondary);
        font-variant-numeric: tabular-nums;
    }
    .artifact-card {
        display: flex;
        flex-direction: column;
        width: 100%;
        padding-bottom: 4px;
    }
    .artifact-img-box {
        width: 100%;
        aspect-ratio: 1 / 1;
        background-color: #0b1829;
        border-radius: 8px;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 11px;
    }
    .artifact-img-box img {
        width: 100%;
        height: 100%;
        object-fit: contain;
        display: block;
        border-radius: 8px;
    }
    .artifact-class-title {
        color: var(--accent-primary);
        font-size: 0.92rem;
        font-weight: 600;
        line-height: 1.3;
        min-height: 1.3em;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin: 0 0 8px 0;
    }
    .artifact-sim-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 5px;
    }
    .artifact-sim-label {
        color: var(--text-secondary);
        font-size: 0.86rem;
        font-weight: 400;
    }
    .artifact-sim-value {
        color: var(--accent-retrieval);
        font-size: 0.98rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
    }
    .artifact-bar-track {
        width: 100%;
        height: 4px;
        background-color: rgba(148, 163, 184, 0.18);
        border-radius: 999px;
        overflow: hidden;
        margin-bottom: 7px;
    }
    .artifact-bar-fill {
        height: 100%;
        background-color: var(--accent-retrieval);
        border-radius: 999px;
    }
    .artifact-sub-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        color: var(--text-secondary);
        font-size: 0.8rem;
        font-variant-numeric: tabular-nums;
        padding-bottom: 11px;
        margin-bottom: 10px;
        border-bottom: 1px solid rgba(6, 182, 212, 0.12);
    }
    .artifact-culture {
        color: #e2e8f0;
        font-size: 0.87rem;
        font-weight: 500;
        line-height: 1.3;
        min-height: 1.3em;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin-bottom: 2px;
    }
    .artifact-period {
        color: var(--text-secondary);
        font-size: 0.81rem;
        line-height: 1.3;
        min-height: 1.3em;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Data Loading & Caching ---
@st.cache_resource(show_spinner="Loading motif indices...")
def load_search_engine(corpus_fingerprint: str):
    """Builds or loads retrieval and classification indices and API metadata."""
    feature_cfg = FEATURE_CONFIGS["raw_shape_base"]

    index_ret = MotifIndex(feature_config=feature_cfg)
    index_cls = MotifIndex(feature_config=feature_cfg)
    was_rebuilt = False

    if CROPS_DIR.exists():
        image_paths = collect_images(CROPS_DIR, recursive=True)

        if image_paths:
            # Classification index MUST strictly exclude negative controls
            classification_paths = [p for p in image_paths if p.parent.name != "negative_control"]

            was_rebuilt_ret = index_ret.load_or_build(INDEX_RET_FILE, image_paths)
            was_rebuilt_cls = index_cls.load_or_build(INDEX_CLS_FILE, classification_paths)
            was_rebuilt = was_rebuilt_ret or was_rebuilt_cls
            if was_rebuilt:
                print("⚙️ MotifIndex: Corpus or features modified. Index successfully rebuilt.")

    metadata = {}
    if METADATA_FILE.exists():
        with open(METADATA_FILE, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    primary_method = REJECTION_CONFIG.get("primary_rejection_method", "max_sim")
    thresholds = {primary_method: load_calibrated_threshold()}
    return index_ret, index_cls, metadata, was_rebuilt, thresholds


# --- UI Sidebar ---
sidebar_header_html = (
    f'<img src="{header_b64}" class="sidebar-banner" alt="Symbolic Detective" />'
    if header_b64
    else '<div style="font-size: 1.05rem; font-weight: 700; color: var(--accent-interactive); margin-bottom: 8px; text-align: center;">✴️ SYMBOLIC DETECTIVE</div>'
)

st.sidebar.markdown(
    f"""
    {sidebar_header_html}
    <p class="sidebar-version">v0.2 — Related Motif Discrimination</p>
    <hr class="sidebar-divider" />
    """,
    unsafe_allow_html=True,
)

image_paths = (
    collect_images(CROPS_DIR, recursive=True)
    if CROPS_DIR.exists()
    else []
)
corpus_fingerprint = MotifIndex.compute_fingerprint(image_paths)

try:
    motif_index_ret, motif_index_cls, api_metadata, was_rebuilt, thresholds = load_search_engine(corpus_fingerprint)
except (FileNotFoundError, ValueError, KeyError) as e:
    st.error(f"Configuration / Threshold Error: {e}")
    st.stop()

# Safely trigger the UI toast exactly once per session if a rebuild occurred
if was_rebuilt and "notified_rebuild" not in st.session_state:
    st.toast("⚙️ Corpus or features modified. Index rebuilt.")
    st.session_state.notified_rebuild = True

if not getattr(motif_index_ret, "corpus", None):
    st.sidebar.error("⚠️ Corpus is empty.")
    st.warning("No motifs found in `data/crops/`. Add images to begin indexing.")
    st.stop()

st.sidebar.markdown(
    f"""
    <p class="sidebar-section-label">DATASET &amp; INDICES</p>
    <div class="sidebar-indices-card">
        <div class="sidebar-index-block">
            <div class="sidebar-index-title">Retrieval Index</div>
            <div class="sidebar-index-metric">
                <span class="sidebar-index-number">{len(motif_index_ret.corpus)}</span>
                <span class="sidebar-index-unit">motifs</span>
            </div>
        </div>
        <div class="sidebar-index-block">
            <div class="sidebar-index-title">Classification Index</div>
            <div class="sidebar-index-metric">
                <span class="sidebar-index-number">{len(motif_index_cls.corpus)}</span>
                <span class="sidebar-index-unit">known motifs</span>
            </div>
        </div>
    </div>
    <hr class="sidebar-divider" />
    <p class="sidebar-section-label">RETRIEVAL SETTINGS</p>
    """,
    unsafe_allow_html=True,
)

top_k = st.sidebar.slider("Number of results", min_value=5, max_value=50, value=12)

st.sidebar.markdown(
    """
    <div class="sidebar-status-loaded">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#10b981" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">
            <circle cx="12" cy="12" r="10"></circle>
            <path d="m9 12 2 2 4-4"></path>
        </svg>
        <span>Indices loaded</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Main Interface Header ---
if header_b64:
    st.markdown(
        f"""
        <div class="brand-header">
            <img src="{header_b64}" class="brand-banner" alt="Symbolic Detective" />
            <p class="brand-subtitle">Motif Identification &amp; Retrieval</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <div class="brand-header">
            <h1 class="brand-title">✴️ Symbolic Detective</h1>
            <p class="brand-subtitle">Motif Identification &amp; Retrieval</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    "<p class='hero-description'>Classify motifs and explore visually related artifacts.</p>",
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Upload a motif image",
    type=SUPPORTED_UPLOAD_TYPES,
    label_visibility="collapsed",
)

if uploaded_file is not None:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
                suffix=Path(uploaded_file.name).suffix.lower(),
                delete=False,
        ) as tmp:
            tmp.write(uploaded_file.getbuffer())
            temp_path = Path(tmp.name)

        with st.spinner("Extracting geometry, performing classification & searching..."):
            # Extract OpenCV geometry for edge visualization and reference shape scores
            q_cv = preprocess_for_opencv(temp_path)
            q_shape_ret = (
                compute_shape_features(q_cv, config=RETRIEVAL_FROZEN_CONFIG["feature_config"])
                if q_cv is not None
                else None
            )

            try:
                # 1. Classification Pipeline (driven by REJECTION_CONFIG)
                classification_result = classify_motif(temp_path, motif_index_cls)
                predicted_class = classification_result["predicted_class"]
                max_sim = classification_result["max_sim"]
                weight_conf = classification_result["weight_conf"]
                rejection_method = classification_result["rejection_method"]
                threshold_used = classification_result["threshold_used"]

                # 2. Retrieval Pipeline (selected DINOv2-only configuration)
                retrieval_alpha = EVALUATION_RETRIEVAL_CONFIGS[
                    SELECTED_INFERENCE_CONFIG
                ]["alpha"]

                top_results_ret = motif_index_ret.search(
                    temp_path,
                    alpha=retrieval_alpha,
                    top_k=top_k,
                )

            except (ValueError, FileNotFoundError, KeyError) as e:
                st.error(f"Search Engine Error: {e}")
                top_results_ret = None
                classification_result = None

        if top_results_ret is not None and classification_result is not None:
            cls_strategy_desc = (
                f"DINOv2 visual embeddings ({REJECTION_CONFIG['strategy']} K={REJECTION_CONFIG['k']} voting)"
                if REJECTION_CONFIG["alpha"] == 0.0
                else f"hybrid geometric and visual embedding strategy (alpha={REJECTION_CONFIG['alpha']}, {REJECTION_CONFIG['strategy']} K={REJECTION_CONFIG['k']} voting)"
            )

            # --- Classification Verdict Panel ---
            if predicted_class == "unknown":
                st.markdown(
                    """
                    <div class="status-unknown">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#f59e0b" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0; margin-top:2px;">
                            <circle cx="12" cy="12" r="10"></circle>
                            <line x1="12" y1="8" x2="12" y2="12"></line>
                            <line x1="12" y1="16" x2="12.01" y2="16"></line>
                        </svg>
                        <div>No reliable match among currently supported motif classes.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="status-known">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#10b981" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">
                            <circle cx="12" cy="12" r="10"></circle>
                            <path d="m9 12 2 2 4-4"></path>
                        </svg>
                        <span>Predicted Motif Class: {format_class_name(predicted_class)}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Extraction Column View (1:1 aligned containers)
            col1, col2, col3 = st.columns([1, 1, 2])
            with col1:
                with Image.open(temp_path) as q_pil:
                    query_b64 = pil_to_base64(q_pil)
                st.markdown(
                    f"""
                    <div class="query-card">
                        <div class="query-img-box">
                            <img src="{query_b64}" alt="Input Motif" />
                        </div>
                        <p class="query-img-caption">Input Motif</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col2:
                if q_shape_ret:
                    vis = cv2.cvtColor(q_cv, cv2.COLOR_GRAY2BGR)
                    vis[q_shape_ret["edge_mask"] > 0] = (60, 146, 251)
                    edge_b64 = pil_to_base64(Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)))
                else:
                    placeholder = np.full((256, 256, 3), (11, 24, 41), dtype=np.uint8)
                    edge_b64 = pil_to_base64(Image.fromarray(placeholder))
                st.markdown(
                    f"""
                    <div class="query-card">
                        <div class="query-img-box">
                            <img src="{edge_b64}" alt="Extracted Edge Structure" />
                        </div>
                        <p class="query-img-caption">Extracted Edge Structure</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if not q_shape_ret:
                    st.info("No edge structure detected. Visual retrieval is unaffected.")
            with col3:
                st.markdown(
                    f"""
                    <div class="scores-panel">
                        <div class="scores-title">Classification Scores</div>
                        <div class="scores-grid">
                            <div>
                                <div class="score-item-label">Maximum Similarity</div>
                                <div class="score-item-value">{max_sim:.4f}</div>
                                <p class="scores-threshold">Rejection threshold: {threshold_used:.4f}</p>
                            </div>
                            <div>
                                <div class="score-item-label">Voting Agreement</div>
                                <div class="score-item-value">{weight_conf:.4f}</div>
                            </div>
                        </div>
                        <p class="disclaimer-text">Scores are not calibrated probabilities. Classification reflects visual resemblance, not historical or symbolic identity.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            valid_results = top_results_ret

            st.markdown(
                f"""
                <div class="results-section-header">
                    <p class="results-section-title">Visually Similar Artifacts</p>
                    <span class="results-section-count">{len(valid_results)} results</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            for i in range(0, len(valid_results), 4):
                cols = st.columns(4)
                chunk = valid_results[i:i + 4]

                for j, res in enumerate(chunk):
                    with cols[j]:
                        img_src = get_card_image_b64(str(res["path"]))
                        class_label = html.escape(format_class_name(res["class"]))
                        bar_pct = max(0.0, min(100.0, float(res["s_hybrid"]) * 100.0))

                        stem = res["path"].stem
                        if stem in api_metadata:
                            obj_id = stem
                        else:
                            matching_keys = [k for k in api_metadata if stem.startswith(f"{k}_")]
                            obj_id = max(matching_keys, key=len) if matching_keys else stem

                        prov = api_metadata.get(obj_id)

                        if prov:
                            culture_raw = (
                                    prov.get("culture")
                                    or prov.get("country")
                                    or prov.get("source")
                                    or "Unknown culture"
                            )
                            period_raw = (
                                    prov.get("period")
                                    or prov.get("objectDate")
                                    or prov.get("date")
                                    or "Unknown period"
                            )
                            culture_html = html.escape(str(culture_raw))
                            period_html = html.escape(str(period_raw))
                        else:
                            culture_html = html.escape(f"Artifact ID: {obj_id}")
                            period_html = "&nbsp;"

                        st.markdown(
                            f"""
                            <div class="artifact-card">
                                <div class="artifact-img-box">
                                    <img src="{img_src}" alt="{class_label}" />
                                </div>
                                <div class="artifact-class-title" title="{class_label}">{class_label}</div>
                                <div class="artifact-sim-row">
                                    <span class="artifact-sim-label">Visual Similarity</span>
                                    <span class="artifact-sim-value">{res['s_hybrid']:.3f}</span>
                                </div>
                                <div class="artifact-bar-track">
                                    <div class="artifact-bar-fill" style="width: {bar_pct:.1f}%;"></div>
                                </div>
                                <div class="artifact-sub-row">
                                    <span>Shape: {res['s_shape']:.2f}</span>
                                </div>
                                <div class="artifact-culture" title="{culture_html}">{culture_html}</div>
                                <div class="artifact-period" title="{period_html}">{period_html}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
            with st.expander("Methodology & Limitations", expanded=False):
                st.markdown(
                    f"**Classification:** {cls_strategy_desc}."
                )
                st.markdown(
                    "**Retrieval:** Similarity search operates independently "
                    "of the classification outcome."
                )
                st.markdown(
                    "**Limitations:** Classification is based on visual "
                    "features and does not establish historical or symbolic identity."
                )
                st.markdown(
                    "Shape similarity is displayed for reference only and does not affect retrieval ranking."
                )
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
