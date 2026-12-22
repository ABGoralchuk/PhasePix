"""
PhasePix - SEM Phase Analyzer Streamlit Application.
Provides automated Cellpose deep learning segmentation, morphological quantification,
phase classification (air bubbles vs. fat particles), and comparative KDE size distribution.
"""

from typing import Any, Dict, Iterable, List, Optional, Tuple
from pathlib import Path
import base64
from datetime import datetime, timezone
import hashlib
import inspect
import io
import json
import math
import os
import re
import shutil
import subprocess
import time
import zipfile
from xml.etree import ElementTree
from xml.sax.saxutils import escape as xml_escape

# ---------------- CPU THREADING GUARD (v1.7.3) ----------------
# The strict MKL/OpenMP/OpenCV cap only exists for the Windows CPU-only fallback,
# where the oversubscribed pools freeze the backend for 10+ minutes on tiny
# images. On macOS (darwin), Linux and CUDA-enabled Windows machines both helpers
# below are complete no-ops, so OpenCV keeps its multi-threaded bilateralFilter /
# medianBlur / morphology kernels and PyTorch keeps a full-size intra-op pool.
# They still sit above every third-party import because the guarded path (and the
# PHASEPIX_FORCE_THREAD_CAP=1 override) must export OMP_NUM_THREADS /
# MKL_NUM_THREADS before numpy and torch read them at initialisation.
from cpu_thread_guard import apply_cpu_thread_env, apply_opencv_thread_limits  # noqa: E402

# No-op on macOS / CUDA machines (returns the native logical CPU count there);
# logs which threading mode is active.
CPU_THREADS = apply_cpu_thread_env()
# cv2.setNumThreads(0) only on the Windows CPU fallback; same log line reports it.
OPENCV_THREADS = apply_opencv_thread_limits()

import cv2  # noqa: E402  (must follow the CPU thread cap)
import numpy as np
import pandas as pd
from PIL import Image
import tifffile
import streamlit as st
import streamlit.components.v1 as components
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import binary_fill_holes, find_objects


# =============================================================================
# 🔄 ZERO-TOUCH AUTO-UPDATE ON BOOT (v2.0.2)
# =============================================================================
# Lab PCs are distributed on a USB stick and started from a shortcut, so nobody
# may ever be asked to open a terminal.  This block runs BEFORE the heavy
# application modules (``cellpose_model``, ``analyzer``, ``visualizer``) are
# imported: when an update is applied the script reruns and imports the *new*
# files, so a single launch moves the whole installation forward.
#
# Rules that make it safe to run unattended:
#   * it only ever fast-forwards - a checkout with local commits, or with
#     modifications to TRACKED files, is left completely untouched;
#   * ``origin/main`` must be a descendant of ``HEAD`` (``merge-base
#     --is-ancestor``), so ``reset --hard`` can never destroy anyone's work;
#   * ``git fetch`` gets a hard 6 s timeout, so an offline laptop just starts;
#   * locally saved ``*_presets.json`` recipes are parked in memory and written
#     back after the reset, so no calibration is ever lost;
#   * the whole thing is wrapped in ``st.cache_resource`` - it executes exactly
#     once per Streamlit server process, not on every rerun;
#   * ``PHASEPIX_DISABLE_AUTO_UPDATE=1`` switches it off entirely.
APP_REPO_DIR = Path(__file__).resolve().parent
AUTO_UPDATE_TIMEOUT_S = 6
AUTO_UPDATE_PRESET_PATTERNS: Tuple[str, ...] = ("*_presets.json",)


def _find_git_binary(repo_dir: Path) -> Optional[str]:
    """Return the git executable: portable bundle first, then ``PATH``."""
    repo_dir = Path(repo_dir)
    for relative in (
        "../git/cmd/git.exe",  # PhasePix_Portable layout (app/ + git/cmd/)
        "../git/cmd/git",
        "../git/bin/git.exe",
        "../git/bin/git",
    ):
        candidate = (repo_dir / relative).resolve()
        if candidate.is_file():
            return str(candidate)
    return shutil.which("git")


def _build_version_on_disk(repo_dir: Path) -> str:
    """Read ``PHASEPIX_BUILD_VERSION`` from the ``app.py`` currently on disk."""
    try:
        source = (Path(repo_dir) / "app.py").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    match = re.search(r'PHASEPIX_BUILD_VERSION\s*=\s*"([^"]+)"', source)
    return match.group(1) if match else ""


def _format_auto_update_result(result: Dict[str, Any]) -> str:
    """One-line human summary of the boot update, for the server log."""
    return (
        f"[PhasePix] boot auto-update: status={result.get('status')} "
        f"{result.get('from_version') or '?'} -> {result.get('to_version') or '?'}"
        f" | presets kept: {', '.join(result.get('preserved') or []) or 'none'}"
    )


@st.cache_resource(show_spinner=False)
def _auto_self_update_on_boot(
    repo_dir: str,
    timeout_seconds: int = AUTO_UPDATE_TIMEOUT_S,
) -> Dict[str, Any]:
    """Silently fast-forward this checkout to ``origin/main`` (once per process).

    Args:
        repo_dir: Repository root (``app.py``'s folder) as a string, because
            ``st.cache_resource`` hashes the arguments.
        timeout_seconds: Hard limit for every git subprocess (default 6 s), so an
            offline or throttled PC never hangs on startup.

    Returns:
        A dictionary with ``status`` (``"updated"``, ``"up-to-date"``,
        ``"offline"``, ``"diverged"``, ``"dirty-worktree"``, ``"detached-head"``,
        ``"not-a-repository"``, ``"git-missing"``, ``"reset-failed"``,
        ``"disabled"`` or ``"skipped"``), ``updated``, ``branch``,
        ``from_version``, ``to_version``, ``preserved`` and ``detail``.
    """
    result: Dict[str, Any] = {
        "status": "skipped",
        "updated": False,
        "repo_dir": str(repo_dir),
        "branch": "",
        "from_version": "",
        "to_version": "",
        "preserved": [],
        "detail": "",
    }
    if str(os.environ.get("PHASEPIX_DISABLE_AUTO_UPDATE", "")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        result["status"] = "disabled"
        return result

    repo = Path(repo_dir)
    if not (repo / ".git").exists():
        result["status"] = "not-a-repository"
        return result
    git_exe = _find_git_binary(repo)
    if git_exe is None:
        result["status"] = "git-missing"
        return result

    def _git(args: List[str]) -> Optional[subprocess.CompletedProcess]:
        try:
            return subprocess.run(
                [git_exe, "-c", "safe.directory=*", *args],
                cwd=str(repo),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return None

    def _out(completed: Optional[subprocess.CompletedProcess]) -> str:
        if completed is None or completed.returncode != 0:
            return ""
        return (completed.stdout or "").strip()

    probe = _git(["rev-parse", "--is-inside-work-tree"])
    if _out(probe).lower() != "true":
        result["status"] = "not-a-repository"
        result["detail"] = (
            (probe.stderr or "") if probe is not None else ""
        ).strip()[:400]
        return result

    branch = _out(_git(["rev-parse", "--abbrev-ref", "HEAD"]))
    result["branch"] = branch
    if branch in ("", "HEAD"):
        result["status"] = "detached-head"
        return result

    result["from_version"] = _build_version_on_disk(repo)

    # Untracked files (presets, model weights, micrographs) must never block:
    # only modifications to TRACKED files mean "somebody is editing this checkout".
    dirty = _out(_git(["status", "--porcelain", "--untracked-files=no"]))
    if dirty:
        result["status"] = "dirty-worktree"
        result["detail"] = dirty[:400]
        return result

    fetch = _git(["fetch", "--quiet", "origin", "main"])
    if fetch is None or fetch.returncode != 0:
        result["status"] = "offline"
        return result

    local_head = _out(_git(["rev-parse", "HEAD"]))
    remote_head = _out(_git(["rev-parse", "origin/main"])) or _out(
        _git(["rev-parse", "FETCH_HEAD"])
    )
    if not local_head or not remote_head or local_head == remote_head:
        result["status"] = "up-to-date"
        result["to_version"] = result["from_version"]
        return result

    ancestor = _git(["merge-base", "--is-ancestor", "HEAD", "origin/main"])
    if ancestor is None or ancestor.returncode != 0:
        result["status"] = "diverged"
        result["detail"] = (
            "origin/main is not a fast-forward of HEAD (local commits). "
            "Use the sidebar 🔄 button after committing."
        )
        return result

    # Park every locally saved preset/calibration file (the app rewrites them).
    preserved: Dict[str, bytes] = {}
    for pattern in AUTO_UPDATE_PRESET_PATTERNS:
        for candidate in sorted(repo.glob(pattern)):
            if not candidate.is_file():
                continue
            try:
                preserved[candidate.name] = candidate.read_bytes()
            except OSError:
                continue

    reset = _git(["reset", "--hard", "origin/main"])
    if reset is None or reset.returncode != 0:
        result["status"] = "reset-failed"
        result["detail"] = (
            (reset.stderr or "") if reset is not None else ""
        ).strip()[:400]
        return result

    restored: List[str] = []
    for name, payload in preserved.items():
        try:
            (repo / name).write_bytes(payload)
            restored.append(name)
        except OSError:
            continue

    result.update(
        {
            "status": "updated",
            "updated": True,
            "to_version": _build_version_on_disk(repo),
            "preserved": restored,
        }
    )
    return result


# Executed once per server process, before the heavy modules are imported.
AUTO_UPDATE_RESULT: Dict[str, Any] = _auto_self_update_on_boot(str(APP_REPO_DIR))
print(_format_auto_update_result(AUTO_UPDATE_RESULT), flush=True)
if AUTO_UPDATE_RESULT.get("updated"):
    _auto_update_from = str(AUTO_UPDATE_RESULT.get("from_version") or "previous build")
    _auto_update_to = str(AUTO_UPDATE_RESULT.get("to_version") or "latest build")
    # Drop every cached artefact of the previous build and re-execute this very
    # script from disk, so the running session immediately uses the new code.
    st.cache_data.clear()
    try:
        st.cache_resource.clear()
    except Exception:  # noqa: BLE001 - cache clearing must never block the boot
        pass
    try:
        st.session_state["_auto_update_notice"] = (
            f"🔄 **PhasePix updated itself on startup:** {_auto_update_from} → "
            f"**{_auto_update_to}**. No restart and no terminal were needed."
        )
    except Exception:  # noqa: BLE001 - the notice must never block the rerun
        pass
    st.rerun()


# Internal application modules
from cellpose_model import get_cellpose_model, run_inference, get_device, detect_hardware, cached_segment_air_bubbles_auto, cached_segment_fat_in_bubbles_deepscan, cached_segment_crystallized_multiscale, cached_segment_clsm_microspheres, cached_segment_self_shaping_hybrid, smooth_internal_crystals, to_grayscale_2d
from analyzer import (
    extract_metrics,
    compute_shape_descriptors,
    _contour_shape_descriptors,
    classify_self_shaping_morphologies,
    compute_sub_resolution_diagnostics,
    summarize_self_shaping_classes,
    SELF_SHAPING_CLASSES,
    SHAPE_DESCRIPTOR_COLUMNS,
    SHAPE_ML_FEATURES,
    calculate_granulometry_metrics,
    parse_canvas_manual_objects,
    calculate_manual_object_metrics,
    snap_contour_to_edges,
    build_combined_training_mask,
    create_combined_training_mask,
    prepare_cellpose_training_package,
    compute_interfacial_adsorption_metrics,
    compute_matrix_coalescence_metrics,
    build_cluster_size_distribution,
    CONTACT_ANGLE_MODE_INDIVIDUAL,
)
from shape_ml import (
    CURRENT_FEATURE_SCHEMA,
    DEFAULT_SELF_SHAPING_MODELS_DIR,
    SKLEARN_AVAILABLE as SHAPE_ML_AVAILABLE,
    backfill_image_features_in_bank,
    build_class_readiness_table,
    clear_training_bank,
    delete_bank_samples,
    find_images_missing_features,
    get_bank_path,
    get_latest_series_name,
    get_model_path,
    get_verified_ids_for_image,
    list_saved_models,
    load_shape_model_bundle,
    load_training_bank,
    predict_with_shape_model,
    relabel_bank_samples,
    remove_image_from_bank,
    remove_particles_from_bank,
    sample_clean_spheres_for_bank,
    sanitize_model_name,
    summarize_bank_images,
    train_shape_classifier,
    upsert_training_samples,
)
from docx_omml import (
    OMML_GENERATOR_ID,
    build_omml_document_xml,
    parse_markdown_blocks_with_math,
)
from visualizer import (
    classify_by_size,
    plot_single_phase_distribution,
    compute_phase_histogram_table,
    compute_histogram_plot_table,
    build_coordination_plot_table,
    plot_cluster_size_distribution,
    plot_shape_composition,
    render_single_particle_crop,
    render_shape_qc_contact_sheet,
    clean_adsorbed_globule_table,
    PALETTE_COLORS,
    SELF_SHAPING_RGB,
    SELF_SHAPING_UNCLASSIFIED_RGB,
    render_self_shaping_lut_overlay,
    apply_footer_dimming,
    create_mask_overlay,
    render_selected_bubbles_inspection_overlay,
    render_coalescence_network_overlay,
    GLOBULE_ROLE_INTERIOR,
    GLOBULE_ROLE_CORONA,
)
from scale_detector import detect_scale_bar_pixels, detect_scale_bar

# Drawable canvas used by the "Manual Correction" tab. On the pinned Streamlit
# 1.39 this widget is fully native: `streamlit.elements.image.image_to_url` still
# exists with the positional signature the component expects, so the background
# micrograph is served through Streamlit's own MediaFileManager - no patching.
from streamlit_drawable_canvas import st_canvas


@st.cache_resource(show_spinner=False)
def get_cached_shape_ml_bundle(model_path: str, file_mtime: float) -> dict:
    """Load and cache a Few-Shot ``.joblib`` shape model bundle keyed by path and mtime."""
    _ = float(file_mtime)
    return load_shape_model_bundle(model_path)


def _sync_ss_outline_from_sidebar() -> None:
    val = bool(st.session_state.get("ss_outline_only_spheres_sidebar", False))
    st.session_state["ss_outline_only_spheres"] = val
    st.session_state["ss_outline_only_spheres_canvas"] = val


def _sync_ss_outline_from_canvas() -> None:
    val = bool(st.session_state.get("ss_outline_only_spheres_canvas", False))
    st.session_state["ss_outline_only_spheres"] = val
    st.session_state["ss_outline_only_spheres_sidebar"] = val


def _sync_ss_series_from_studio() -> None:
    val = str(st.session_state.get("ss_ml_studio_series_input", "") or "").strip()
    if val:
        st.session_state["ss_ml_active_series_name"] = val


def _attach_missing_shape_features(
    sub_df: pd.DataFrame,
    active_manual_polygons: list,
    pixel_to_um_ratio: float,
) -> pd.DataFrame:
    """Populate missing ``SHAPE_ML_FEATURES`` for manual polygons before bank upsert."""
    if sub_df is None or sub_df.empty:
        return sub_df
    work = sub_df.copy()
    poly_map = {
        int(mp["id"]): np.asarray(mp["points"], dtype=np.float32)
        for mp in (active_manual_polygons or ())
        if isinstance(mp, dict) and mp.get("id") is not None and mp.get("points") is not None
    }
    if not poly_map:
        return work
    ratio = float(pixel_to_um_ratio) if float(pixel_to_um_ratio) > 0 else 1.0
    for ridx, rrow in work.iterrows():
        if any(f not in work.columns or pd.isna(rrow.get(f)) for f in SHAPE_ML_FEATURES):
            pts_h = poly_map.get(int(rrow["id"]))
            if pts_h is not None and pts_h.ndim == 2 and pts_h.shape[0] >= 3:
                d_h = _contour_shape_descriptors(
                    pts_h,
                    area_px_fallback=float(rrow.get("area_um2", 0.0)) / max(ratio ** 2, 1e-12),
                    pixel_to_um_ratio=ratio,
                )
                for dk, dv in d_h.items():
                    work.loc[ridx, dk] = dv
    return work


def _save_manual_canvas_edits_to_bank(
    classified_df: pd.DataFrame,
    manual_items_key: str,
    active_manual_polygons: list,
    pixel_to_um_ratio: float,
    bank_path: Path,
    image_name: str,
) -> Tuple[int, int]:
    """Save manually reclassified or drawn particles on the current image to ``bank_path``."""
    ov_ids = {int(k) for k in (st.session_state.get("manual_phase_overrides") or {}).keys()}
    drawn_ids = {
        int(it["id"])
        for it in st.session_state.get(manual_items_key, [])
        if isinstance(it, dict) and it.get("id") is not None
    }
    corr_ids = ov_ids | drawn_ids
    if not corr_ids or classified_df.empty:
        return 0, len(load_training_bank(bank_path))
    corr_sub = classified_df[classified_df["id"].isin(corr_ids)].copy()
    if corr_sub.empty:
        return 0, len(load_training_bank(bank_path))
    corr_sub = _attach_missing_shape_features(
        corr_sub, active_manual_polygons, pixel_to_um_ratio
    )
    corr_sub["label"] = corr_sub["phase_class"]
    updated_bank, n_up = upsert_training_samples(
        bank_path, image_name, corr_sub, label_col="label"
    )
    return int(n_up), int(len(updated_bank))


def safe_st_canvas(**kwargs):
    """Call ``st_canvas`` while tolerating keyword changes across releases.

    Only unsupported keyword *names* are removed (``display_toolbar`` is the one
    that differs between streams of the component). Every value - in particular
    ``background_image``, which stays the untouched PIL image handed in by the
    caller - is forwarded exactly as supplied, so Streamlit keeps encoding the
    micrograph natively through ``image_to_url``.
    """
    cleaned_kwargs = dict(kwargs)
    try:
        parameters = inspect.signature(st_canvas).parameters
    except (TypeError, ValueError):
        parameters = {}
    accepts_var_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    if parameters and not accepts_var_kwargs:
        cleaned_kwargs = {
            name: value
            for name, value in cleaned_kwargs.items()
            if name in parameters
        }
    for _ in range(4):
        try:
            return st_canvas(**cleaned_kwargs)
        except TypeError as exc:
            match = re.search(r"unexpected keyword argument '([^']+)'", str(exc))
            if not match or match.group(1) not in cleaned_kwargs:
                raise
            cleaned_kwargs.pop(match.group(1))
    return st_canvas(**cleaned_kwargs)


# Streamlit 1.39 sizes images with ``use_column_width``; 1.40 renamed it to
# ``use_container_width`` for ``st.image``. Detect the supported keyword once so
# every ``st.image`` call below renders full-width on both APIs.
try:
    _FULL_WIDTH_IMAGE_KWARGS = (
        {"use_container_width": True}
        if "use_container_width" in inspect.signature(st.image).parameters
        else {"use_column_width": True}
    )
except (TypeError, ValueError):
    _FULL_WIDTH_IMAGE_KWARGS = {"use_column_width": True}


# ---------------- LIGHT MICROSCOPY CALIBRATION PRESETS ----------------
# Laboratory-validated objective coefficients for transmitted-light micrographs.
# Stored values: um_per_px (physical size of one pixel) and the reference
# stage-micrometer / scale-bar geometry used to derive it.
DEFAULT_LIGHT_OBJECTIVES = {
    "10x Objective": {"um_per_px": 0.72098, "scale_bar_um": 10.0, "scale_bar_px": 13.87},
    "10x + 1.6x Objective": {"um_per_px": 0.45998, "scale_bar_um": 10.0, "scale_bar_px": 21.74},
    "20x Objective": {"um_per_px": 0.35348, "scale_bar_um": 10.0, "scale_bar_px": 28.29},
    "20x + 1.6x Objective": {"um_per_px": 0.22989, "scale_bar_um": 10.0, "scale_bar_px": 43.50},
    "40x Objective": {"um_per_px": 0.17915, "scale_bar_um": 10.0, "scale_bar_px": 55.82},
    "40x + 1.6x Objective": {"um_per_px": 0.11662, "scale_bar_um": 10.0, "scale_bar_px": 85.75},
    "63x Objective": {"um_per_px": 0.11424, "scale_bar_um": 10.0, "scale_bar_px": 87.54},
    "63x + 1.6x Objective": {"um_per_px": 0.07420, "scale_bar_um": 10.0, "scale_bar_px": 134.77},
    "100x Objective": {"um_per_px": 0.07149, "scale_bar_um": 10.0, "scale_bar_px": 139.87},
    "100x + 1.6x Objective": {"um_per_px": 0.04667, "scale_bar_um": 10.0, "scale_bar_px": 214.28},
    "Custom Calibration": {"um_per_px": 0.200, "scale_bar_um": 10.0, "scale_bar_px": 50.0},
}

LIGHT_PRESETS_FILE = "light_calibration_presets.json"
# Resolve relative to the application root so presets survive any working directory.
LIGHT_PRESETS_PATH = Path(__file__).resolve().parent / LIGHT_PRESETS_FILE


def load_light_presets() -> dict:
    """
    Load light-microscopy objective presets from ``light_calibration_presets.json``.

    Defaults are always available; any user-saved / edited entries found in the
    JSON file override their built-in counterparts. Malformed entries or a
    corrupted file fall back silently to the built-in defaults so the UI never
    breaks during a session.

    Returns:
        dict: Mapping ``objective name -> {"um_per_px", "scale_bar_um", "scale_bar_px"}``.
    """
    presets = {name: dict(values) for name, values in DEFAULT_LIGHT_OBJECTIVES.items()}

    try:
        if LIGHT_PRESETS_PATH.exists():
            with open(LIGHT_PRESETS_PATH, "r", encoding="utf-8") as fh:
                stored = json.load(fh)
            if isinstance(stored, dict):
                for name, values in stored.items():
                    if not isinstance(values, dict):
                        continue
                    try:
                        um_per_px = float(values.get("um_per_px"))
                        scale_bar_um = float(values.get("scale_bar_um", 10.0))
                        scale_bar_px = float(values.get("scale_bar_px", 10.0 / um_per_px))
                    except (TypeError, ValueError, ZeroDivisionError):
                        continue
                    if um_per_px <= 0 or scale_bar_um <= 0 or scale_bar_px <= 0:
                        continue
                    presets[str(name)] = {
                        "um_per_px": um_per_px,
                        "scale_bar_um": scale_bar_um,
                        "scale_bar_px": scale_bar_px,
                    }
    except (OSError, json.JSONDecodeError):
        # Corrupted / unreadable file: keep the in-memory defaults.
        pass

    if "Custom Calibration" not in presets:
        presets["Custom Calibration"] = dict(DEFAULT_LIGHT_OBJECTIVES["Custom Calibration"])

    return presets


def save_light_presets(presets: dict) -> None:
    """
    Persist light-microscopy objective presets to ``light_calibration_presets.json``.

    Args:
        presets: Mapping ``objective name -> {"um_per_px", "scale_bar_um", "scale_bar_px"}``.

    Raises:
        OSError: If the JSON file cannot be written (caller surfaces the message in the UI).
    """
    with open(LIGHT_PRESETS_PATH, "w", encoding="utf-8") as fh:
        json.dump(presets, fh, indent=2, ensure_ascii=False)


# ---------------- CONFOCAL (CLSM) CALIBRATION PRESETS ----------------
# Laboratory-validated objective coefficients for confocal laser scanning
# micrographs (🔦 Confocal Fluorescence). Stored values mirror the Light block:
# um_per_px (physical size of one pixel) plus the reference scale-bar geometry
# used to derive it. 20x (0.799 µm/px) and 63x (0.099 µm/px) are the exact lab
# calibrations; the remaining objectives are placeholders until calibrated.
DEFAULT_CLSM_OBJECTIVES = {
    "10x CLSM Objective (400×400)": {
        "um_per_px": 1.59800,
        "scale_bar_um": 50.0,
        "scale_bar_px": 31.29,
    },
    "20x CLSM Objective (400×400)": {
        "um_per_px": 0.79900,
        "scale_bar_um": 50.0,
        "scale_bar_px": 62.58,
    },
    "40x CLSM Objective": {
        "um_per_px": 0.39950,
        "scale_bar_um": 20.0,
        "scale_bar_px": 50.06,
    },
    "63x CLSM Objective (1024×1024)": {
        "um_per_px": 0.09900,
        "scale_bar_um": 10.0,
        "scale_bar_px": 101.01,
    },
    "100x CLSM Objective": {
        "um_per_px": 0.06200,
        "scale_bar_um": 10.0,
        "scale_bar_px": 161.29,
    },
    "Custom CLSM Calibration": {
        "um_per_px": 0.79900,
        "scale_bar_um": 50.0,
        "scale_bar_px": 62.58,
    },
}

CLSM_PRESETS_FILE = "clsm_calibration_presets.json"
# Resolve relative to the application root so presets survive any working directory.
CLSM_PRESETS_PATH = Path(__file__).resolve().parent / CLSM_PRESETS_FILE

# Dispersed phase offered by Section 4 in Confocal Fluorescence mode (single
# st.radio option, matching the SEM "Sample Type" / Light style).
CLSM_DISPERSED_SYSTEM = "🟣 Colloidal Microspheres & Aggregates (Silica)"
# 20x CLSM frames are dominated by 5-10 µm silica spheres, so the AI target scale
# defaults to 8 µm (≈ 10 px at 0.799 µm/px) instead of the old 14 µm.
CLSM_DEFAULT_MICROSPHERE_UM = 8.0
# Dedicated dispersed phase for Confocal Fluorescence.  Everything downstream
# (tables, charts, manual correction, manifest) keys off this single name, so a
# CLSM session can never be mistaken for a fat/emulsion analysis.
CLSM_PHASE_KEY = "silica"
CLSM_PHASE_LABEL = "Silica"
# Vivid sky-cyan / azure silica fill.  On a CLSM composite (Snap-22.tif) the matrix
# is bright green and the fluorescent shells are magenta, so the old amber-gold
# silica blended with both hues into a muddy brownish tone.  Sky-cyan is the
# complementary pole of magenta and never occurs in the green matrix, so every
# microsphere stays unmistakable against both channels.
CLSM_PHASE_COLOR = (0, 200, 255)         # vivid sky-cyan / azure fill
CLSM_PHASE_EDGE_COLOR = (130, 240, 255)  # crisp bright ice-blue sphere boundary
# Bright lemon-yellow replaces the SEM lime-green Unclassified: a CLSM composite has
# a bright GREEN matrix, so green highlights are invisible there - and the new
# cyan/blue silica spheres need an Unclassified hue that can never be confused
# with them (nor with the green matrix).
CLSM_UNCLASSIFIED_COLOR = (255, 230, 0)  # bright lemon-yellow

# ---------------------------------------------------------------------------
# CLSM image backdrop (what the analyst sees UNDER the masks)
# ---------------------------------------------------------------------------
# A composite CLSM frame is already a two-channel physics sandwich:
#   * ``rgb[:, :, 1]`` (G) is the c1 NEGATIVE-CONTRAST MATRIX - a bright grey
#     continuous phase with dark silica cores, i.e. the crispest possible backdrop
#     for a cyan overlay;
#   * ``max(rgb[:, :, 0], rgb[:, :, 2])`` (R/B) is the c0 fluorescent SHELL channel,
#     which isolates the magenta silica rims.
# Exposing both as grayscale backdrops lets the analyst switch diagnostic views
# without re-acquiring the sample.
CLSM_BACKDROP_COMPOSITE = "🎨 Composite Color (RGB)"
CLSM_BACKDROP_C1 = "⚫ Grayscale c1 (Matrix — Best Contrast)"
CLSM_BACKDROP_C0 = "⚪ Grayscale c0 (Shell Rings)"
CLSM_BACKDROP_OPTIONS: Tuple[str, ...] = (
    CLSM_BACKDROP_COMPOSITE,
    CLSM_BACKDROP_C1,
    CLSM_BACKDROP_C0,
)
# One canonical session-state slot: the Sidebar Section 6 radio is the ONLY place
# the backdrop can be changed, and every view (Dashboard overlay / raw / ruler /
# PNG exports, Cluster network map) reads this slot.
CLSM_BACKDROP_STATE_KEY = "clsm_backdrop_mode"
# Widget key of that single selector (kept in one place so nothing can drift).
CLSM_BACKDROP_WIDGET_KEY = "clsm_backdrop_radio_sidebar"


def _clsm_backdrop_widget_key(location_key: str = "sidebar") -> str:
    """Return the widget key of the CLSM backdrop radio (the Sidebar copy)."""
    if location_key == "sidebar":
        return CLSM_BACKDROP_WIDGET_KEY
    return f"clsm_backdrop_radio_{location_key}"


def _on_clsm_backdrop_change(source_widget_key: str) -> None:
    """
    Publish the backdrop chosen in the Sidebar radio to the whole session.

    Streamlit runs ``on_change`` callbacks BEFORE the script body is re-executed, so
    ``base_display_img`` - which is built far below the sidebar, after the whole
    Section 1-6 block - already sees the new mode on that very same run. That is why
    no ``st.rerun()`` and no widget-state juggling are needed: this callback only
    writes :data:`CLSM_BACKDROP_STATE_KEY`.

    Args:
        source_widget_key: Key of the radio that fired the change.
    """
    chosen = st.session_state.get(source_widget_key)
    if chosen in CLSM_BACKDROP_OPTIONS:
        st.session_state[CLSM_BACKDROP_STATE_KEY] = chosen


def extract_clsm_backdrop_rgb(color_img: Optional[np.ndarray], backdrop_mode: str) -> Optional[np.ndarray]:
    """
    Build the RGB backdrop shown under the CLSM overlay from one colour frame.

    The composite CLSM TIFF already carries both acquisition channels, so the
    grayscale backdrops are derived analytically (never estimated):

    * ``⚫ Grayscale c1`` -> green channel ``color_img[:, :, 1]`` (negative-contrast
      matrix: dark silica spheres on a bright grey field);
    * ``⚪ Grayscale c0`` -> ``max(R, B)`` (fluorescent magenta shell rings);
    * ``🎨 Composite Color`` -> the frame untouched, so the true acquisition hues
      survive.

    Args:
        color_img: Decoded micrograph - ``(H, W, 3)`` RGB colour frame, a 2D plane,
            or ``None`` when no image is loaded.
        backdrop_mode: One of :data:`CLSM_BACKDROP_OPTIONS` (matched by its leading
            emoji so a reworded label keeps working).

    Returns:
        Optional[np.ndarray]: ``(H, W, 3)`` RGB uint8 backdrop, or ``None`` when no
        image was supplied.
    """
    if color_img is None:
        return None
    arr = np.asarray(color_img)

    # Already a single intensity plane: every backdrop mode looks identical.
    if arr.ndim == 2:
        return np.repeat(arr[:, :, None], 3, axis=2)

    if arr.ndim != 3:
        return arr
    if arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=2)

    mode = str(backdrop_mode or "").strip()
    if mode.startswith("⚫"):
        plane = arr[:, :, 1]                      # c1 negative-contrast matrix
    elif mode.startswith("⚪"):
        plane = np.maximum(arr[:, :, 0], arr[:, :, 2])  # c0 fluorescent shells
    else:
        return np.ascontiguousarray(arr[:, :, :3])      # composite acquisition
    return np.repeat(np.ascontiguousarray(plane)[:, :, None], 3, axis=2)


def clsm_backdrop_selector(location_key: str = "sidebar") -> str:
    """
    Render the single ``🖼️ CLSM Image Backdrop`` radio and return the active mode.

    The control lives ONLY in Sidebar Section 6 ("Visualization Settings") - the
    Dashboard and Cluster & Coalescence tabs deliberately expose no duplicate, they
    simply follow :data:`CLSM_BACKDROP_STATE_KEY`. :func:`_on_clsm_backdrop_change`
    republishes every click BEFORE the script body runs, so ``base_display_img`` and
    the exports downstream always render the freshly chosen channel.

    Args:
        location_key: Widget-key suffix; defaults to the sidebar copy
            (``"clsm_backdrop_radio_sidebar"``).

    Returns:
        str: The backdrop mode currently in force.
    """
    widget_key = _clsm_backdrop_widget_key(location_key)
    current = str(
        st.session_state.get(CLSM_BACKDROP_STATE_KEY, CLSM_BACKDROP_COMPOSITE)
    )
    if current not in CLSM_BACKDROP_OPTIONS:
        current = CLSM_BACKDROP_COMPOSITE

    # Publish the canonical value on the very first CLSM render so every consumer
    # (base_display_img, the exports) reads an explicit mode. This only runs when the
    # slot is missing / invalid - a value written by _on_clsm_backdrop_change is
    # already valid and is therefore never touched.
    if st.session_state.get(CLSM_BACKDROP_STATE_KEY) not in CLSM_BACKDROP_OPTIONS:
        st.session_state[CLSM_BACKDROP_STATE_KEY] = current

    # Seed the widget ONLY once (or after an invalid value): a valid value is either
    # the fresh click that triggered this rerun or the previously stored choice, and
    # overwriting it here is what used to snap the radio back to Composite Color.
    if st.session_state.get(widget_key) not in CLSM_BACKDROP_OPTIONS:
        st.session_state[widget_key] = current

    st.radio(
        "🖼️ CLSM Image Backdrop",
        options=list(CLSM_BACKDROP_OPTIONS),
        index=CLSM_BACKDROP_OPTIONS.index(current),
        horizontal=True,
        key=widget_key,
        on_change=_on_clsm_backdrop_change,
        args=(widget_key,),
        help=(
            "Background under the overlay, the Raw Micrograph view, the Interactive "
            "Ruler, the PNG exports and the Coalescence Network Map. **Composite "
            "Color** keeps the true green-matrix / magenta-shell acquisition; "
            "**Grayscale c1** shows the matrix channel (G) where the silica spheres "
            "are dark and maximally crisp; **Grayscale c0** shows the fluorescent "
            "shell channel (max(R, B))."
        ),
    )
    return current


def load_clsm_presets() -> dict:
    """
    Load confocal objective presets from ``clsm_calibration_presets.json``.

    Defaults are always available; any user-saved / edited entries found in the
    JSON file override their built-in counterparts. Malformed entries or a
    corrupted file fall back silently to the built-in defaults so the UI never
    breaks during a session.

    Returns:
        dict: Mapping ``objective name -> {"um_per_px", "scale_bar_um", "scale_bar_px"}``.
    """
    presets = {name: dict(values) for name, values in DEFAULT_CLSM_OBJECTIVES.items()}

    try:
        if CLSM_PRESETS_PATH.exists():
            with open(CLSM_PRESETS_PATH, "r", encoding="utf-8") as fh:
                stored = json.load(fh)
            if isinstance(stored, dict):
                for name, values in stored.items():
                    if not isinstance(values, dict):
                        continue
                    try:
                        um_per_px = float(values.get("um_per_px"))
                        scale_bar_um = float(values.get("scale_bar_um", 50.0))
                        scale_bar_px = float(values.get("scale_bar_px", 50.0 / um_per_px))
                    except (TypeError, ValueError, ZeroDivisionError):
                        continue
                    if um_per_px <= 0 or scale_bar_um <= 0 or scale_bar_px <= 0:
                        continue
                    presets[str(name)] = {
                        "um_per_px": um_per_px,
                        "scale_bar_um": scale_bar_um,
                        "scale_bar_px": scale_bar_px,
                    }
    except (OSError, json.JSONDecodeError):
        # Corrupted / unreadable file: keep the in-memory defaults.
        pass

    if "Custom CLSM Calibration" not in presets:
        presets["Custom CLSM Calibration"] = dict(
            DEFAULT_CLSM_OBJECTIVES["Custom CLSM Calibration"]
        )

    return presets


def save_clsm_presets(presets: dict) -> None:
    """
    Persist confocal objective presets to ``clsm_calibration_presets.json``.

    Args:
        presets: Mapping ``objective name -> {"um_per_px", "scale_bar_um", "scale_bar_px"}``.

    Raises:
        OSError: If the JSON file cannot be written (caller surfaces the message in the UI).
    """
    with open(CLSM_PRESETS_PATH, "w", encoding="utf-8") as fh:
        json.dump(presets, fh, indent=2, ensure_ascii=False)


# ---------------- AI PARAMETER ADVISOR + CUSTOM PARAMETER PRESETS ----------------
PARAMETER_PRESETS_FILE = "parameter_presets.json"
# Resolve relative to the application root so student recipes survive any cwd.
PARAMETER_PRESETS_PATH = Path(__file__).resolve().parent / PARAMETER_PRESETS_FILE

SEM_FOCUS_AIR = "🫧 Air Bubbles Only (Fast & Precise)"
SEM_FOCUS_TWO_PASS = "🫧+🟠 Both Air Bubbles & Fat Particles (Two-Pass)"
LIGHT_PROFILE_LIQUID = "💧 Liquid Fat (Smooth Globules)"
LIGHT_PROFILE_CRYSTALLIZED = "❄️ Crystallized Fat (Textured / Internal Crystals)"
LIGHT_PROFILE_SELF_SHAPING = "🔷 Self-Shaping Emulsion (Geometric Shapes)"

# ---------------- MANUAL CORRECTION: selection methods (v1.7.6) ----------------
# Short labels keep all four options on one row; every downstream branch keys off
# the leading emoji/prefix, so shortening them is behaviour-preserving.
MANUAL_MODE_SMART_BOX = "📦 AI Smart Box (SAM)"
MANUAL_MODE_RECLASSIFY = "🎨 Click to Reclassify (Group Click)"
MANUAL_MODE_EXACT = "📐 Exact Smooth Curve (Points)"
MANUAL_MODE_ONE_CLICK = "🪄 1-Click Dark Pore"
MANUAL_SELECTION_METHODS = [
    MANUAL_MODE_SMART_BOX,
    MANUAL_MODE_RECLASSIFY,
    MANUAL_MODE_EXACT,
    MANUAL_MODE_ONE_CLICK,
]
MANUAL_MODE_WIDGET_KEY = "manual_assist_mode"

# Pickering corona capture: a globule counts as corona-adsorbed when at least this
# fraction of its own segmented area overlaps the dilated bubble-rim band. Matches
# ``analyzer._CORONA_OVERLAP_MIN`` so classification and interfacial metrics agree.
CORONA_OVERLAP_MIN = 0.15
# Canonical ``👑 Corona Rim Capture Distance (µm)`` default (1.2 µm rim band).
CORONA_CAPTURE_UM_DEFAULT = 1.2
# Canonical ``👑 Corona Fat Min Circularity`` default. A Pickering corona globule is a
# compact, roundish fat globule sitting on the fractured rim; elongated rim-wall shards
# are freeze-fracture debris, so they are rejected below this circularity (0.30 is the
# permissive floor, 0.60 the scientifically sensible default).
CORONA_MIN_CIRCULARITY_DEFAULT = 0.60
# Pure bright lemon-yellow used for ``corona_fat`` everywhere in the UI
# (RGB 255, 242, 32 / #FFF220) with a warm golden-amber edge (255, 190, 0) — an
# unmistakably yellow shade, so it can never clash with the lime-green Unclassified
# underlay (50, 205, 50); lighter than the interior adsorbed_fat honey-gold
# (230, 175, 0) and the matrix fat (255, 165, 0).
CORONA_FAT_RGB = (255, 242, 32)
# Smallest rim band even at 0 µm: absorbs the anti-aliased edge of the air contour.
CORONA_PX_FLOOR = 2

# ---- 🛡️ Interfacial Analytics: locked methodology labels (v1.8.0) --------------
# Two globule populations, two surfaces — no user-selectable recipes any more:
#   * interior crater globules (is_corona_globule == False) → Surface Coverage (%)
#     + Packing Density (glob/µm²) inside the bubble area Ω_b,
#   * corona rim globules (is_corona_globule == True)       → θ_i = arcsin(L_c,i / D_i)
#     + Rim Coverage (%) along the equatorial rim band.
# The labels below are rendered as read-only captions so the protocol names the exact
# recipe that produced the exported numbers.
CONTACT_ANGLE_MODE_INDIVIDUAL_LABEL = (
    "👑 Individual Corona Globule Size (True Profile — Locked)"
)
INTERFACIAL_COVERAGE_SCOPE_LABEL = "🧪 Interior Crater Globules Only"
INTERFACIAL_THETA_SCOPE_LABEL = "👑 Corona Rim Globules Only"

# ---- 🔬 Interfacial inspection modes (v1.8.0) ----------------------------------
# The former D_ref radio is gone; in its place the researcher switches which globule
# population the overlay / crop inspector visualises, because the two populations are
# measured on two different surfaces of the freeze-fractured bubble.
INSPECTION_MODE_COVERAGE_LABEL = (
    "🫧 Surface Coverage Mode (Interior Crater Globules)"
)
INSPECTION_MODE_THETA_LABEL = (
    "👑 Contact Angle θ Mode (Equatorial Corona Globules)"
)
INSPECTION_MODE_LABELS = (
    INSPECTION_MODE_COVERAGE_LABEL,
    INSPECTION_MODE_THETA_LABEL,
)


def theta_exclusion_state_key(image_name: str) -> str:
    """Session-state key holding the particle ids excluded from theta for one image."""
    return f"theta_excluded_particle_ids_{image_name}"


def theta_exclusion_rev_key(image_name: str) -> str:
    """Session-state key holding the data-editor revision of the theta exclusions."""
    return f"theta_exclusion_rev_{image_name}"


def get_theta_excluded_ids(image_name: str) -> set:
    """Return the persistent, per-image set of particle ids excluded from theta."""
    stored = st.session_state.get(theta_exclusion_state_key(image_name), set())
    if isinstance(stored, (set, list, tuple, frozenset)):
        try:
            return {int(value) for value in stored}
        except (TypeError, ValueError):
            return set()
    return set()


# ---------------- INTERACTIVE ADSORBED-GLOBULE TABLE ACTIONS ----------------
# Action selector of the ``🟡 Adsorbed Globule Detail`` data editor. Beyond keeping or
# deleting a particle, the researcher can now switch it between the three fat populations
# straight from the table: equatorial corona (`corona_fat`), interior crater adsorbed
# (`adsorbed_fat`) and free matrix fat (`fat_particles`).
ADSORBED_DETAIL_ACTION_KEEP = "Keep"
ADSORBED_DETAIL_ACTION_CORONA = "Move to Corona Fat"
ADSORBED_DETAIL_ACTION_INTERIOR = "Move to Interior Adsorbed"
ADSORBED_DETAIL_ACTION_MOVE = "Move to Matrix Fat"
ADSORBED_DETAIL_ACTION_DELETE = "Delete"
ADSORBED_DETAIL_ACTIONS = (
    ADSORBED_DETAIL_ACTION_KEEP,
    ADSORBED_DETAIL_ACTION_CORONA,
    ADSORBED_DETAIL_ACTION_INTERIOR,
    ADSORBED_DETAIL_ACTION_MOVE,
    ADSORBED_DETAIL_ACTION_DELETE,
)


def adsorbed_detail_column_config() -> dict:
    """Column configuration of the interactive ``🟡 Adsorbed Globule Detail`` editor.

    The first four columns are the action surface: ``Particle ID`` and ``Bubble ID`` are
    read-only identifiers, ``Excluded from θ`` is the editable checkbox that feeds the
    θ statistics and ``Action`` is the tri-state selector committed by
    ``✅ Apply Changes``. Every remaining column keeps the default numeric rendering of
    :func:`visualizer.clean_adsorbed_globule_table`.

    Returns:
        dict: ``st.data_editor`` ``column_config`` mapping.
    """
    return {
        "Particle ID": st.column_config.NumberColumn(
            "Particle ID",
            help="Read-only: particle ID of this globule.",
            format="%d",
        ),
        "Bubble ID": st.column_config.NumberColumn(
            "Bubble ID",
            help="Read-only: parent bubble of this globule.",
            format="%d",
        ),
        "Excluded from θ": st.column_config.CheckboxColumn(
            "Excluded from θ",
            help=(
                "Tick to drop this **corona rim globule** from every θ statistic "
                "(histogram and mean; Rim Coverage is unaffected). Interior crater "
                "globules carry no θ and are always inert."
            ),
            default=False,
        ),
        "Action": st.column_config.SelectboxColumn(
            "Action",
            help=(
                "**Keep** = unchanged · **Move to Corona Fat** = reclassify this "
                "particle as an equatorial corona rim globule (`corona_fat`, pure "
                "lemon-yellow) · **Move to Interior Adsorbed** = reclassify it as an "
                "interior crater globule (`adsorbed_fat`, warm gold) · **Move to Matrix "
                "Fat** = reclassify it as free matrix fat (`fat_particles`) · **Delete** "
                "= drop the particle from every downstream statistic."
            ),
            options=list(ADSORBED_DETAIL_ACTIONS),
            required=True,
            default=ADSORBED_DETAIL_ACTION_KEEP,
        ),
    }


def set_theta_excluded_ids(image_name: str, new_ids) -> None:
    """Persist the excluded-from-theta ids and bump the crop-editor revision.

    Bumping the revision changes the ``st.data_editor`` widget key, so the next run
    rebuilds the checkbox column from the freshly stored exclusions instead of
    replaying the widget's own (now stale) edit deltas.
    """
    cleaned = set()
    for value in new_ids or ():
        try:
            cleaned.add(int(value))
        except (TypeError, ValueError):
            continue
    st.session_state[theta_exclusion_state_key(image_name)] = cleaned
    st.session_state[theta_exclusion_rev_key(image_name)] = (
        int(st.session_state.get(theta_exclusion_rev_key(image_name), 0) or 0) + 1
    )


def apply_adsorbed_globule_detail_changes(
    image_name: str,
    baseline_table: pd.DataFrame,
    edited_table: pd.DataFrame,
    corona_particle_ids,
) -> dict:
    """Commit the edits of the ``🟡 Adsorbed Globule Detail`` data editor.

    Each row of that editor exposes the researcher controls, applied in this order:

    * ``Excluded from θ`` — only rows whose checkbox actually flipped are merged into
      the image-wide ``theta_excluded_particle_ids_{image_name}`` set (exclusions of
      other images / bubbles are preserved). Only corona rim globules may enter or leave
      the set, because interior crater globules never carry a θ. The revision counter is
      bumped through :func:`set_theta_excluded_ids`, so the editor rebuilds from the
      freshly stored state on the next run.
    * ``Move to Corona Fat`` — writes ``manual_phase_overrides[particle_id] =
      "corona_fat"`` so the globule becomes an equatorial Pickering rim globule
      (pure lemon-yellow, feeds the corona / θ population).
    * ``Move to Interior Adsorbed`` — writes ``manual_phase_overrides[particle_id] =
      "adsorbed_fat"`` so the globule becomes an interior crater globule (warm gold,
      feeds Surface Coverage / Packing Density).
    * ``Move to Matrix Fat`` — writes ``manual_phase_overrides[particle_id] =
      "fat_particles"`` so the globule is reclassified as free matrix fat.
    * ``Delete`` — adds the particle to ``interactive_excluded_ids`` so it drops out of
      every downstream statistic.

    Manual overrides are authoritative: an explicit move always wins over the automatic
    corona promotion (see :func:`_promote_corona_rim_globules`).

    Args:
        image_name: Source image name (scopes the θ exclusion session state).
        baseline_table: Table exactly as rendered (its ``Excluded from θ`` column holds
            the current state used as the "before" reference).
        edited_table: Table returned by ``st.data_editor``.
        corona_particle_ids: Iterable of particle ids that are corona rim globules and
            therefore eligible for θ exclusions.

    Returns:
        dict: Counts ``{"theta": int, "corona": int, "interior": int, "moved": int,
        "deleted": int}`` of applied edits.
    """
    summary = {
        "theta": 0,
        "corona": 0,
        "interior": 0,
        "moved": 0,
        "deleted": 0,
    }
    if not isinstance(edited_table, pd.DataFrame) or edited_table.empty:
        return summary

    eligible_ids = set()
    for value in corona_particle_ids or ():
        try:
            eligible_ids.add(int(value))
        except (TypeError, ValueError):
            continue

    baseline_flags: dict = {}
    if isinstance(baseline_table, pd.DataFrame) and not baseline_table.empty:
        base_ids = pd.to_numeric(
            baseline_table.get("Particle ID", pd.Series(dtype=float)), errors="coerce"
        ).tolist()
        base_theta = baseline_table.get(
            "Excluded from θ", pd.Series(False, index=baseline_table.index)
        ).tolist()
        for raw_id, flag in zip(base_ids, base_theta):
            if pd.isna(raw_id):
                continue
            baseline_flags[int(raw_id)] = bool(flag) if pd.notna(flag) else False

    edited_ids = pd.to_numeric(
        edited_table.get("Particle ID", pd.Series(dtype=float)), errors="coerce"
    ).tolist()
    edited_theta = edited_table.get(
        "Excluded from θ", pd.Series(False, index=edited_table.index)
    ).tolist()
    edited_actions = edited_table.get(
        "Action", pd.Series(ADSORBED_DETAIL_ACTION_KEEP, index=edited_table.index)
    ).tolist()

    new_excluded_ids = get_theta_excluded_ids(image_name)
    theta_changes = 0
    corona_override_ids: list[int] = []
    interior_override_ids: list[int] = []
    moved_ids: list[int] = []
    deleted_ids: list[int] = []

    for raw_id, theta_flag, action in zip(edited_ids, edited_theta, edited_actions):
        if pd.isna(raw_id):
            continue
        try:
            particle_id = int(raw_id)
        except (TypeError, ValueError):
            continue

        wants_excluded = bool(theta_flag) if pd.notna(theta_flag) else False
        was_excluded = baseline_flags.get(particle_id, wants_excluded)
        if (
            particle_id in eligible_ids
            and wants_excluded != was_excluded
        ):
            if wants_excluded:
                new_excluded_ids.add(particle_id)
            else:
                new_excluded_ids.discard(particle_id)
            theta_changes += 1

        action_value = str(action).strip() if pd.notna(action) else ""
        if action_value == ADSORBED_DETAIL_ACTION_CORONA:
            corona_override_ids.append(particle_id)
        elif action_value == ADSORBED_DETAIL_ACTION_INTERIOR:
            interior_override_ids.append(particle_id)
        elif action_value == ADSORBED_DETAIL_ACTION_MOVE:
            moved_ids.append(particle_id)
        elif action_value == ADSORBED_DETAIL_ACTION_DELETE:
            deleted_ids.append(particle_id)

    if theta_changes:
        set_theta_excluded_ids(image_name, new_excluded_ids)
        summary["theta"] = theta_changes

    if corona_override_ids or interior_override_ids or moved_ids:
        if "manual_phase_overrides" not in st.session_state:
            st.session_state["manual_phase_overrides"] = {}
        overrides = st.session_state["manual_phase_overrides"]
        for particle_id in corona_override_ids:
            overrides[int(particle_id)] = "corona_fat"
        for particle_id in interior_override_ids:
            overrides[int(particle_id)] = "adsorbed_fat"
        for particle_id in moved_ids:
            overrides[int(particle_id)] = "fat_particles"
        summary["corona"] = len(corona_override_ids)
        summary["interior"] = len(interior_override_ids)
        summary["moved"] = len(moved_ids)

    if deleted_ids:
        if "interactive_excluded_ids" not in st.session_state:
            st.session_state["interactive_excluded_ids"] = set()
        st.session_state["interactive_excluded_ids"].update(
            {int(particle_id) for particle_id in deleted_ids}
        )
        summary["deleted"] = len(deleted_ids)

    return summary


def merge_bubble_theta_exclusions(
    current_ids,
    particle_ids,
    corona_mask,
    checked_mask,
    individual_theta_mode: bool,
) -> set:
    """Merge one bubble's ticked rows into the image-wide θ-exclusion set.

    Exclusions of the *other* bubbles are preserved: only the ids of the inspected
    bubble are replaced by their current checkbox state. In the individual-corona mode
    only corona globules are eligible (interior globules carry no valid θ and their row
    is pre-ticked for transparency), so ticking/un-ticking them can never change the set.

    Args:
        current_ids: Iterable of currently excluded particle ids (whole image).
        particle_ids: Particle ids of the inspected bubble (array-like of ints).
        corona_mask: Boolean array — True for corona rim globules of that bubble.
        checked_mask: Boolean array — current state of the ``Exclude from θ`` column.
        individual_theta_mode: True when θ is computed for corona globules only.

    Returns:
        set: The updated, image-wide set of excluded particle ids.
    """
    current = set()
    for value in current_ids or ():
        try:
            current.add(int(value))
        except (TypeError, ValueError):
            continue

    ids = list(particle_ids) if particle_ids is not None else []
    if not ids:
        return current
    corona = (
        list(corona_mask) if corona_mask is not None else [True] * len(ids)
    )
    checked = list(checked_mask) if checked_mask is not None else [False] * len(ids)
    if len(corona) != len(ids):
        corona = [True] * len(ids)
    if len(checked) != len(ids):
        return current

    bubble_ids = set()
    for value in ids:
        try:
            bubble_ids.add(int(value))
        except (TypeError, ValueError):
            continue

    updated = current - bubble_ids
    for raw_id, is_corona, is_checked in zip(ids, corona, checked):
        try:
            particle_id = int(raw_id)
        except (TypeError, ValueError):
            continue
        eligible = bool(is_corona) if individual_theta_mode else True
        if eligible and bool(is_checked):
            updated.add(particle_id)
    return updated


def build_theta_protocol_csv(
    per_bubble_row,
    particle_rows: pd.DataFrame,
) -> str:
    """Build the per-bubble CSV protocol (bubble summary + adsorbed globule detail).

    The detail block is the raw ``compute_interfacial_adsorption_metrics`` table of the
    inspected bubble, so it carries ``is_corona_globule``, ``globule_diam_um``,
    ``corona_chord_um``, ``contact_angle_deg`` and ``excluded_from_theta`` for every
    globule — an excluded particle is exported with ``excluded_from_theta=True`` while
    its measured angle stays readable in the protocol.

    Args:
        per_bubble_row: One row of the per-bubble metrics table (Series or dict).
        particle_rows: Adsorbed-globule table filtered to the inspected bubble.

    Returns:
        str: Two-section CSV payload for ``st.download_button``.
    """
    if isinstance(per_bubble_row, (pd.Series, dict)):
        summary_frame = pd.DataFrame([per_bubble_row])
    elif per_bubble_row is None:
        summary_frame = pd.DataFrame()
    else:
        summary_frame = pd.DataFrame(per_bubble_row)
    detail_frame = (
        particle_rows.copy()
        if isinstance(particle_rows, pd.DataFrame)
        else pd.DataFrame()
    )
    protocol = "BUBBLE SUMMARY\n" + summary_frame.to_csv(index=False)
    protocol += "\nADSORBED GLOBULES DETAIL\n" + detail_frame.to_csv(index=False)
    return protocol


def render_theta_exclusion_editor(
    image_name: str,
    clean_stem: str,
    inspect_id: int,
    bubble_particles: pd.DataFrame,
    individual_theta_mode: bool,
) -> None:
    """Render the interactive ``Exclude from θ`` editor of the crop inspector.

    The editor is fed the **corona rim globules** of one bubble (Surface Coverage mode
    never renders it). The researcher ticks the freeze-fracture artefacts (globules
    cleaved off-centre or partially occluded, whose visible cross-section is not their
    true diameter) and presses **✅ Apply θ Exclusions**: the ticked IDs of *this*
    bubble are merged into ``theta_excluded_particle_ids_{image_name}`` while the
    exclusions of the other bubbles are preserved, and ``st.rerun()`` recomputes every
    θ statistic. Interior globules are never passed here because they already carry
    ``contact_angle_deg = NaN``.

    Args:
        image_name: Source image name (session-state scoping key).
        clean_stem: File stem used in the widget key.
        inspect_id: Bubble id currently inspected.
        bubble_particles: Corona-globule rows of this bubble (analyzer output).
        individual_theta_mode: True when θ is computed for corona globules only.
    """

    theta_excluded_ids = get_theta_excluded_ids(image_name)
    bubble_particles = (
        bubble_particles.copy()
        if isinstance(bubble_particles, pd.DataFrame)
        else pd.DataFrame()
    )
    theta_editor_out = None
    particle_ids = None
    corona_mask = None

    if bubble_particles.empty:
        st.caption("No corona rim globules were found inside this bubble.")
        st.dataframe(
            pd.DataFrame(columns=["Exclude from θ", "particle_id"]),
            use_container_width=True,
            hide_index=True,
            height=120,
        )
    else:
        particle_ids = (
            pd.to_numeric(bubble_particles["id"], errors="coerce")
            .fillna(-1)
            .astype(int)
            .to_numpy()
        )
        corona_mask = (
            bubble_particles["is_corona_globule"].fillna(False).astype(bool).to_numpy()
        )
        theta_editor_df = pd.DataFrame({
            "Exclude from θ": bubble_particles["excluded_from_theta"]
            .fillna(False)
            .astype(bool)
            .to_numpy(),
            "particle_id": particle_ids,
            "globule_role": np.where(corona_mask, "👑 Corona", "Interior"),
            "diameter_um": pd.to_numeric(
                bubble_particles["globule_diam_um"], errors="coerce"
            ).to_numpy(),
            "chord_length_um": pd.to_numeric(
                bubble_particles["corona_chord_um"], errors="coerce"
            ).to_numpy(),
            "contact_angle_deg": pd.to_numeric(
                bubble_particles["contact_angle_deg"], errors="coerce"
            ).to_numpy(),
        })
        editor_rev = int(
            st.session_state.get(theta_exclusion_rev_key(image_name), 0) or 0
        )
        theta_editor_out = st.data_editor(
            theta_editor_df,
            key=f"theta_exclusion_editor_{clean_stem}_{inspect_id}_{editor_rev}",
            hide_index=True,
            use_container_width=True,
            height=220,
            column_config={
                "Exclude from θ": st.column_config.CheckboxColumn(
                    "Exclude from θ",
                    help=(
                        "Tick to remove this globule from the θ statistics (its label "
                        "turns grey on the crop). Interior globules are ticked "
                        "automatically — they carry no valid θ."
                    ),
                    default=False,
                ),
                "particle_id": st.column_config.NumberColumn(
                    "Particle ID (on crop)", format="%d", disabled=True
                ),
                "globule_role": st.column_config.TextColumn(
                    "Globule Role",
                    help="👑 Corona = valid for θ · Interior = 2D cap only",
                    disabled=True,
                ),
                "diameter_um": st.column_config.NumberColumn(
                    "True Globule Ø (µm)", format="%.2f", disabled=True
                ),
                "chord_length_um": st.column_config.NumberColumn(
                    "Chord L_c (µm)", format="%.2f", disabled=True
                ),
                "contact_angle_deg": st.column_config.NumberColumn(
                    "θ (°)", format="%.1f", disabled=True
                ),
            },
        )

    excl_btn, reset_btn = st.columns(2)
    with excl_btn:
        apply_theta_exclusions = st.button(
            f"✅ Apply θ Exclusions for Bubble #{inspect_id}",
            use_container_width=True,
            help=(
                "Stores the ticked particle IDs for this image and recomputes every θ "
                "statistic without them."
            ),
        )
    with reset_btn:
        reset_theta_exclusions = st.button(
            "🔄 Reset θ Exclusions",
            use_container_width=True,
            help="Clears the θ exclusions of every bubble of this image.",
        )

    if (
        apply_theta_exclusions
        and theta_editor_out is not None
        and particle_ids is not None
    ):
        checked_mask = (
            theta_editor_out["Exclude from θ"].fillna(False).astype(bool).to_numpy()
        )
        set_theta_excluded_ids(
            image_name,
            merge_bubble_theta_exclusions(
                current_ids=theta_excluded_ids,
                particle_ids=particle_ids,
                corona_mask=corona_mask,
                checked_mask=checked_mask,
                individual_theta_mode=individual_theta_mode,
            ),
        )
        st.rerun()

    if reset_theta_exclusions:
        set_theta_excluded_ids(image_name, set())
        st.rerun()

# Stable widget-key defaults for every Section 4 / Section 5 control.
# They are used (a) as fallbacks when a control is hidden by the active
# profile/sample-type branch and (b) to snapshot "current settings" when the
# student saves a custom preset.
PARAMETER_WIDGET_DEFAULTS: dict = {
    "SEM": {
        "sem_sample_type_radio": "Whipped Emulsion",
        "sem_detection_focus_radio": SEM_FOCUS_AIR,
        "sem_min_air_um": 10.0,
        "sem_max_air_um": 100.0,
        "sem_min_fat_um": 0.20,
        "sem_max_fat_um": 5.0,
        "shared_flow_slider": 0.70,
        "shared_cellprob_slider": -1.0,
        "shared_fat_circ_slider": 0.60,
        "sem_air_circ_slider": 0.50,
        "sem_ads_circ_slider": 0.30,
        "sem_deepscan_checkbox": False,
        "sem_corona_Capture_um": CORONA_CAPTURE_UM_DEFAULT,
        "sem_corona_circ_slider": CORONA_MIN_CIRCULARITY_DEFAULT,
        "shared_clahe_checkbox": True,
        "shared_model_type_select": "cyto2",
    },
    "CLSM": {
        "clsm_dispersed_system_radio": CLSM_DISPERSED_SYSTEM,
        "clsm_min_particle_size_input": 0.50,
        "clsm_max_particle_size_input": 80.0,
        "clsm_microsphere_um": CLSM_DEFAULT_MICROSPHERE_UM,
        "clsm_microsphere_circ_slider": 0.55,
        "shared_flow_slider": 0.70,
        "shared_cellprob_slider": -1.0,
        "shared_clahe_checkbox": True,
        "shared_model_type_select": "cyto2",
    },
    "Light": {
        "light_min_fat_size_input": 0.50,
        "light_max_fat_size_input": 50.0,
        "light_emulsion_profile_radio": LIGHT_PROFILE_CRYSTALLIZED,
        "light_expected_droplet_um": 9.0,
        "light_crystal_smooth_slider": 3,
        "light_multiscale_checkbox": True,
        "light_invert_bf_checkbox": False,
        "light_solidity_slider": 0.84,
        "self_shaping_min_px_slider": 13,
        "self_shaping_rod_ar_slider": 2.15,
        "self_shaping_tri_slider": 0.78,
        "self_shaping_quad_slider": 0.80,
        "self_shaping_solidity_slider": 0.82,
        "shared_fat_circ_slider": 0.60,
        "shared_flow_slider": 0.70,
        "shared_cellprob_slider": -1.0,
        "shared_clahe_checkbox": False,
        "shared_model_type_select": "cyto2",
    },
}


def default_parameter_presets() -> dict:
    """
    Built-in laboratory recipes offered by the Parameter Preset Manager.

    Returns:
        dict: ``{"SEM": {preset_name: {widget_key: value}}, "Light": {...}}``.
    """
    return {
        "Light": {
            "💧 Liquid Emulsion (Standard 40x)": {
                "light_emulsion_profile_radio": LIGHT_PROFILE_LIQUID,
                "light_expected_droplet_um": 5.0,
                "light_min_fat_size_input": 0.50,
                "light_max_fat_size_input": 40.0,
                "light_crystal_smooth_slider": 0,
                "light_multiscale_checkbox": False,
                "light_invert_bf_checkbox": True,
                "light_solidity_slider": 0.75,
                "shared_fat_circ_slider": 0.68,
                "shared_flow_slider": 0.70,
                "shared_cellprob_slider": -1.0,
                "shared_clahe_checkbox": False,
            },
            "❄️ Crystallized Fat Emulsion (Multi-Scale 40x/63x)": {
                "light_emulsion_profile_radio": LIGHT_PROFILE_CRYSTALLIZED,
                "light_expected_droplet_um": 9.0,
                "light_min_fat_size_input": 0.50,
                "light_max_fat_size_input": 60.0,
                "light_crystal_smooth_slider": 3,
                "light_multiscale_checkbox": True,
                "light_invert_bf_checkbox": False,
                "light_solidity_slider": 0.84,
                "shared_fat_circ_slider": 0.60,
                "shared_flow_slider": 0.70,
                "shared_cellprob_slider": -1.0,
                "shared_clahe_checkbox": False,
            },
            "🔷 Self-Shaping Emulsion (Geometric Shapes, 32x)": {
                "light_emulsion_profile_radio": LIGHT_PROFILE_SELF_SHAPING,
                "light_expected_droplet_um": 7.0,
                "light_min_fat_size_input": 0.50,
                "light_max_fat_size_input": 150.0,
                "self_shaping_min_px_slider": 13,
                "self_shaping_rod_ar_slider": 2.15,
                "self_shaping_tri_slider": 0.78,
                "self_shaping_quad_slider": 0.80,
                "self_shaping_solidity_slider": 0.82,
                "shared_flow_slider": 0.70,
                "shared_cellprob_slider": -1.0,
                "shared_clahe_checkbox": False,
            },
        },
        "CLSM": {
            "🔦 Silica Microspheres 5–10 µm (20x, auto channel)": {
                "clsm_dispersed_system_radio": CLSM_DISPERSED_SYSTEM,
                "clsm_min_particle_size_input": 0.50,
                "clsm_max_particle_size_input": 40.0,
                "clsm_microsphere_um": CLSM_DEFAULT_MICROSPHERE_UM,
                "clsm_microsphere_circ_slider": 0.55,
                "shared_flow_slider": 0.70,
                "shared_cellprob_slider": -1.0,
                "shared_clahe_checkbox": True,
            },
        },
        "SEM": {
            "🫧+🟠 Whipped Emulsion (Two-Pass + Deep-Scan)": {
                "sem_sample_type_radio": "Whipped Emulsion",
                "sem_detection_focus_radio": SEM_FOCUS_TWO_PASS,
                "sem_min_air_um": 5.0,
                "sem_max_air_um": 150.0,
                "sem_min_fat_um": 0.20,
                "sem_max_fat_um": 5.0,
                "shared_flow_slider": 0.75,
                "shared_cellprob_slider": -1.5,
                "shared_fat_circ_slider": 0.60,
                "sem_air_circ_slider": 0.50,
                "sem_ads_circ_slider": 0.30,
                "sem_deepscan_checkbox": True,
                "sem_corona_Capture_um": 1.2,
                "shared_clahe_checkbox": True,
            },
            "🫧 Whipped Emulsion (Fast Air Bubbles Preview)": {
                "sem_sample_type_radio": "Whipped Emulsion",
                "sem_detection_focus_radio": SEM_FOCUS_AIR,
                "sem_min_air_um": 10.0,
                "sem_max_air_um": 100.0,
                "sem_min_fat_um": 0.20,
                "sem_max_fat_um": 5.0,
                "shared_flow_slider": 0.70,
                "shared_cellprob_slider": -1.0,
                "shared_fat_circ_slider": 0.60,
                "sem_air_circ_slider": 0.50,
                "sem_ads_circ_slider": 0.30,
                "sem_deepscan_checkbox": False,
                "sem_corona_Capture_um": 1.2,
                "shared_clahe_checkbox": True,
            },
            "🟠 SEM Single-Phase Emulsion": {
                "sem_sample_type_radio": "Emulsion",
                "sem_detection_focus_radio": SEM_FOCUS_AIR,
                "sem_min_air_um": 10.0,
                "sem_max_air_um": 100.0,
                "sem_min_fat_um": 0.20,
                "sem_max_fat_um": 5.0,
                "shared_flow_slider": 0.70,
                "shared_cellprob_slider": -1.0,
                "shared_fat_circ_slider": 0.60,
                "sem_air_circ_slider": 0.50,
                "sem_ads_circ_slider": 0.30,
                "sem_deepscan_checkbox": False,
                "sem_corona_Capture_um": 1.2,
                "shared_clahe_checkbox": True,
            },
        },
    }


def load_parameter_presets() -> dict:
    """
    Load Section 4 / Section 5 widget recipes from ``parameter_presets.json``.

    A modality that is stored in ``parameter_presets.json`` is authoritative: the
    file holds the exact dictionary of active recipes, so presets deleted from the
    sidebar stay deleted across restarts. Modalities that were never written (or a
    missing / corrupted file) fall back to the built-in laboratory recipes.
    :func:`restore_builtin_parameter_presets` re-seeds the built-ins on demand.

    Returns:
        dict: ``{"SEM": {name: {widget_key: value}}, "Light": {...}}``.
    """
    presets = {
        modality: {name: dict(values) for name, values in recipes.items()}
        for modality, recipes in default_parameter_presets().items()
    }
    try:
        if PARAMETER_PRESETS_PATH.exists():
            with open(PARAMETER_PRESETS_PATH, "r", encoding="utf-8") as fh:
                stored = json.load(fh)
            if isinstance(stored, dict):
                # CLSM presets are persisted too, so a saved microsphere recipe
                # survives an app restart exactly like the SEM / Light ones.
                for modality in ("SEM", "Light", "CLSM"):
                    if modality not in stored:
                        # Never written yet: keep the built-in laboratory recipes.
                        continue
                    recipes = stored.get(modality)
                    if not isinstance(recipes, dict):
                        continue
                    # The stored dictionary replaces the built-ins verbatim so that
                    # user deletions survive the next app start.
                    presets[modality] = {
                        str(name): dict(values)
                        for name, values in recipes.items()
                        if isinstance(values, dict)
                    }
    except (OSError, json.JSONDecodeError):
        pass
    return presets


def restore_builtin_parameter_presets(modality: str) -> dict:
    """
    Re-seed the built-in laboratory recipes for one modality.

    Custom presets saved by the operator are preserved; only missing built-in
    recipes are re-added (e.g. after they were deleted from the sidebar).

    Args:
        modality: ``"SEM"`` or ``"Light"``.

    Returns:
        dict: The updated ``modality -> {preset_name: {widget_key: value}}`` map,
        ready to be handed to :func:`save_parameter_presets`.
    """
    presets = load_parameter_presets()
    builtin_recipes = default_parameter_presets().get(modality, {})
    # Built-ins first (canonical order), then any user-only presets.
    merged = {name: dict(values) for name, values in builtin_recipes.items()}
    for name, values in presets.get(modality, {}).items():
        if name not in merged:
            merged[name] = dict(values)
    presets[modality] = merged
    return presets


def save_parameter_presets(presets: dict) -> None:
    """
    Persist Section 4 / Section 5 widget recipes to ``parameter_presets.json``.

    Args:
        presets: Mapping ``modality -> {preset_name: {widget_key: value}}``.

    Raises:
        OSError: If the JSON file cannot be written (surfaced by the caller).
    """
    with open(PARAMETER_PRESETS_PATH, "w", encoding="utf-8") as fh:
        json.dump(presets, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def _json_safe_parameter(value):
    """Coerce numpy scalars into plain JSON-serialisable Python values."""
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    return value


def collect_parameter_snapshot(modality: str, live_values: Optional[dict] = None) -> dict:
    """
    Build a complete ``widget_key -> value`` recipe for the active modality.

    Hidden controls (e.g. crystal smoothing while the liquid profile is active)
    fall back to their canonical defaults so a saved preset can always be
    re-applied deterministically.

    Args:
        modality: ``"SEM"`` or ``"Light"``.
        live_values: Values read from the currently rendered sidebar controls.

    Returns:
        dict: Filtered, JSON-safe widget state for the modality.
    """
    snapshot = dict(PARAMETER_WIDGET_DEFAULTS.get(modality, {}))
    for key in list(st.session_state.keys()):
        if key in snapshot and st.session_state[key] is not None:
            snapshot[key] = st.session_state[key]
    for key, value in (live_values or {}).items():
        if key in snapshot and value is not None:
            snapshot[key] = value
    return {key: _json_safe_parameter(value) for key, value in snapshot.items()}


def build_default_parameter_state(
    is_light_mode: bool,
    light_profile: Optional[str] = None,
    is_clsm_mode: bool = False,
) -> dict:
    """
    Return the clean Section 4/5 defaults for the active modality and optical profile.

    Light mode follows the selected droplet profile (crystallized vs liquid), CLSM
    mode restores the validated silica-microsphere recipe (8 µm AI target, silica
    size window, 0.55 circularity gate), and SEM mode uses the canonical
    whipped-emulsion recipe. Used by the sidebar "🔄 Reset to Defaults" action and
    when a new micrograph is loaded.

    Args:
        is_light_mode: Whether Light Microscopy is active.
        light_profile: Current light-mode profile string (ignored in SEM / CLSM).
        is_clsm_mode: Whether Confocal Fluorescence (CLSM) is active.

    Returns:
        dict: JSON-safe ``widget_key -> default_value`` mapping.
    """
    if is_clsm_mode:
        modality = "CLSM"
    elif is_light_mode:
        modality = "Light"
    else:
        modality = "SEM"
    defaults = dict(PARAMETER_WIDGET_DEFAULTS.get(modality, {}))

    if is_light_mode:
        profile_str = str(light_profile or LIGHT_PROFILE_CRYSTALLIZED)
        if profile_str.startswith("🔷"):
            defaults.update(
                {
                    "light_emulsion_profile_radio": LIGHT_PROFILE_SELF_SHAPING,
                    "light_expected_droplet_um": 7.0,
                    "light_min_fat_size_input": 0.50,
                    "light_max_fat_size_input": 150.0,
                    "self_shaping_min_px_slider": 13,
                    "self_shaping_rod_ar_slider": 2.15,
                    "self_shaping_tri_slider": 0.78,
                    "self_shaping_quad_slider": 0.80,
                    "self_shaping_solidity_slider": 0.82,
                    "shared_clahe_checkbox": False,
                }
            )
        else:
            crystallized = profile_str.startswith("❄️")
            defaults.update(
                {
                    "light_emulsion_profile_radio": (
                        LIGHT_PROFILE_CRYSTALLIZED if crystallized else LIGHT_PROFILE_LIQUID
                    ),
                    "light_expected_droplet_um": 9.0 if crystallized else 5.0,
                    "light_crystal_smooth_slider": 3 if crystallized else 0,
                    "light_multiscale_checkbox": bool(crystallized),
                    "light_invert_bf_checkbox": not crystallized,
                    "light_solidity_slider": 0.84 if crystallized else 0.72,
                    "shared_fat_circ_slider": 0.60,
                }
            )

    return {key: _json_safe_parameter(value) for key, value in defaults.items()}


# ---------------- DUAL-MODALITY DIAGNOSTIC & RECOMMENDATION ENGINE ----------------
def _ellipse(size: int) -> np.ndarray:
    """Return an elliptical structuring element of the requested odd size."""
    size = max(1, int(size))
    if size % 2 == 0:
        size += 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _prepare_analysis_gray(image: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Normalise an analysis image to 8-bit grayscale and limit its working size.

    Args:
        image: Raw analysis image (footer already excluded).

    Returns:
        Tuple[np.ndarray, float]: working grayscale image and the resize factor
        (``working_px / original_px``) needed to convert calibrated µm/px.
    """
    arr = np.asarray(image)
    if arr.size == 0:
        raise ValueError("Empty analysis image - load a micrograph first.")
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.dtype != np.uint8:
        arr = cv2.normalize(arr.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    max_dim = int(max(arr.shape[:2]))
    if max_dim > 900:
        factor = 900.0 / float(max_dim)
        new_size = (
            max(1, int(round(arr.shape[1] * factor))),
            max(1, int(round(arr.shape[0] * factor))),
        )
        return cv2.resize(arr, new_size, interpolation=cv2.INTER_AREA), factor
    return arr, 1.0


def _component_areas(mask_u8: np.ndarray, min_area: int) -> list:
    """Return component areas that are plausibly objects (not the background)."""
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask_u8.astype(np.uint8), 8)
    limit = 0.45 * float(mask_u8.size)
    areas = []
    for idx in range(1, n_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if min_area <= area <= limit:
            areas.append(area)
    return areas


def _fill_holes(mask_u8: np.ndarray) -> np.ndarray:
    """Fill enclosed holes so dark refractive rims become solid droplet footprints."""
    padded = cv2.copyMakeBorder(mask_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    ff_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    filled = cv2.bitwise_or(padded, holes)
    return filled[1:-1, 1:-1]


def _remove_border_background(mask_u8: np.ndarray, min_fraction: float = 0.05) -> np.ndarray:
    """Drop large connected regions touching the frame edge (background phase)."""
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8.astype(np.uint8), 8)
    height, width = mask_u8.shape[:2]
    out = mask_u8.copy()
    for idx in range(1, n_labels):
        x, y, w, h, area = stats[idx]
        touches_border = x <= 1 or y <= 1 or (x + w) >= width - 1 or (y + h) >= height - 1
        if touches_border and area > min_fraction * float(mask_u8.size):
            out[labels == idx] = 0
    return out


def _distance_transform_diameters(mask_u8: np.ndarray, um_per_px: float) -> list:
    """Estimate object diameters (µm) from distance-transform local maxima."""
    dist = cv2.distanceTransform(mask_u8.astype(np.uint8), cv2.DIST_L2, 5)
    if float(dist.max()) <= 0:
        return []
    peaks = ((dist >= cv2.dilate(dist, _ellipse(5)) - 1e-3) & (dist > 1.0)).astype(np.uint8)
    n_peaks, labels = cv2.connectedComponents(peaks, 8)
    diameters = []
    for idx in range(1, n_peaks):
        radii = dist[labels == idx]
        if radii.size == 0:
            continue
        diameter_um = 2.0 * float(radii.max()) * float(um_per_px)
        if 0.15 <= diameter_um <= 2000.0:
            diameters.append(diameter_um)
    return diameters


def _watershed_droplet_diameters(
    mask_u8: np.ndarray,
    um_per_px: float,
    min_peak_separation_px: int = 6,
) -> Tuple[list, list]:
    """
    Split touching droplets and return (region diameters, peak diameters) in µm.

    Distance-transform maxima are used as watershed seeds (one seed per droplet
    lobe), which prevents a merged doublet from being reported as one giant
    droplet. Peak radii are converted with ``2 * r_px * um_per_px`` and kept as a
    fallback; the primary distribution uses each watershed region's area-equivalent
    diameter so D[2,1] is not inflated by merged lobes.

    Args:
        mask_u8: Binary (0/1 or 0/255) droplet mask.
        um_per_px: Physical size of one pixel (µm).
        min_peak_separation_px: Minimum spacing between accepted maxima.

    Returns:
        Tuple[list, list]: (watershed region diameters, local-maximum diameters),
        both filtered to 0.8-200 µm.
    """
    mask = (mask_u8 > 0).astype(np.uint8)
    if not np.any(mask):
        return [], []
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if float(dist.max()) <= 0:
        return [], []

    separation = max(3, int(min_peak_separation_px))
    local_max = cv2.dilate(dist, _ellipse(separation))
    peaks = ((dist >= local_max - 1e-3) & (dist > 1.0)).astype(np.uint8)
    n_peaks, peak_labels = cv2.connectedComponents(peaks, 8)
    if n_peaks <= 1:
        return [], []

    # Literal peak-radius diameter (2 * r_px * µm/px), filtered below 0.8 µm.
    peak_diameters = []
    for label in range(1, n_peaks):
        radii = dist[peak_labels == label]
        if radii.size == 0:
            continue
        diameter_um = 2.0 * float(radii.max()) * float(um_per_px)
        if 0.8 <= diameter_um <= 200.0:
            peak_diameters.append(diameter_um)

    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[mask == 0] = 1  # background seed
    markers[peaks > 0] = peak_labels[peaks > 0] + 1  # one seed per droplet lobe
    vis = cv2.cvtColor((mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.watershed(vis, markers)

    diameters = []
    for region_id in range(2, n_peaks + 1):
        region = (markers == region_id) & (mask > 0)
        area = int(np.count_nonzero(region))
        if area < 4:
            continue
        diameter_um = 2.0 * math.sqrt(area / math.pi) * float(um_per_px)
        if 0.8 <= diameter_um <= 200.0:
            diameters.append(diameter_um)
    return diameters, peak_diameters


def _contour_diameters(mask_u8: np.ndarray, um_per_px: float) -> list:
    """Fallback equivalent-circle diameters (µm) from external contours."""
    contours, _ = cv2.findContours(mask_u8.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    diameters = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area <= 4.0:
            continue
        diameter_um = 2.0 * math.sqrt(area / math.pi) * float(um_per_px)
        if 0.15 <= diameter_um <= 2000.0:
            diameters.append(diameter_um)
    return diameters


def _floor_to_step(value: float, step: float) -> float:
    """Round ``value`` DOWN to the nearest multiple of ``step`` (artifact-free)."""
    if step <= 0:
        return float(value)
    return float(round(math.floor(round(float(value) / step, 6)) * step, 6))


def _ceil_to_step(value: float, step: float) -> float:
    """Round ``value`` UP to the nearest multiple of ``step`` (artifact-free)."""
    if step <= 0:
        return float(value)
    return float(round(math.ceil(round(float(value) / step, 6)) * step, 6))


def _clean_micron_min(value: float) -> float:
    """
    Round a *lower* size bound DOWNWARD to clean, human-readable laboratory values.

    Directional flooring is essential for minimums: symmetric rounding can push a
    minimum above the smallest object that was actually measured and silently clip
    it (0.62 µm -> 0.6 µm is safe, 0.64 µm -> 0.7 µm is not). A lower bound must
    always err towards smaller values.

    Args:
        value: Raw lower bound in µm.

    Returns:
        float: Floored bound on the same 10 / 5 / 0.5 / 0.1 / 0.01 µm ladder that
        the Section 4 number inputs use.
    """
    val = max(0.0, float(value))
    if val >= 50.0:
        return _floor_to_step(val, 10.0)
    if val >= 10.0:
        return _floor_to_step(val, 5.0)
    if val >= 2.0:
        return _floor_to_step(val, 0.5)
    if val >= 0.5:
        return _floor_to_step(val, 0.1)
    return _floor_to_step(val, 0.01)


def _clean_micron_max(value: float) -> float:
    """
    Round an *upper* size bound UPWARD to clean, human-readable laboratory values.

    An upper bound must never be rounded down: a 54 µm recommendation rounded
    symmetrically to 50 µm would clip every detected bubble larger than 50 µm.
    Ceiling rounding preserves the full measured range plus its safety headroom.

    Args:
        value: Raw upper bound in µm.

    Returns:
        float: Ceiled bound on the same 10 / 5 / 0.5 / 0.1 / 0.01 µm ladder that
        the Section 4 number inputs use.
    """
    val = max(0.0, float(value))
    if val >= 50.0:
        return _ceil_to_step(val, 10.0)
    if val >= 10.0:
        return _ceil_to_step(val, 5.0)
    if val >= 2.0:
        return _ceil_to_step(val, 0.5)
    if val >= 0.5:
        return _ceil_to_step(val, 0.1)
    return _ceil_to_step(val, 0.01)


def _fmt_um(value) -> str:
    """Format a physical size for the comparison table."""
    if value is None:
        return "-"
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if val >= 100.0:
        return f"{val:.0f} µm"
    if val >= 10.0:
        return f"{val:.1f} µm"
    return f"{val:.2f} µm"


def _current_value(current_params: dict, key: str):
    """Read a current widget value, falling back to its canonical default."""
    if isinstance(current_params, dict) and current_params.get(key) is not None:
        return current_params[key]
    for defaults in PARAMETER_WIDGET_DEFAULTS.values():
        if key in defaults:
            return defaults[key]
    return None


def _format_param_value(key: str, value) -> str:
    """Render a widget value for the educational comparison table."""
    if value is None:
        return "-"
    if key in (
        "sem_min_air_um",
        "sem_max_air_um",
        "sem_min_fat_um",
        "sem_max_fat_um",
        "light_min_fat_size_input",
        "light_max_fat_size_input",
        "light_expected_droplet_um",
        "clsm_min_particle_size_input",
        "clsm_max_particle_size_input",
        "clsm_microsphere_um",
    ):
        return _fmt_um(value)
    if isinstance(value, (bool, np.bool_)):
        return "On" if bool(value) else "Off"
    if key in (
        "shared_flow_slider",
        "shared_cellprob_slider",
        "shared_fat_circ_slider",
        "sem_air_circ_slider",
        "sem_ads_circ_slider",
        "light_solidity_slider",
        "clsm_microsphere_circ_slider",
        "self_shaping_rod_ar_slider",
        "self_shaping_tri_slider",
        "self_shaping_quad_slider",
        "self_shaping_solidity_slider",
    ):
        return f"{float(value):.2f}"
    if key == "self_shaping_min_px_slider":
        return f"{int(round(float(value)))} px"
    if key in (
        "self_shaping_min_tri_um",
        "self_shaping_min_rod_um",
        "self_shaping_min_quad_um",
        "self_shaping_min_poly_um",
    ):
        return _fmt_um(value) if float(value) > 0.0 else "Off (0.0 µm)"
    if key == "light_crystal_smooth_slider":
        return f"{int(value)} / 4" if int(value) > 0 else "Off"
    return str(value)


def _comparison_row(key: str, label: str, recommended, current_params: dict, why: str) -> dict:
    """Build one fully formatted row of the educational comparison table."""
    return {
        "Parameter": label,
        "Current": _format_param_value(key, _current_value(current_params, key)),
        "Recommended": _format_param_value(key, recommended),
        "Why (Educational Rationale)": why,
    }


def _diagnose_light_microscopy(gray: np.ndarray, um_per_px: float, current_params: dict) -> dict:
    """
    Brightfield diagnostics: internal crystal striations, packing, polarity and scale.

    Internal crystal needles are dark lines *inside* bright fat globules, so plain
    Otsu thresholding labels them as "background" and shreds each globule into tiny
    bright patches. The fix is to separate two views of the same image:

    * a crystal-smoothed copy used to build macro-droplet masks and size estimates;
    * the raw (unsmoothed) image used to measure crystal striation physics strictly
      inside the eroded macro-droplet interiors (rims excluded).
    """
    work, resize_factor = _prepare_analysis_gray(gray)
    try:
        ratio_value = float(um_per_px)
    except (TypeError, ValueError):
        ratio_value = 0.0
    px_um = ratio_value if math.isfinite(ratio_value) and ratio_value > 0 else 0.18
    px_um = px_um / resize_factor if resize_factor > 0 else px_um

    # ── 1. Crystal-smoothed copy: erase internal needles, keep outer rims ─────
    try:
        smoothed = smooth_internal_crystals(work, strength=3)
    except Exception:
        smoothed = work.copy()
    blur_s = cv2.GaussianBlur(smoothed, (5, 5), 0)

    p5, _, p95 = (float(np.percentile(blur_s, q)) for q in (5.0, 50.0, 95.0))
    contrast = p95 - p5

    # Polarity is decided on the smoothed image so striations cannot masquerade
    # as the "dark object" class (the root cause of the old 0.77x misclassification).
    otsu_thr, _ = cv2.threshold(blur_s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright_mask = (blur_s >= otsu_thr).astype(np.uint8)
    dark_mask = (1 - bright_mask).astype(np.uint8)
    min_area = max(12, int(round(0.00004 * float(work.size))))

    # ── 2. Macro-droplet interior mask (bridges thin internal crystal lines) ──
    # Dark inter-droplet ridges are detected first: the closing bridges internal
    # crystal needles, but restoring those outer ridges prevents neighbouring
    # globules from merging into one giant sheet.
    ridge_k = max(5, int(round(1.2 / max(px_um, 1e-4))) | 1)
    outer_ridges = (
        cv2.morphologyEx(blur_s, cv2.MORPH_BLACKHAT, _ellipse(ridge_k)) > 14.0
    ).astype(np.uint8)

    close_k = max(9, int(round(2.5 / max(px_um, 1e-4))) | 1)
    macro_seed = cv2.morphologyEx(blur_s, cv2.MORPH_CLOSE, _ellipse(close_k))
    macro_seed[outer_ridges > 0] = 0
    macro_blur = cv2.GaussianBlur(macro_seed, (5, 5), 0)
    macro_thr, _ = cv2.threshold(macro_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    macro_bright = (macro_blur >= macro_thr).astype(np.uint8)
    macro_dark = (1 - macro_bright).astype(np.uint8)

    def _macro_candidate(binary_mask: np.ndarray):
        """Return (mask, coverage, n_components, plausible) for one polarity."""
        candidate = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, _ellipse(3))
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, _ellipse(5))
        candidate = _fill_holes(candidate)
        foreground = int(np.count_nonzero(candidate))
        coverage_value = foreground / float(candidate.size)
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
        valid_areas = [
            int(stats[i, cv2.CC_STAT_AREA])
            for i in range(1, n_labels)
            if min_area <= stats[i, cv2.CC_STAT_AREA] <= 0.45 * candidate.size
        ]
        all_areas = [
            int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_labels)
        ]
        largest_fraction = (
            max(all_areas) / float(foreground) if all_areas and foreground > 0 else 0.0
        )
        # A bright background sheet enclosing dilute droplets looks like "objects"
        # by component count, but its near-total coverage and dominant single region
        # reveal that it is the background phase.
        is_plausible = (
            0.02 <= coverage_value <= 0.97
            and len(valid_areas) >= 3
            and (coverage_value <= 0.90 or largest_fraction <= 0.85)
        )
        return candidate, coverage_value, len(valid_areas), is_plausible

    bright_candidate = _macro_candidate(macro_bright)
    dark_candidate = _macro_candidate(macro_dark)
    if bright_candidate[3] and dark_candidate[3]:
        bright_objects = bright_candidate[2] >= dark_candidate[2]
    elif bright_candidate[3]:
        bright_objects = True
    elif dark_candidate[3]:
        bright_objects = False
    else:
        # Fallback for ambiguous fields: the polarity with more compact components wins.
        bright_objects = bright_candidate[2] >= dark_candidate[2]

    macro_mask, packing, _, _ = bright_candidate if bright_objects else dark_candidate
    macro_bool = macro_mask > 0

    # ── 3. Internal crystal striations measured on the UNSMOOTHED image ───────
    blackhat = cv2.morphologyEx(work, cv2.MORPH_BLACKHAT, _ellipse(7))
    lap = np.abs(cv2.Laplacian(work.astype(np.float32), cv2.CV_32F, ksize=3))
    # Erode each macro-droplet proportionally to its own radius (>= 3 px) so the
    # dark outer rim / refraction halo never leaks into the texture sample.
    macro_dist = cv2.distanceTransform(macro_mask, cv2.DIST_L2, 5)
    n_macro, macro_labels, macro_stats, _ = cv2.connectedComponentsWithStats(
        macro_mask, 8
    )
    interior = np.zeros_like(macro_mask)
    for idx in range(1, n_macro):
        area = int(macro_stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, w_box, h_box, _ = (int(v) for v in macro_stats[idx])
        if w_box < 2 or h_box < 2:
            continue
        crop_labels = macro_labels[y : y + h_box, x : x + w_box]
        crop_dist = macro_dist[y : y + h_box, x : x + w_box]
        component = crop_labels == idx
        if not np.any(component):
            continue
        max_radius = float(crop_dist[component].max())
        max_radius = min(max_radius, 0.5 * float(min(macro_mask.shape)))
        if max_radius < 5.0:
            continue
        erode_px = max(3, int(round(0.45 * max_radius)))
        kernel_size = 2 * erode_px + 1
        if kernel_size >= min(w_box, h_box) or kernel_size >= 2 * max_radius:
            continue
        core = cv2.erode(component.astype(np.uint8), _ellipse(kernel_size))
        interior[y : y + h_box, x : x + w_box] |= core
    if np.count_nonzero(interior) < 80:
        interior = cv2.erode(macro_mask, _ellipse(7))
    interior_bool = interior.astype(bool)
    if not np.any(interior_bool):
        interior_bool = macro_bool.copy()

    striation_mask = (blackhat > 12) & interior_bool
    striation_density = float(np.count_nonzero(striation_mask)) / float(
        np.count_nonzero(interior_bool)
    )
    striation_intensity = float(blackhat[interior_bool].mean())
    interior_values = work[interior_bool]
    if interior_values.size > 20:
        low_pct, high_pct = np.percentile(interior_values, [10.0, 90.0])
        trimmed_values = interior_values[
            (interior_values >= low_pct) & (interior_values <= high_pct)
        ]
        internal_std = (
            float(trimmed_values.std()) if trimmed_values.size else float(interior_values.std())
        )
    else:
        internal_std = float(interior_values.std())
    lap_energy = float(lap[interior_bool].mean())
    outer_bool = ~macro_bool
    lap_outside = float(lap[outer_bool].mean()) if np.any(outer_bool) else lap_energy
    lap_ratio = lap_energy / max(lap_outside, 1e-6)

    crystallized = bool(
        striation_density >= 0.035
        or internal_std > 18.0
        or (packing > 0.55 and (lap_energy >= 6.0 or lap_ratio >= 1.15))
    )
    crystal_score = float(
        np.clip(
            0.55 * (striation_density / 0.12)
            + 0.30 * (internal_std / 30.0)
            + 0.15 * (packing / 0.75),
            0.0,
            1.0,
        )
    )

    # ── 4. Droplet size on the crystal-smoothed mask ──────────────────────────
    # Dark inter-droplet borders are removed via a black-hat ridge map, and the
    # distance-transform peaks seed a marker-controlled watershed so merged
    # doublets are split into their true lobes.
    if bright_objects:
        # Bright bodies: subtract dark contact ridges, then fill to get footprints.
        size_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, _ellipse(3))
        size_mask = (size_mask.astype(bool) & ~outer_ridges.astype(bool)).astype(np.uint8)
        size_mask = cv2.morphologyEx(size_mask, cv2.MORPH_OPEN, _ellipse(3))
        size_mask = _fill_holes(size_mask)
        size_mask = cv2.erode(size_mask, _ellipse(3))
    else:
        # Dark-rim droplets: the rim IS the droplet boundary. Subtract nothing and
        # fill the enclosed bright interior so each ring becomes a solid footprint.
        size_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, _ellipse(3))
        size_mask = _fill_holes(size_mask)

    min_peak_sep_px = max(6, int(round(1.5 / max(px_um, 1e-4))))
    diameters, peak_diameters = _watershed_droplet_diameters(
        size_mask, px_um, min_peak_separation_px=min_peak_sep_px
    )
    if len(diameters) < 3:
        diameters = peak_diameters
    if len(diameters) < 3:
        diameters = _distance_transform_diameters(size_mask, px_um)
    if len(diameters) < 3:
        diameters = _contour_diameters(size_mask, px_um)
    if not diameters:
        diameters = [3.0, 6.0, 9.0]
    diam_arr = np.asarray(diameters, dtype=float)
    d5, d50, d70, d75, d90, d95, d98 = (
        float(np.percentile(diam_arr, q))
        for q in (5.0, 50.0, 70.0, 75.0, 90.0, 95.0, 98.0)
    )
    polydispersity = d90 / max(d50, 1e-6)

    # Liquid emulsions: area-weighted D[2,1] + P75 avoids being dragged down by
    # tiny interstitial droplets. Crystallized/polydisperse packed emulsions use a
    # robust Sauter D[3,2] + P82 instead, because the 1.0x fine pass must not cut
    # inside 15-24 µm globules.
    d_area_weighted = float(
        np.sum(diam_arr ** 2) / max(np.sum(diam_arr), 1e-6)
    )
    # Sauter D[3,2] is extremely tail-sensitive: a handful of coalesced/merged
    # lobes can double it. Winsorizing at P85 keeps the volume-weighted scale
    # anchored to the bulk globule population instead of a few outliers.
    sauter_cap = float(np.percentile(diam_arr, 85.0))
    sauter_arr = np.minimum(diam_arr, sauter_cap)
    d_sauter = float(
        np.sum(sauter_arr ** 3) / max(np.sum(sauter_arr ** 2), 1e-6)
    )
    p82 = float(np.percentile(diam_arr, 82.0))
    use_crystal_scale = bool(crystallized or polydispersity > 1.6)
    if use_crystal_scale:
        crystal_target = 0.5 * d_sauter + 0.5 * p82
        # Large central macro-globules: never let the base pass fall below 8 µm.
        if d95 >= 11.0:
            crystal_target = max(crystal_target, 8.0)
    else:
        crystal_target = 0.5 * d_area_weighted + 0.5 * d75
    expected_droplet = float(
        np.clip(round(crystal_target * 2.0) / 2.0, 3.0, 22.0)
    )
    # Never truncate the large central globules of a crystallized emulsion:
    # 18-25 µm macro-globules must stay classified as fat, not "Unclassified".
    min_fat = float(round(max(0.40, min(1.0, d5 * 0.65)), 2))
    max_fat = float(round(max(25.0, d98 * 1.6, expected_droplet * 3.2), 1))
    multiscale = bool(crystallized or polydispersity > 1.6)

    # Brightfield polarity: packed bright bodies (dark contact borders) vs. dilute
    # dark-rimmed droplets on a bright background.
    if bright_objects and (crystallized or packing >= 0.28):
        invert_bf = False
        invert_why = (
            "Tightly packed bright-body globules separated by thin dark contact "
            f"borders (packing {packing:.0%}): the native polarity already gives "
            "Cellpose filled bodies, whereas inversion would turn every globule into "
            "a hole."
        )
    elif (not bright_objects) and packing <= 0.70:
        invert_bf = True
        invert_why = (
            "Dilute droplets present dark refractive rims/halos on a bright background; "
            "inverting converts those rims into solid bright bodies so Cellpose can close "
            "the true outer droplet boundary."
        )
    else:
        invert_bf = not crystallized
        invert_why = (
            "Mixed/ambiguous polarity: inversion follows the optical profile "
            "(crystallized-packed keeps OFF, liquid/dispersed keeps ON)."
        )

    cellprob = -1.5 if contrast < 65.0 else -1.0
    profile = LIGHT_PROFILE_CRYSTALLIZED if crystallized else LIGHT_PROFILE_LIQUID
    solidity = 0.84 if crystallized else 0.75
    fat_circularity = 0.60 if crystallized else 0.68
    smoothing_strength = 3 if crystallized else 0

    crystal_pipeline_active = bool(
        crystallized and smoothing_strength >= 3 and multiscale
    )
    # Foundation-model choice is derived ONLY from the measured optics: contrast,
    # crystal striation density and packing. current_model_choice is reported for
    # the "Current" column but never feeds the recommendation, so a cyto3 selected
    # for a previous image can no longer be echoed back as a "measured" finding.
    current_model_choice = str(
        _current_value(current_params, "shared_model_type_select") or "cyto2"
    )
    if crystallized:
        # Smoothing 3 + multi-scale already suppress internal crystal lines; cyto2
        # is faster and equally clean unless the optics are genuinely faint.
        model_recommendation = "cyto3" if contrast < 75.0 else "cyto2"
    else:
        model_recommendation = "cyto3" if contrast < 65.0 else "cyto2"

    recommended_state = {
        "light_emulsion_profile_radio": profile,
        "light_crystal_smooth_slider": smoothing_strength,
        "light_solidity_slider": solidity,
        "shared_fat_circ_slider": fat_circularity,
        "light_expected_droplet_um": expected_droplet,
        "light_min_fat_size_input": min_fat,
        "light_max_fat_size_input": max_fat,
        "light_multiscale_checkbox": multiscale,
        "light_invert_bf_checkbox": bool(invert_bf),
        "shared_clahe_checkbox": False,
        "shared_flow_slider": 0.70,
        "shared_cellprob_slider": float(cellprob),
        "shared_model_type_select": model_recommendation,
    }
    return {
        "profile": profile,
        "crystallized": crystallized,
        "contrast": contrast,
        "d5": d5,
        "d50": d50,
        "d70": d70,
        "d75": d75,
        "d90": d90,
        "d95": d95,
        "d98": d98,
        "d_area_weighted": d_area_weighted,
        "d_sauter": d_sauter,
        "sauter_cap": sauter_cap,
        "p82": p82,
        "use_crystal_scale": use_crystal_scale,
        "crystal_target": crystal_target,
        "expected_droplet": expected_droplet,
        "smoothing_strength": smoothing_strength,
        "crystal_pipeline_active": crystal_pipeline_active,
        "model_recommendation": model_recommendation,
        "current_model_choice": current_model_choice,
        "min_peak_sep_px": min_peak_sep_px,
        "striation_density": striation_density,
        "striation_intensity": striation_intensity,
        "internal_std": internal_std,
        "lap_energy": lap_energy,
        "lap_ratio": lap_ratio,
        "packing": packing,
        "coverage": packing,
        "crystal_score": crystal_score,
        "texture_ratio": lap_ratio,
        "polydispersity": polydispersity,
        "recommended": recommended_state,
        "invert_why": invert_why,
        "cellprob": cellprob,
    }


def _diagnose_sem_micrograph(
    gray: np.ndarray,
    um_per_px: float,
    current_params: dict,
    sample_type: str = "Whipped Emulsion",
) -> dict:
    """
    SEM diagnostics: dark craters/pores, fine matrix globules, shadow depth.

    The recommended widget state is a *pure function* of the pixels, the
    calibration and the user-selected ``sample_type``. ``current_params`` is
    accepted only so the caller can render the "Current" column of the comparison
    table next to the proposal - it must never influence a recommended value,
    otherwise a range tuned on a previous micrograph would be echoed back as if it
    had been measured on this one.

    The analysis mode itself is **never** recommended: ``Sample Type`` is the
    researcher's explicit choice in Section 4, so only the parameters that belong
    to that mode are diagnosed (Emulsion -> fat only, Foam -> air only,
    Whipped Emulsion -> full multi-phase recipe).

    Args:
        gray: Cropped SEM micrograph (footer already excluded).
        um_per_px: Active calibration in µm per pixel.
        current_params: Sidebar values, used by the comparison table only.
        sample_type: Active ``Sample Type`` from Section 4
            (``"Emulsion"`` / ``"Whipped Emulsion"`` / ``"Foam"``).

    Returns:
        dict: Measured statistics plus the ``recommended`` widget-state mapping.
    """

    work, resize_factor = _prepare_analysis_gray(gray)
    try:
        ratio_value = float(um_per_px)
    except (TypeError, ValueError):
        ratio_value = 0.0
    px_um = ratio_value if math.isfinite(ratio_value) and ratio_value > 0 else 0.2
    px_um = px_um / resize_factor if resize_factor > 0 else px_um

    blur = cv2.GaussianBlur(work, (5, 5), 0)
    p5, p95 = (float(np.percentile(blur, q)) for q in (5.0, 95.0))
    contrast = p95 - p5
    bg_level = float(np.percentile(blur, 85.0))

    # 1a. Reference dark mask (22nd percentile, Otsu fallback). It doubles as the
    #     base mask for the adsorbed-fat speckle statistic computed further below.
    p22 = float(np.percentile(blur, 22.0))
    bg_median = float(np.median(blur))
    dark_threshold = p22
    if p22 > bg_median - 10.0:
        otsu_threshold, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark_threshold = float(min(otsu_threshold, p22))
    dark = (blur <= dark_threshold).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, _ellipse(3))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, _ellipse(5))

    # Matrix anchor for the "is this really part of the dark phase?" test below.
    # Percentile anchors collapse when dark craters cover most of the frame (dense
    # foam), so the test is skipped there and the local ring test alone decides.
    dark_fraction = float(np.count_nonzero(dark)) / float(dark.size)
    dark_reference = (
        bg_median - max(8.0, 0.25 * (bg_median - p5))
        if dark_fraction <= 0.45
        else None
    )

    # 1b. Pore candidates: multi-threshold + morphological contour pass.
    #     A single 22nd-percentile cut silently misses valid bubbles whenever a
    #     field holds only 1-2 large craters (the percentile then lands on the
    #     matrix, not on the pores) or when a crater interior is coated with bright
    #     adsorbed fat. We therefore probe several independent dark cuts - raw
    #     percentiles p18/p25/p35 plus Otsu on a CLAHE-enhanced copy and on its
    #     inverse (the two views segment_air_bubbles_auto also uses in Step B) -
    #     flood-fill internal holes so bright adsorbed fat cannot break the pore
    #     mask, and keep only the largest valid contour per spatial region.
    #     The cuts are probed on a mildly denoised view (~0.5 µm of physical
    #     smoothing): pixel noise would otherwise make every percentile cut split
    #     into hundreds of pseudo-craters, while 20-100 µm bubbles are unaffected.
    def _clahe_view(img: np.ndarray) -> np.ndarray:
        """Return the CLAHE-enhanced analysis view (identity if CLAHE fails)."""
        try:
            return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
        except cv2.error:
            return img.copy()

    pore_sigma = float(np.clip(0.5 / max(px_um, 1e-6), 1.5, 9.0))
    pore_view = cv2.GaussianBlur(
        work, (0, 0), sigmaX=pore_sigma, sigmaY=pore_sigma
    )
    clahe_img = _clahe_view(pore_view)
    inv_clahe = np.clip(255 - clahe_img, 0, 255).astype(np.uint8)

    candidate_masks = [
        (pore_view <= float(np.percentile(pore_view, pct))).astype(np.uint8)
        for pct in (18.0, 22.0, 25.0, 35.0)
    ]
    # Otsu on the CLAHE view isolates locally boosted (shadowed) pore walls.
    clahe_otsu, _ = cv2.threshold(clahe_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    candidate_masks.append((clahe_img <= clahe_otsu).astype(np.uint8))
    # Otsu on the inverted view: craters become bright islands there, so the bright
    # class of the inverted histogram is the dark-object class of the original.
    inv_otsu, _ = cv2.threshold(inv_clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    candidate_masks.append((inv_clahe >= inv_otsu).astype(np.uint8))

    min_pore_px = max(
        9,
        min(
            int(round(math.pi * (0.35 / max(px_um, 1e-6)) ** 2)),
            max(9, int(0.01 * float(blur.size))),
        ),
    )
    max_pore_px = 0.35 * float(blur.size)
    # (filled area, circularity, bbox, local mask, pore record) kept together so
    # overlapping candidates can be deduplicated by size before the masks are freed.
    pore_candidates = []
    for candidate_mask in candidate_masks:
        cleaned = cv2.morphologyEx(candidate_mask, cv2.MORPH_OPEN, _ellipse(3))
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, _ellipse(5))
        # Bright adsorbed fat / internal shadow speckle inside a crater must not
        # split or puncture the pore footprint.
        cleaned = _fill_holes(cleaned)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, _ellipse(3))
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            contour_area = float(cv2.contourArea(contour))
            if contour_area < float(min_pore_px) or contour_area > max_pore_px:
                continue
            perimeter = float(cv2.arcLength(contour, True))
            if contour_area <= 0.0 or perimeter <= 0.0:
                continue
            circularity = float(4.0 * math.pi * contour_area / (perimeter ** 2))
            if circularity < 0.30:
                continue
            diameter_um = 2.0 * math.sqrt(contour_area / math.pi) * px_um
            if not 1.5 <= diameter_um <= 5000.0:
                continue
            box_x, box_y, box_w, box_h = cv2.boundingRect(contour)
            if box_w < 2 or box_h < 2:
                continue
            local = np.zeros((box_h, box_w), np.uint8)
            shifted = contour.copy()
            shifted[:, :, 0] -= box_x
            shifted[:, :, 1] -= box_y
            cv2.drawContours(local, [shifted], -1, 1, thickness=cv2.FILLED)
            local_bool = local.astype(bool)
            filled_px = float(np.count_nonzero(local_bool))
            if filled_px <= 0.0:
                continue
            values = blur[box_y : box_y + box_h, box_x : box_x + box_w][local_bool]
            shadow = float(bg_level - float(values.mean()))
            # Every cut can still grab flat matrix patches; genuine craters must be
            # measurably darker than the surrounding material.
            if shadow < 4.0:
                continue
            # Absolute darkness: a crater interior belongs to the dark phase, i.e. it
            # sits clearly below the matrix mode. A percentile cut applied to a
            # featureless field produces thin bands whose interior median equals the
            # matrix mode, and those must never be reported as air bubbles.
            if dark_reference is not None and float(np.median(values)) > dark_reference:
                continue
            # Local contrast-to-noise: a real crater stands out of the material that
            # directly surrounds it. Flat matrix texture - which any percentile cut
            # inevitably splits - has inside ≈ ring and is discarded here, while a
            # medium-gray bubble interior sitting in a bright matrix still passes.
            # Medians / IQR keep neighbouring craters inside the ring from faking a
            # shadow or inflating the local noise estimate.
            ring_pad = max(2, int(round(math.sqrt(filled_px / math.pi) * 0.35)))
            crop_y0 = max(0, box_y - ring_pad)
            crop_y1 = min(blur.shape[0], box_y + box_h + ring_pad)
            crop_x0 = max(0, box_x - ring_pad)
            crop_x1 = min(blur.shape[1], box_x + box_w + ring_pad)
            crop = blur[crop_y0:crop_y1, crop_x0:crop_x1]
            padded_local = np.zeros(crop.shape, np.uint8)
            padded_local[
                box_y - crop_y0 : box_y - crop_y0 + box_h,
                box_x - crop_x0 : box_x - crop_x0 + box_w,
            ] = local
            ring = (cv2.dilate(padded_local, _ellipse(2 * ring_pad + 1)) > 0) & (
                padded_local == 0
            )
            if np.any(ring):
                ring_values = crop[ring].astype(np.float32)
                ring_level = float(np.median(ring_values))
                ring_q25, ring_q75 = np.percentile(ring_values, [25.0, 75.0])
                ring_sigma = float((ring_q75 - ring_q25) / 1.349)
                inside_level = float(np.median(crop[padded_local > 0]))
                prominence_gate = max(
                    6.0, min(1.5 * ring_sigma, 0.5 * max(float(contrast), 1.0))
                )
                if (ring_level - inside_level) < prominence_gate:
                    continue
            pore_candidates.append(
                (
                    filled_px,
                    circularity,
                    (box_x, box_y, box_w, box_h),
                    local_bool,
                    {
                        "d_um": diameter_um,
                        "circ": circularity,
                        "shadow": shadow,
                        "inner_std": float(values.std()),
                    },
                )
            )

    # Deduplicate overlapping candidates: the largest valid contour wins its
    # spatial region, so a wide percentile cut cannot re-add a bubble that the
    # darkest (or a tighter) cut already explained.
    pore_candidates.sort(key=lambda item: (-item[0], -item[1]))
    pores = []
    occupied = np.zeros(blur.shape[:2], dtype=bool)
    for filled_px, _circularity, bbox, local_bool, pore in pore_candidates:
        box_x, box_y, box_w, box_h = bbox
        seen = occupied[box_y : box_y + box_h, box_x : box_x + box_w]
        overlap_fraction = float(np.count_nonzero(seen & local_bool)) / filled_px
        if overlap_fraction >= 0.50:
            continue
        seen |= local_bool
        pores.append(pore)

    # 2. Fine bright matrix globules via white top-hat (isolates objects up to ~3 µm).
    max_kernel = max(3, min(work.shape[:2]) - 1)
    tophat_len = int(np.clip(round(3.0 / max(px_um, 1e-6)), 5, min(41, max_kernel)))
    tophat = cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, _ellipse(tophat_len))
    fat_threshold = max(6.0, float(np.percentile(tophat, 99.0)))
    fat_mask = (tophat >= fat_threshold).astype(np.uint8)
    fat_mask = cv2.morphologyEx(fat_mask, cv2.MORPH_OPEN, _ellipse(3))
    n_fat, _, fat_stats, _ = cv2.connectedComponentsWithStats(fat_mask, 8)
    fat_diams = []
    for idx in range(1, n_fat):
        area = int(fat_stats[idx, cv2.CC_STAT_AREA])
        if area < 3:
            continue
        diameter_um = 2.0 * math.sqrt(area / math.pi) * px_um
        if 0.1 <= diameter_um <= 40.0:
            fat_diams.append(diameter_um)

    # A pore population must be genuinely darker than the matrix noise floor.
    # (Kept as a final safety net: a handful of residual blobs must never be
    # promoted to an air phase.)
    if pores:
        noise_floor = max(6.0, 0.35 * float(contrast))
        if float(np.max([p["shadow"] for p in pores])) < noise_floor:
            pores = []

    air_vals = np.asarray([p["d_um"] for p in pores], dtype=float)
    fat_vals = np.asarray(fat_diams, dtype=float)
    # Even a single prominent air bubble is real evidence: requiring >= 3 pores used
    # to discard micrographs that contain only 1-2 large craters.
    has_pores = bool(air_vals.size >= 1 and float(np.max(air_vals)) >= 2.0)
    has_fine = bool(fat_vals.size >= 15)
    if air_vals.size:
        air_p10, air_p50, air_p95 = (float(np.percentile(air_vals, q)) for q in (10.0, 50.0, 95.0))
        air_d_min = float(np.min(air_vals))
        air_d_max = float(np.max(air_vals))
    else:
        air_p10 = air_p50 = air_p95 = 0.0
        air_d_min = air_d_max = 0.0
    if fat_vals.size:
        fat_p5, fat_p10, fat_p50, fat_p95, fat_p98 = (
            float(np.percentile(fat_vals, q)) for q in (5.0, 10.0, 50.0, 95.0, 98.0)
        )
    else:
        fat_p5 = fat_p10 = fat_p50 = fat_p95 = fat_p98 = 0.0

    # 3. Shadow depth + internal crater variance (adsorbed-fat evidence).
    shadow_depth = float(np.median([p["shadow"] for p in pores])) if pores else 0.0
    speck_density = 0.0
    if np.any(dark):
        speck_density = float((tophat[dark.astype(bool)] >= max(8.0, fat_threshold * 0.5)).mean())
    inner_stds = [p["inner_std"] for p in pores if p["d_um"] >= 2.0]
    internal_speck = bool(
        (inner_stds and float(np.median(inner_stds)) >= 14.0) or speck_density >= 0.02
    )
    # 4. Phase evidence + the user's analysis mode.
    #    current_params is deliberately not read here: the recommendation must be
    #    identical for identical pixels, regardless of what the sidebar currently
    #    holds (the "Current" column of the comparison table shows those values).
    #    ``sample_type`` is an explicit input, not sidebar leakage: the researcher
    #    chose the analysis mode, and the advisor must never override it.
    both_present = bool(has_pores and has_fine and fat_p95 < max(air_p50 * 0.75, 1.0))
    _sem_modes = ("Emulsion", "Whipped Emulsion", "Foam")
    active_sample_type = str(sample_type or "Whipped Emulsion").strip()
    if active_sample_type not in _sem_modes:
        active_sample_type = "Whipped Emulsion"
    # Emulsion -> fat phase only; Foam -> air phase only; Whipped -> both phases.
    diagnoses_air = active_sample_type in ("Whipped Emulsion", "Foam")
    diagnoses_fat = active_sample_type in ("Whipped Emulsion", "Emulsion")
    # AI Detection Target / Two-Pass exists only for Whipped Emulsion in Section 4.
    rec_focus = (
        SEM_FOCUS_TWO_PASS
        if (active_sample_type == "Whipped Emulsion" and both_present)
        else SEM_FOCUS_AIR
    )
    if rec_focus not in (SEM_FOCUS_AIR, SEM_FOCUS_TWO_PASS):
        rec_focus = SEM_FOCUS_AIR

    # 5. Directional size bounds: minima are floored, maxima are ceiled. Every
    #    bound is derived from the measured pixels alone, so the recommendation is
    #    a pure function of (image, calibration).
    default_min_air = float(PARAMETER_WIDGET_DEFAULTS["SEM"]["sem_min_air_um"])
    default_max_air = float(PARAMETER_WIDGET_DEFAULTS["SEM"]["sem_max_air_um"])
    default_min_fat = float(PARAMETER_WIDGET_DEFAULTS["SEM"]["sem_min_fat_um"])
    default_max_fat = float(PARAMETER_WIDGET_DEFAULTS["SEM"]["sem_max_fat_um"])

    if has_pores:
        # min(10.0, 0.65 * smallest bubble): never above the validated 10 µm
        # default, so a field of 25-80 µm bubbles still admits 10-20 µm ones.
        rec_min_air = _clean_micron_min(
            max(0.5, min(default_min_air, air_d_min * 0.65))
        )
        # max(100.0, 1.35 * largest bubble): never below the validated 100 µm
        # default, unless the whole frame is narrower than 80 µm (high magnification)
        # where a 100 µm object cannot physically exist.
        frame_width_um = float(work.shape[1]) * px_um
        air_max_floor = (
            default_max_air
            if frame_width_um >= 80.0
            else max(default_max_air * 0.1, frame_width_um)
        )
        rec_max_air = _clean_micron_max(max(air_max_floor, air_d_max * 1.35))
    else:
        # No pore population measured: fall back to the canonical SEM defaults,
        # never to whatever range the previous image left behind.
        rec_min_air, rec_max_air = default_min_air, default_max_air

    if has_fine:
        rec_min_fat = _clean_micron_min(max(0.1, fat_p5 * 0.60))
        rec_max_fat = _clean_micron_max(max(default_max_fat, fat_p98 * 1.40))
    else:
        rec_min_fat, rec_max_fat = default_min_fat, default_max_fat

    low_contrast = bool(contrast < 65.0 or shadow_depth > 55.0)
    if contrast < 45.0 or shadow_depth > 75.0:
        flow = 0.80
    elif low_contrast:
        flow = 0.75
    else:
        flow = 0.70
    cellprob = -1.5 if low_contrast else -1.0
    # Deep-scan is an image property (adsorbed-fat speckle inside craters) and is
    # never inherited from the currently checked checkbox.
    deepscan = bool(internal_speck)
    dust_score = float(
        np.clip(0.5 * (shadow_depth / 80.0) + 0.5 * (1.0 if internal_speck else 0.0), 0.0, 1.0)
    )

    # Only parameters that actually exist for the active Sample Type are proposed:
    # an Emulsion run has no air-bubble controls in Section 4, a Foam run has no fat
    # controls, and `Sample Type` itself is never recommended.
    recommended_state = {}
    if active_sample_type == "Whipped Emulsion":
        recommended_state["sem_detection_focus_radio"] = rec_focus
    if diagnoses_air:
        recommended_state["sem_min_air_um"] = float(rec_min_air)
        recommended_state["sem_max_air_um"] = float(rec_max_air)
    if diagnoses_fat:
        recommended_state["sem_min_fat_um"] = float(rec_min_fat)
        recommended_state["sem_max_fat_um"] = float(rec_max_fat)
    recommended_state["shared_flow_slider"] = float(flow)
    recommended_state["shared_cellprob_slider"] = float(cellprob)
    if diagnoses_fat:
        recommended_state["shared_fat_circ_slider"] = 0.60
    if diagnoses_air:
        recommended_state["sem_air_circ_slider"] = 0.50
    if active_sample_type == "Whipped Emulsion":
        recommended_state["sem_ads_circ_slider"] = 0.30
        recommended_state["sem_deepscan_checkbox"] = bool(deepscan)
    recommended_state["shared_clahe_checkbox"] = True
    # Low-contrast craters or internal shadow speckle benefit from cyto3's much
    # broader training distribution.
    recommended_state["shared_model_type_select"] = (
        "cyto3" if (low_contrast or internal_speck) else "cyto2"
    )
    return {
        "n_pores": int(air_vals.size),
        "n_globules": int(fat_vals.size),
        "sample_type": active_sample_type,
        "air_p10": air_p10,
        "air_p50": air_p50,
        "air_p95": air_p95,
        "air_d_min": air_d_min,
        "air_d_max": air_d_max,
        "fat_p5": fat_p5,
        "fat_p10": fat_p10,
        "fat_p50": fat_p50,
        "fat_p95": fat_p95,
        "fat_p98": fat_p98,
        "has_pores": has_pores,
        "has_fine": has_fine,
        "both_present": both_present,
        "contrast": contrast,
        "shadow_depth": shadow_depth,
        "speck_density": speck_density,
        "internal_speck": internal_speck,
        "dust_score": dust_score,
        "low_contrast": low_contrast,
        "flow": flow,
        "cellprob": cellprob,
        "recommended": recommended_state,
    }



def _light_summary_metrics(diag: dict) -> dict:
    """Measured facts shown as diagnostic badges."""
    return {
        "Droplet Ø (P5-P95)": f"{diag['d5']:.1f}-{diag['d95']:.1f} µm",
        "AI Target Ø": f"{diag['expected_droplet']:.1f} µm",
        "Crystal Striation / Packing": (
            f"{diag['striation_density'] * 100:.0f}% · {diag['packing']:.2f}"
        ),
        "Optical Contrast (P95-P5)": f"{diag['contrast']:.0f} GL",
        "Recommended Profile": (
            "❄️ Crystallized Fat" if diag["crystallized"] else "💧 Liquid Fat"
        ),
    }


def _light_comparison_rows(diag: dict, current_params: dict) -> list:
    """Educational Current vs. Recommended table for brightfield light microscopy."""
    rec = diag["recommended"]
    crystallized = bool(diag["crystallized"])
    if crystallized:
        profile_why = (
            f"Black-hat striation density inside eroded globule interiors is "
            f"{diag['striation_density']:.1%} (internal std {diag['internal_std']:.1f} GL, "
            f"packing {diag['packing']:.0%}, Laplacian energy {diag['lap_energy']:.1f}). "
            "These dark refraction lines are the optical signature of internal fat "
            "crystals; edge-preserving smoothing plus strict convexity keeps each "
            "globule intact instead of splitting it along crystal needles."
        )
    else:
        profile_why = (
            f"Globule interiors are optically smooth (striation density "
            f"{diag['striation_density']:.1%}, internal std {diag['internal_std']:.1f} GL, "
            f"packing {diag['packing']:.0%}); smoothing and the extra convexity "
            "constraint would only erode genuine diffuse droplet boundaries."
        )

    if rec["shared_model_type_select"] == "cyto3":
        if diag["crystal_pipeline_active"] and diag["contrast"] < 75.0:
            model_why = (
                f"Contrast is {diag['contrast']:.0f} GL (< 75), so even with smoothing "
                f"{diag['smoothing_strength']} + multi-scale the faint crystal boundaries "
                "benefit from cyto3's broader multi-modality training. Measured striation "
                f"density {diag['striation_density']:.1%}, internal std "
                f"{diag['internal_std']:.1f} GL."
            )
        else:
            model_why = (
                f"Low optical contrast ({diag['contrast']:.0f} GL < 65) makes faint "
                "droplet boundaries ambiguous; cyto3's super-generalist training recovers "
                f"them better than cyto2. Striation density "
                f"{diag['striation_density']:.1%}, internal std {diag['internal_std']:.1f} GL."
            )
    elif diag["crystal_pipeline_active"]:
        model_why = (
            f"Smoothing {diag['smoothing_strength']} + multi-scale already erase internal "
            f"crystal refraction lines cleanly, and contrast is {diag['contrast']:.0f} GL "
            "(≥ 75), so cyto2 reaches the same boundaries much faster than cyto3."
        )
    else:
        model_why = (
            f"Globule interiors are smooth (striation density "
            f"{diag['striation_density']:.1%}, internal std {diag['internal_std']:.1f} GL) "
            f"and contrast is adequate ({diag['contrast']:.0f} GL); cyto2 reaches the "
            "same boundaries much faster."
        )

    rows = [
        _comparison_row(
            "light_emulsion_profile_radio",
            "Emulsion Droplet Profile",
            rec["light_emulsion_profile_radio"],
            current_params,
            profile_why,
        ),
        _comparison_row(
            "light_expected_droplet_um",
            "Typical Droplet Diameter for AI (µm)",
            rec["light_expected_droplet_um"],
            current_params,
            (
                (
                    "A marker-controlled watershed seeded by distance-transform maxima "
                    f"(min peak separation {diag['min_peak_sep_px']} px) separates touching "
                    "globules. For crystallized multi-scale segmentation the robust Sauter "
                    f"D[3,2] = {diag['d_sauter']:.2f} µm (winsorized at P85 = "
                    f"{diag['sauter_cap']:.2f} µm) is blended 50/50 with P82 = "
                    f"{diag['p82']:.2f} µm, giving {diag['expected_droplet']:.1f} µm. "
                    "That keeps the 1.0× pass from cutting inside 15-24 µm globules, "
                    "where a number-median scale of ~6.5 µm split them into two lobes."
                )
                if diag["use_crystal_scale"]
                else (
                    "A marker-controlled watershed seeded by distance-transform maxima "
                    f"(min peak separation {diag['min_peak_sep_px']} px) separates touching "
                    f"globules. Area-weighted D[2,1] = {diag['d_area_weighted']:.2f} µm and "
                    f"P75 = {diag['d75']:.2f} µm blend to {diag['expected_droplet']:.1f} µm, "
                    "so tiny interstitial droplets cannot drag the AI scale down."
                )
            ),
        ),
        _comparison_row(
            "light_min_fat_size_input",
            "Min Fat Particle Size (µm)",
            rec["light_min_fat_size_input"],
            current_params,
            (
                f"The P5 droplet diameter is {diag['d5']:.2f} µm; 65% of it, capped at "
                f"1.0 µm, gives {rec['light_min_fat_size_input']:.2f} µm - enough to "
                "suppress sub-resolution noise while keeping the genuine small-droplet "
                "tail."
            ),
        ),
        _comparison_row(
            "light_max_fat_size_input",
            "Max Fat Particle Size (µm)",
            rec["light_max_fat_size_input"],
            current_params,
            (
                f"P98 = {diag['d98']:.1f} µm; 1.6× P98 and 3.2× the AI target give "
                f"{rec['light_max_fat_size_input']:.1f} µm (always ≥ 25 µm), so "
                "18-25 µm central macro-globules are classified as fat instead of "
                "falling into Unclassified."
            ),
        ),
    ]
    rows.extend(
        [
            _comparison_row(
                "light_multiscale_checkbox",
                "Multi-Scale Globule Detection",
                rec["light_multiscale_checkbox"],
                current_params,
                (
                    f"Size spread P90/P50 = {diag['polydispersity']:.2f} "
                    f"({'broad' if diag['polydispersity'] > 1.6 else 'narrow'}) with "
                    f"{'crystallized' if crystallized else 'liquid'} droplets. Multi-scale "
                    "runs a coarse pass for large globules (avoiding internal splitting) "
                    "plus a fine pass for the small droplet population."
                ),
            ),
            _comparison_row(
                "light_crystal_smooth_slider",
                "Internal Crystal Smoothing Strength",
                rec["light_crystal_smooth_slider"],
                current_params,
                (
                    f"Measured internal black-hat striation density is "
                    f"{diag['striation_density']:.1%}; strength 3 edge-preserving "
                    "smoothing erases those crystal needles before inference, so "
                    "Cellpose sees one continuous droplet instead of several shards."
                    if crystallized
                    else f"Striation density is only {diag['striation_density']:.1%}, so "
                    "smoothing is switched off to preserve the faint refractive rim of "
                    "liquid droplets."
                ),
            ),
            _comparison_row(
                "light_invert_bf_checkbox",
                "Invert Brightfield (Dark-Rim Droplets)",
                rec["light_invert_bf_checkbox"],
                current_params,
                diag["invert_why"],
            ),
            _comparison_row(
                "light_solidity_slider",
                "Matrix Fat Min Solidity",
                rec["light_solidity_slider"],
                current_params,
                (
                    "Crystallized globules are solid convex bodies: Solidity ≥ 0.84 "
                    "rejects crescent shards and inter-droplet background fragments that "
                    "survive circularity filtering."
                    if crystallized
                    else "Liquid droplets are deformable; 0.75 tolerates slight elongation "
                    "while still rejecting concave fragments and shards."
                ),
            ),
        ]
    )
    rows.extend(
        [
            _comparison_row(
                "shared_fat_circ_slider",
                "Matrix Fat Min Circularity",
                rec["shared_fat_circ_slider"],
                current_params,
                (
                    "0.60 accommodates faceted crystal outlines and touching boundaries "
                    "between packed globules."
                    if crystallized
                    else "0.68 rejects rim fragments and elongated debris while keeping "
                    "near-spherical liquid droplets."
                ),
            ),
            _comparison_row(
                "shared_flow_slider",
                "flow_threshold",
                rec["shared_flow_slider"],
                current_params,
                (
                    "Brightfield droplet boundaries are optically crisp, so 0.70 keeps the "
                    "learned flow field stable while tolerating slightly irregular "
                    "crystallized outlines."
                ),
            ),
            _comparison_row(
                "shared_cellprob_slider",
                "cellprob_threshold",
                rec["shared_cellprob_slider"],
                current_params,
                (
                    f"Measured P95-P5 optical contrast is {diag['contrast']:.0f} GL "
                    f"({'< 65, so -1.5 recovers faint droplets' if diag['contrast'] < 65 else 'adequate, so -1.0 avoids background false positives'})."
                ),
            ),
            _comparison_row(
                "shared_clahe_checkbox",
                "Enable CLAHE Preprocessing",
                False,
                current_params,
                "CLAHE is disabled in brightfield: it amplifies the dark refractive halos "
                "and uneven illumination gradients that already dominate the gradient "
                "field, producing spurious boundaries.",
            ),
            _comparison_row(
                "shared_model_type_select",
                "Cellpose Foundation Model",
                rec["shared_model_type_select"],
                current_params,
                model_why,
            ),
        ]
    )
    return rows


def _sem_summary_metrics(diag: dict) -> dict:
    """Three-to-four measured facts shown as diagnostic badges."""

    def _range_text(p10: float, p95: float) -> str:
        if p10 <= 0.0 or p95 <= 0.0:
            return "not detected"
        return f"{p10:.1f}-{p95:.1f} µm"

    return {
        "Pore Ø (P10-P95)": _range_text(diag["air_p10"], diag["air_p95"]),
        "Matrix Globule Ø (P10-P95)": _range_text(diag["fat_p10"], diag["fat_p95"]),
        "Optical Contrast (P95-P5)": f"{diag['contrast']:.0f} GL",
        "Crater Shadow / Speck Score": (
            f"−{diag['shadow_depth']:.0f} GL · {diag['dust_score']:.2f}"
        ),
    }


def _sem_comparison_rows(diag: dict, current_params: dict) -> list:
    """
    Educational Current vs. Recommended table for SEM micrographs.

    The rows are scoped by the *user's* ``Sample Type``: ``Sample Type`` itself is
    never proposed (the advisor must not talk the researcher out of an explicit
    choice), an Emulsion run only compares fat-particle parameters, a Foam run only
    compares air-bubble parameters, and Whipped Emulsion keeps the full multi-phase
    recipe.
    """
    rec = dict(diag["recommended"])
    active_sample_type = str(diag.get("sample_type", "Whipped Emulsion"))
    # Parameters outside the active Sample Type are not proposed; the canonical
    # defaults only keep their (filtered-out) formatting paths harmless.
    rec.setdefault("sem_detection_focus_radio", SEM_FOCUS_AIR)
    rec.setdefault("sem_min_air_um", PARAMETER_WIDGET_DEFAULTS["SEM"]["sem_min_air_um"])
    rec.setdefault("sem_max_air_um", PARAMETER_WIDGET_DEFAULTS["SEM"]["sem_max_air_um"])
    rec.setdefault("sem_min_fat_um", PARAMETER_WIDGET_DEFAULTS["SEM"]["sem_min_fat_um"])
    rec.setdefault("sem_max_fat_um", PARAMETER_WIDGET_DEFAULTS["SEM"]["sem_max_fat_um"])
    rec.setdefault("sem_deepscan_checkbox", False)
    pore_text = (
        f"{diag['n_pores']} near-circular dark craters spanning "
        f"{diag['air_d_min']:.1f}-{diag['air_d_max']:.1f} µm (min-max)"
        if diag["has_pores"]
        else "no large dark craters were segmented"
    )
    globule_text = (
        f"{diag['n_globules']} fine bright matrix globules with P95 = "
        f"{diag['fat_p95']:.2f} µm"
        if diag["has_fine"]
        else "no dense fine-globule population was isolated by the top-hat filter"
    )
    phase_evidence = (
        f"{pore_text} coexist with {globule_text}. Two physically distinct phases "
        "are measured with separate detection scales: the air pass captures dark "
        "craters, the fat pass captures the fine matrix emulsion."
        if diag["both_present"]
        else f"{pore_text}; {globule_text}. Only one phase is statistically dominant, "
        "so the air pass stays on the single measurable phase instead of switching the "
        "detection logic on weak evidence."
    )
    focus_why = (
        "Two-pass is recommended because the pore and globule size distributions barely "
        "overlap: the air pass captures dark craters at the air-bubble scale, then the "
        "fat pass captures the fine matrix emulsion."
        if diag["both_present"]
        else "Air-bubbles-only keeps the dedicated dark-crater detector on the single "
        "dominant phase measured in this field of view; a second pass would only add "
        "runtime and false positives."
    )
    focus_why = f"{phase_evidence} {focus_why}"
    rows = [
        _comparison_row(
            "sem_detection_focus_radio",
            "AI Detection Target",
            rec["sem_detection_focus_radio"],
            current_params,
            focus_why,
        ),
        _comparison_row(
            "sem_min_air_um",
            "Min Air Bubble Size (µm)",
            rec["sem_min_air_um"],
            current_params,
            (
                f"min(10.0 µm, 0.65 × the smallest measured bubble "
                f"{diag['air_d_min']:.1f} µm) = {rec['sem_min_air_um']:.1f} µm after "
                "rounding DOWN to a clean laboratory step. The cap keeps the bound at "
                "or below the validated default, so 10-20 µm bubbles are never excluded "
                "even when every detected crater is large."
                if diag["has_pores"]
                else "No pore population was measured, so the canonical SEM default of "
                "10.0 µm is used (never the range left over from the previous image)."
            ),
        ),
        _comparison_row(
            "sem_max_air_um",
            "Max Air Bubble Size (µm)",
            rec["sem_max_air_um"],
            current_params,
            (
                f"max(100.0 µm, 1.35 × the largest measured bubble "
                f"{diag['air_d_max']:.1f} µm) = {rec['sem_max_air_um']:.1f} µm after "
                "rounding UP to a clean laboratory step. Ceiling rounding plus the 35% "
                "headroom guarantees that no detected bubble can ever be clipped, and "
                "the bound only drops below 100 µm when the whole frame is narrower "
                "than 80 µm."
                if diag["has_pores"]
                else "No pore population was measured, so the canonical SEM default of "
                "100.0 µm is used (never the range left over from the previous image)."
            ),
        ),
    ]
    rows.extend(
        [
            _comparison_row(
                "sem_min_fat_um",
                "Min Fat Particle Size (µm)",
                rec["sem_min_fat_um"],
                current_params,
                (
                    f"0.60 × the top-hat globule P5 ({diag['fat_p5']:.2f} µm) = "
                    f"{rec['sem_min_fat_um']:.2f} µm after rounding DOWN to a clean step: "
                    "sub-resolution texture is removed while the genuine small-droplet "
                    "tail is preserved."
                    if diag["has_fine"]
                    else "The fine-globule population was too sparse to re-bound, so the "
                    "canonical SEM default of 0.20 µm is used."
                ),
            ),
            _comparison_row(
                "sem_max_fat_um",
                "Max Fat Particle Size (µm)",
                rec["sem_max_fat_um"],
                current_params,
                (
                    f"max(5.0 µm, 1.40 × the globule P98 ({diag['fat_p98']:.2f} µm)) = "
                    f"{rec['sem_max_fat_um']:.1f} µm after rounding UP to a clean step: "
                    "the coarse tail of the matrix emulsion is captured without "
                    "swallowing air-crater rims."
                    if diag["has_fine"]
                    else "The fine-globule population was too sparse to re-bound, so the "
                    "canonical SEM default of 5.0 µm is used."
                ),
            ),
            _comparison_row(
                "shared_flow_slider",
                "flow_threshold",
                rec["shared_flow_slider"],
                current_params,
                (
                    f"Global contrast is {diag['contrast']:.0f} GL with a median pore "
                    f"shadow of {diag['shadow_depth']:.0f} GL; a stricter flow bound "
                    "keeps the learned flow field from leaking across blurred crater walls."
                ),
            ),
            _comparison_row(
                "shared_cellprob_slider",
                "cellprob_threshold",
                rec["shared_cellprob_slider"],
                current_params,
                (
                    f"Low contrast ({diag['contrast']:.0f} GL < 65) or deep crater shadow "
                    f"({diag['shadow_depth']:.0f} GL) means faint pores fall below the "
                    "default probability: -1.5 recovers them."
                    if diag["low_contrast"]
                    else f"Contrast ({diag['contrast']:.0f} GL) and crater shadow "
                    f"({diag['shadow_depth']:.0f} GL) are adequate, so -1.0 suppresses "
                    "background false positives."
                ),
            ),
            _comparison_row(
                "sem_air_circ_slider",
                "Air Bubbles Min Circularity",
                0.50,
                current_params,
                "Air bubbles are near-spherical; 0.50 removes irregular inter-particle "
                "gaps while tolerating partially occluded bubble rims.",
            ),
            _comparison_row(
                "shared_fat_circ_slider",
                "Matrix Fat Min Circularity",
                0.60,
                current_params,
                "Matrix fat globules are spherical but often touching; 0.60 keeps merged "
                "round pairs and rejects angular mineral debris.",
            ),
            _comparison_row(
                "sem_ads_circ_slider",
                "Adsorbed Fat Min Circularity",
                0.30,
                current_params,
                "Adsorbed fat sits as caps/patches on curved bubble walls, so a low bound "
                "(0.30) is required to retain these non-spherical interfacial objects.",
            ),
            _comparison_row(
                "sem_deepscan_checkbox",
                "Deep-Scan Adsorbed Fat inside Bubbles",
                rec["sem_deepscan_checkbox"],
                current_params,
                (
                    f"Crater interiors show internal variance (speck density "
                    f"{diag['speck_density']:.3f}), consistent with adsorbed fat globules "
                    "hiding in the dark shadow - a localized deep-scan recovers them."
                    if diag["internal_speck"]
                    else "Crater interiors are homogeneous, so a localized deep-scan would "
                    "only add runtime; deep-scan stays off for this image."
                ),
            ),
            _comparison_row(
                "shared_clahe_checkbox",
                "Enable CLAHE Preprocessing",
                True,
                current_params,
                "SEM craters and shadowed pore walls are locally low-contrast; CLAHE "
                "(clipLimit=2.0) normalises those dark regions before the network sees "
                "the image.",
            ),
            _comparison_row(
                "shared_model_type_select",
                "Cellpose Foundation Model",
                rec["shared_model_type_select"],
                current_params,
                (
                    f"Low contrast ({diag['contrast']:.0f} GL), deep crater shadow "
                    f"({diag['shadow_depth']:.0f} GL) or internal speckle (density "
                    f"{diag['speck_density']:.3f}) requires cyto3's broader multi-modality "
                    "training to separate faint pore walls from matrix texture."
                    if rec["shared_model_type_select"] == "cyto3"
                    else f"Contrast ({diag['contrast']:.0f} GL) and crater definition "
                    f"({diag['shadow_depth']:.0f} GL shadow) are sufficient for the faster "
                    "cyto2 baseline."
                ),
            ),
        ]
    )

    # Scope the educational table to the user's explicit Sample Type: rows whose
    # parameter does not exist in that mode are hidden instead of being "recommended"
    # (e.g. air-bubble bounds in Emulsion, fat bounds in Foam).
    _row_scope = {
        "AI Detection Target": ("Whipped Emulsion",),
        "Min Air Bubble Size (µm)": ("Whipped Emulsion", "Foam"),
        "Max Air Bubble Size (µm)": ("Whipped Emulsion", "Foam"),
        "Min Fat Particle Size (µm)": ("Whipped Emulsion", "Emulsion"),
        "Max Fat Particle Size (µm)": ("Whipped Emulsion", "Emulsion"),
        "Air Bubbles Min Circularity": ("Whipped Emulsion", "Foam"),
        "Matrix Fat Min Circularity": ("Whipped Emulsion", "Emulsion"),
        "Adsorbed Fat Min Circularity": ("Whipped Emulsion",),
        "Deep-Scan Adsorbed Fat inside Bubbles": ("Whipped Emulsion",),
    }
    all_modes = ("Emulsion", "Whipped Emulsion", "Foam")
    return [
        row
        for row in rows
        if active_sample_type in _row_scope.get(row["Parameter"], all_modes)
    ]


def _diagnose_self_shaping_microscopy(
    gray: np.ndarray,
    um_per_px: float,
    current_params: dict,
) -> dict:
    """
    Tailored diagnostics for Light Microscopy Self-Shaping Emulsion micrographs.

    Measures the droplet diameter distribution (P5–P98), optical contrast, and
    pixel scale via :func:`_diagnose_light_microscopy`, while always preserving
    ``LIGHT_PROFILE_SELF_SHAPING`` and tuning vertex-preserving geometry gates.
    """
    base_diag = _diagnose_light_microscopy(gray, um_per_px, current_params)
    try:
        px_um_val = float(um_per_px)
    except (TypeError, ValueError):
        px_um_val = 0.20
    px_um = max(px_um_val if math.isfinite(px_um_val) and px_um_val > 0 else 0.20, 1e-4)

    d5 = float(base_diag["d5"])
    d50 = float(base_diag["d50"])
    d75 = float(base_diag["d75"])
    d95 = float(base_diag["d95"])
    d98 = float(base_diag["d98"])
    d_aw = float(base_diag["d_area_weighted"])
    contrast = float(base_diag["contrast"])
    packing = float(base_diag["packing"])

    expected_droplet = float(
        np.clip(round((0.55 * d_aw + 0.45 * d75) * 2.0) / 2.0, 2.5, 25.0)
    )
    min_size_um = float(round(max(0.35, min(1.0, d5 * 0.60)), 2))
    max_size_um = float(round(max(80.0, d98 * 2.2, expected_droplet * 5.0), 1))

    median_px = d50 / px_um
    min_classify_px = int(np.clip(round(max(12.0, min(16.0, 0.75 * median_px))), 10, 22))
    rod_ar = 2.15
    tri_min = 0.78
    quad_min = 0.80
    min_solidity = 0.84 if packing >= 0.55 else 0.82
    flow = 0.75 if contrast < 60.0 else 0.70
    cellprob = -1.5 if contrast < 60.0 else -1.0
    model_rec = "cyto3" if contrast < 65.0 else "cyto2"

    recommended_state = {
        "light_emulsion_profile_radio": LIGHT_PROFILE_SELF_SHAPING,
        "light_expected_droplet_um": expected_droplet,
        "light_min_fat_size_input": min_size_um,
        "light_max_fat_size_input": max_size_um,
        "self_shaping_min_px_slider": min_classify_px,
        "self_shaping_rod_ar_slider": rod_ar,
        "self_shaping_tri_slider": tri_min,
        "self_shaping_quad_slider": quad_min,
        "self_shaping_solidity_slider": min_solidity,
        "shared_flow_slider": float(flow),
        "shared_cellprob_slider": float(cellprob),
        "shared_clahe_checkbox": False,
        "shared_model_type_select": model_rec,
    }

    summary_metrics = {
        "Droplet Ø (P5-P95)": f"{d5:.1f}-{d95:.1f} µm",
        "AI Target Ø": f"{expected_droplet:.1f} µm",
        "Shape Gate (Min Ø)": f"{min_classify_px} px ({min_classify_px * px_um:.2f} µm)",
        "Optical Contrast (P95-P5)": f"{contrast:.0f} GL",
        "Active Profile": "🔷 Self-Shaping (5 Shapes)",
    }

    comparison_rows = [
        _comparison_row(
            "light_emulsion_profile_radio",
            "Emulsion Droplet Profile",
            LIGHT_PROFILE_SELF_SHAPING,
            current_params,
            (
                "Self-Shaping Emulsion mode is preserved so the vertex-preserving "
                "hybrid extractor and 5-class geometric classifier remain active."
            ),
        ),
        _comparison_row(
            "light_expected_droplet_um",
            "Typical Droplet Diameter for AI (µm)",
            expected_droplet,
            current_params,
            (
                f"Area-weighted mean D[2,1] = {d_aw:.2f} µm and P75 = {d75:.2f} µm "
                f"map Stream B Cellpose rescue to {expected_droplet:.1f} µm "
                f"({expected_droplet / px_um:.0f} px at {px_um:.4f} µm/px) without "
                "over-splitting large faceted droplets."
            ),
        ),
        _comparison_row(
            "light_min_fat_size_input",
            "Min Particle Size (µm)",
            min_size_um,
            current_params,
            (
                f"P5 droplet diameter is {d5:.2f} µm; 60% of P5 ({min_size_um:.2f} µm) "
                "suppresses sub-resolution camera speckle while retaining genuine tiny spheres."
            ),
        ),
        _comparison_row(
            "light_max_fat_size_input",
            "Max Particle Size (µm)",
            max_size_um,
            current_params,
            (
                f"P98 = {d98:.1f} µm; setting {max_size_um:.1f} µm ensures large "
                "polygonal platelets and elongated cooling rods stay classified."
            ),
        ),
        _comparison_row(
            "self_shaping_min_px_slider",
            "Min Shape Classification Diameter (px)",
            min_classify_px,
            current_params,
            (
                f"Median droplet diameter is {median_px:.1f} px; setting the anti-pixelation "
                f"gate to {min_classify_px} px ({min_classify_px * px_um:.2f} µm) prevents "
                "staircased small circles from being misclassified as quadrilaterals or polygons."
            ),
        ),
        _comparison_row(
            "self_shaping_rod_ar_slider",
            "Rod Min Aspect Ratio (L/W)",
            rod_ar,
            current_params,
            "Minimum rotated-box L/W >= 2.15 cleanly isolates elongated rods from ovals.",
        ),
        _comparison_row(
            "self_shaping_tri_slider",
            "Triangle Min Triangularity",
            tri_min,
            current_params,
            (
                "Evaluated with hull triangularity (T_hull >= 0.78) and 3-fold radial FFT "
                "symmetry S_3 so concave cooling triangles are captured cleanly."
            ),
        ),
        _comparison_row(
            "self_shaping_quad_slider",
            "Quadrilateral Min Rectangularity",
            quad_min,
            current_params,
            (
                "Requires rectangularity >= 0.80 (or 4-fold diamond FFT symmetry S_4) with "
                "low circle fill (<= 0.78) and low H_3 so circles never trigger false quads."
            ),
        ),
        _comparison_row(
            "self_shaping_solidity_slider",
            "Min Convexity / Solidity",
            min_solidity,
            current_params,
            (
                f"Packing density is {packing:.0%}; solidity >= {min_solidity:.2f} "
                "rejects concave inter-droplet background gaps and unsplit clusters."
            ),
        ),
        _comparison_row(
            "shared_clahe_checkbox",
            "Enable CLAHE Preprocessing",
            False,
            current_params,
            (
                "Disabled for Self-Shaping brightfield frames so local contrast "
                "equalization never exaggerates dark refraction halos around rims."
            ),
        ),
        _comparison_row(
            "shared_model_type_select",
            "Pretrained Model",
            model_rec,
            current_params,
            (
                f"Optical contrast is {contrast:.0f} GL; {model_rec} provides the best "
                "speed/accuracy balance for Stream B sphere rescue."
            ),
        ),
    ]

    return {
        "modality": "💡 Light Microscopy (🔷 Self-Shaping Emulsion)",
        "summary_metrics": summary_metrics,
        "recommended_widget_state": recommended_state,
        "comparison_rows": comparison_rows,
    }


def diagnose_and_recommend_parameters(
    analysis_img: np.ndarray,
    pixel_to_um_ratio: float,
    is_light_mode: bool,
    current_params: dict,
    sample_type: str = "Whipped Emulsion",
    is_clsm_mode: bool = False,
) -> dict:
    """
    Measure the current micrograph and translate the optics into Cellpose settings.

    The advisor never mutates widget state: it returns a structured proposal that
    the UI shows in an interactive review card. Physical sizes are derived from the
    active calibration (``pixel_to_um_ratio`` µm/px) so both SEM and light
    microscopy modes produce values in µm.

    Args:
        analysis_img: Cropped grayscale micrograph (SEM footer already excluded).
        pixel_to_um_ratio: Active calibration in µm per pixel.
        is_light_mode: ``True`` for brightfield light microscopy, ``False`` for SEM.
        current_params: Mapping of Section 4 / 5 widget keys to their current values.
        sample_type: User-selected SEM ``Sample Type`` (``"Emulsion"`` /
            ``"Whipped Emulsion"`` / ``"Foam"``). The advisor tailors — and never
            overrides — this explicit analysis mode.
        is_clsm_mode: ``True`` for Confocal Fluorescence (single dispersed silica
            phase). The proposal is then expressed with the CLSM widget keys, so an
            Apply click never touches hidden SEM controls and the saved recipe lands
            in the ``"CLSM"`` preset bucket.

    Returns:
        dict: ``modality``, ``summary_metrics``, ``recommended_widget_state``,
        ``sample_type`` and ``comparison_rows`` (Parameter / Current / Recommended /
        Rationale).

    Raises:
        ValueError: If the analysis image is empty.
    """
    gray = np.asarray(analysis_img)
    if gray.size == 0:
        raise ValueError("Empty analysis image - load a micrograph before running the advisor.")

    if is_light_mode:
        _active_profile = str(
            (current_params or {}).get("light_emulsion_profile_radio") or ""
        )
        if _active_profile.startswith("🔷"):
            return _diagnose_self_shaping_microscopy(
                gray, pixel_to_um_ratio, current_params
            )
        diag = _diagnose_light_microscopy(gray, pixel_to_um_ratio, current_params)
        return {
            "modality": "💡 Light Microscopy",
            "summary_metrics": _light_summary_metrics(diag),
            "recommended_widget_state": dict(diag["recommended"]),
            "comparison_rows": _light_comparison_rows(diag, current_params),
        }

    if is_clsm_mode:
        # Confocal Fluorescence: one dispersed silica phase.  The single-phase
        # Emulsion diagnostics already measure exactly what a microsphere bed needs
        # (compact particle diameters), so they are reused and the proposal is
        # translated onto the CLSM widget keys.
        aliased_params = dict(current_params or {})
        aliased_params.setdefault("sem_sample_type_radio", "Emulsion")
        # Polarity matters: the single-phase Emulsion probe looks for BRIGHT compact
        # bodies on a dark background, while a CLSM composite renders the silica
        # cores as DARK discs inside a bright green matrix (exactly what the
        # segmentation uses via ``255 - G``).  Feeding the inversion therefore
        # measures the sphere population instead of the matrix texture.
        clsm_probe_img = cv2.bitwise_not(np.ascontiguousarray(gray, dtype=np.uint8))
        clsm_diag = _diagnose_sem_micrograph(
            clsm_probe_img, pixel_to_um_ratio, aliased_params, sample_type="Emulsion"
        )
        key_map = {
            "sem_min_fat_um": "clsm_min_particle_size_input",
            "sem_max_fat_um": "clsm_max_particle_size_input",
            "shared_fat_circ_slider": "clsm_microsphere_circ_slider",
        }
        recommended: dict = {}
        for key, value in clsm_diag["recommended"].items():
            mapped_key = key_map.get(key)
            if mapped_key is not None:
                recommended[mapped_key] = value
            elif key in (
                "shared_flow_slider",
                "shared_cellprob_slider",
                "shared_clahe_checkbox",
                "shared_model_type_select",
            ):
                recommended[key] = value
        recommended.setdefault(
            "clsm_microsphere_um", CLSM_DEFAULT_MICROSPHERE_UM
        )
        # Size window: the SEM-style top-hat probe cannot resolve a densely packed
        # colloidal bed (it isolates only the brightest specks, e.g. P10-P95 =
        # 2.0-3.4 µm on Snap-22.tif), so proposing *its* bounds would silently throw
        # away most real spheres.  The window is therefore anchored on the physical
        # AI target scale (a ±2-stop / ×4 window), and the probe statistics stay
        # visible in the diagnostics above as measured reference values.
        target_um = float(recommended.get("clsm_microsphere_um", CLSM_DEFAULT_MICROSPHERE_UM))
        target_um = float(np.clip(target_um, 1.0, 60.0))
        recommended["clsm_min_particle_size_input"] = round(max(0.50, 0.25 * target_um), 2)
        recommended["clsm_max_particle_size_input"] = round(
            min(500.0, max(2.0 * target_um, 4.0 * target_um)), 2
        )

        diameter_text = (
            f"{clsm_diag['fat_p10']:.1f}-{clsm_diag['fat_p95']:.1f} µm"
            if clsm_diag["has_fine"]
            else "not resolvable by the top-hat probe"
        )
        target_um_text = f"{target_um:.1f} µm"
        measured_why = (
            f"The bright compact probe of this CLSM field spans {diameter_text} "
            f"(P10-P95, {clsm_diag['n_globules']} objects), but a dense colloidal bed "
            "is only partially resolved by that probe. The silica size window is "
            f"therefore anchored on the physical AI target scale ({target_um_text}): "
            "0.25 x target as the lower bound and 4 x target as the upper bound, so "
            "every sphere of the population survives the size filter."
        )
        rows = [
            _comparison_row(
                "clsm_min_particle_size_input",
                "Min Particle Size (µm)",
                recommended["clsm_min_particle_size_input"],
                current_params,
                measured_why,
            ),
            _comparison_row(
                "clsm_max_particle_size_input",
                "Max Particle Size (µm)",
                recommended["clsm_max_particle_size_input"],
                current_params,
                measured_why,
            ),
            _comparison_row(
                "clsm_microsphere_circ_slider",
                "Microsphere Min Circularity",
                recommended["clsm_microsphere_circ_slider"],
                current_params,
                "Silica microspheres are compact by nature; a 0.60 circularity gate "
                "keeps complete spheres and drops aggregate debris and rim shards, "
                "while the watershed split already separates touching spheres.",
            ),
            _comparison_row(
                "shared_flow_slider",
                "flow_threshold",
                recommended["shared_flow_slider"],
                current_params,
                "Flow threshold controls how much boundary error Cellpose tolerates. "
                "0.70 is the validated default for crisp fluorescent sphere rims.",
            ),
            _comparison_row(
                "shared_cellprob_slider",
                "cellprob_threshold",
                recommended["shared_cellprob_slider"],
                current_params,
                "A negative cell-probability threshold lets the network accept dim "
                "cores inside dense agglomerates instead of only the bright ones.",
            ),
            _comparison_row(
                "shared_clahe_checkbox",
                "Enable CLAHE Preprocessing",
                recommended["shared_clahe_checkbox"],
                current_params,
                "CLAHE locally normalises the green matrix / magenta shell contrast, "
                "which keeps small spheres in shadowed cavities visible.",
            ),
        ]
        return {
            "modality": "🔦 Confocal Fluorescence",
            "sample_type": "Emulsion (CLSM silica microspheres)",
            "summary_metrics": _sem_summary_metrics(clsm_diag),
            "recommended_widget_state": recommended,
            "comparison_rows": rows,
        }

    diag = _diagnose_sem_micrograph(
        gray, pixel_to_um_ratio, current_params, sample_type=sample_type
    )
    return {
        "modality": "🔬 SEM Micrograph",
        "sample_type": str(diag.get("sample_type", sample_type)),
        "summary_metrics": _sem_summary_metrics(diag),
        "recommended_widget_state": dict(diag["recommended"]),
        "comparison_rows": _sem_comparison_rows(diag, current_params),
    }


# ---------------------------------------------------------------------------
# Visual Ruler: self-contained HTML5 caliper (no websocket, zero latency)
# ---------------------------------------------------------------------------
# The template is rendered with ``st.components.v1.html`` and therefore lives
# entirely in the browser: dragging a line never triggers a Streamlit rerun, so
# the measurement appears instantly and cannot be lost by a websocket hiccup.
#
# The markup is deliberately styled like a native Streamlit card (white card,
# 1px #e6e9ef border, 8px radius, "Source Sans Pro" typography, dark slate
# #31333F text) so the caliper blends into the light dashboard instead of
# looking like an embedded third-party widget.
#
# __NATIVE_W__ / __NATIVE_H__ are the *native* micrograph dimensions,
# __BITMAP_W__ / __BITMAP_H__ the embedded JPEG dimensions and __UM_PER_PX__ the
# active calibration. Because every pointer event is mapped from CSS pixels to
# bitmap pixels and then to native pixels, the µm value is exact regardless of
# browser zoom, canvas downscaling or CSS responsiveness.
_VISUAL_RULER_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  :root { color-scheme: light; }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: #ffffff; }
  body {
    font-family: "Source Sans Pro", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 14px; color: #31333F;
    -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility;
  }
  .pp-ruler {
    width: 100%; background: #ffffff; border: 1px solid #e6e9ef;
    border-radius: 8px; overflow: hidden;
  }
  /* ---- Compact top bar: measurements left, compact controls right ---- */
  .pp-topbar {
    display: flex; flex-wrap: wrap; align-items: center;
    justify-content: space-between; gap: 6px 16px;
    padding: 7px 10px; border-bottom: 1px solid #e6e9ef; background: #ffffff;
  }
  .pp-metrics { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 16px; }
  .pp-metric { display: inline-flex; align-items: baseline; gap: 5px; white-space: nowrap; }
  .pp-label { font-size: 11.5px; font-weight: 400; color: #555867; }
  .pp-value { font-size: 14px; font-weight: 600; color: #31333F; font-variant-numeric: tabular-nums; }
  .pp-value.accent { color: #ff4b4b; }
  .pp-unit { font-size: 11.5px; font-weight: 400; color: #808495; font-variant-numeric: tabular-nums; }
  .pp-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; }
  .pp-control { display: inline-flex; align-items: center; gap: 5px; font-size: 11.5px; color: #555867; }
  input[type="color"] {
    width: 26px; height: 22px; padding: 0; border: 1px solid #e6e9ef;
    border-radius: 6px; background: #ffffff; cursor: pointer;
  }
  input[type="range"] { width: 76px; accent-color: #ff4b4b; cursor: pointer; }
  .pp-width-val { min-width: 28px; color: #808495; font-variant-numeric: tabular-nums; }
  button {
    font-family: inherit; font-size: 12px; font-weight: 400; line-height: 1.4;
    color: #31333F; background: #ffffff; border: 1px solid #e6e9ef;
    border-radius: 8px; padding: 3px 10px; cursor: pointer;
    transition: border-color .12s ease, color .12s ease, background .12s ease;
  }
  button:hover { border-color: #ff4b4b; color: #ff4b4b; }
  button:active { background: #f6f7f9; }
  /* ---- Micrograph stage: always full column width, zero letterboxing ---- */
  .pp-stage { position: relative; line-height: 0; background: #ffffff; }
  canvas { display: block; width: 100%; height: auto; cursor: crosshair; touch-action: none; }
  .pp-badge {
    position: absolute; transform: translate(-50%, -135%); pointer-events: none;
    background: #ffffff; border: 1px solid #e6e9ef; border-radius: 8px;
    padding: 3px 8px; line-height: 1.35; white-space: nowrap; opacity: 0;
    box-shadow: 0 2px 10px rgba(49, 51, 63, 0.14);
    transition: opacity .07s linear;
  }
  .pp-badge-um {
    display: block; font-size: 12.5px; font-weight: 600; color: #31333F;
    font-variant-numeric: tabular-nums;
  }
  .pp-badge-px {
    display: block; font-size: 10.5px; font-weight: 400; color: #808495;
    font-variant-numeric: tabular-nums;
  }
  /* ---- Auto-hiding measurement history (only after the first line) ---- */
  .pp-table-wrap { display: none; max-height: 168px; overflow-y: auto; border-top: 1px solid #e6e9ef; }
  .pp-table-wrap.visible { display: block; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  th, td { padding: 5px 10px; text-align: right; border-bottom: 1px solid #f0f2f6; }
  th {
    position: sticky; top: 0; background: #f6f7f9; color: #555867;
    font-size: 10.5px; font-weight: 600; letter-spacing: .03em; text-transform: uppercase;
  }
  th:first-child, td:first-child { text-align: left; }
  tbody tr:last-child td { border-bottom: none; }
  tbody tr:hover { background: #fafbfc; }
</style>
</head>
<body>
<div class="pp-ruler" id="pp-ruler">
  <div class="pp-topbar">
    <div class="pp-metrics">
      <span class="pp-metric">
        <span class="pp-label">Measured Size</span>
        <span class="pp-value accent" id="v-um">0.00 µm</span>
        <span class="pp-unit" id="v-px">(0.0 px)</span>
      </span>
      <span class="pp-metric">
        <span class="pp-label">Suggested Min (80%)</span>
        <span class="pp-value" id="v-min">0.00 µm</span>
      </span>
      <span class="pp-metric">
        <span class="pp-label">Suggested Max (120%)</span>
        <span class="pp-value" id="v-max">0.00 µm</span>
      </span>
    </div>
    <div class="pp-controls">
      <label class="pp-control" title="Measurement line colour">Line Color
        <input type="color" id="line-color" value="#ff4b4b" />
      </label>
      <label class="pp-control" title="Measurement line thickness">Line Width
        <input type="range" id="line-width" min="1" max="10" step="1" value="3" />
        <span class="pp-width-val" id="line-width-val">3 px</span>
      </label>
      <button type="button" id="btn-undo" title="Remove the last measurement line">↩️ Undo</button>
      <button type="button" id="btn-clear" title="Remove every measurement line">🗑️ Clear</button>
    </div>
  </div>
  <div class="pp-stage">
    <canvas id="ruler-canvas"></canvas>
    <div class="pp-badge" id="badge">
      <span class="pp-badge-um" id="badge-um">0.00 µm</span>
      <span class="pp-badge-px" id="badge-px">0.0 px</span>
    </div>
  </div>
  <div class="pp-table-wrap" id="table-wrap">
    <table>
      <thead>
        <tr><th>Line #</th><th>Length (px)</th><th>Length (µm)</th><th>Suggested Min (µm)</th><th>Suggested Max (µm)</th></tr>
      </thead>
      <tbody id="history"></tbody>
    </table>
  </div>
</div>
<script>
(function () {
  "use strict";

  // ---- Streamlit iframe bootstrap -----------------------------------------
  // The component lives in a same-origin iframe created by
  // ``st.components.v1.html``. Announcing componentReady and then
  // setFrameHeight keeps the iframe exactly as tall as its content, so the
  // auto-hiding history table never leaves a gap and is never clipped.
  function postToStreamlit(message) {
    try { window.parent.postMessage(message, "*"); } catch (err) { /* standalone */ }
  }
  postToStreamlit({ isStreamlitMessage: true, type: "streamlit:componentReady", apiVersion: 1 });

  // ---- Native micrograph geometry & calibration (injected by app.py) --------
  var NATIVE_W = __NATIVE_W__;
  var NATIVE_H = __NATIVE_H__;
  var BITMAP_W = __BITMAP_W__;
  var BITMAP_H = __BITMAP_H__;
  var UM_PER_PX = __UM_PER_PX__;
  var IMAGE_SRC = "__IMAGE_SRC__";

  var root = document.getElementById("pp-ruler");
  var canvas = document.getElementById("ruler-canvas");
  var stage = canvas.parentNode;
  var ctx = canvas.getContext("2d");
  var badge = document.getElementById("badge");
  var badgeUm = document.getElementById("badge-um");
  var badgePx = document.getElementById("badge-px");
  var historyBody = document.getElementById("history");
  var tableWrap = document.getElementById("table-wrap");
  var colorInput = document.getElementById("line-color");
  var widthInput = document.getElementById("line-width");
  var widthLabel = document.getElementById("line-width-val");

  var lines = [];
  var drag = null;
  var preview = null;
  var lineSeq = 0;
  var bgReady = false;
  var bg = new Image();

  canvas.width = BITMAP_W;
  canvas.height = BITMAP_H;

  // Keep the surrounding iframe in sync with the rendered content height.
  var frameTimer = null;
  function syncFrameHeight() {
    if (!root) { return; }
    var height = Math.ceil(root.getBoundingClientRect().height) + 2;
    postToStreamlit({
      isStreamlitMessage: true,
      type: "streamlit:setFrameHeight",
      height: height
    });
  }
  function scheduleFrameHeight() {
    if (frameTimer) { window.clearTimeout(frameTimer); }
    frameTimer = window.setTimeout(syncFrameHeight, 30);
  }

  // ---- Geometry helpers ----------------------------------------------------
  // CSS pixel -> canvas bitmap pixel.
  function toBitmap(evt) {
    var rect = canvas.getBoundingClientRect();
    var scaleX = rect.width ? canvas.width / rect.width : 1;
    var scaleY = rect.height ? canvas.height / rect.height : 1;
    return {
      x: (evt.clientX - rect.left) * scaleX,
      y: (evt.clientY - rect.top) * scaleY
    };
  }

  // Bitmap pixel delta -> native micrograph pixel length.
  // X and Y are scaled independently so a non-square canvas / downscaled bitmap
  // can never skew the result.
  function nativePx(dxBitmap, dyBitmap) {
    var dx = dxBitmap * (NATIVE_W / BITMAP_W);
    var dy = dyBitmap * (NATIVE_H / BITMAP_H);
    return Math.sqrt(dx * dx + dy * dy);
  }

  function fmt(value, digits) {
    var number = Number(value);
    if (!isFinite(number)) { return (0).toFixed(digits); }
    return number.toFixed(digits);
  }

  // Bitmap pixels per CSS pixel, so strokes and labels stay readable while the
  // bitmap is scaled down to the column width.
  function bitmapScale() {
    var cssWidth = canvas.getBoundingClientRect().width;
    if (!(cssWidth > 0)) { return 1; }
    return BITMAP_W / cssWidth;
  }

  // ---- Live dashboard ------------------------------------------------------
  function updateDashboard(pixelLength) {
    var um = pixelLength * UM_PER_PX;
    document.getElementById("v-um").textContent = fmt(um, 2) + " µm";
    document.getElementById("v-px").textContent = "(" + fmt(pixelLength, 1) + " px)";
    document.getElementById("v-min").textContent = fmt(um * 0.8, 2) + " µm";
    document.getElementById("v-max").textContent = fmt(um * 1.2, 2) + " µm";
    return um;
  }

  function updateBadge(evt, pixelLength, um) {
    if (!(um > 0)) { hideBadge(); return; }
    var rect = stage.getBoundingClientRect();
    badge.style.left = (evt.clientX - rect.left) + "px";
    badge.style.top = (evt.clientY - rect.top) + "px";
    badge.style.opacity = "1";
    badgeUm.textContent = fmt(um, 2) + " µm";
    badgePx.textContent = fmt(pixelLength, 1) + " px";
  }

  function hideBadge() { badge.style.opacity = "0"; }

  // Keep stroke thickness visually constant even when the bitmap is downscaled.
  function strokeWidth() {
    var requested = parseFloat(widthInput.value) || 3;
    return Math.max(1, requested * bitmapScale());
  }

  // ---- Rendering -----------------------------------------------------------
  function drawScaleBar() {
    if (!(UM_PER_PX > 0)) { return; }
    var candidates = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000];
    var target = BITMAP_W * 0.16;
    var chosen = candidates[0];
    for (var i = 0; i < candidates.length; i++) {
      var candidatePx = (candidates[i] / UM_PER_PX) * (BITMAP_W / NATIVE_W);
      if (candidatePx <= target) { chosen = candidates[i]; }
    }
    var barPx = (chosen / UM_PER_PX) * (BITMAP_W / NATIVE_W);
    var pad = Math.max(9, BITMAP_W * 0.012);
    var y = BITMAP_H - pad;
    var fontSize = Math.max(11, Math.round(BITMAP_W * 0.015));

    ctx.save();
    ctx.lineCap = "butt";
    ctx.strokeStyle = "rgba(0, 0, 0, 0.85)";
    ctx.lineWidth = Math.max(4, BITMAP_W * 0.006);
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(pad + barPx, y); ctx.stroke();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = Math.max(2, BITMAP_W * 0.0025);
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(pad + barPx, y); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(pad, y - fontSize * 0.45); ctx.lineTo(pad, y + fontSize * 0.45);
    ctx.moveTo(pad + barPx, y - fontSize * 0.45); ctx.lineTo(pad + barPx, y + fontSize * 0.45);
    ctx.stroke();
    ctx.font = "bold " + fontSize + "px sans-serif";
    ctx.textBaseline = "bottom";
    var label = chosen + " µm";
    ctx.lineWidth = Math.max(2, BITMAP_W * 0.0035);
    ctx.strokeStyle = "rgba(0, 0, 0, 0.85)";
    ctx.strokeText(label, pad, y - fontSize * 0.7);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, pad, y - fontSize * 0.7);
    ctx.restore();
  }

  function drawSegment(segment, isPreview) {
    var lw = strokeWidth();
    ctx.save();
    ctx.strokeStyle = segment.color;
    ctx.fillStyle = segment.color;
    ctx.lineWidth = lw;
    ctx.lineCap = "round";
    if (isPreview) { ctx.setLineDash([lw * 2.4, lw * 2.0]); }
    ctx.beginPath();
    ctx.moveTo(segment.x1, segment.y1);
    ctx.lineTo(segment.x2, segment.y2);
    ctx.stroke();
    ctx.setLineDash([]);

    var radius = Math.max(2.5, lw * 1.25);
    ctx.beginPath(); ctx.arc(segment.x1, segment.y1, radius, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(segment.x2, segment.y2, radius, 0, Math.PI * 2); ctx.fill();

    if (!isPreview) {
      var fontSize = Math.max(12, Math.round(BITMAP_W * 0.017));
      var text = fmt(segment.um, 2) + " µm";
      var midX = (segment.x1 + segment.x2) / 2;
      var midY = (segment.y1 + segment.y2) / 2 - fontSize * 0.85;
      ctx.font = "bold " + fontSize + "px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      var textWidth = ctx.measureText(text).width;
      var padX = fontSize * 0.4;
      var boxHeight = fontSize * 1.5;
      // Light chip keeps the label readable on any micrograph without breaking
      // the light UI look of the component.
      ctx.fillStyle = "rgba(255, 255, 255, 0.93)";
      ctx.fillRect(
        midX - textWidth / 2 - padX, midY - boxHeight / 2,
        textWidth + padX * 2, boxHeight
      );
      ctx.strokeStyle = segment.color;
      ctx.lineWidth = Math.max(1, lw * 0.35);
      ctx.strokeRect(
        midX - textWidth / 2 - padX, midY - boxHeight / 2,
        textWidth + padX * 2, boxHeight
      );
      ctx.fillStyle = "#31333F";
      ctx.fillText(text, midX, midY);
    }
    ctx.restore();
  }

  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (bgReady) { ctx.drawImage(bg, 0, 0, BITMAP_W, BITMAP_H); }
    drawScaleBar();
    for (var i = 0; i < lines.length; i++) { drawSegment(lines[i], false); }
    if (preview) { drawSegment(preview, true); }
  }

  // ---- Measurement history (hidden until the first line is drawn) ----------
  function renderHistory() {
    historyBody.innerHTML = "";
    if (lines.length > 0) {
      tableWrap.classList.add("visible");
    } else {
      tableWrap.classList.remove("visible");
    }
    for (var i = lines.length - 1; i >= 0; i--) {
      var line = lines[i];
      var cells = [
        "#" + line.id,
        fmt(line.px, 1),
        fmt(line.um, 2),
        fmt(line.um * 0.8, 2),
        fmt(line.um * 1.2, 2)
      ];
      var row = document.createElement("tr");
      for (var c = 0; c < cells.length; c++) {
        var cell = document.createElement("td");
        cell.textContent = cells[c];
        row.appendChild(cell);
      }
      historyBody.appendChild(row);
    }
    scheduleFrameHeight();
  }

  // ---- Interaction ---------------------------------------------------------
  function finishDrag(evt) {
    if (!drag) { return; }
    var pixelLength = nativePx(drag.x2 - drag.x1, drag.y2 - drag.y1);
    if (pixelLength >= 1.5) {
      lineSeq += 1;
      lines.push({
        id: lineSeq,
        x1: drag.x1, y1: drag.y1, x2: drag.x2, y2: drag.y2,
        px: pixelLength,
        um: pixelLength * UM_PER_PX,
        color: colorInput.value
      });
      updateDashboard(pixelLength);
      renderHistory();
    }
    drag = null;
    preview = null;
    hideBadge();
    draw();
    if (evt && evt.preventDefault) { evt.preventDefault(); }
  }

  canvas.addEventListener("pointerdown", function (evt) {
    if (evt.button !== undefined && evt.button > 0) { return; }
    var point = toBitmap(evt);
    drag = { x1: point.x, y1: point.y, x2: point.x, y2: point.y };
    preview = { x1: point.x, y1: point.y, x2: point.x, y2: point.y, color: colorInput.value };
    if (canvas.setPointerCapture) {
      try { canvas.setPointerCapture(evt.pointerId); } catch (err) { /* ignore */ }
    }
    updateDashboard(0);
    hideBadge();
    draw();
    evt.preventDefault();
  });

  canvas.addEventListener("pointermove", function (evt) {
    if (!drag) { return; }
    var point = toBitmap(evt);
    drag.x2 = point.x;
    drag.y2 = point.y;
    preview.x2 = point.x;
    preview.y2 = point.y;
    var pixelLength = nativePx(drag.x2 - drag.x1, drag.y2 - drag.y1);
    var um = updateDashboard(pixelLength);
    updateBadge(evt, pixelLength, um);
    draw();
    evt.preventDefault();
  });

  canvas.addEventListener("pointerup", finishDrag);
  canvas.addEventListener("pointercancel", function () {
    drag = null; preview = null; hideBadge(); draw();
  });
  canvas.addEventListener("pointerleave", function () {
    if (!drag) { hideBadge(); }
  });

  document.getElementById("btn-undo").addEventListener("click", function () {
    if (lines.length) { lines.pop(); }
    renderHistory();
    if (lines.length) {
      updateDashboard(lines[lines.length - 1].px);
    } else {
      updateDashboard(0);
    }
    hideBadge();
    draw();
  });

  document.getElementById("btn-clear").addEventListener("click", function () {
    lines = [];
    lineSeq = 0;
    renderHistory();
    updateDashboard(0);
    hideBadge();
    draw();
  });

  colorInput.addEventListener("input", function () { draw(); });
  widthInput.addEventListener("input", function () {
    widthLabel.textContent = widthInput.value + " px";
    draw();
  });

  // ---- Boot ----------------------------------------------------------------
  window.addEventListener("resize", scheduleFrameHeight);

  bg.onload = function () {
    bgReady = true;
    draw();
    scheduleFrameHeight();
  };
  bg.onerror = function () {
    draw();
    scheduleFrameHeight();
  };
  bg.src = IMAGE_SRC;

  renderHistory();
  updateDashboard(0);
  draw();
  syncFrameHeight();
  window.setTimeout(syncFrameHeight, 250);
})();
</script>
</body>
</html>
"""


def build_visual_ruler_html(
    image_src: str,
    native_w: int,
    native_h: int,
    bitmap_w: int,
    bitmap_h: int,
    um_per_px: float,
) -> str:
    """Render the self-contained HTML5 caliper used by the Interactive Dashboard.

    Args:
        image_src: ``data:image/jpeg;base64,...`` URL of the measurement image
            (raw micrograph or segmentation overlay).
        native_w: Native image width in calibration pixels.
        native_h: Native image height in calibration pixels.
        bitmap_w: Width of the embedded JPEG (after optional downscaling).
        bitmap_h: Height of the embedded JPEG.
        um_per_px: Active calibration factor (micrometres per native pixel).

    Returns:
        A complete HTML document string for ``st.components.v1.html``.
    """
    replacements = {
        "__NATIVE_W__": str(int(native_w)),
        "__NATIVE_H__": str(int(native_h)),
        "__BITMAP_W__": str(int(bitmap_w)),
        "__BITMAP_H__": str(int(bitmap_h)),
        "__UM_PER_PX__": repr(float(um_per_px)),
        "__IMAGE_SRC__": image_src,
    }
    html = _VISUAL_RULER_HTML
    for token, value in replacements.items():
        html = html.replace(token, value)
    return html


def encode_image_data_url(
    image: np.ndarray,
    max_width: int = 1600,
    quality: int = 92,
) -> Tuple[str, int, int]:
    """Encode an image as a self-contained ``data:image/jpeg;base64,...`` URL.

    A high-quality JPEG keeps the HTML component payload small (a 1600 px
    micrograph lands well below 1 MB), so the browser-side caliper appears
    instantly, whereas a multi-megabyte base64 PNG used to stall the component.
    The returned bitmap dimensions are used by the browser-side caliper to
    convert dragged (CSS) distances back into *native* micrograph pixels, so
    downscaling never changes the physical measurement.

    Args:
        image: Grayscale (H, W) or colour (H, W, 3/4) uint8 array.
        max_width: Downscale ceiling for the embedded bitmap; ``0`` disables it.
        quality: JPEG quality (1-95); 92 is visually lossless for this purpose.

    Returns:
        ``(data_url, bitmap_width, bitmap_height)``.
    """
    array = np.asarray(image)
    if array.ndim == 2:
        pil_image = Image.fromarray(array).convert("RGB")
    else:
        pil_image = Image.fromarray(
            np.ascontiguousarray(array[:, :, :3])
        ).convert("RGB")

    if max_width and pil_image.width > max_width:
        ratio = max_width / float(pil_image.width)
        new_size = (
            int(max_width),
            max(1, int(round(pil_image.height * ratio))),
        )
        resample = getattr(Image, "Resampling", Image).LANCZOS
        pil_image = pil_image.resize(new_size, resample)

    buffer = io.BytesIO()
    # ``optimize=True`` makes Pillow mis-estimate libjpeg's output buffer, which
    # raises ``OSError: broken data stream when writing image file`` for
    # high-entropy canvases (e.g. sharp overlay edges). The optimisation saves only
    # a few percent, so it is disabled - encoding must never fail.
    pil_image.save(
        buffer,
        format="JPEG",
        quality=int(quality),
        subsampling=0,
    )
    data_url = (
        "data:image/jpeg;base64,"
        + base64.b64encode(buffer.getvalue()).decode("ascii")
    )
    return data_url, int(pil_image.width), int(pil_image.height)


# Configure page layout and aesthetics
st.set_page_config(
    page_title="PhasePix - Quantitative Microstructure & Colloid Analyzer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------- BUILD IDENTITY (v2.0.3) ----------------
# One source of truth for the sidebar build badge *and* the exported session manifest,
# so a manuscript can always be traced back to the exact PhasePix build that produced
# its numbers (together with the source-image SHA-256 recorded in Tab 4).
PHASEPIX_BUILD_VERSION = "v2.1.0"
PHASEPIX_BUILD_DATE = "2026-12-22"
PHASEPIX_BUILD_TITLE = "PhasePix 2.1.0 — Self-Shaping Emulsion ML Analytics & Native Word OMML Docs"


# =============================================================================
# 📚 DOCUMENTATION, SOP & METHODOLOGY HUB (v2.0.1)
# =============================================================================
# The repository ships a ``docs/`` folder that is the *single source of truth*
# for every laboratory procedure (``SOP_*``) and every equation
# (``Methodology_*``) behind the three imaging modalities.  Every document
# exists twice, once as reviewable text and once as a fileable Word document:
#
#     docs/SOP_SEM.md           <->  docs/SOP_SEM.docx
#     docs/Methodology_SEM.md   <->  docs/Methodology_SEM.docx
#     docs/SOP_Light.md         <->  docs/SOP_Light.docx   (a.k.a. SOP_light.docx)
#     docs/Methodology_Light.md <->  docs/Methodology_Light.docx
#     docs/SOP_CLSM.md          <->  docs/SOP_CLSM.docx
#     docs/Methodology_CLSM.md  <->  docs/Methodology_CLSM.docx
#
# * ``.md`` files are versioned in Git, reviewed like code, rendered live in the
#   "📚 SOP & Methodology" tab and mirrored in the Sidebar Quick-Help.  They
#   carry native LaTeX (``$$ ... $$`` / ``$ ... $``) which Streamlit renders
#   with KaTeX, so every symbol is typeset exactly as in the manuscript.
# * ``.docx`` files are what a laboratory signs, prints and archives.  They are
#   generated from the ``.md`` counterpart when that file is missing or newer,
#   BUT a Word file edited or supplied by a human is never overwritten - see
#   ``ensure_docx_from_markdown``: a sidecar manifest
#   (``docs/.docx_generation_manifest.json``) records the SHA-256 of every
#   auto-generated document, so a ``.docx`` whose hash no longer matches is
#   treated as user-supplied and served verbatim.  Reverse direction: when the
#   ``.md`` is absent, ``extract_docx_content`` / ``docx_blocks_to_markdown``
#   read the user's own Word paragraphs *and* tables so the Hub can still
#   display them (python-docx when installed, otherwise a dependency-free
#   OpenXML reader built on ``zipfile`` + ``ElementTree``).
DOCS_DIR = Path(__file__).resolve().parent / "docs"
DOC_KINDS: Tuple[str, ...] = ("SOP", "Methodology")
DOC_MODALITIES: Tuple[str, ...] = ("SEM", "Light", "CLSM")
DOC_MODALITY_LABELS: Dict[str, str] = {
    "SEM": "🔬 SEM Micrograph",
    "Light": "💡 Light Microscopy",
    "CLSM": "🔦 Confocal Fluorescence (CLSM)",
}
DOC_KIND_LABELS: Dict[str, str] = {
    "SOP": "📋 Standard Operating Procedure",
    "Methodology": "📐 Methodology, Equations & Assumptions",
}
DOC_MODALITY_ICONS: Dict[str, str] = {"SEM": "🔬", "Light": "💡", "CLSM": "🔦"}
DOC_TEXT_SUFFIXES: Tuple[str, ...] = (".md", ".docx")
DOC_MANIFEST_FILENAME = ".docx_generation_manifest.json"
LEGACY_DOC_PREFIXES: Tuple[str, ...] = ("SOP_", "Methodology_")
DOC_DOWNLOAD_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)
# Repository root: the one-click updater runs ``git pull`` from here, so a
# PhasePix folder copied to a USB drive can refresh itself in place.
PHASEPIX_REPO_DIR = Path(__file__).resolve().parent
# Label of the interactive Documentation Hub tab (used as the fallback navigation
# target when the running Streamlit release has no ``st.dialog``).
SOP_HUB_TAB_LABEL = "📚 SOP & Methodology"
GIT_PULL_TIMEOUT_S = 15


def doc_sha256_bytes(payload: bytes) -> str:
    """Return the hex SHA-256 of ``payload`` (shared reproducibility helper)."""
    return hashlib.sha256(payload).hexdigest()


def doc_sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of a file, or ``""`` when it cannot be read."""
    try:
        return doc_sha256_bytes(Path(path).read_bytes())
    except OSError:
        return ""


def ensure_docs_dir(docs_dir: Path = DOCS_DIR) -> Path:
    """Create ``docs/`` when missing and return it as a ``Path``."""
    docs_dir = Path(docs_dir)
    try:
        docs_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        # A read-only checkout still serves whatever documents already exist.
        pass
    return docs_dir


def normalize_document_modality(value: str) -> str:
    """Map any modality label/emoji/loose spelling onto ``SEM``/``Light``/``CLSM``."""
    text = str(value or "").strip().lower()
    if "clsm" in text or "confocal" in text or "🔦" in text:
        return "CLSM"
    if "light" in text or "brightfield" in text or "💡" in text:
        return "Light"
    return "SEM"


def normalize_document_kind(value: str) -> str:
    """Map any document label onto ``SOP`` or ``Methodology``."""
    text = str(value or "").strip().lower()
    return "Methodology" if "method" in text else "SOP"


def canonical_document_stem(doc_kind: str, modality: str) -> str:
    """Return the canonical, case-stable stem, e.g. ``Methodology_CLSM``."""
    return f"{normalize_document_kind(doc_kind)}_{normalize_document_modality(modality)}"


def sync_legacy_documents(
    docs_dir: Path = DOCS_DIR,
    project_root: Optional[Path] = None,
) -> List[Path]:
    """Move legacy root-level ``SOP_*`` / ``Methodology_*`` files into ``docs/``.

    Older PhasePix releases (and users upgrading by hand) keep their Word
    procedures next to ``app.py``.  The Hub expects them inside ``docs/``, so the
    first time the Hub is opened every root-level ``.md`` / ``.docx`` file whose
    name starts with ``SOP_`` or ``Methodology_`` is relocated.

    Safety guarantees (this helper runs on a live project folder):

    * an existing ``docs/<name>`` is never overwritten - the root duplicate is
      simply left where it is, so nothing is ever lost;
    * only the two documentation prefixes are touched (``README.md``,
      ``requirements.txt`` etc. are ignored);
    * a failure to move one file never aborts the rest.

    Returns:
        The files that were actually moved, in deterministic order.
    """
    docs_dir = ensure_docs_dir(docs_dir)
    project_root = Path(project_root) if project_root is not None else docs_dir.parent
    moved: List[Path] = []
    try:
        entries = sorted(project_root.iterdir(), key=lambda item: item.name.lower())
    except OSError:
        return moved
    for source in entries:
        if not source.is_file():
            continue
        if source.parent.resolve() == docs_dir.resolve():
            continue
        if source.suffix.lower() not in DOC_TEXT_SUFFIXES:
            continue
        if not source.name.startswith(LEGACY_DOC_PREFIXES):
            continue
        destination = docs_dir / source.name
        if destination.exists():
            continue
        try:
            shutil.move(str(source), str(destination))
        except OSError:
            continue
        moved.append(destination)
    return moved


def find_document_path(
    doc_kind: str,
    modality: str,
    suffix: str,
    docs_dir: Path = DOCS_DIR,
) -> Optional[Path]:
    """Locate one document on disk, tolerating case/separator spelling drift.

    Resolution order (first hit wins):

    1. exact canonical name - ``docs/SOP_CLSM.md``;
    2. case-insensitive canonical name - ``docs/SOP_light.docx`` (the file that
       shipped with v2.0.0 uses a lower-case ``light``);
    3. case/separator-insensitive prefix match - ``docs/SOP-CLSM.md``,
       ``docs/SOP CLSM v2.docx`` and similar hand-renamed copies.
    """
    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        return None
    stem = canonical_document_stem(doc_kind, modality)
    suffix = str(suffix).lower()
    try:
        entries = sorted(docs_dir.iterdir(), key=lambda item: item.name.lower())
    except OSError:
        return None
    # Directory listing (not a direct ``is_file`` probe) keeps the result
    # independent of the host filesystem's case sensitivity: on macOS/Windows an
    # ``is_file()`` call for ``SOP_Light.docx`` would silently succeed against a
    # shipped ``SOP_light.docx`` and the returned path would not exist on Linux.
    files = [entry for entry in entries if entry.is_file()]
    exact_name = f"{stem}{suffix}"
    for entry in files:
        if entry.name == exact_name:
            return entry
    wanted = exact_name.lower()
    for entry in files:
        if entry.name.lower() == wanted:
            return entry
    normalized_stem = stem.lower().replace("-", "_").replace(" ", "_")
    for entry in files:
        if entry.suffix.lower() != suffix:
            continue
        candidate = entry.stem.lower().replace("-", "_").replace(" ", "_")
        if candidate.startswith(normalized_stem):
            return entry
    return None


# One-shot migration of legacy root-level documents into ``docs/`` (idempotent:
# a file that already exists in ``docs/`` always wins, so nothing is overwritten,
# and only ``SOP_*`` / ``Methodology_*`` names are touched). It runs once per
# Streamlit rerun of this module and is a no-op after the first migration.
LEGACY_DOCS_MIGRATED: List[Path] = sync_legacy_documents()


_DOC_TABLE_SEPARATOR_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")
_LATEX_SYMBOLS: Dict[str, str] = {
    r"\mu": "µ",
    r"\times": "×",
    r"\cdot": "·",
    r"\pm": "±",
    r"\leq": "≤",
    r"\le": "≤",
    r"\geq": "≥",
    r"\ge": "≥",
    r"\approx": "≈",
    r"\neq": "≠",
    r"\infty": "∞",
    r"\sum": "Σ",
    r"\prod": "Π",
    r"\sqrt": "√",
    r"\pi": "π",
    r"\theta": "θ",
    r"\phi": "φ",
    r"\varphi": "φ",
    r"\sigma": "σ",
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\rho": "ρ",
    r"\lambda": "λ",
    r"\eta": "η",
    r"\Delta": "Δ",
    r"\Omega": "Ω",
    r"\Sigma": "Σ",
    r"\rightarrow": "→",
    r"\to": "→",
    r"\partial": "∂",
    r"\in": "∈",
    r"\circ": "°",
    r"\degree": "°",
    r"\propto": "∝",
}


def latex_to_plain(text: str) -> str:
    """Flatten native LaTeX into readable Unicode for the Word fallback writer.

    Streamlit renders ``$$ ... $$`` / ``$ ... $`` with KaTeX, but a ``.docx``
    generated without Microsoft Equation support must stay legible in Word,
    Pages and Google Docs.  Greek letters and operators become their Unicode
    equivalents, fractions become ``(a)/(b)`` and grouping braces are dropped.
    """
    plain = str(text or "")
    plain = plain.replace("$$", "").replace("$", "")
    for command, symbol in _LATEX_SYMBOLS.items():
        plain = re.sub(re.escape(command) + r"(?![A-Za-z])", symbol, plain)
    plain = re.sub(r"\\(?:left|right|displaystyle|limits|quad|qquad)(?![A-Za-z])", "", plain)
    plain = re.sub(r"\\[,;:!]", " ", plain)
    plain = re.sub(r"\\(?:mathrm|mathbf|mathit|mathsf|text|operatorname)\{([^{}]*)\}", r"\1", plain)
    plain = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", plain)
    plain = re.sub(r"\\[A-Za-z]+", "", plain)
    plain = plain.replace("{", "").replace("}", "")
    return re.sub(r"[ \t]{2,}", " ", plain).strip()


def strip_inline_markdown(text: str) -> str:
    """Remove inline Markdown/HTML markup so the text is safe in a Word run."""
    plain = latex_to_plain(str(text or ""))
    plain = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", plain)
    plain = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", plain)
    plain = re.sub(r"`{1,3}([^`]*)`{1,3}", r"\1", plain)
    plain = plain.replace("**", "").replace("__", "")
    plain = re.sub(r"(?<![\w*])[*_]([^*_]+)[*_](?![\w*])", r"\1", plain)
    plain = re.sub(r"<br\s*/?>", " ", plain, flags=re.IGNORECASE)
    plain = re.sub(r"<[^>]+>", "", plain)
    return re.sub(r"[ \t]{2,}", " ", plain).strip()


def markdown_blocks(markdown_text: str) -> List[Dict[str, Any]]:
    """Split Markdown into Word-writable blocks with native OMML display math."""
    return parse_markdown_blocks_with_math(markdown_text)


def _docx_paragraph_xml(
    text: str,
    style: Optional[str] = None,
    bold: bool = False,
    indent_twips: int = 0,
) -> str:
    """Build one ``<w:p>`` element (single run) for the OpenXML fallback writer."""
    properties: List[str] = []
    if style:
        properties.append(f'<w:pStyle w:val="{style}"/>')
    if indent_twips > 0:
        properties.append(f'<w:ind w:left="{int(indent_twips)}"/>')
    paragraph_properties = f"<w:pPr>{''.join(properties)}</w:pPr>" if properties else ""
    cleaned = strip_inline_markdown(text)
    if not cleaned:
        return f"<w:p>{paragraph_properties}</w:p>"
    run_properties = "<w:rPr><w:b/><w:bCs/></w:rPr>" if bold else ""
    return (
        f"<w:p>{paragraph_properties}<w:r>{run_properties}"
        f'<w:t xml:space="preserve">{xml_escape(cleaned)}</w:t></w:r></w:p>'
    )


def _docx_table_xml(rows: List[List[str]], header_bold: bool = True) -> str:
    """Build a bordered ``<w:tbl>`` with one paragraph per cell."""
    if not rows:
        return ""
    columns = max(len(row) for row in rows) or 1
    borders = "".join(
        f'<w:{edge} w:val="single" w:sz="6" w:space="0" w:color="BFBFBF"/>'
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV")
    )
    parts: List[str] = [
        '<w:tbl><w:tblPr><w:tblW w:w="5000" w:type="pct"/>'
        f"<w:tblBorders>{borders}</w:tblBorders></w:tblPr>"
    ]
    for row_index, row in enumerate(rows):
        cells = list(row) + [""] * (columns - len(row))
        parts.append("<w:tr>")
        for cell in cells:
            parts.append(
                '<w:tc><w:tcPr><w:tcW w:w="0" w:type="auto"/></w:tcPr>'
                + _docx_paragraph_xml(
                    cell,
                    style="TableText",
                    bold=bool(header_bold and row_index == 0),
                )
                + "</w:tc>"
            )
        parts.append("</w:tr>")
    parts.append("</w:tbl>")
    return "".join(parts)


def _docx_document_xml(blocks: List[Dict[str, Any]], title: str = "") -> str:
    """Render a parsed Markdown block list into ``word/document.xml`` with OMML math."""
    return build_omml_document_xml(blocks, title=title)


def _docx_heading_style_xml(
    style_id: str,
    name: str,
    size_half_points: int,
    spacing_before: int,
    spacing_after: int,
) -> str:
    """Build one Word heading style definition for the fallback ``styles.xml``."""
    outline_level = max(int(style_id[-1]) - 1, 0)
    return (
        f'<w:style w:type="paragraph" w:styleId="{style_id}">'
        f'<w:name w:val="{name}"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
        f'<w:pPr><w:keepNext/><w:spacing w:before="{spacing_before}" w:after="{spacing_after}"/>'
        f'<w:outlineLvl w:val="{outline_level}"/></w:pPr>'
        f'<w:rPr><w:b/><w:bCs/><w:sz w:val="{size_half_points}"/>'
        f'<w:szCs w:val="{size_half_points}"/></w:rPr></w:style>'
    )


def _docx_styles_xml() -> str:
    """Return a self-contained ``word/styles.xml`` (no numbering part required)."""
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:docDefaults><w:rPrDefault><w:rPr>"
        '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
        '<w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr></w:rPrDefault>'
        '<w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="276" w:lineRule="auto"/>'
        "</w:pPr></w:pPrDefault></w:docDefaults>"
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
        '<w:name w:val="Normal"/><w:qFormat/></w:style>'
        '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/>'
        '<w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:after="240"/></w:pPr>'
        '<w:rPr><w:b/><w:sz w:val="40"/><w:szCs w:val="40"/></w:rPr></w:style>'
        + _docx_heading_style_xml("Heading1", "heading 1", 32, 240, 120)
        + _docx_heading_style_xml("Heading2", "heading 2", 28, 220, 100)
        + _docx_heading_style_xml("Heading3", "heading 3", 24, 200, 80)
        + _docx_heading_style_xml("Heading4", "heading 4", 22, 180, 60)
        + '<w:style w:type="paragraph" w:styleId="ListParagraph">'
        '<w:name w:val="List Paragraph"/><w:basedOn w:val="Normal"/><w:qFormat/>'
        '<w:pPr><w:spacing w:after="40"/></w:pPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="TableText">'
        '<w:name w:val="Table Text"/><w:basedOn w:val="Normal"/>'
        '<w:pPr><w:spacing w:after="0"/></w:pPr>'
        '<w:rPr><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="CodeBlock">'
        '<w:name w:val="Code Block"/><w:basedOn w:val="Normal"/>'
        '<w:pPr><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/></w:pPr>'
        '<w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/>'
        '<w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr></w:style>'
        "</w:styles>"
    )


def _docx_core_xml(title: str, author: str = "PhasePix Documentation Hub") -> str:
    """Build ``docProps/core.xml`` (title, author, creation timestamp)."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:dcmitype="http://purl.org/dc/dcmitype/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        f"<dc:title>{xml_escape(title)}</dc:title>"
        f"<dc:creator>{xml_escape(author)}</dc:creator>"
        f"<cp:lastModifiedBy>{xml_escape(author)}</cp:lastModifiedBy>"
        f'<dcterms:created xsi:type="dcterms:W3CDTF">{timestamp}</dcterms:created>'
        f'<dcterms:modified xsi:type="dcterms:W3CDTF">{timestamp}</dcterms:modified>'
        "</cp:coreProperties>"
    )


_DOCX_CONTENT_TYPES_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
    '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
    '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
    '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
    "</Types>"
)

_DOCX_ROOT_RELS_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
    '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
    '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
    "</Relationships>"
)

_DOCX_DOCUMENT_RELS_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    "</Relationships>"
)


def _docx_app_xml() -> str:
    """Build ``docProps/app.xml`` (application name shown in Word properties)."""
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
        "<Application>PhasePix Documentation Hub</Application>"
        "<AppVersion>2.1</AppVersion></Properties>"
    )


def write_minimal_docx(
    blocks: List[Dict[str, Any]],
    docx_path: Path,
    title: str = "",
    author: str = "PhasePix Documentation Hub",
) -> Path:
    """Write a valid, dependency-free ``.docx`` (OpenXML) file from blocks.

    ``python-docx`` is optional in this project (it is deliberately absent from
    ``requirements.txt`` so the portable Windows bundle stays small), therefore
    the writer assembles the minimal OpenXML package by hand with ``zipfile``:

    ``[Content_Types].xml``, ``_rels/.rels``, ``docProps/core.xml``,
    ``docProps/app.xml``, ``word/document.xml``, ``word/styles.xml`` and
    ``word/_rels/document.xml.rels``.

    The result opens in Word, LibreOffice, Pages and Google Docs with real
    Heading 1-4 styles, bulleted paragraphs and bordered tables.  The archive is
    written to a ``.tmp`` sibling and atomically moved into place, so an
    interrupted run can never leave a corrupt document behind.

    Raises:
        OSError: If the destination is not writable.
    """
    destination = Path(docx_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("[Content_Types].xml", _DOCX_CONTENT_TYPES_XML)
            archive.writestr("_rels/.rels", _DOCX_ROOT_RELS_XML)
            archive.writestr("docProps/core.xml", _docx_core_xml(title, author))
            archive.writestr("docProps/app.xml", _docx_app_xml())
            archive.writestr("word/document.xml", _docx_document_xml(blocks, title))
            archive.writestr("word/styles.xml", _docx_styles_xml())
            archive.writestr(
                "word/_rels/document.xml.rels", _DOCX_DOCUMENT_RELS_XML
            )
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass
    return destination


def doc_manifest_path(docs_dir: Path = DOCS_DIR) -> Path:
    """Return the sidecar manifest that tracks auto-generated Word files."""
    return Path(docs_dir) / DOC_MANIFEST_FILENAME


def load_doc_manifest(docs_dir: Path = DOCS_DIR) -> Dict[str, Any]:
    """Read ``docs/.docx_generation_manifest.json`` (empty dict when absent)."""
    try:
        payload = json.loads(doc_manifest_path(docs_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if isinstance(payload, dict) and isinstance(payload.get("documents"), dict):
        return {
            str(name): dict(entry)
            for name, entry in payload["documents"].items()
            if isinstance(entry, dict)
        }
    return {}


def save_doc_manifest(documents: Dict[str, Any], docs_dir: Path = DOCS_DIR) -> None:
    """Persist the auto-generation manifest (best effort, never raises)."""
    payload = {
        "generated_by": "PhasePix Documentation Hub",
        "note": (
            "Entries list the SHA-256 of every Word file PhasePix generated from "
            "its Markdown twin. A .docx whose hash differs from the recorded "
            "value was edited or replaced by a human and is never overwritten."
        ),
        "documents": documents,
    }
    try:
        Path(docs_dir).mkdir(parents=True, exist_ok=True)
        doc_manifest_path(docs_dir).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except OSError:
        pass


def docx_is_user_supplied(
    docx_path: Path,
    docs_dir: Optional[Path] = None,
) -> bool:
    """Return ``True`` when a ``.docx`` was not produced by the Hub generator.

    A file counts as user-supplied when it has no manifest entry, or when its
    current SHA-256 differs from the hash recorded at generation time (i.e. the
    laboratory opened it in Word and saved changes).  Such files are always
    served verbatim and are never regenerated behind the user's back.
    """
    docx_path = Path(docx_path)
    if not docx_path.is_file():
        return False
    docs_dir = Path(docs_dir) if docs_dir is not None else docx_path.parent
    entry = load_doc_manifest(docs_dir).get(docx_path.name) or {}
    recorded = str(entry.get("docx_sha256") or "")
    return recorded != doc_sha256_file(docx_path)


def ensure_docx_from_markdown(
    md_path: Path,
    docx_path: Path,
    docs_dir: Optional[Path] = None,
    title: str = "",
    force: bool = False,
    overwrite_user_docx: bool = False,
) -> Optional[Path]:
    """Guarantee that a downloadable Word twin of ``md_path`` exists.

    Decision table (``md_path`` exists in every branch):

    ==========================  ==========================================
    ``docx_path`` state         Action
    ==========================  ==========================================
    missing                     generate with :func:`write_minimal_docx`
    auto-generated and current  return unchanged (no disk writes)
    auto-generated and stale    regenerate from the Markdown source
    user-supplied               **never touched** - returned verbatim
    ==========================  ==========================================

    "Stale" means the Markdown SHA-256 differs from the hash recorded when the
    Word file was generated, or the ``.docx`` mtime is older than the ``.md``
    mtime.  "Auto-generated" is decided by
    :func:`docx_is_user_supplied`, which compares the live file hash with the
    sidecar manifest - so dropping your own edited ``SOP_*.docx`` into ``docs/``
    immediately makes it authoritative.

    Args:
        md_path: Markdown source (``docs/SOP_CLSM.md``).
        docx_path: Word target (``docs/SOP_CLSM.docx``).
        docs_dir: Folder that owns the generation manifest; defaults to
            ``docx_path.parent``.
        title: Title written into the document properties and as a Title
            paragraph; defaults to the Markdown's first ``# heading``.
        force: Regenerate even when the Word file is already current (used by
            the explicit "Rebuild Word files" action).
        overwrite_user_docx: Allow replacing a user-supplied Word file. Stays
            ``False`` unless the user explicitly asks for it.

    Returns:
        The path of the servable ``.docx``, or ``None`` when neither the
        Markdown nor an existing Word file is available.
    """
    md_path = Path(md_path)
    docx_path = Path(docx_path)
    docs_dir = Path(docs_dir) if docs_dir is not None else docx_path.parent
    if not md_path.is_file():
        return docx_path if docx_path.is_file() else None

    manifest = load_doc_manifest(docs_dir)
    entry = dict(manifest.get(docx_path.name) or {})
    markdown_sha = doc_sha256_file(md_path)

    if docx_path.is_file():
        user_supplied = docx_is_user_supplied(docx_path, docs_dir)
        if user_supplied and not overwrite_user_docx:
            return docx_path
        if not user_supplied and not force:
            same_source = str(entry.get("markdown_sha256") or "") == markdown_sha
            same_generator = str(entry.get("generator") or "") == OMML_GENERATOR_ID
            try:
                newer_than_markdown = (
                    docx_path.stat().st_mtime >= md_path.stat().st_mtime
                )
            except OSError:
                newer_than_markdown = True
            if same_source and same_generator and newer_than_markdown:
                return docx_path

    try:
        markdown_text = md_path.read_text(encoding="utf-8")
        blocks = markdown_blocks(markdown_text)
        document_title = title or next(
            (
                strip_inline_markdown(block.get("text", ""))
                for block in blocks
                if block.get("type") == "heading" and int(block.get("level") or 0) == 1
            ),
            md_path.stem.replace("_", " "),
        )
        write_minimal_docx(blocks, docx_path, title=document_title)
    except (OSError, ValueError, zipfile.BadZipFile):
        # A read-only folder, an exotic filesystem or malformed Markdown must not
        # break the Hub: serve the existing Word file when there is one.
        return docx_path if docx_path.is_file() else None

    manifest[docx_path.name] = {
        "markdown": md_path.name,
        "markdown_sha256": markdown_sha,
        "docx_sha256": doc_sha256_file(docx_path),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generator": OMML_GENERATOR_ID,
    }
    save_doc_manifest(manifest, docs_dir)
    return docx_path


def _docx_local_tag(element: Any) -> str:
    """Return the local (namespace-free) tag name of an lxml/ElementTree node."""
    tag = getattr(element, "tag", "")
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _docx_paragraph_text(element: Any) -> str:
    """Collect the visible text of one ``<w:p>`` element."""
    pieces: List[str] = []
    for node in element.iter():
        tag = _docx_local_tag(node)
        if tag == "t" and node.text:
            pieces.append(node.text)
        elif tag == "tab":
            pieces.append("\t")
        elif tag in {"br", "cr"}:
            pieces.append("\n")
    return "".join(pieces).strip()


def _docx_table_rows(element: Any) -> List[List[str]]:
    """Extract a ``<w:tbl>`` element as a list of rows of cell strings."""
    rows: List[List[str]] = []
    for row in element:
        if _docx_local_tag(row) != "tr":
            continue
        cells: List[str] = []
        for cell in row:
            if _docx_local_tag(cell) != "tc":
                continue
            cell_text = " ".join(
                _docx_paragraph_text(paragraph)
                for paragraph in cell
                if _docx_local_tag(paragraph) == "p"
            ).strip()
            cells.append(re.sub(r"\s{2,}", " ", cell_text))
        if any(cells):
            rows.append(cells)
    return rows


def _docx_blocks_from_python_docx(docx_path: Path) -> Optional[List[Dict[str, Any]]]:
    """Read ordered body blocks with ``python-docx`` (``None`` when unavailable)."""
    try:
        from docx import Document as PythonDocxDocument  # type: ignore
        from docx.table import Table as PythonDocxTable  # type: ignore
        from docx.text.paragraph import Paragraph as PythonDocxParagraph  # type: ignore
    except Exception:
        return None
    try:
        document = PythonDocxDocument(str(docx_path))
        blocks: List[Dict[str, Any]] = []
        for child in document.element.body.iterchildren():
            tag = _docx_local_tag(child)
            if tag == "p":
                text = (PythonDocxParagraph(child, document).text or "").strip()
                if not text:
                    text = _docx_paragraph_text(child)
                if text:
                    blocks.append({"type": "paragraph", "text": text})
            elif tag == "tbl":
                rows = _docx_table_rows(child)
                if not rows:
                    table = PythonDocxTable(child, document)
                    rows = [
                        [(cell.text or "").strip() for cell in row.cells]
                        for row in table.rows
                    ]
                    rows = [row for row in rows if any(cell for cell in row)]
                if rows:
                    blocks.append({"type": "table", "rows": rows})
        return blocks or None
    except Exception:
        return None


def _docx_blocks_from_openxml(docx_path: Path) -> List[Dict[str, Any]]:
    """Dependency-free ordered reader: ``zipfile`` + ``ElementTree``."""
    with zipfile.ZipFile(docx_path) as archive:
        document_xml = archive.read("word/document.xml")
    root = ElementTree.fromstring(document_xml)
    body = next((child for child in root if _docx_local_tag(child) == "body"), root)
    blocks: List[Dict[str, Any]] = []
    for child in body:
        tag = _docx_local_tag(child)
        if tag == "p":
            text = _docx_paragraph_text(child)
            if text:
                blocks.append({"type": "paragraph", "text": text})
        elif tag == "tbl":
            rows = _docx_table_rows(child)
            if rows:
                blocks.append({"type": "table", "rows": rows})
    return blocks


def extract_docx_content(docx_path: Path) -> Optional[Dict[str, Any]]:
    """Read paragraphs *and* tables from a Word file, preserving body order.

    ``python-docx`` is used when it is importable (it understands styles and
    merged cells); otherwise a dependency-free OpenXML reader parses
    ``word/document.xml`` directly, so a laboratory Word file can always be
    displayed by the Hub even when the Markdown twin is missing.

    Returns:
        ``{"blocks": [...], "paragraphs": [...], "tables": [...],
        "engine": "python-docx" | "openxml"}`` or ``None`` when the file is not
        a readable ``.docx`` package.
    """
    docx_path = Path(docx_path)
    if not docx_path.is_file():
        return None
    blocks = _docx_blocks_from_python_docx(docx_path)
    engine = "python-docx"
    if not blocks:
        try:
            blocks = _docx_blocks_from_openxml(docx_path)
        except (OSError, KeyError, ElementTree.ParseError, zipfile.BadZipFile):
            return None
        engine = "openxml"
    paragraphs = [
        block.get("text", "") for block in blocks if block.get("type") == "paragraph"
    ]
    tables = [
        block.get("rows") or [] for block in blocks if block.get("type") == "table"
    ]
    return {
        "blocks": blocks,
        "paragraphs": paragraphs,
        "tables": tables,
        "engine": engine,
    }


def docx_blocks_to_markdown(
    blocks: List[Dict[str, Any]],
    title: str = "",
    heading: Optional[str] = None,
) -> str:
    """Render extracted Word blocks as Markdown for the Hub's on-screen view.

    Used when a user drops a custom ``SOP_*.docx`` / ``Methodology_*.docx`` into
    ``docs/`` without a Markdown twin: paragraphs become text lines and tables
    become GitHub-flavoured pipe tables, so nothing is silently hidden.
    """
    lines: List[str] = []
    if heading or title:
        lines.extend([f"# {heading or title}", ""])
    for block in blocks:
        if block.get("type") == "table":
            rows = [list(row) for row in (block.get("rows") or [])]
            if not rows:
                continue
            width = max(len(row) for row in rows)
            normalized = [row + [""] * (width - len(row)) for row in rows]

            def escape_cell(value: Any) -> str:
                return str(value).replace("|", r"\|").replace("\n", " ")

            lines.append("| " + " | ".join(escape_cell(c) for c in normalized[0]) + " |")
            lines.append("|" + "|".join([" --- "] * width) + "|")
            for row in normalized[1:]:
                lines.append("| " + " | ".join(escape_cell(c) for c in row) + " |")
            lines.append("")
        else:
            lines.extend([str(block.get("text", "")), ""])
    return "\n".join(lines).strip()


def documentation_status(
    doc_kind: str,
    modality: str,
    docs_dir: Path = DOCS_DIR,
) -> Dict[str, Any]:
    """Describe one ``(kind, modality)`` pair without touching the disk.

    Returns a dictionary with the resolved paths, per-format availability flags,
    whether the Word file is user-supplied (and therefore authoritative), and
    whether the Markdown is newer than the Word twin (a rebuild is pending).
    """
    docs_dir = Path(docs_dir)
    kind = normalize_document_kind(doc_kind)
    modality = normalize_document_modality(modality)
    stem = f"{kind}_{modality}"
    markdown_path = find_document_path(kind, modality, ".md", docs_dir)
    docx_path = find_document_path(kind, modality, ".docx", docs_dir)
    user_supplied = bool(docx_path) and docx_is_user_supplied(docx_path, docs_dir)
    rebuild_pending = False
    if markdown_path and docx_path and not user_supplied:
        try:
            rebuild_pending = (
                markdown_path.stat().st_mtime > docx_path.stat().st_mtime
            ) or (
                str(
                    (load_doc_manifest(docs_dir).get(docx_path.name) or {}).get(
                        "markdown_sha256"
                    )
                    or ""
                )
                != doc_sha256_file(markdown_path)
            )
        except OSError:
            rebuild_pending = False
    elif markdown_path and not docx_path:
        rebuild_pending = True
    return {
        "kind": kind,
        "modality": modality,
        "stem": stem,
        "kind_label": DOC_KIND_LABELS.get(kind, kind),
        "modality_label": DOC_MODALITY_LABELS.get(modality, modality),
        "icon": DOC_MODALITY_ICONS.get(modality, "📄"),
        "markdown_path": markdown_path,
        "docx_path": docx_path,
        "has_markdown": markdown_path is not None,
        "has_docx": docx_path is not None,
        "docx_is_user_supplied": user_supplied,
        "rebuild_pending": rebuild_pending,
        "label": f"{DOC_MODALITY_ICONS.get(modality, '📄')} {kind} · {modality}",
    }


def read_document(
    doc_kind: str,
    modality: str,
    docs_dir: Path = DOCS_DIR,
    ensure_word: bool = True,
) -> Dict[str, Any]:
    """Load one modality document in every format the Hub can offer.

    This is the single entry point the 📚 SOP & Methodology tab and the Sidebar
    Quick-Help use, so both always show identical content:

    * the Markdown source is returned for live rendering (LaTeX included);
    * the Word file is (re)generated from that Markdown when it is missing or
      stale, unless the laboratory supplied its own copy;
    * when the Markdown twin is absent, the Word file's paragraphs *and* tables
      are converted to Markdown so the document is still readable on screen;
    * raw ``.docx`` bytes are returned ready for ``st.download_button``.

    Args:
        doc_kind: ``"SOP"`` or ``"Methodology"`` (labels/emoji tolerated).
        modality: ``"SEM"``, ``"Light"`` or ``"CLSM"`` (labels/emoji tolerated).
        docs_dir: Documentation folder, defaults to :data:`DOCS_DIR`.
        ensure_word: When ``True`` (default) a missing/stale ``.docx`` is
            rebuilt so a download is always available.

    Returns:
        A dictionary with ``markdown``, ``markdown_source`` (``"markdown"`` or
        ``"docx"``), ``markdown_path``, ``docx_path``, ``docx_bytes``,
        ``docx_paragraphs``, ``docx_tables``, ``docx_engine``,
        ``docx_is_user_supplied``, ``has_markdown``, ``has_docx`` and the
        descriptive ``kind``/``modality``/``label`` fields.
    """
    docs_dir = ensure_docs_dir(docs_dir)
    kind = normalize_document_kind(doc_kind)
    modality_key = normalize_document_modality(modality)
    stem = f"{kind}_{modality_key}"

    markdown_path = find_document_path(kind, modality_key, ".md", docs_dir)
    docx_path = find_document_path(kind, modality_key, ".docx", docs_dir)
    if docx_path is None and markdown_path is not None:
        docx_path = docs_dir / f"{stem}.docx"

    if ensure_word and markdown_path is not None and docx_path is not None:
        resolved = ensure_docx_from_markdown(
            markdown_path, docx_path, docs_dir=docs_dir
        )
        docx_path = resolved or (docx_path if docx_path.is_file() else None)

    markdown_text: Optional[str] = None
    if markdown_path is not None:
        try:
            markdown_text = markdown_path.read_text(encoding="utf-8")
        except OSError:
            markdown_text = None

    docx_content = extract_docx_content(docx_path) if docx_path is not None else None
    markdown_source = "markdown"
    if not markdown_text and docx_content:
        markdown_text = docx_blocks_to_markdown(
            docx_content["blocks"],
            heading=f"{DOC_KIND_LABELS.get(kind, kind)} · "
            f"{DOC_MODALITY_LABELS.get(modality_key, modality_key)}",
        )
        markdown_source = "docx"

    docx_bytes: Optional[bytes] = None
    if docx_path is not None and docx_path.is_file():
        try:
            docx_bytes = docx_path.read_bytes()
        except OSError:
            docx_bytes = None

    return {
        "kind": kind,
        "modality": modality_key,
        "stem": stem,
        "label": f"{DOC_MODALITY_ICONS.get(modality_key, '📄')} {kind} · {modality_key}",
        "kind_label": DOC_KIND_LABELS.get(kind, kind),
        "modality_label": DOC_MODALITY_LABELS.get(modality_key, modality_key),
        "markdown": markdown_text,
        "markdown_source": markdown_source,
        "markdown_path": markdown_path,
        "docx_path": docx_path if docx_path is not None and docx_path.is_file() else None,
        "docx_bytes": docx_bytes,
        "docx_paragraphs": docx_content["paragraphs"] if docx_content else [],
        "docx_tables": docx_content["tables"] if docx_content else [],
        "docx_engine": docx_content["engine"] if docx_content else None,
        "docx_is_user_supplied": bool(docx_path)
        and docx_is_user_supplied(docx_path, docs_dir),
        "has_markdown": markdown_path is not None,
        "has_docx": docx_bytes is not None,
    }


def documentation_inventory(docs_dir: Path = DOCS_DIR) -> List[Dict[str, Any]]:
    """Return :func:`documentation_status` for all six shipped documents."""
    ensure_docs_dir(docs_dir)
    return [
        documentation_status(kind, modality, docs_dir)
        for modality in DOC_MODALITIES
        for kind in DOC_KINDS
    ]


# Tracked files that the running application rewrites by itself. They must be
# parked before a fast-forward pull, otherwise git aborts with "Your local
# changes to the following files would be overwritten by merge" and the
# installation silently stays on an old build forever.
GIT_PRESERVED_FILES: Tuple[str, ...] = (
    "parameter_presets.json",
    "light_calibration_presets.json",
)


def run_git_pull(
    repo_dir: Optional[Path] = None,
    timeout: int = GIT_PULL_TIMEOUT_S,
) -> Dict[str, Any]:
    """Fast-forward this working copy from ``origin/main`` (USB-drive updater).

    Runs ``git pull --ff-only origin main`` in the repository root with
    ``capture_output=True`` and a hard ``timeout``, so the button can never hang
    the Streamlit UI.  ``--ff-only`` guarantees that local commits are never
    merged, rebased or discarded.

    Two real-world reasons why an installation can stay on an old build are
    handled explicitly:

    1. **Not a Git clone** - a hand-copied folder, a zip without ``.git`` or a
       portable distribution started from the wrong launcher.  The status is
       ``"not-a-repository"`` and the UI explains what to do instead.
    2. **Locally modified tracked presets.**  ``parameter_presets.json`` and
       ``light_calibration_presets.json`` are rewritten by PhasePix itself every
       time a lab recipe is saved, which makes ``git pull`` abort with "Your
       local changes ... would be overwritten by merge".  Their bytes are kept in
       memory, the files are restored to ``HEAD`` for the pull, and the
       laboratory's own recipes are written back afterwards.

    Args:
        repo_dir: Folder to run in; defaults to :data:`PHASEPIX_REPO_DIR`.
        timeout: Seconds before a git subprocess is killed (default 15).

    Returns:
        A dictionary with ``status`` (``"ok"``, ``"error"``, ``"timeout"``,
        ``"missing"`` or ``"not-a-repository"``), ``ok``, ``command``,
        ``returncode``, ``stdout``, ``stderr``, ``already_current``, ``branch``,
        ``head``, ``working_tree`` (porcelain output), ``preserved_files``,
        ``recovered_from_local_changes``, ``build_version`` (read from the
        on-disk ``app.py`` *after* the pull), ``running_version``, ``is_portable``
        and ``repo_dir``.
    """
    repo = Path(repo_dir) if repo_dir is not None else PHASEPIX_REPO_DIR
    base: Dict[str, Any] = {
        "command": "git pull --ff-only origin main",
        "returncode": None,
        "stdout": "",
        "stderr": "",
        "already_current": False,
        "repo_dir": str(repo),
        "branch": "",
        "head": "",
        "working_tree": "",
        "preserved_files": [],
        "recovered_from_local_changes": False,
        "build_version": "",
        "running_version": PHASEPIX_BUILD_VERSION,
        "is_portable": (repo.parent / "PhasePix_Start.bat").is_file(),
    }

    # 1. Is git available, and is this folder actually a clone?
    try:
        probe = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        return {
            **base,
            "status": "missing",
            "ok": False,
            "stderr": "Git executable not found (is Git installed and on PATH?).",
        }
    except subprocess.TimeoutExpired:
        return {
            **base,
            "status": "timeout",
            "ok": False,
            "stderr": f"`git rev-parse` did not finish within {int(timeout)} s.",
        }
    except OSError as exc:
        return {**base, "status": "error", "ok": False, "stderr": str(exc)}

    if (probe.stdout or "").strip().lower() != "true":
        return {
            **base,
            "status": "not-a-repository",
            "ok": False,
            "stderr": (probe.stderr or "").strip()
            or f"{repo} is not inside a Git working tree.",
        }

    # 2. Park the two tracked preset files the application rewrites at runtime.
    preserved: Dict[str, bytes] = {}
    for name in GIT_PRESERVED_FILES:
        candidate = repo / name
        if candidate.is_file():
            try:
                preserved[name] = candidate.read_bytes()
            except OSError:
                continue

    def _git(args: List[str]) -> Optional[subprocess.CompletedProcess]:
        try:
            return subprocess.run(
                ["git", *args],
                cwd=str(repo),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return None

    completed = _git(["pull", "--ff-only", "origin", "main"])

    if completed is None:
        return {
            **base,
            "status": "timeout",
            "ok": False,
            "stderr": (
                "`git pull --ff-only origin main` did not finish within "
                f"{int(timeout)} s."
            ),
            "build_version": _build_version_on_disk(repo),
        }

    # 3. A fast-forward blocked by PhasePix's own preset edits: park, retry once.
    recovered = False
    combined_output = f"{completed.stdout or ''}\n{completed.stderr or ''}".lower()
    blocked_by_local_changes = (
        "would be overwritten by merge" in combined_output
        or "your local changes" in combined_output
        or "please commit your changes or stash them" in combined_output
        or "overwritten by checkout" in combined_output
    )
    if completed.returncode != 0 and blocked_by_local_changes:
        _git(["checkout", "--", *GIT_PRESERVED_FILES])
        retry = _git(["pull", "--ff-only", "origin", "main"])
        if retry is not None:
            completed = retry
            recovered = completed.returncode == 0

    # 4. The laboratory's own recipes always win - write them back verbatim.
    restored: List[str] = []
    for name, payload in preserved.items():
        try:
            (repo / name).write_bytes(payload)
            restored.append(name)
        except OSError:
            continue

    stdout = (completed.stdout or "").strip()
    stderr = (completed.stderr or "").strip()
    succeeded = completed.returncode == 0

    def _text(args: List[str]) -> str:
        finished = _git(args)
        if finished is None or finished.returncode != 0:
            return ""
        return (finished.stdout or "").strip()

    return {
        **base,
        "status": "ok" if succeeded else "error",
        "ok": succeeded,
        "returncode": completed.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "already_current": succeeded and "already up to date" in stdout.lower(),
        "branch": _text(["rev-parse", "--abbrev-ref", "HEAD"]),
        "head": _text(["log", "-1", "--oneline"]),
        "working_tree": _text(["status", "--porcelain"]),
        "preserved_files": restored,
        "recovered_from_local_changes": recovered,
        "build_version": _build_version_on_disk(repo),
    }


def render_git_pull_report(result: Dict[str, Any]) -> None:
    """Render the outcome of :func:`run_git_pull` as an actionable message."""
    status = str(result.get("status") or "")
    command = str(result.get("command") or "git pull --ff-only origin main")
    repo_dir = str(result.get("repo_dir") or PHASEPIX_REPO_DIR)
    is_portable = bool(result.get("is_portable"))
    working_tree = str(result.get("working_tree") or "")
    if status == "missing":
        st.warning(
            "🔄 Automatic update unavailable: **Git was not found** on this "
            "computer. Copy the latest PhasePix folder from your administrator "
            "instead — the current files keep working unchanged."
        )
        return
    if status == "timeout":
        st.warning(
            f"⏱️ `{command}` timed out after {GIT_PULL_TIMEOUT_S} s — the machine "
            "is probably offline. PhasePix continues with the current files."
        )
        return
    if status == "not-a-repository":
        st.warning(
            f"🔄 `{repo_dir}` is **not a Git clone**, so there is nothing to pull "
            "from. "
            + (
                "This looks like the portable distribution: start PhasePix with "
                "**`PhasePix_Start.bat`** — it updates the folder on every launch."
                if is_portable
                else "Copy the complete latest folder from your administrator, or "
                "clone once with `git clone https://github.com/ABGoralchuk/PhasePix.git`."
            )
        )
        return
    if result.get("ok"):
        build_version = str(result.get("build_version") or "")
        running_version = str(result.get("running_version") or "")
        if result.get("already_current"):
            st.info(
                "✅ **PhasePix is already up to date**"
                + (f" ({build_version})" if build_version else "")
                + " — code, SOPs and Methodology documents are current."
            )
        else:
            st.success(
                "✅ **Update downloaded**"
                + (
                    f" — the build on disk is now **{build_version}**."
                    if build_version
                    else "."
                )
            )
            if build_version and running_version and build_version != running_version:
                st.warning(
                    f"🔁 This window is still running **{running_version}**. Stop the "
                    "server (Ctrl+C) and start PhasePix again — a browser refresh is "
                    "not enough, the Python process keeps the old `app.py` in memory."
                )
        preserved = [str(name) for name in (result.get("preserved_files") or [])]
        if preserved:
            st.caption(
                "🧪 Your laboratory presets were preserved: "
                + ", ".join(f"`{name}`" for name in preserved)
                + (
                    " (local edits had blocked the fast-forward — it was unblocked "
                    "automatically)."
                    if result.get("recovered_from_local_changes")
                    else "."
                )
            )
        output = str(result.get("stdout") or "")
        if output:
            st.code(output, language="text")
        return

    st.warning(
        "⚠️ **Fast-forward update was not possible.** PhasePix keeps running with "
        "the files already on disk."
    )
    detail = str(result.get("stderr") or result.get("stdout") or "")
    if detail:
        st.code(detail, language="text")

    diagnostics: List[str] = []
    if result.get("branch"):
        diagnostics.append(f"branch: {result['branch']}")
    if result.get("head"):
        diagnostics.append(f"HEAD:   {result['head']}")
    if working_tree:
        diagnostics.append("uncommitted changes:\n" + working_tree)
    if diagnostics:
        st.code("\n".join(diagnostics), language="text")

    hints: List[str] = []
    if working_tree:
        hints.append(
            "commit or stash the files listed above, or press 🔄 again — PhasePix "
            "now preserves `parameter_presets.json` / "
            "`light_calibration_presets.json` automatically"
        )
    if is_portable:
        hints.append(
            "start PhasePix with `PhasePix_Start.bat`, which runs `git fetch` + "
            "`git reset --hard origin/main` on every launch"
        )
    hints.append(
        "run `git pull --ff-only origin main` in a terminal inside the project "
        "folder to see the full error text"
    )
    st.caption("💡 " + "; ".join(hints) + ".")


def render_document_download_buttons(
    modality: str,
    key_prefix: str,
    columns: bool = True,
) -> None:
    """Render the two ``📥 .docx`` download buttons for one modality.

    The Word file is taken from ``docs/``; a missing or stale one is generated
    from its Markdown twin by :func:`ensure_docx_from_markdown` (inside
    :func:`read_document`), so a download is always offered.  A modality without
    any document shows a disabled button with an explanatory tooltip instead of
    breaking the sidebar.

    Args:
        modality: ``"SEM"``, ``"Light"`` or ``"CLSM"`` (labels/emoji tolerated).
        key_prefix: Unique widget-key prefix, so the sidebar copy and the modal
            copy never collide.
        columns: Lay the two buttons side by side (default) or stack them.
    """
    modality_key = normalize_document_modality(modality)
    slots: List[Any] = (
        list(st.columns(2)) if columns else [st.container(), st.container()]
    )
    plan = (
        ("SOP", "📥 Download SOP (.docx)"),
        ("Methodology", "📥 Download Methodology (.docx)"),
    )
    for slot, (kind, label) in zip(slots, plan):
        with slot:
            document = read_document(kind, modality_key)
            payload = document.get("docx_bytes")
            docx_path = document.get("docx_path")
            file_name = (
                docx_path.name
                if docx_path is not None
                else f"{canonical_document_stem(kind, modality_key)}.docx"
            )
            widget_key = f"{key_prefix}_{kind.lower()}_docx"
            if payload:
                st.download_button(
                    label,
                    data=payload,
                    file_name=file_name,
                    mime=DOC_DOWNLOAD_MIME,
                    use_container_width=True,
                    key=widget_key,
                    help=f"Signed procedure for {modality_key} — `docs/{file_name}`",
                )
            else:
                st.button(
                    label,
                    disabled=True,
                    use_container_width=True,
                    key=widget_key,
                    help=(
                        f"No Word file is available for {kind} · {modality_key}. "
                        f"Add `docs/{canonical_document_stem(kind, modality_key)}.md` "
                        "and it will be generated automatically."
                    ),
                )


def render_document_viewer(
    modality: str,
    key_prefix: str,
    show_header: bool = True,
) -> None:
    """Interactive viewer for the SOP / Methodology of one modality.

    Used by the ``📖 Open Interactive SOP & Methodology`` button.  The document
    follows the **active** sidebar modality, renders native LaTeX through
    Streamlit's KaTeX pipeline, and offers the same two Word downloads.

    Args:
        modality: Active imaging modality (``SEM`` / ``Light`` / ``CLSM``).
        key_prefix: Unique widget-key prefix for this viewer instance.
        show_header: Show the "follows the active modality" caption.
    """
    modality_key = normalize_document_modality(modality)
    if show_header:
        st.caption(
            f"Active modality: **{DOC_MODALITY_LABELS.get(modality_key, modality_key)}** "
            "— this viewer always follows Sidebar → *0. Imaging Modality*."
        )
    kind_label = st.radio(
        "Document type",
        options=[DOC_KIND_LABELS[kind] for kind in DOC_KINDS],
        horizontal=True,
        key=f"{key_prefix}_kind_radio",
        label_visibility="collapsed",
    )
    doc_kind = normalize_document_kind(kind_label)
    document = read_document(doc_kind, modality_key)
    render_document_download_buttons(modality_key, key_prefix)
    markdown_text = document.get("markdown") or ""
    if not markdown_text:
        st.warning(
            f"⚠️ No **{doc_kind}** document is available for **{modality_key}**. "
            f"Add `docs/{canonical_document_stem(doc_kind, modality_key)}.md` "
            "(or the matching `.docx`) and reopen this viewer."
        )
        return
    if document.get("docx_is_user_supplied"):
        rendered_from = "user-supplied Word file"
    elif document.get("markdown_source") == "docx":
        rendered_from = "Word file generated from Markdown"
    else:
        rendered_from = "Markdown source"
    st.caption(
        f"📄 Rendered from the {rendered_from} · {len(markdown_text):,} characters · "
        "equations typeset with KaTeX"
    )
    st.markdown(markdown_text)


def _sop_methodology_dialog_body(modality: str) -> None:
    """Body of the wide ``📚 SOP & Methodology`` modal dialog."""
    render_document_viewer(modality, key_prefix="sop_dialog", show_header=True)


def _dialog_factory(width: str = "large") -> Optional[Any]:
    """Return a ``st.dialog`` wrapper configured for a wide modal.

    ``st.dialog`` exists from Streamlit 1.37 onwards, but the ``width`` keyword
    only appears in later releases, while this project pins 1.39 and still runs
    on newer versions.  The signature is therefore inspected once: ``None`` means
    the running Streamlit has no dialog support at all and the caller must fall
    back to tab navigation.
    """
    dialog = getattr(st, "dialog", None)
    if dialog is None:
        return None
    try:
        accepts_width = "width" in inspect.signature(dialog).parameters
    except (TypeError, ValueError):
        accepts_width = False
    if accepts_width:
        return lambda title: dialog(title, width=width)
    return lambda title: dialog(title)


_SOP_DIALOG_FACTORY = _dialog_factory("large")
# ``None`` on Streamlit releases without ``st.dialog``; the sidebar then switches
# the navigation tab to SOP_HUB_TAB_LABEL instead of opening a modal.
render_sop_methodology_dialog = (
    _SOP_DIALOG_FACTORY("📚 SOP & Methodology")(_sop_methodology_dialog_body)
    if _SOP_DIALOG_FACTORY is not None
    else None
)

# Options of the Documentation Hub tab. The exact strings requested by the UI
# specification are kept verbatim; ``normalize_document_modality`` and
# ``normalize_document_kind`` map them back onto SEM/Light/CLSM and SOP/Methodology.
SOP_HUB_MODALITY_OPTIONS: Tuple[str, ...] = (
    "🔬 SEM Micrograph",
    "💡 Light Microscopy",
    "🔦 Confocal Fluorescence",
)
SOP_HUB_KIND_OPTIONS: Tuple[str, ...] = (
    "📋 Standard Operating Procedure (SOP)",
    "📐 Mathematical Methodology",
)
SOP_HUB_PRINTABLE_NOTE = (
    "MathJax typesets the equations (internet needed on first load); text, "
    "colour emojis and tables render offline."
)


def _html_escape(value: Any) -> str:
    """Escape a value for HTML text and attribute context."""
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _html_inline(text: str) -> str:
    """Convert inline Markdown to HTML while leaving LaTeX for MathJax.

    Only the constructs used by the bundled documents are handled; ``$ ... $``
    spans are deliberately untouched so MathJax receives the original source,
    including ``\\text{}``, ``_{}`` and ``\\frac{}{}``.
    """
    escaped = _html_escape(text)
    escaped = re.sub(
        r"!\[([^\]]*)\]\(([^)]+)\)",
        r'<img alt="\1" src="\2" style="max-width:100%">',
        escaped,
    )
    escaped = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', escaped)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<em>\1</em>", escaped)
    return escaped


def markdown_to_html_fragment(markdown_text: str) -> str:
    """Render Markdown to an HTML fragment for the printable view.

    Display equations are stashed before block parsing so a multi-line
    ``$$ ... $$`` stays one MathJax text node; splitting it across ``<p>`` tags
    is the classic reason printable SOPs show raw dollar signs.
    """
    equations: List[str] = []

    def _stash(match: "re.Match[str]") -> str:
        equations.append(match.group(1).strip())
        return f"@@PHASEPIX_MATH_{len(equations) - 1}@@"

    stashed = re.sub(
        r"\$\$(.+?)\$\$", _stash, str(markdown_text or ""), flags=re.DOTALL
    )
    html_parts: List[str] = []
    for block in markdown_blocks(stashed):
        block_type = block.get("type")
        if block_type == "heading":
            level = min(max(int(block.get("level") or 1), 1), 4)
            html_parts.append(
                f"<h{level}>{_html_inline(block.get('text', ''))}</h{level}>"
            )
        elif block_type == "bullet":
            indent = 18 * int(block.get("level") or 0)
            html_parts.append(
                f'<p class="bullet" style="margin-left:{indent}px">'
                f"• {_html_inline(block.get('text', ''))}</p>"
            )
        elif block_type == "table":
            rows = [list(row) for row in (block.get("rows") or [])]
            if not rows:
                continue
            header = "".join(f"<th>{_html_inline(cell)}</th>" for cell in rows[0])
            body = "".join(
                "<tr>"
                + "".join(f"<td>{_html_inline(cell)}</td>" for cell in row)
                + "</tr>"
                for row in rows[1:]
            )
            html_parts.append(
                f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"
            )
        elif block_type == "code":
            html_parts.append(
                f"<pre><code>{_html_escape(block.get('text', ''))}</code></pre>"
            )
        else:
            text = str(block.get("text", ""))
            math_match = re.fullmatch(r"@@PHASEPIX_MATH_(\d+)@@", text.strip())
            if math_match:
                latex = equations[int(math_match.group(1))]
                html_parts.append(f'<div class="mathblock">$${latex}$$</div>')
            else:
                for index, latex in enumerate(equations):
                    text = text.replace(f"@@PHASEPIX_MATH_{index}@@", f"$${latex}$$")
                html_parts.append(f"<p>{_html_inline(text)}</p>")
    return "\n".join(html_parts)


    return "\n".join(html_parts)


_PRINTABLE_MATHJAX_HEAD = """<script>
window.MathJax = {
  tex: { inlineMath: [['$', '$']], displayMath: [['$$', '$$']], processEscapes: true },
  options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] },
  svg: { fontCache: 'global' }
};
</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
"""

_PRINTABLE_STYLE = """<style>
  :root { color-scheme: light; }
  body { margin: 0 auto; max-width: 60rem; padding: 2.2rem 1.6rem 4rem;
         font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue",
                      Arial, "Noto Sans", sans-serif;
         font-size: 15.5px; line-height: 1.55; color: #1f2328; background: #ffffff;
         font-variant-emoji: emoji; }
  h1, h2, h3, h4 { line-height: 1.25; margin: 1.6em 0 .5em; }
  h1 { font-size: 1.9rem; border-bottom: 3px solid #d0d7de; padding-bottom: .4rem; }
  h2 { font-size: 1.45rem; border-bottom: 1px solid #eaeef2; padding-bottom: .3rem; }
  h3 { font-size: 1.2rem; }
  .subtitle { color: #57606a; margin-top: -.4rem; }
  code { background: #f6f8fa; padding: .12em .35em; border-radius: 4px;
         font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: .92em; }
  pre { background: #f6f8fa; padding: .8rem; border-radius: 6px; overflow-x: auto; }
  table { border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: .95em; }
  th, td { border: 1px solid #d0d7de; padding: .4rem .55rem; text-align: left; vertical-align: top; }
  th { background: #f6f8fa; }
  .mathblock { margin: 1.1rem 0; overflow-x: auto; }
  .bullet { margin: .25rem 0; }
  .toolbar { position: sticky; top: 0; background: #ffffff; padding: .5rem 0;
             border-bottom: 1px solid #d0d7de; margin-bottom: 1rem; color: #57606a; }
  @media print { .toolbar { display: none; } body { max-width: none; } }
</style>
"""

_PRINTABLE_OPENER_TEMPLATE = """<style>
  #phasepix-print-open { width: 100%; padding: 0.55rem 0.75rem; border-radius: 0.5rem;
    border: 1px solid rgba(49, 51, 63, 0.2); background: #ffffff; color: #262730;
    font: 400 1rem/1.2 "Source Sans Pro", sans-serif; cursor: pointer; }
  #phasepix-print-open:hover { border-color: #ff4b4b; color: #ff4b4b; }
  #phasepix-print-hint { margin-top: 4px; font: 12px/1.35 "Source Sans Pro", sans-serif;
    color: #808495; }
</style>
<button id="phasepix-print-open" type="button">__LABEL__</button>
<div id="phasepix-print-hint"></div>
<script>
(function () {
  var html = __PAYLOAD__;
  var hint = document.getElementById('phasepix-print-hint');
  document.getElementById('phasepix-print-open').addEventListener('click', function () {
    try {
      var blob = new Blob([html], { type: 'text/html;charset=utf-8' });
      var url = URL.createObjectURL(blob);
      var opened = window.open(url, '_blank');
      if (!opened) {
        hint.textContent = 'Popup blocked - use the printable HTML download instead.';
      } else {
        hint.textContent = 'Opened in a new browser tab.';
        setTimeout(function () { URL.revokeObjectURL(url); }, 60000);
      }
    } catch (err) {
      hint.textContent = 'Could not open a new tab: ' + err;
    }
  });
})();
</script>
"""


def build_printable_html(
    markdown_text: str,
    title: str,
    subtitle: str = "",
) -> str:
    """Build a self-contained, print-ready HTML page with MathJax and emojis."""
    body = markdown_to_html_fragment(markdown_text)
    subtitle_html = (
        f'<p class="subtitle">{_html_escape(subtitle)}</p>' if subtitle else ""
    )
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_html_escape(title)}</title>\n"
        + _PRINTABLE_MATHJAX_HEAD
        + _PRINTABLE_STYLE
        + "</head>\n<body>\n"
        + '<div class="toolbar">🖨️ Press <strong>Ctrl/Cmd + P</strong> to print or '
        "save as PDF · "
        + _html_escape(SOP_HUB_PRINTABLE_NOTE)
        + "</div>\n"
        + f"<h1>{_html_escape(title)}</h1>\n"
        + subtitle_html
        + body
        + "\n</body>\n</html>\n"
    )


def build_printable_opener_html(
    printable_html: str,
    label: str = "🌐 Open Printable View in New Browser Tab",
) -> str:
    """Wrap a printable page in a button that opens it in a new browser tab.

    The page is turned into a ``Blob`` at click time (``data:`` URLs are blocked
    for top-level navigation by modern browsers). Streamlit's component iframe is
    sandboxed with ``allow-popups`` + ``allow-popups-to-escape-sandbox``, so the
    new tab opens unsandboxed and MathJax runs normally.
    """
    payload = json.dumps(printable_html).replace("</", "<\\/")
    return (
        _PRINTABLE_OPENER_TEMPLATE.replace("__LABEL__", _html_escape(label))
        .replace("__PAYLOAD__", payload)
    )


def split_markdown_sections(markdown_text: str) -> List[Dict[str, Any]]:
    """Split a document into heading-scoped sections (fenced code aware)."""
    sections: List[Dict[str, Any]] = []
    current: Dict[str, Any] = {"level": 0, "title": "Document preamble", "lines": []}
    in_fence = False

    def _finalize(raw: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "level": int(raw["level"]),
            "title": str(raw["title"]),
            "text": "\n".join(raw["lines"]).strip(),
        }

    for line in str(markdown_text or "").replace("\r\n", "\n").split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
        heading = None if in_fence else re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if heading:
            if current["lines"]:
                sections.append(_finalize(current))
            current = {
                "level": len(heading.group(1)),
                "title": heading.group(2).strip(),
                "lines": [line],
            }
        else:
            current["lines"].append(line)
    if current["lines"]:
        sections.append(_finalize(current))
    return sections


def filter_markdown_sections(
    markdown_text: str,
    query: str,
) -> Dict[str, Any]:
    """Keep only the sections that match ``query`` (title/preamble always kept).

    Returns a dictionary with the filtered ``markdown``, the number of matching
    sections, the total number of sections and the matching section records (so
    the caller can render highlighted excerpts).
    """
    sections = split_markdown_sections(markdown_text)
    needle = str(query or "").strip().casefold()
    if not needle:
        return {
            "markdown": "\n\n".join(section["text"] for section in sections),
            "matched": len(sections),
            "total": len(sections),
            "sections": sections,
            "query": "",
        }
    matching = [
        section
        for section in sections
        if section["level"] <= 1 or needle in section["text"].casefold()
    ]
    return {
        "markdown": "\n\n".join(section["text"] for section in matching),
        "matched": len(matching),
        "total": len(sections),
        "sections": matching,
        "query": str(query).strip(),
    }


def extract_latex_equations(markdown_text: str) -> List[Dict[str, str]]:
    """Collect every display equation (``$$ ... $$``) with its section label."""
    text = str(markdown_text or "")
    equations: List[Dict[str, str]] = []
    seen: set = set()
    for match in re.finditer(r"\$\$(.+?)\$\$", text, flags=re.DOTALL):
        latex = match.group(1).strip()
        if not latex or latex in seen:
            continue
        seen.add(latex)
        headings = list(
            re.finditer(r"^#{2,4}\s+(.+)$", text[: match.start()], flags=re.MULTILINE)
        )
        label = (
            strip_inline_markdown(headings[-1].group(1)).strip()
            if headings
            else "Document"
        )
        equations.append({"label": label, "latex": latex})
    return equations


def render_latex_formula_bank(markdown_text: str) -> None:
    """🧮 Copyable LaTeX & Word Formula Bank (Streamlit's ``st.code`` copies)."""
    equations = extract_latex_equations(markdown_text)
    with st.expander("🧮 Copyable LaTeX & Word Formula Bank", expanded=False):
        st.caption(
            "Every core equation of this methodology. Use the copy icon of a block "
            "and paste it into Word (**Insert → Equation**, `Alt+=`), LaTeX or "
            "Overleaf — no retyping of `\\frac` or `_` subscripts."
        )
        if not equations:
            st.info("This document contains no display equations.")
            return
        st.caption(f"{len(equations)} equations · the section each equation belongs to is shown above it.")
        for index, equation in enumerate(equations, start=1):
            st.markdown(f"**{index}. {equation['label']}**")
            st.code(equation["latex"], language="latex")


def render_printable_view(document: Dict[str, Any], key_prefix: str) -> None:
    """🌐 Printable-view button (new browser tab) with an HTML-file fallback."""
    markdown_text = document.get("markdown") or ""
    if not markdown_text:
        st.button(
            "🌐 Open Printable View in New Browser Tab",
            disabled=True,
            use_container_width=True,
            key=f"{key_prefix}_printable_disabled",
            help="No document is available for this modality / document type.",
        )
        return
    title = (
        f"{document.get('kind_label', 'Document')} · {document.get('modality', '')}"
    ).strip()
    source_path = document.get("markdown_path") or document.get("docx_path")
    printable_html = build_printable_html(
        markdown_text,
        title=title,
        subtitle=f"PhasePix {PHASEPIX_BUILD_VERSION} · source: {source_path or 'docs/'}",
    )
    components.html(
        build_printable_opener_html(printable_html),
        height=72,
        scrolling=False,
    )
    st.download_button(
        "💾 Save Printable HTML",
        data=printable_html.encode("utf-8"),
        file_name=f"{document.get('stem', 'phasepix_document')}_printable.html",
        mime="text/html",
        use_container_width=True,
        key=f"{key_prefix}_printable_download",
        help="Same page as a file — open it in any browser, or print it to PDF.",
    )


def highlight_section_excerpts(
    section_text: str,
    query: str,
    max_snippets: int = 2,
    radius: int = 70,
) -> List[str]:
    """Return HTML snippets with every ``query`` occurrence wrapped in ``<mark>``."""
    needle = str(query or "").strip()
    if not needle:
        return []
    haystack = str(section_text or "").replace("\n", " ")
    lowered = haystack.casefold()
    needle_lower = needle.casefold()
    escaped_needle = re.escape(_html_escape(needle))
    excerpts: List[str] = []
    start = 0
    while len(excerpts) < max_snippets:
        index = lowered.find(needle_lower, start)
        if index < 0:
            break
        left = max(0, index - radius)
        right = min(len(haystack), index + len(needle) + radius)
        snippet = _html_escape(haystack[left:right])
        snippet = re.sub(
            escaped_needle,
            lambda match: f"<mark>{match.group(0)}</mark>",
            snippet,
            flags=re.IGNORECASE,
        )
        excerpts.append(
            ("…" if left > 0 else "")
            + snippet
            + ("…" if right < len(haystack) else "")
        )
        start = index + max(len(needle), 1)
    return excerpts


def render_sop_methodology_tab(default_modality: str = "SEM") -> None:
    """📚 SOP & Methodology tab: modality/type controls, downloads and reader.

    Rendered from the same ``docs/`` files the sidebar serves, so the tab, the
    modal viewer and the downloadable Word documents can never disagree. It works
    with **and** without a loaded micrograph, because nothing here depends on
    segmentation output.
    """
    default_key = normalize_document_modality(default_modality)
    st.subheader("📚 SOP & Methodology")
    st.caption(
        "Every procedure and every equation behind PhasePix, rendered from `docs/` — "
        "the same files the download buttons serve. Available with or without a "
        "loaded micrograph."
    )

    modality_col, kind_col, search_col = st.columns([1.15, 1.25, 1.6])
    with modality_col:
        default_index = next(
            (
                index
                for index, label in enumerate(SOP_HUB_MODALITY_OPTIONS)
                if normalize_document_modality(label) == default_key
            ),
            0,
        )
        modality_label = st.radio(
            "Modality",
            options=list(SOP_HUB_MODALITY_OPTIONS),
            index=default_index,
            horizontal=True,
            key="sop_hub_modality_radio",
            help="Defaults to the modality selected in Sidebar → 0. Imaging Modality.",
        )
    with kind_col:
        kind_label = st.radio(
            "Document Type",
            options=list(SOP_HUB_KIND_OPTIONS),
            index=0,
            horizontal=True,
            key="sop_hub_doc_kind_radio",
        )
    with search_col:
        query = st.text_input(
            "🔍 Filter / Search in Document",
            value="",
            placeholder="e.g. D[3,2], Fractal, Watershed, Calibration...",
            key="sop_hub_search_input",
            help=(
                "Keeps only the sections that mention the term and highlights every "
                "match — the document title is always kept."
            ),
        )

    modality_key = normalize_document_modality(modality_label)
    doc_kind = normalize_document_kind(kind_label)
    document = read_document(doc_kind, modality_key)
    markdown_text = document.get("markdown") or ""

    docx_col, markdown_col, printable_col = st.columns([1.05, 1.15, 1.5])
    with docx_col:
        docx_path = document.get("docx_path")
        if document.get("docx_bytes") and docx_path is not None:
            st.download_button(
                "📥 Download Word Document (.docx)",
                data=document["docx_bytes"],
                file_name=docx_path.name,
                mime=DOC_DOWNLOAD_MIME,
                use_container_width=True,
                key="sop_hub_download_docx",
                help=(
                    "Opens in Microsoft Word or LibreOffice — copy formulas and "
                    "tables straight into a manuscript."
                ),
            )
        else:
            st.button(
                "📥 Download Word Document (.docx)",
                disabled=True,
                use_container_width=True,
                key="sop_hub_download_docx",
                help=f"No Word file is available for {doc_kind} · {modality_key}.",
            )
    with markdown_col:
        markdown_path = document.get("markdown_path")
        if markdown_text:
            st.download_button(
                "📥 Download Markdown / LaTeX Source (.md)",
                data=markdown_text.encode("utf-8"),
                file_name=(
                    markdown_path.name
                    if markdown_path is not None
                    else f"{document['stem']}.md"
                ),
                mime="text/markdown",
                use_container_width=True,
                key="sop_hub_download_markdown",
                help=(
                    "Raw Markdown with the original LaTeX — ideal for Overleaf or a "
                    "LaTeX manuscript."
                ),
            )
        else:
            st.button(
                "📥 Download Markdown / LaTeX Source (.md)",
                disabled=True,
                use_container_width=True,
                key="sop_hub_download_markdown",
                help="Only a Word file was supplied for this document.",
            )
    with printable_col:
        render_printable_view(document, "sop_hub")

    st.divider()

    # ---------------- Reader area ----------------
    if not markdown_text:
        st.warning(
            f"⚠️ No **{doc_kind}** document is available for **{modality_key}**. Add "
            f"`docs/{canonical_document_stem(doc_kind, modality_key)}.md` (or the "
            "matching `.docx`) and reload this tab."
        )
        return

    filtered = filter_markdown_sections(markdown_text, query)
    matching_content = [
        section for section in filtered["sections"] if int(section["level"]) > 1
    ]
    st.caption(
        f"📄 **{document.get('kind_label', doc_kind)}** · "
        f"{document.get('modality_label', modality_key)} · "
        f"{len(markdown_text):,} characters · equations typeset with KaTeX"
    )

    if filtered["query"]:
        st.caption(
            f"🔍 **{len(matching_content)} matching section(s)** for "
            f"“{filtered['query']}” out of {filtered['total']} — the document title is "
            "always kept, so the heading above the matches stays in context."
        )
        if matching_content:
            with st.expander("🔍 Highlighted matches", expanded=True):
                for section in matching_content:
                    st.markdown(f"**{section['title']}**")
                    for excerpt in highlight_section_excerpts(
                        section["text"], filtered["query"]
                    ):
                        st.markdown(
                            '<div style="margin:0 0 .35rem 0;color:#4a4a4a">'
                            f"{excerpt}</div>",
                            unsafe_allow_html=True,
                        )
        else:
            st.info(
                "No section mentions that term — showing the complete document instead."
            )

    if filtered["query"] and matching_content:
        st.markdown(filtered["markdown"])
    else:
        st.markdown(markdown_text)

    if doc_kind == "Methodology":
        render_latex_formula_bank(markdown_text)

    st.caption(
        f"📄 Markdown: `{document.get('markdown_path') or '—'}` · Word: "
        f"`{document.get('docx_path') or '—'}` · "
        + (
            "user-supplied Word file (authoritative, never regenerated)"
            if document.get("docx_is_user_supplied")
            else "PhasePix Word file"
        )
    )


@st.cache_data(show_spinner="Running Cellpose AI segmentation...")
def cached_segmentation(
    image: np.ndarray,
    model_name: str = "cyto2",
    custom_model_path: Optional[str] = None,
    diameter: Optional[float] = 30.0,
    flow_threshold: float = 0.7,
    cellprob_threshold: float = -1.0,
    enable_clahe: bool = True,
    allow_downscale: bool = False,
) -> np.ndarray:
    """
    Run and cache Cellpose segmentation on cropped analysis image array.
    Streamlit caching guarantees that changing downstream parameters
    (e.g., intensity threshold slider or spatial scale) will NEVER
    re-trigger the expensive deep learning inference.

    Args:
        image: 2D numpy array of the micrograph to analyze.
        model_name: Cellpose model identifier or 'Custom Model File...'.
        custom_model_path: Optional filesystem path to user-supplied custom .pth weights.
        diameter: Estimated average particle diameter in pixels.
        flow_threshold: Flow error threshold for detection.
        cellprob_threshold: Cell probability threshold for detection.
        enable_clahe: Whether to apply CLAHE preprocessing for low-contrast pores.
        allow_downscale: Forwarded to ``run_inference`` (v1.8.8).  ``True`` for Light
            Microscopy, where the "Typical Droplet Diameter for AI (µm)" slider can
            produce 7-220 px requests: the diameter is clamped to 28-45 px and the frame
            capped at 1024 px, so one pass always costs ~1-1.3 Mpx (single-digit seconds).
            ``False`` (SEM)
            leaves inference byte-identical to v1.8.5.

    Returns:
        np.ndarray: 2D integer array of segmented object masks.
    """
    model = get_cellpose_model(model_type=model_name, custom_model_path=custom_model_path)
    masks = run_inference(
        model=model,
        image=image,
        diameter=diameter,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
        enable_clahe=enable_clahe,
        allow_downscale=allow_downscale,
    )
    return masks


@st.cache_data(show_spinner=False, max_entries=16)
def decode_image_bytes(file_bytes: bytes) -> np.ndarray:
    """
    Decode image bytes into a 2D grayscale uint8 numpy array.
    Supports JPG, PNG, and multi-mode TIFF files.

    Cached via ``@st.cache_data`` (16 entries) because the same bytes are decoded
    several times per rerun (sidebar calibration probe, preview rendering and the
    analysis pass).  Re-decoding a 20 MP TIFF on every widget interaction is pure
    overhead - the decoded array is a deterministic function of the raw bytes.
    """
    try:
        # First attempt decoding via tifffile (handles scientific 16-bit/8-bit TIFFs)
        try:
            arr = tifffile.imread(io.BytesIO(file_bytes))
            if isinstance(arr, np.ndarray) and arr.size > 0:
                if arr.ndim == 3:
                    arr = arr[:, :, 0]
                if arr.dtype != np.uint8:
                    # Normalize to 0-255 uint8 range for consistent intensity metrics
                    arr = (
                        (arr - arr.min()) / (max(arr.max() - arr.min(), 1e-6)) * 255.0
                    ).astype(np.uint8)
                return arr
        except Exception:
            pass

        # Fallback to standard PIL decoding
        pil_img = Image.open(io.BytesIO(file_bytes)).convert("L")
        return np.array(pil_img, dtype=np.uint8)

    except Exception as exc:
        st.error(f"Failed to read image file: {exc}")
        raise exc


def _to_uint8_preserving_color(arr: np.ndarray) -> np.ndarray:
    """
    Scale a decoded numeric array to uint8 while KEEPING its channel structure.

    Unlike the analysis decoder (which collapses everything to one plane), this
    helper keeps a multi-channel CLSM stack as ``(H, W, 3)`` RGB. 16-bit data is
    stretched with a single global min/max pair so the relative R:G:B intensity
    balance (i.e. the colour mix the microscopist tuned on the confocal) is
    preserved exactly - per-channel stretching would shift the hue.

    Args:
        arr: Decoded array of any numeric dtype with shape ``(H, W)``,
            ``(H, W, 1)``, ``(H, W, 2)`` or ``(H, W, C>=3)``.

    Returns:
        np.ndarray: ``(H, W)`` uint8 for single-channel input, ``(H, W, 3)``
        uint8 RGB for multi-channel input (alpha / extra channels dropped).
    """
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] == 2:
        # Two-channel stacks (e.g. fluorescence + transmitted light): the first
        # channel carries the signal of interest, the second is a reference.
        arr = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] > 3:
        # RGBA / multi-channel: keep the visible RGB triplet, drop alpha & extras.
        arr = arr[:, :, :3]

    if arr.dtype != np.uint8:
        arr = np.clip(
            (arr.astype(np.float32) - float(arr.min()))
            / max(float(arr.max()) - float(arr.min()), 1e-6)
            * 255.0,
            0,
            255,
        ).astype(np.uint8)

    return arr


@st.cache_data(show_spinner=False, max_entries=16)
def decode_image_rgb_bytes(file_bytes: bytes) -> np.ndarray:
    """
    Decode image bytes into a uint8 array that PRESERVES colour channels.

    Confocal (CLSM) acquisitions are frequently stored as 8-bit or 16-bit
    multi-channel TIFF/PNG/JPG stacks, and the channel mixing carries the actual
    biological contrast (e.g. green droplets against a red matrix).
    ``decode_image_bytes`` deliberately collapses every file to a single 2D
    intensity plane for quantitative metrics; this companion decoder keeps the
    full colour information on the way in so the overlay / dashboard can render
    the frame exactly as it was acquired.

    Cached via ``@st.cache_data`` (16 entries) for the same reason as
    ``decode_image_bytes``: the sidebar size probe and the analysis pass request
    the very same bytes several times per rerun.

    Args:
        file_bytes: Raw bytes of the uploaded micrograph.

    Returns:
        np.ndarray: ``(H, W, 3)`` uint8 RGB for multi-channel files, or a plain
        ``(H, W)`` uint8 grayscale array for single-channel files.
    """
    try:
        # First attempt decoding via tifffile (handles scientific 16-bit/8-bit
        # TIFFs as well as multi-page / multi-channel CLSM stacks).
        try:
            arr = tifffile.imread(io.BytesIO(file_bytes))
            if isinstance(arr, np.ndarray) and arr.size > 0:
                return _to_uint8_preserving_color(arr)
        except Exception:
            pass

        # Fallback to standard PIL decoding: colour modes stay RGB, single
        # channel / scientific modes are normalised through the same helper.
        pil_img = Image.open(io.BytesIO(file_bytes))
        if pil_img.mode in ("L", "I", "F", "I;16", "I;16B", "I;16L", "I;16N"):
            return _to_uint8_preserving_color(np.array(pil_img))
        return _to_uint8_preserving_color(np.array(pil_img.convert("RGB")))

    except Exception as exc:
        st.error(f"Failed to read image file: {exc}")
        raise exc


@st.cache_data(show_spinner=False, max_entries=16)
def cached_detect_scale_bar(
    file_bytes: bytes,
    footer_height: int,
) -> Tuple[int, Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    """Cached SEM scale-bar probe used by the sidebar calibration panel.

    ``detect_scale_bar`` runs a full morphological search (thresholding, contour
    analysis, tick pairing) on the uploaded micrograph.  Re-running it on every
    widget interaction of the Streamlit rerun loop is wasteful, so both the image
    decoding and the detection are memoised on ``(file_bytes, footer_height)``.

    Args:
        file_bytes: Raw bytes of the uploaded micrograph.
        footer_height: Height in pixels of the databar/footer band to search in.

    Returns:
        Tuple[int, Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
        Tick-to-tick bar length in pixels, an annotated RGB preview crop, and the
        bar bounding box ``(x, y, w, h)`` in full-image coordinates.
    """
    probe_img = decode_image_bytes(file_bytes)
    return detect_scale_bar(probe_img, footer_height=footer_height)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_extract_metrics(
    original_image: np.ndarray,
    mask: np.ndarray,
    pixel_to_um_ratio: float,
) -> pd.DataFrame:
    """Cached ``regionprops`` extraction for a segmentation mask.

    ``extract_metrics`` (from ``analyzer.py``) walks every labeled object to compute
    area, perimeter-derived circularity, convex-hull solidity and the fitted ellipse
    axes.  On micrographs with thousands of particles this dominates runtime, yet its
    output depends ONLY on ``(image, mask, calibration)`` - it must never re-run when
    the user merely moves an opacity slider, edits a size range or switches tabs.

    Args:
        original_image: 2D grayscale image the mask was computed on.
        mask: Labeled integer mask (0 = background).
        pixel_to_um_ratio: Spatial calibration in micrometres per pixel.

    Returns:
        pd.DataFrame: The morphological/photometric metrics table from
        ``analyzer.extract_metrics`` (a fresh copy on every cache hit).
    """
    return extract_metrics(
        original_image=original_image,
        mask=mask,
        pixel_to_um_ratio=pixel_to_um_ratio,
    )


@st.cache_data(show_spinner=False, max_entries=16)
def cached_compute_shape_descriptors(
    mask: np.ndarray,
    pixel_to_um_ratio: float,
    raw_img: Optional[np.ndarray] = None,
    schema_version: str = CURRENT_FEATURE_SCHEMA,
) -> pd.DataFrame:
    """Cached geometric, facet, border, and optical descriptor extraction for Self-Shaping mode."""
    _ = str(schema_version)
    return compute_shape_descriptors(
        mask=mask,
        pixel_to_um_ratio=pixel_to_um_ratio,
        raw_img=raw_img,
    )


def extract_scale_um_from_filename(image_name: str) -> float:
    """
    Extract nominal scale-bar length in micrometers from a filename.

    Looks for patterns like '_5um_', '_200um_', '5.00 um' via
    re.search(r'(\\d+(?:\\.\\d+)?)\\s*um', ..., re.IGNORECASE).

    Returns:
        float: Parsed µm value, or 0.0 if not found.
    """
    if not image_name:
        return 0.0
    match = re.search(r"(\d+(?:\.\d+)?)\s*um", str(image_name), re.IGNORECASE)
    if not match:
        return 0.0
    try:
        return float(match.group(1))
    except (TypeError, ValueError):
        return 0.0


def create_sample_sem_image() -> bytes:
    """Generate a realistic synthetic SEM micrograph byte stream for instant demo testing."""
    height, width = 400, 400
    rng = np.random.default_rng(42)
    # Background matrix
    base = np.full((height, width), 130, dtype=np.int16)
    grid_y, grid_x = np.ogrid[:height, :width]

    # Air bubbles (dark pores in SEM, low mean intensity < 100)
    bubble_centers = [(80, 90, 26), (100, 280, 32), (250, 100, 22), (320, 260, 28)]
    for cy, cx, r in bubble_centers:
        dist_sq = (grid_y - cy) ** 2 + (grid_x - cx) ** 2
        mask = dist_sq <= r ** 2
        base[mask] = 50 + rng.integers(-8, 8, np.sum(mask))

    # Fat particles (brighter features in SEM, high mean intensity > 150)
    fat_centers = [(180, 200, 35), (290, 320, 24), (120, 190, 20), (330, 120, 30), (220, 300, 25)]
    for cy, cx, r in fat_centers:
        dist_sq = (grid_y - cy) ** 2 + (grid_x - cx) ** 2
        mask = dist_sq <= r ** 2
        base[mask] = 205 + rng.integers(-10, 10, np.sum(mask))

    # Add realistic SEM Gaussian noise
    base += rng.normal(0, 7, (height, width)).astype(np.int16)

    # Add SEM databar band with a 150px white calibration scale bar line
    base[355:, :] = 20
    base[375:378, 200:350] = 255

    img_uint8 = np.clip(base, 0, 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(img_uint8).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()




def get_local_images(directory: str = "images") -> list:
    """Return list of supported image paths from the local directory."""
    dir_path = Path(directory)
    if not dir_path.exists():
        dir_path.mkdir(parents=True, exist_ok=True)
    supported_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    return sorted([p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in supported_exts])


IMAGE_ROOT_DIR = Path("images")
SEM_IMAGE_DIR = IMAGE_ROOT_DIR / "sem"
LIGHT_IMAGE_DIR = IMAGE_ROOT_DIR / "light"
CLSM_IMAGE_DIR = IMAGE_ROOT_DIR / "clsm"


def resolve_clsm_image_dir() -> Path:
    """
    Return the CLSM image folder, honouring both ``images/CLSM`` and ``images/clsm``.

    Confocal exports are commonly stored in an upper-case ``images/CLSM`` folder
    created by hand, while the code base uses lower-case modality folders. Both
    spellings are accepted (the lookup is effectively case-insensitive so files
    dropped into either folder are listed automatically). A variant that already
    contains micrographs wins over an empty one, otherwise the existing folder is
    kept and ``images/clsm`` is the fallback that gets created on demand.

    Returns:
        Path: Path to the CLSM micrograph folder.
    """
    candidates = (IMAGE_ROOT_DIR / "CLSM", CLSM_IMAGE_DIR)
    for candidate in candidates:
        if candidate.is_dir() and get_local_images(str(candidate)):
            return candidate
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return CLSM_IMAGE_DIR


def ensure_modality_image_folders() -> None:
    """Create images/, images/sem/, images/light/ and the CLSM folder on startup."""
    for _dir in (IMAGE_ROOT_DIR, SEM_IMAGE_DIR, LIGHT_IMAGE_DIR):
        _dir.mkdir(parents=True, exist_ok=True)
    # Never create a second CLSM folder next to a hand-made images/CLSM.
    if not (IMAGE_ROOT_DIR / "CLSM").is_dir() and not CLSM_IMAGE_DIR.is_dir():
        CLSM_IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def get_modality_images(
    is_light_mode: bool,
    is_clsm_mode: bool = False,
) -> Tuple[list, str, bool]:
    """
    Return the image list for the active imaging modality.

    SEM reads ``images/sem/``, Light Microscopy reads ``images/light/`` and
    Confocal Fluorescence reads ``images/CLSM/`` (or ``images/clsm/``). If the
    modality folder is empty, files directly under ``images/`` are listed instead
    so existing projects keep working.

    Args:
        is_light_mode: Whether the sidebar modality switch is set to Light Microscopy.
        is_clsm_mode: Whether the sidebar modality switch is set to Confocal
            Fluorescence (takes precedence over ``is_light_mode``).

    Returns:
        Tuple[list, str, bool]: (image_paths, primary_folder, used_legacy_fallback)
    """
    ensure_modality_image_folders()
    if is_clsm_mode:
        primary_dir = resolve_clsm_image_dir()
    elif is_light_mode:
        primary_dir = LIGHT_IMAGE_DIR
    else:
        primary_dir = SEM_IMAGE_DIR
    modality_files = get_local_images(str(primary_dir))
    if modality_files:
        return modality_files, str(primary_dir), False
    return get_local_images(str(IMAGE_ROOT_DIR)), str(primary_dir), True


def _rasterize_manual_air_bubbles(
    manual_items: Optional[list],
    shape: Tuple[int, int],
    phase_overrides: Optional[dict] = None,
) -> np.ndarray:
    """Rasterize manual objects classified as air bubbles into a boolean canvas."""
    canvas = np.zeros(shape[:2], dtype=np.uint8)
    if not manual_items:
        return canvas.astype(bool)
    overrides = phase_overrides or {}
    for item in manual_items:
        if not isinstance(item, dict):
            continue
        obj_id = item.get("id")
        phase = str(
            overrides.get(obj_id, item.get("assigned_class", "air_bubbles"))
        ).lower()
        if phase != "air_bubbles":
            continue
        polygon = item.get("polygon")
        points = polygon.get("points") if isinstance(polygon, dict) else None
        if points is None:
            continue
        try:
            pts = np.asarray(points, dtype=np.float32)
        except (TypeError, ValueError):
            continue
        if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] < 2:
            continue
        cv2.fillPoly(canvas, [np.round(pts[:, :2]).astype(np.int32)], 1)
    return canvas.astype(bool)


def _lut_label_filter(
    mask: np.ndarray,
    labels: Iterable[int],
    keep: bool = True,
) -> np.ndarray:
    """Filter a labeled mask through an O(1) NumPy look-up table (LUT).

    ``np.where(np.isin(mask, list(ids)), mask, 0)`` sorts every label of the *whole*
    image and binary-searches it, which dominates runtime on multi-megapixel masks
    holding thousands of objects.  Building a dense ``mask.max() + 1`` boolean LUT and
    gathering it with the mask is a single vectorised pass:

        keep_lut = np.zeros(int(mask.max()) + 1, dtype=bool)
        keep_lut[valid_ids] = True
        mask = mask * keep_lut[mask]

    Args:
        mask: Labeled 2D (or ``(H, W, 1)``) integer mask, 0 = background.
        labels: Object ids to keep (``keep=True``) or to zero out (``keep=False``).
        keep: When True only ``labels`` survive, otherwise ``labels`` are removed.

    Returns:
        np.ndarray: Filtered 2D mask with the original dtype and shape.
    """
    mask_2d = mask.squeeze() if mask.ndim == 3 else mask
    if not np.issubdtype(mask_2d.dtype, np.integer):
        mask_2d = mask_2d.astype(np.int32)
    if mask_2d.size == 0:
        return mask_2d

    max_label = int(mask_2d.max())
    if max_label <= 0:
        # Only background present - nothing to keep or drop.
        return mask_2d

    accepted = np.zeros(max_label + 1, dtype=bool) if keep else np.ones(max_label + 1, dtype=bool)
    # Background must always stay background, in both modes.
    accepted[0] = True
    for value in labels:
        try:
            label = int(value)
        except (TypeError, ValueError):
            continue
        if 0 < label <= max_label:
            accepted[label] = keep

    return np.where(accepted[mask_2d], mask_2d, 0).astype(mask_2d.dtype, copy=False)


# ---------------- SMALL-DROPLET PIXEL-GRID TOLERANCE (v1.8.7) ----------------
# On a wide-field 10x frame (100 um scale bar) an 8-22 px droplet is only a few dozen
# pixels, so rasterisation alone costs it a measurable amount of roundness: the
# discretised boundary of a perfectly round 10 px disc scores ~0.62-0.72 circularity
# and ~0.80-0.88 solidity, i.e. right on the Step-4 gates.  Small discrete droplets
# therefore get a fixed relief so genuine round droplets are kept as fat_particles
# instead of being thrown away by the discretisation.
SMALL_DROPLET_GRID_PX = 20.0
SMALL_DROPLET_GRID_TOLERANCE = 0.08
SMALL_DROPLET_MIN_CIRCULARITY = 0.50
SMALL_DROPLET_MIN_SOLIDITY = 0.68


def small_droplet_shape_gates(
    diameters_um: "pd.Series",
    pixel_to_um_ratio: float,
    min_circularity: float,
    min_solidity: float,
    is_light_mode: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per-object circularity / solidity thresholds with the pixel-grid relief.

    Light Microscopy at low magnification renders small droplets as a handful of
    pixels, and polygon discretisation alone lowers their measured circularity and
    solidity below the sidebar gates.  Every object whose pixel diameter is below
    ``SMALL_DROPLET_GRID_PX`` therefore gets ``SMALL_DROPLET_GRID_TOLERANCE`` of
    relief on both gates, floored so the filter can never become permissive:
    circularity never drops under 0.50 and solidity never under 0.68.

    Args:
        diameters_um: Equivalent circular diameters in micrometres.
        pixel_to_um_ratio: Spatial calibration (um / px).
        min_circularity: Sidebar ``Fat Min Circularity`` gate.
        min_solidity: Sidebar ``Fat Min Solidity`` gate.
        is_light_mode: When False the gates are returned unchanged (SEM untouched).

    Returns:
        Tuple[np.ndarray, np.ndarray]: (circularity threshold, solidity threshold)
        arrays aligned with ``diameters_um``.
    """
    diameters = np.asarray(diameters_um, dtype=float).ravel()
    base_circ = np.full(diameters.shape, float(min_circularity), dtype=float)
    base_solid = np.full(diameters.shape, float(min_solidity), dtype=float)
    if not is_light_mode or diameters.size == 0:
        return base_circ, base_solid

    ratio = max(float(pixel_to_um_ratio), 1e-6)
    diam_px = diameters / ratio
    small = np.isfinite(diam_px) & (diam_px < SMALL_DROPLET_GRID_PX)
    if not small.any():
        return base_circ, base_solid

    base_circ[small] = max(
        SMALL_DROPLET_MIN_CIRCULARITY, float(min_circularity) - SMALL_DROPLET_GRID_TOLERANCE
    )
    base_solid[small] = max(
        SMALL_DROPLET_MIN_SOLIDITY, float(min_solidity) - SMALL_DROPLET_GRID_TOLERANCE
    )
    return base_circ, base_solid


def _parse_particle_id_filter(raw_text: str) -> Optional[set]:
    """
    Parse the ``🔍 Search / Filter by Particle ID`` box into a set of object IDs.

    The box accepts a single ID (``142``), a comma / semicolon / whitespace
    separated list (``12, 45, 142``) and inclusive ranges (``100-120`` or
    ``100..120``), so a whole neighbourhood of interest can be inspected at once.

    Args:
        raw_text: Raw widget text.

    Returns:
        Optional[set]: Parsed integer IDs, or ``None`` when the box is empty or
        holds no numeric token (``None`` means "no filter" — the full table stays
        visible instead of being silently emptied by a typo).
    """
    if raw_text is None:
        return None
    text = str(raw_text).strip()
    if not text:
        return None

    tokens = [token for token in re.split(r"[,;\s]+", text) if token]
    ids: set = set()
    for token in tokens:
        range_match = re.fullmatch(r"(\d+)\s*(?:-|\.\.|:)\s*(\d+)", token)
        if range_match:
            start, end = int(range_match.group(1)), int(range_match.group(2))
            low, high = (start, end) if start <= end else (end, start)
            # Guard against a typo like "1-999999" flooding the filter with IDs.
            if high - low <= 100000:
                ids.update(range(low, high + 1))
            continue
        if token.isdigit():
            ids.add(int(token))

    return ids or None


# ---------------- ⚠️ QC BORDERLINE FILTER (v1.7.8) ----------------
# A dedicated quality-control view of the Phase Classifications table: instead of
# scanning hundreds of rows, the microscopist sees only the objects whose automatic
# classification is unresolved (``Unclassified``) or sits on a decision boundary —
# circularity just above the phase's minimum, or a diameter within 10 % of the active
# Min/Max size limits. Those are exactly the particles that flip phase after a small
# re-measurement, so they are the ones that deserve a human look.
QC_BORDERLINE_CIRC_MARGIN = 0.05      # absolute circularity band above the threshold
QC_BORDERLINE_SIZE_FRACTION = 0.10    # relative band around the Min/Max size limits


def _qc_borderline_mask(
    df_in: pd.DataFrame,
    min_circ_by_phase: dict,
    size_bounds_by_phase: Optional[dict] = None,
    circ_margin: float = QC_BORDERLINE_CIRC_MARGIN,
    size_fraction: float = QC_BORDERLINE_SIZE_FRACTION,
) -> pd.Series:
    """Boolean mask of particles that need human quality-control inspection.

    A particle is flagged when **any** of the following holds:
      * ``phase_class`` is ``Unclassified`` (the classifier could not place it);
      * ``circularity`` lies inside ``[min_circ, min_circ + circ_margin]`` of its own
        phase's minimum circularity threshold (borderline shape);
      * ``diameter_um`` lies within ``size_fraction`` (relative) of that phase's active
        Min or Max size boundary (borderline size).

    Args:
        df_in: Classified metrics table (needs ``phase_class``; ``circularity`` and
            ``diameter_um`` are used when present).
        min_circ_by_phase: Per-phase minimum circularity, e.g.
            ``{"air_bubbles": 0.55, "fat_particles": 0.70, "adsorbed_fat": 0.30}``.
        size_bounds_by_phase: Per-phase ``(min_um, max_um)`` limit pair. Phases missing
            from this mapping are only shape-tested.
        circ_margin: Absolute circularity band above the phase threshold (default 0.05).
        size_fraction: Relative band around each size limit (default 0.10 = 10 %).

    Returns:
        pd.Series: Boolean mask aligned with ``df_in.index``.
    """
    if df_in is None or len(df_in) == 0:
        return pd.Series(dtype=bool)

    index = df_in.index
    needs_qc = pd.Series(False, index=index)
    if "phase_class" not in df_in.columns:
        return needs_qc

    phases = df_in["phase_class"].astype(str).str.strip().str.lower()
    needs_qc |= phases.eq("unclassified")

    nan_column = pd.Series(np.nan, index=index, dtype=float)
    circularity = (
        pd.to_numeric(df_in["circularity"], errors="coerce")
        if "circularity" in df_in.columns
        else nan_column
    )
    diameter = (
        pd.to_numeric(df_in["diameter_um"], errors="coerce")
        if "diameter_um" in df_in.columns
        else nan_column
    )

    size_bounds_by_phase = size_bounds_by_phase or {}
    band = max(float(size_fraction), 0.0)
    margin = max(float(circ_margin), 0.0)

    for phase_key, min_circ in dict(min_circ_by_phase or {}).items():
        in_phase = phases.eq(str(phase_key).strip().lower())
        if not bool(in_phase.any()):
            continue

        borderline = pd.Series(False, index=index)
        if min_circ is not None:
            circ_min = float(min_circ)
            borderline |= (circularity >= circ_min) & (circularity <= circ_min + margin)

        bounds = size_bounds_by_phase.get(phase_key)
        if bounds is not None and len(bounds) == 2:
            lo_bound, hi_bound = float(bounds[0]), float(bounds[1])
            if lo_bound > 0:
                borderline |= (diameter >= lo_bound * (1.0 - band)) & (
                    diameter <= lo_bound * (1.0 + band)
                )
            if hi_bound > 0:
                borderline |= (diameter >= hi_bound * (1.0 - band)) & (
                    diameter <= hi_bound * (1.0 + band)
                )

        needs_qc |= in_phase & borderline

    return needs_qc.fillna(False).astype(bool)


def _filter_qc_borderline_particles(
    df_in: pd.DataFrame,
    min_circ_by_phase: dict,
    size_bounds_by_phase: Optional[dict] = None,
    circ_margin: float = QC_BORDERLINE_CIRC_MARGIN,
    size_fraction: float = QC_BORDERLINE_SIZE_FRACTION,
) -> pd.DataFrame:
    """Return only the borderline / unclassified rows of ``df_in`` (column order kept).

    Args:
        df_in: Classified metrics table (or the already ID-filtered view).
        min_circ_by_phase: Per-phase minimum circularity thresholds.
        size_bounds_by_phase: Per-phase ``(min_um, max_um)`` limits.
        circ_margin: Absolute circularity band above each threshold.
        size_fraction: Relative band around each size limit.

    Returns:
        pd.DataFrame: Filtered copy with a fresh ``RangeIndex``.
    """
    if df_in is None:
        return pd.DataFrame()
    if len(df_in) == 0:
        return df_in

    mask = _qc_borderline_mask(
        df_in,
        min_circ_by_phase=min_circ_by_phase,
        size_bounds_by_phase=size_bounds_by_phase,
        circ_margin=circ_margin,
        size_fraction=size_fraction,
    )
    return df_in.loc[mask].reset_index(drop=True)


def _apply_particle_editor_changes(
    edited_view: pd.DataFrame,
    classified_df: pd.DataFrame,
    excluded_ids: set,
    phase_overrides: dict,
) -> Tuple[set, dict]:
    """
    Merge the rows visible in the Phase Classifications editor into session state.

    Only rows present in ``edited_view`` are written, so the 🔍 ID filter narrows
    the *edit scope*: particles hidden by the filter keep their exclusions and
    phase overrides untouched. Checked ``Excluded`` rows are added to
    ``excluded_ids``; every remaining row whose ``Phase Class`` differs from the
    classified value is recorded in ``phase_overrides``.

    Args:
        edited_view: Table returned by ``st.data_editor`` (possibly ID-filtered).
        classified_df: Full classified metrics table (source of truth for phases).
        excluded_ids: Mutable set of excluded particle IDs (updated in place).
        phase_overrides: Mutable dict of manual phase overrides (updated in place).

    Returns:
        Tuple[set, dict]: The updated ``excluded_ids`` and ``phase_overrides``.
    """
    if edited_view is None or edited_view.empty:
        return excluded_ids, phase_overrides

    marked_ids: set = set()
    for value in edited_view.loc[edited_view["Excluded"] == True, "id"].tolist():
        try:
            marked_ids.add(int(value))
        except (TypeError, ValueError):
            continue
    if marked_ids:
        excluded_ids.update(marked_ids)
        # An excluded particle is dropped from the analysis entirely, so a stale
        # phase override would only resurface if it were ever restored.
        for marked_id in marked_ids:
            phase_overrides.pop(marked_id, None)

    for _, row in edited_view.iterrows():
        try:
            particle_id = int(row["id"])
        except (TypeError, ValueError):
            continue
        if particle_id in marked_ids:
            continue
        new_phase = str(row["phase_class"])
        original = classified_df.loc[
            classified_df["id"] == particle_id, "phase_class"
        ].values
        if len(original) > 0 and str(original[0]) != new_phase:
            phase_overrides[particle_id] = new_phase

    return excluded_ids, phase_overrides


def _dilate_bubble_mask(mask: Optional[np.ndarray], radius_px: int) -> np.ndarray:
    """
    Grow a binary bubble mask by ``radius_px`` with an elliptical structuring element.

    Used to build the Pickering "corona" rim band: fat globules that form the
    adsorbed monolayer sit ON the bubble boundary, so a strictly-inside test misses
    them whenever the segmented air contour runs along their inner edge.

    Args:
        mask: Boolean/uint8 bubble mask (non-zero = bubble).
        radius_px: Dilation radius in pixels (<= 0 returns the mask unchanged).

    Returns:
        np.ndarray: Boolean mask of the same shape, grown by ``radius_px``.
    """
    if mask is None:
        return np.zeros((0, 0), dtype=bool)
    mask_bool = np.asarray(mask).astype(bool)
    if mask_bool.size == 0 or not mask_bool.any() or int(radius_px) <= 0:
        return mask_bool
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * int(radius_px) + 1, 2 * int(radius_px) + 1)
    )
    return cv2.dilate(mask_bool.astype(np.uint8), kernel, iterations=1) > 0


def _corona_rim_flags(
    df: pd.DataFrame,
    masks: Optional[np.ndarray],
    corona_bubble_mask: Optional[np.ndarray],
    overlap_min_fraction: float = CORONA_OVERLAP_MIN,
) -> np.ndarray:
    """
    Flag particles that belong to the Pickering corona around a bubble rim.

    A corona globule touches the interface, so the segmented air-bubble contour
    frequently follows its inner edge and the geometric centroid lands a few pixels
    OUTSIDE ``combined_bubble_mask``. Under the previous centroid-only test those
    globules were silently demoted to orange matrix fat. A particle is flagged when
    **either**

      a) its centroid falls inside the dilated ``corona_bubble_mask``, or
      b) at least ``overlap_min_fraction`` (15 %) of its own segmented area
         (``masks == obj_id``) overlaps that band.

    Bubbles themselves are handled by the caller (they are excluded from the
    fat/adsorbed decision), so no additional filtering is applied here.

    Args:
        df: Metrics table with 'id', 'centroid_x' and 'centroid_y'.
        masks: Labeled segmentation mask (0 = background); may be None.
        corona_bubble_mask: Dilated bubble mask (see ``_dilate_bubble_mask``).
        overlap_min_fraction: Minimum fraction of the particle's own area inside
            the band to count as corona-adsorbed.

    Returns:
        np.ndarray: Boolean array aligned with ``df``'s rows.
    """
    if df is None or df.empty:
        return np.zeros(0, dtype=bool)
    flags = np.zeros(len(df), dtype=bool)
    if corona_bubble_mask is None or not np.any(corona_bubble_mask):
        return flags

    shape = corona_bubble_mask.shape[:2]
    try:
        cx_arr = np.clip(
            np.rint(df["centroid_x"].to_numpy(dtype=float)).astype(np.intp), 0, shape[1] - 1
        )
        cy_arr = np.clip(
            np.rint(df["centroid_y"].to_numpy(dtype=float)).astype(np.intp), 0, shape[0] - 1
        )
    except (KeyError, TypeError, ValueError):
        return flags

    flags |= corona_bubble_mask[cy_arr, cx_arr]

    if masks is None or not isinstance(masks, np.ndarray) or masks.size == 0:
        return flags
    mask_2d = masks.squeeze() if masks.ndim == 3 else masks
    if mask_2d.shape[:2] != shape:
        return flags
    mask_int = mask_2d if np.issubdtype(mask_2d.dtype, np.integer) else mask_2d.astype(np.int32)
    max_label = int(mask_int.max())
    if max_label <= 0:
        return flags

    # Two O(N) bincount passes: per-label total area and per-label area inside the
    # rim band. Particles that are not in the mask (manual objects) simply read 0.
    area_lut = np.bincount(mask_int.ravel(), minlength=max_label + 1)
    band = corona_bubble_mask & (mask_int > 0)
    band_lut = np.bincount(mask_int[band], minlength=max_label + 1)

    ids = pd.to_numeric(df["id"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(ids) & (ids > 0) & (ids <= max_label)
    ids_int = np.where(valid, np.nan_to_num(ids), 0).astype(np.intp)
    areas = area_lut[ids_int]
    overlaps = band_lut[ids_int]
    with np.errstate(divide="ignore", invalid="ignore"):
        fractions = np.where(areas > 0, overlaps / np.maximum(areas, 1), 0.0)
    flags |= valid & (fractions >= float(overlap_min_fraction))
    return flags


def _canvas_click_points(canvas_result, scale_ratio: float = 1.0) -> list[tuple[float, float]]:
    """
    Extract the clicked centres (in native image pixels) from a ``st_canvas`` result.

    ``point`` drawing mode stores every click as a fabric ``circle`` object whose
    ``left``/``top`` are expressed relative to its ``originX``/``originY`` anchor.
    The anchor is normalised here so the returned coordinates are the true circle
    centres, mapped back to native image pixels with ``scale_ratio``.

    Args:
        canvas_result: Result object returned by ``st_canvas`` (may be None).
        scale_ratio: Canvas-to-image scale factor (1.0 for the 1:1 manual canvas).

    Returns:
        list[tuple[float, float]]: ``(x, y)`` click centres in image pixels.
    """
    if canvas_result is None:
        return []
    json_data = getattr(canvas_result, "json_data", None)
    if not isinstance(json_data, dict):
        return []

    eff_scale = max(float(scale_ratio or 1.0), 1e-6)
    origin_offsets = {"left": 0.0, "center": 0.5, "right": 1.0}
    points: list[tuple[float, float]] = []
    for obj in json_data.get("objects", []) or []:
        if not isinstance(obj, dict) or str(obj.get("type", "")).lower() != "circle":
            continue
        try:
            left = float(obj.get("left", 0.0))
            top = float(obj.get("top", 0.0))
            width = float(obj.get("width", 0.0)) * float(obj.get("scaleX", 1.0))
            height = float(obj.get("height", 0.0)) * float(obj.get("scaleY", 1.0))
        except (TypeError, ValueError):
            continue
        off_x = 0.5 - origin_offsets.get(str(obj.get("originX", "left")).lower(), 0.0)
        off_y = 0.5 - origin_offsets.get(str(obj.get("originY", "top")).lower(), 0.0)
        points.append(
            ((left + width * off_x) / eff_scale, (top + height * off_y) / eff_scale)
        )
    return points


def _resolve_clicked_particles(
    click_points: list,
    masks: Optional[np.ndarray],
    classified_df: pd.DataFrame,
    manual_polygons: Optional[list] = None,
    pixel_to_um_ratio: float = 1.0,
    neighborhood_px: int = 1,
) -> Tuple[set, list]:
    """
    Map canvas click coordinates onto segmented particle IDs.

    Resolution order for every click (the first hit wins):

      1. ``masks[py, px]`` — the label under the cursor, plus a small
         ``(2 * neighborhood_px + 1)^2`` window so near-edge clicks still land on
         the intended particle (the exact pixel label is preferred);
      2. a saved manual polygon (id >= 10000) containing the point
         (``cv2.pointPolygonTest``);
      3. the closest ``classified_df`` centroid within ``0.6 * diameter_px``.

    Args:
        click_points: ``(x, y)`` click centres in native image pixels.
        masks: Labeled segmentation mask (0 = background); may be None.
        classified_df: Classified metrics table with 'id', 'centroid_x',
            'centroid_y' and 'diameter_um'.
        manual_polygons: Manual contour dicts ({'id': int, 'points': (N, 2)}).
        pixel_to_um_ratio: Calibration used to convert diameters to pixels.
        neighborhood_px: Half-size of the search window around each click.

    Returns:
        Tuple[set, list]: matched particle IDs and the clicks that hit nothing.
    """
    matched: set = set()
    unmatched: list = []
    if not click_points:
        return matched, unmatched

    mask_2d = None
    if isinstance(masks, np.ndarray) and masks.size:
        candidate = masks.squeeze() if masks.ndim == 3 else masks
        if candidate.ndim == 2:
            mask_2d = candidate
    mask_h, mask_w = mask_2d.shape[:2] if mask_2d is not None else (0, 0)

    polygon_entries: list[tuple[int, np.ndarray]] = []
    for polygon in manual_polygons or []:
        if not isinstance(polygon, dict):
            continue
        try:
            poly_id = int(polygon.get("id"))
        except (TypeError, ValueError):
            continue
        pts = polygon.get("points")
        if pts is None:
            continue
        try:
            pts_arr = np.asarray(pts, dtype=np.float32)
        except (TypeError, ValueError):
            continue
        if pts_arr.ndim == 2 and pts_arr.shape[0] >= 3 and pts_arr.shape[1] >= 2:
            polygon_entries.append((poly_id, pts_arr[:, :2]))

    ids_arr = np.empty(0, dtype=float)
    cx_arr = np.empty(0, dtype=float)
    cy_arr = np.empty(0, dtype=float)
    radius_arr = np.empty(0, dtype=float)
    if isinstance(classified_df, pd.DataFrame) and not classified_df.empty:
        if {"id", "centroid_x", "centroid_y"}.issubset(classified_df.columns):
            ids_arr = pd.to_numeric(
                classified_df["id"], errors="coerce"
            ).to_numpy(dtype=float)
            cx_arr = pd.to_numeric(
                classified_df["centroid_x"], errors="coerce"
            ).to_numpy(dtype=float)
            cy_arr = pd.to_numeric(
                classified_df["centroid_y"], errors="coerce"
            ).to_numpy(dtype=float)
            if "diameter_um" in classified_df.columns:
                diam_um = pd.to_numeric(
                    classified_df["diameter_um"], errors="coerce"
                ).to_numpy(dtype=float)
            else:
                diam_um = np.zeros_like(ids_arr)
            ratio = float(pixel_to_um_ratio) if float(pixel_to_um_ratio or 0) > 0 else 1.0
            radius_arr = 0.6 * np.nan_to_num(diam_um, nan=0.0) / ratio

    for raw_x, raw_y in click_points:
        try:
            px_f, py_f = float(raw_x), float(raw_y)
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(px_f) and np.isfinite(py_f)):
            continue
        px, py = int(round(px_f)), int(round(py_f))

        hit_id = None
        for poly_id, pts_arr in polygon_entries:
            if cv2.pointPolygonTest(pts_arr, (px_f, py_f), False) >= 0:
                hit_id = int(poly_id)
                break

        if hit_id is None and mask_2d is not None and 0 <= py < mask_h and 0 <= px < mask_w:
            exact = int(mask_2d[py, px])
            if exact > 0:
                hit_id = exact
            else:
                pad = int(max(0, neighborhood_px))
                y0, y1 = max(0, py - pad), min(mask_h, py + pad + 1)
                x0, x1 = max(0, px - pad), min(mask_w, px + pad + 1)
                labels = mask_2d[y0:y1, x0:x1]
                labels = labels[labels > 0]
                if labels.size:
                    values, counts = np.unique(labels, return_counts=True)
                    hit_id = int(values[int(np.argmax(counts))])

        if hit_id is None and ids_arr.size:
            finite = np.isfinite(ids_arr) & np.isfinite(cx_arr) & np.isfinite(cy_arr)
            if np.any(finite):
                dist = np.hypot(cx_arr[finite] - px_f, cy_arr[finite] - py_f)
                nearest = int(np.argmin(dist))
                limit = float(radius_arr[finite][nearest])
                if limit > 0 and float(dist[nearest]) <= limit:
                    hit_id = int(ids_arr[finite][nearest])

        if hit_id is None:
            unmatched.append((px_f, py_f))
        else:
            matched.add(int(hit_id))

    return matched, unmatched


def _respect_manual_adsorbed_overrides(
    classified_df: pd.DataFrame,
    overrides: dict,
    min_fat_size: float,
    max_fat_size: float,
) -> Tuple[pd.DataFrame, dict]:
    """
    Apply manual phase overrides, treating an explicit ``adsorbed_fat`` as final.

    The automatic "adsorbed fat may only exist inside a bubble" rule (Rule 4) used
    to delete the researcher's override whenever the particle centroid happened to
    fall outside ``combined_bubble_mask`` — which is exactly what happens for corona
    globules on a rim, or when the parent bubble was never segmented as an air
    bubble. A manual ``adsorbed_fat`` assignment is a human decision and therefore
    authoritative:

      * the particle keeps ``phase_class = "adsorbed_fat"``,
      * it is forced to ``in_bubble = True`` / ``is_partial_in_bubble = True`` so it
        is rendered gold and included in the interfacial metrics,
      * the automatic demotion rule is skipped for every manually overridden id.

    Overrides pointing at objects that no longer exist are pruned.

    Args:
        classified_df: Classified metrics table (modified in place and returned).
        overrides: ``manual_phase_overrides`` mapping ``{obj_id: phase}``.
        min_fat_size: Lower fat-size bound (µm) used by the demotion rule.
        max_fat_size: Upper fat-size bound (µm) used by the demotion rule.

    Returns:
        Tuple[pd.DataFrame, dict]: the updated table and the pruned override dict.
    """
    if classified_df is None or classified_df.empty or not overrides:
        return classified_df, dict(overrides or {})

    kept_overrides = dict(overrides)
    for raw_id, override_phase in list(kept_overrides.items()):
        try:
            obj_id = int(raw_id)
        except (TypeError, ValueError):
            kept_overrides.pop(raw_id, None)
            continue
        norm_ov = (
            "adsorbed_fat"
            if str(override_phase).lower() in ("adsorbed_fat", "partial_fat")
            else override_phase
        )
        match = classified_df["id"] == obj_id
        if not bool(match.any()):
            if norm_ov == "adsorbed_fat":
                # The object disappeared from the analysis -> drop the stale override.
                kept_overrides.pop(raw_id, None)
            continue
        if norm_ov == "adsorbed_fat":
            classified_df.loc[match, "in_bubble"] = True
        classified_df.loc[match, "phase_class"] = norm_ov
        if "shape_confidence" in classified_df.columns:
            classified_df.loc[match, "shape_confidence"] = 100.0

    if "in_bubble" in classified_df.columns:
        manual_ids = set()
        for raw_id in kept_overrides:
            try:
                manual_ids.add(int(raw_id))
            except (TypeError, ValueError):
                continue
        outside_ads = (
            (~classified_df["in_bubble"].fillna(False).astype(bool))
            & classified_df["phase_class"].astype(str).str.lower().isin(["adsorbed_fat"])
            & (~classified_df["id"].isin(manual_ids))
        )
        if outside_ads.any():
            in_fat = (
                (classified_df["diameter_um"] >= float(min_fat_size))
                & (classified_df["diameter_um"] <= float(max_fat_size))
            )
            classified_df.loc[outside_ads, "phase_class"] = np.where(
                in_fat[outside_ads], "fat_particles", "Unclassified"
            )

    classified_df["is_partial_in_bubble"] = (
        classified_df["phase_class"].astype(str).str.lower().eq("adsorbed_fat")
    )
    return classified_df, kept_overrides


def _promote_corona_rim_globules(
    classified_df: pd.DataFrame,
    ads_particles_df: Optional[pd.DataFrame],
    corona_min_circularity: float,
    manual_override_ids: Optional[Iterable[int]] = None,
) -> pd.DataFrame:
    """Relabel detected equatorial corona globules as ``phase_class = 'corona_fat'``.

    The interfacial analysis already knows which particles straddle the bubble rim
    (``is_corona_globule == True``) and how compact each one is. Every such globule whose
    ``circularity`` reaches ``corona_min_circularity`` is an *intact* corona globule, so
    it gets its own phase class: it is drawn in pure lemon-yellow (RGB 255, 242, 32)
    everywhere, excluded from the matrix-fat PSD, and reported as its own population.

    Args:
        classified_df: Classified metrics table (never modified in place).
        ads_particles_df: Per-globule table from
            ``compute_interfacial_adsorption_metrics`` ('id', 'is_corona_globule',
            'circularity').
        corona_min_circularity: Minimum circularity of an intact corona globule.
        manual_override_ids: Object ids the researcher assigned manually; they keep
            their explicit phase and are never auto-promoted.

    Returns:
        pd.DataFrame: Copy of ``classified_df`` with promoted ``phase_class`` values
        (the original frame is returned untouched when nothing qualifies).
    """
    if (
        classified_df is None
        or not isinstance(classified_df, pd.DataFrame)
        or classified_df.empty
        or not {"id", "phase_class"}.issubset(classified_df.columns)
        or not isinstance(ads_particles_df, pd.DataFrame)
        or ads_particles_df.empty
        or not {"id", "is_corona_globule"}.issubset(ads_particles_df.columns)
    ):
        return classified_df

    corona_flags = ads_particles_df["is_corona_globule"].fillna(False).astype(bool)
    if (
        "circularity" in ads_particles_df.columns
        and "globule_diam_um" not in ads_particles_df.columns
    ):
        # Legacy fallback only: as of v1.8.5 the analyzer already applies the circularity
        # gate (``corona_min_circularity``) to the *completed* globule mask and reports the
        # surviving role in ``is_corona_globule``. Its ``circularity`` column still
        # describes the raw, possibly cap-only segmentation, so filtering on it here would
        # keep a completed (now round) rim globule labelled ``adsorbed_fat`` in
        # ``2. Phase Classifications`` while the overlay paints it as corona. The extra
        # filter is therefore applied only for legacy tables that do not carry the
        # per-globule geometry.
        corona_circ = pd.to_numeric(ads_particles_df["circularity"], errors="coerce")
        corona_flags = corona_flags & corona_circ.ge(float(corona_min_circularity))

    promoted_ids = {
        int(value)
        for value in ads_particles_df.loc[corona_flags, "id"].tolist()
        if pd.notna(value)
    }
    for raw_id in manual_override_ids or ():
        try:
            promoted_ids.discard(int(raw_id))
        except (TypeError, ValueError):
            continue
    if not promoted_ids:
        return classified_df

    promoted = classified_df.copy()
    # Air bubbles can never become globules, whatever the interfacial table says.
    target = promoted["id"].isin(promoted_ids) & (
        promoted["phase_class"].astype(str).str.lower() != "air_bubbles"
    )
    if not bool(target.any()):
        return classified_df
    promoted.loc[target, "phase_class"] = "corona_fat"
    if "in_bubble" in promoted.columns:
        promoted.loc[target, "in_bubble"] = True
    if "is_partial_in_bubble" in promoted.columns:
        # Corona globules are rim-adsorbed, so they are never free matrix fat either.
        promoted.loc[target, "is_partial_in_bubble"] = True
    return promoted


def _include_intact_corona_in_fat_psd(
    df: pd.DataFrame,
    corona_min_circularity: float,
) -> pd.DataFrame:
    """Return a copy where intact ``corona_fat`` globules join the matrix-fat PSD.

    Used by the ``👑 Include Intact Corona Fat in Fat PSD`` option: a corona globule whose
    ``circularity`` reaches ``corona_min_circularity`` was cleaved through its equator, so
    its visible diameter really is the globule diameter and it may be pooled with the free
    matrix fat. Cleaved/incomplete fragments (lower circularity) stay excluded.

    Args:
        df: Classified metrics table.
        corona_min_circularity: Minimum circularity of an intact corona globule.

    Returns:
        pd.DataFrame: ``df`` itself when nothing qualifies, else a relabelled copy where
        those rows carry ``phase_class = 'fat_particles'`` and
        ``is_partial_in_bubble = False``.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return df
    if not {"phase_class"}.issubset(df.columns):
        return df

    corona_mask = df["phase_class"].astype(str).str.lower().eq("corona_fat")
    if not bool(corona_mask.any()):
        return df
    if "circularity" in df.columns:
        circ = pd.to_numeric(df["circularity"], errors="coerce")
        corona_mask = corona_mask & circ.ge(float(corona_min_circularity))
    if not bool(corona_mask.any()):
        return df

    merged = df.copy()
    merged.loc[corona_mask, "phase_class"] = "fat_particles"
    if "is_partial_in_bubble" in merged.columns:
        merged.loc[corona_mask, "is_partial_in_bubble"] = False
    return merged


def _canvas_phase_visibility(
    reclassify_mode: bool,
    show_unclassified: bool,
    show_fat: bool,
    show_adsorbed: bool,
    show_air: bool,
    show_corona: bool = True,
    isolate_unclassified: bool = False,
    self_shaping_visibility: Optional[dict] = None,
) -> dict:
    """
    Decide which phases are painted onto the Manual-Correction canvas.
    """
    if not reclassify_mode:
        base_vis = {
            "air_bubbles": True,
            "fat_particles": True,
            CLSM_PHASE_KEY: True,
            "adsorbed_fat": True,
            "corona_fat": True,
            "unclassified": True,
        }
        for shape_key in SELF_SHAPING_CLASSES:
            base_vis[shape_key] = True
        return base_vis

    visible = {
        "air_bubbles": bool(show_air),
        "fat_particles": bool(show_fat),
        CLSM_PHASE_KEY: bool(show_fat),
        "adsorbed_fat": bool(show_adsorbed),
        "corona_fat": bool(show_corona),
        "unclassified": bool(show_unclassified),
    }
    for shape_key in SELF_SHAPING_CLASSES:
        if isinstance(self_shaping_visibility, dict):
            visible[shape_key] = bool(self_shaping_visibility.get(shape_key, True))
        else:
            visible[shape_key] = bool(show_fat)
    if isolate_unclassified:
        visible["air_bubbles"] = False
        visible["fat_particles"] = False
        visible[CLSM_PHASE_KEY] = False
        visible["adsorbed_fat"] = False
        visible["corona_fat"] = False
        for shape_key in SELF_SHAPING_CLASSES:
            visible[shape_key] = False
    return visible


def _sem_phase_tool_visibility(sample_type: str) -> dict:
    """
    Return which SEM phase-specific Section 5 controls should be displayed.

    The sidebar must only offer tools that can actually act on the selected
    Phase Classification mode, otherwise the panel is cluttered with sliders whose
    phases do not exist in the current analysis:

      * ``Emulsion`` — single-phase fat: only the Matrix Fat circularity is relevant
        (air-bubble, adsorbed-fat and deep-scan controls are hidden);
      * ``Foam`` — single-phase air: only the Air Bubble circularity is relevant
        (matrix-fat, adsorbed-fat and deep-scan controls are hidden);
      * ``Whipped Emulsion`` — multi-phase: every control is shown.

    Args:
        sample_type: Active ``Sample Type`` radio value.

    Returns:
        dict: ``{"air": bool, "fat": bool, "adsorbed": bool}``.
    """
    mode = str(sample_type or "Whipped Emulsion").strip()
    if mode not in ("Emulsion", "Foam", "Whipped Emulsion"):
        mode = "Whipped Emulsion"
    return {
        "air": mode in ("Foam", "Whipped Emulsion"),
        "fat": mode in ("Emulsion", "Whipped Emulsion"),
        "adsorbed": mode == "Whipped Emulsion",
    }


def _remove_nested_matryoshka_masks(
    df_in: pd.DataFrame,
    mask_arr: Optional[np.ndarray],
    prior_occupied: Optional[np.ndarray] = None,
    overlap_thresh: float = 0.50,
) -> Tuple[pd.DataFrame, Optional[np.ndarray], np.ndarray]:
    """Remove nested duplicate detections ("matryoshka" masks).

    Auto objects (id < 10000) are processed from the largest to the smallest. For each
    object the hole-filled external contour is compared with the canvas already occupied
    by accepted bigger objects; if at least ``overlap_thresh`` of the filled footprint
    lies inside that canvas, the object is discarded. Manual objects (id >= 10000) are
    always preserved.

    Args:
        df_in: Metrics DataFrame with 'id' and 'area_um2'/'diameter_um'.
        mask_arr: Optional labeled mask aligned with ``prior_occupied``.
        prior_occupied: Optional boolean canvas of already accepted regions (e.g. manual
            air bubbles) that should suppress auto detections lying inside them.
        overlap_thresh: Rejection threshold on the filled-footprint overlap fraction.

    Returns:
        Tuple[pd.DataFrame, Optional[np.ndarray], np.ndarray]: cleaned DataFrame, cleaned
        mask (rejected ids zeroed) and the updated occupied canvas.
    """
    if mask_arr is None:
        occupied = (
            prior_occupied.astype(bool, copy=True)
            if prior_occupied is not None
            else np.zeros((0, 0), dtype=bool)
        )
        return df_in, mask_arr, occupied

    mask_2d = mask_arr.squeeze() if mask_arr.ndim == 3 else mask_arr
    if not np.issubdtype(mask_2d.dtype, np.integer):
        mask_2d = mask_2d.astype(np.int32)

    if prior_occupied is not None and prior_occupied.shape[:2] == mask_2d.shape[:2]:
        occupied = prior_occupied.astype(bool, copy=True)
    else:
        occupied = np.zeros(mask_2d.shape[:2], dtype=bool)

    if df_in is None or df_in.empty:
        return df_in, mask_arr, occupied

    sort_col = "area_um2" if "area_um2" in df_in.columns else "diameter_um"
    auto_df = df_in[df_in["id"] < 10000].sort_values(by=sort_col, ascending=False)
    if auto_df.empty:
        return df_in, mask_arr, occupied

    try:
        label_slices = find_objects(mask_2d)
    except Exception:
        label_slices = None

    valid_auto_ids: set = set()
    for _, row in auto_df.iterrows():
        obj_id = int(row["id"])
        sl = None
        if label_slices is not None and 0 < obj_id <= len(label_slices):
            sl = label_slices[obj_id - 1]
        if sl is None:
            full_mask = mask_2d == obj_id
            if not np.any(full_mask):
                continue
            ys, xs = np.nonzero(full_mask)
            sl = (
                slice(int(ys.min()), int(ys.max()) + 1),
                slice(int(xs.min()), int(xs.max()) + 1),
            )

        local = (mask_2d[sl] == obj_id).astype(np.uint8)
        if not np.any(local):
            continue
        filled = np.zeros(local.shape, dtype=np.uint8)
        contours, _ = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
        filled_bool = filled.astype(bool)
        filled_area = float(np.count_nonzero(filled_bool))
        if filled_area <= 0:
            continue

        overlap_fraction = (
            float(np.count_nonzero(filled_bool & occupied[sl])) / filled_area
        )
        if overlap_fraction >= float(overlap_thresh):
            continue

        valid_auto_ids.add(obj_id)
        occupied[sl] |= filled_bool

    manual_ids = set(df_in.loc[df_in["id"] >= 10000, "id"].tolist())
    valid_ids = valid_auto_ids | manual_ids
    df_out = df_in[df_in["id"].isin(valid_ids)].copy().reset_index(drop=True)
    mask_out = _lut_label_filter(mask_2d, valid_ids, keep=True)
    return df_out, mask_out, occupied


@st.cache_data(show_spinner=False, max_entries=8)
def cached_remove_nested_matryoshka_masks(
    df_in: pd.DataFrame,
    mask_arr: Optional[np.ndarray],
    prior_occupied: Optional[np.ndarray] = None,
    overlap_thresh: float = 0.50,
) -> Tuple[pd.DataFrame, Optional[np.ndarray], np.ndarray]:
    """Streamlit-cached wrapper around :func:`_remove_nested_matryoshka_masks`.

    The de-duplication pass walks every auto object (largest first), fills its external
    contour and measures the overlap with the already-accepted canvas - i.e. one
    ``cv2.findContours`` call per particle.  The result is a pure function of the
    metrics table, the mask and the prior canvas, so it is memoised to keep slider,
    tab and opacity re-runs instantaneous.

    Args:
        df_in: Metrics DataFrame with 'id' and 'area_um2'/'diameter_um'.
        mask_arr: Labeled mask aligned with ``df_in`` (0 = background).
        prior_occupied: Optional boolean canvas of already accepted regions.
        overlap_thresh: Rejection threshold on the filled-footprint overlap fraction.

    Returns:
        Tuple[pd.DataFrame, Optional[np.ndarray], np.ndarray]: cleaned DataFrame,
        cleaned mask and the updated occupied canvas.
    """
    return _remove_nested_matryoshka_masks(
        df_in=df_in,
        mask_arr=mask_arr,
        prior_occupied=prior_occupied,
        overlap_thresh=overlap_thresh,
    )


@st.cache_data(show_spinner=False, max_entries=8)
def cached_prune_nested_auto_objects(
    df_in: pd.DataFrame,
    mask_arr: np.ndarray,
    overlap_thresh: float = 0.60,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Cached "matryoshka" cleanup of the combined segmentation mask (Step 3b).

    Auto objects (id < 10000) are visited from the largest to the smallest.  Each
    external contour is hole-filled and compared with the canvas already occupied by
    accepted, larger objects; candidates lying at least ``overlap_thresh`` of their
    own area inside that canvas are detection artifacts and are dropped.  Manual
    objects (id >= 10000) are always preserved.

    v1.8.6 - vectorised, contour-free fast path:
        A single 2D label array can never hold two different ids on one pixel, so an
        object can only ever be "nested" inside a *hole* of a bigger one.  Therefore:
          * the row loop uses ``itertuples(index=False)`` instead of ``iterrows()``;
          * ``np.any(occupied_canvas[sl])`` gates the overlap arithmetic, and an
            object whose bounding box holds only itself records its raw mask - no
            contour work at all (no ``cv2.findContours`` / ``cv2.drawContours``);
          * **phase 1**: a matryoshka parent must have a foreign label inside its
            bounding box, i.e. two bounding boxes must overlap.  A coarse
            difference-array sweep over the bbox rectangles proves the pass is a
            no-op when no two boxes are within ~6 px (the usual well dispersed
            Light Microscopy emulsion), and returns after that single sweep without
            ever allocating the canvas.  Small tables (< 200 objects) skip it.
          * ``scipy.ndimage.binary_fill_holes`` - C, bbox-sized - provides the hole
            fill that keeps the historical matryoshka detection intact.

    The bookkeeping (``find_objects`` slicing + one histogram per object) is the
    single most expensive Python-level loop in the analysis, so the whole pass is
    memoised on ``(df, mask, threshold)``: changing an opacity slider, a size range
    or a tab must never re-run it.

    Args:
        df_in: Metrics DataFrame with 'id' and 'area_um2'/'diameter_um'.
        mask_arr: Labeled mask aligned with ``df_in`` (0 = background).
        overlap_thresh: Rejection threshold on the object-area overlap fraction.

    Returns:
        Tuple[pd.DataFrame, np.ndarray]: cleaned DataFrame and cleaned mask (rejected
        labels zeroed out with an O(1) look-up table).
    """
    masks_int = (
        mask_arr
        if np.issubdtype(mask_arr.dtype, np.integer)
        else mask_arr.astype(np.int32)
    )
    max_auto_mask_id = int(masks_int.max()) if masks_int.size else 0
    auto_df = df_in[df_in["id"] <= max_auto_mask_id].sort_values(by="area_um2", ascending=False)
    valid_auto_ids = []
    label_slices = None
    try:
        label_slices = find_objects(masks_int)
    except Exception:
        label_slices = None

    # Phase 1 (v1.8.6): a nested detection can only sit inside a *hole* of a bigger
    # object, so the parent's bounding box must also hold a foreign label - i.e. two
    # objects must have overlapping bounding boxes.  A coarse difference-array sweep
    # over the bbox rectangles answers that without touching a single image pixel,
    # and when no two boxes are within ~4 px the pass is a proven no-op (the usual
    # situation for a well dispersed Light Microscopy emulsion).  It is skipped for
    # small tables, where the fixed grid cost would exceed the whole prune pass.
    nesting_possible = True
    present = None
    if label_slices is not None and len(auto_df) >= 200:
        cell = 4
        grid_h = (masks_int.shape[0] + cell - 1) // cell
        grid_w = (masks_int.shape[1] + cell - 1) // cell
        present = np.zeros(len(label_slices) + 1, dtype=bool)
        rows0, cols0, rows1, cols1 = [], [], [], []
        for idx, sl in enumerate(label_slices, start=1):
            if sl is None:
                continue
            present[idx] = True
            rows0.append(sl[0].start // cell)
            rows1.append(min(grid_h, (sl[0].stop + cell - 1) // cell))
            cols0.append(sl[1].start // cell)
            cols1.append(min(grid_w, (sl[1].stop + cell - 1) // cell))
        if len(rows0) < 2:
            nesting_possible = False
        else:
            rows0 = np.asarray(rows0, dtype=np.intp)
            rows1 = np.asarray(rows1, dtype=np.intp)
            cols0 = np.asarray(cols0, dtype=np.intp)
            cols1 = np.asarray(cols1, dtype=np.intp)
            stride = grid_w + 2
            flat = np.concatenate(
                [
                    rows0 * stride + cols0,
                    rows0 * stride + cols1,
                    rows1 * stride + cols0,
                    rows1 * stride + cols1,
                ]
            )
            signs = np.concatenate(
                [
                    np.ones(rows0.size),
                    -np.ones(rows0.size),
                    -np.ones(rows0.size),
                    np.ones(rows0.size),
                ]
            )
            coverage = np.bincount(
                flat, weights=signs, minlength=(grid_h + 2) * stride
            ).reshape(grid_h + 2, stride)
            coverage = coverage.cumsum(axis=0).cumsum(axis=1)[:grid_h, :grid_w]
            nesting_possible = bool(coverage.max(initial=0.0) > 1.5)

        if not nesting_possible:
            # An auto id with no pixels in the mask is dropped by the full loop, so
            # the no-op shortcut must not wave it through.
            auto_ids = np.asarray(auto_df["id"].to_numpy(), dtype=np.int64)
            in_range = (auto_ids > 0) & (auto_ids < present.size)
            if not bool(in_range.all()) or not bool(np.all(present[auto_ids[in_range]])):
                nesting_possible = True

    if not nesting_possible:
        valid_all_ids = {int(v) for v in df_in["id"].tolist()}
        df_out = df_in[df_in["id"].isin(valid_all_ids)].copy().reset_index(drop=True)
        return df_out, _lut_label_filter(mask_arr, valid_all_ids, keep=True)

    occupied_canvas = np.zeros(masks_int.shape[:2], dtype=bool)

    for row in auto_df.itertuples(index=False):
        obj_id = int(row.id)
        sl = None
        if label_slices is not None and 0 < obj_id <= len(label_slices):
            sl = label_slices[obj_id - 1]
        if sl is None:
            obj_mask_full = masks_int == obj_id
            if not np.any(obj_mask_full):
                continue
            ys, xs = np.nonzero(obj_mask_full)
            sl = (
                slice(int(ys.min()), int(ys.max()) + 1),
                slice(int(xs.min()), int(xs.max()) + 1),
            )
        obj_sub = masks_int[sl]
        # Fast path: two different labels can never share a pixel, so a droplet
        # whose box holds no accepted footprint is provably un-nested.  It used to
        # pay a cv2.findContours + cv2.drawContours round-trip anyway; it now skips
        # both calls entirely.
        occupied_sub = occupied_canvas[sl]
        obj_mask = obj_sub == obj_id
        obj_area = float(np.count_nonzero(obj_mask))
        if obj_area <= 0:
            continue
        if occupied_sub.any():
            overlap_area = float(np.count_nonzero(obj_mask & occupied_sub))
            # If the object lies more than 60% inside an already accepted bigger
            # object, it is a "matryoshka" detection artifact and is skipped.
            if overlap_area / obj_area >= float(overlap_thresh):
                continue
        valid_auto_ids.append(obj_id)
        # Record the footprint the *next* (smaller) candidates are tested against.
        # A hole can only ever be shared with another label, and the label mask is
        # already complete, so an object whose box contains nothing but itself is
        # recorded as-is; only genuine enclosures need the (bbox-sized, contour
        # free) hole fill that keeps the historical matryoshka detection intact.
        if int(np.count_nonzero(obj_sub)) != int(obj_area):
            occupied_sub |= binary_fill_holes(obj_mask)
        else:
            occupied_sub |= obj_mask

    # Keep valid auto objects and any appended manual objects (id > max_auto_mask_id)
    valid_all_ids = set(valid_auto_ids) | set(
        df_in[df_in["id"] > max_auto_mask_id]["id"].tolist()
    )
    if not valid_all_ids:
        return df_in, mask_arr

    df_out = df_in[df_in["id"].isin(valid_all_ids)].copy().reset_index(drop=True)
    # Clean the mask itself from rejected artifacts through a fast LUT gather
    mask_out = _lut_label_filter(mask_arr, valid_all_ids, keep=True)
    return df_out, mask_out


# ---------------- PIPELINE RUNTIME PROFILER (v1.7.8) ----------------
# Every analysis run is split into four wall-clock stages, each measured with
# ``time.perf_counter()`` around the real work. Because the sidebar is rendered
# *before* the pipeline executes, the badge is written into a placeholder created next
# to the hardware badge and filled once the numbers exist — the sidebar and the
# exported session manifest therefore always report the very same run.
PIPELINE_STAGE_LABELS = {
    "decode": "Decode & Crop",
    "ai": "AI Segmentation",
    "metrics": "Metrics & Classification",
    "overlay": "Overlay Render",
}


def pipeline_timing_template() -> dict:
    """Return a zeroed timing dict for the four core pipeline stages."""
    return {stage: 0.0 for stage in PIPELINE_STAGE_LABELS}


def pipeline_timing_total(timing: dict) -> float:
    """Total wall-clock seconds of the four measured stages."""
    return float(sum(float(timing.get(stage, 0.0)) for stage in PIPELINE_STAGE_LABELS))


def format_pipeline_runtime(timing: dict) -> str:
    """One-line badge: total plus the AI / metrics / render breakdown."""
    return (
        f"⚡ Total: {pipeline_timing_total(timing):.2f} s "
        f"(AI: {float(timing.get('ai', 0.0)):.2f} s · "
        f"Metrics: {float(timing.get('metrics', 0.0)):.2f} s · "
        f"Render: {float(timing.get('overlay', 0.0)):.2f} s)"
    )


def pipeline_timing_breakdown(timing: dict) -> dict:
    """Rounded per-stage seconds + total, ready for the session manifest / JSON."""
    breakdown = {
        PIPELINE_STAGE_LABELS[stage]: round(float(timing.get(stage, 0.0)), 3)
        for stage in PIPELINE_STAGE_LABELS
    }
    breakdown["Total"] = round(pipeline_timing_total(timing), 3)
    return breakdown


def render_pipeline_runtime(placeholder, timing: dict) -> None:
    """Fill the sidebar ⏱️ Pipeline Runtime block created above the pipeline."""
    if placeholder is None:
        return
    with placeholder.container():
        st.caption(format_pipeline_runtime(timing))
        with st.expander("⏱️ Pipeline Runtime", expanded=False):
            rows = "\n".join(
                f"| {PIPELINE_STAGE_LABELS[stage]} | {float(timing.get(stage, 0.0)):.3f} |"
                for stage in PIPELINE_STAGE_LABELS
            )
            st.markdown(
                f"| Stage | Time (s) |\n|---|---:|\n{rows}\n"
                f"| **Total** | **{pipeline_timing_total(timing):.3f}** |"
            )
            st.caption(
                "Wall-clock time of the last analysis run (`time.perf_counter()`). "
                "The first pass of an image also warms the Cellpose / metrics caches, "
                "so repeated slider or tab changes are usually much faster."
            )


# ---------------- SIDEBAR CONFIGURATION ----------------
with st.sidebar:
    # ── Pre-widget session-state synchronisation ─────────────────────────────
    # The AI Parameter Advisor "Apply" action and the preset loader stage their
    # widget values here; writing them BEFORE any widget is instantiated avoids
    # StreamlitAPIException ("cannot be modified after widget is instantiated").
    _pending_parameter_updates = st.session_state.pop("_pending_parameter_updates", None)
    if _pending_parameter_updates:
        for _param_key, _param_value in _pending_parameter_updates.items():
            st.session_state[_param_key] = _param_value
        # Drop sticky particle-editor table state so the new recipe reclassifies
        # immediately on this very run.
        for _stale_editor_key in [
            k for k in list(st.session_state.keys())
            if str(k).startswith("particle_data_editor")
        ]:
            del st.session_state[_stale_editor_key]
        st.session_state["manual_phase_overrides"] = {}
        st.session_state["force_class_refresh"] = True
        # Keep the profile tracker aligned with the applied profile so the
        # profile-driven defaults below cannot overwrite the applied recipe.
        if "light_emulsion_profile_radio" in _pending_parameter_updates:
            st.session_state["light_profile_tracker"] = _pending_parameter_updates[
                "light_emulsion_profile_radio"
            ]
            st.session_state["_persisted_light_emulsion_profile"] = (
                _pending_parameter_updates["light_emulsion_profile_radio"]
            )

    _preset_saved_flash = st.session_state.pop("_preset_saved_flash", None)
    if _preset_saved_flash:
        st.toast(f"💾 Saved preset: {_preset_saved_flash}", icon="💾")
    _preset_loaded_flash = st.session_state.pop("_preset_loaded_flash", None)
    if _preset_loaded_flash:
        st.toast(f"📂 Loaded preset: {_preset_loaded_flash}", icon="📂")
    _preset_deleted_flash = st.session_state.pop("_preset_deleted_flash", None)
    if _preset_deleted_flash:
        st.toast(f"🗑️ Deleted preset: {_preset_deleted_flash}", icon="🗑️")
    _preset_restored_flash = st.session_state.pop("_preset_restored_flash", None)
    if _preset_restored_flash:
        st.toast(f"🔄 Restored built-in presets: {_preset_restored_flash}", icon="🔄")

    st.title("🔬 PhasePix Controls")
    st.markdown(
        "Quantitative SEM · Light Microscopy · Confocal Fluorescence Colloid Analyzer."
    )
    st.caption(
        f"📦 **Build: {PHASEPIX_BUILD_DATE} ({PHASEPIX_BUILD_VERSION} - {PHASEPIX_BUILD_TITLE})**"
    )

    # Hardware Acceleration Status — the fastest backend is picked automatically at
    # startup by get_device(): NVIDIA CUDA -> Apple Metal (MPS) -> CPU.
    device, is_gpu, accelerator_name = detect_hardware()
    if device.type == "cuda":
        st.success(f"🚀 Hardware Acceleration: CUDA ({accelerator_name})")
    elif device.type == "mps":
        st.success("🚀 Hardware Acceleration: Apple Metal (MPS)")
    else:
        st.info("🖥️ Hardware Backend: CPU Mode")
        with st.expander("ℹ️ GPU Acceleration Guide", expanded=False):
            st.markdown(
                "**PhasePix is currently running in CPU mode.**\n\n"
                "Hardware acceleration is detected and enabled **automatically** at startup:\n"
                "* **NVIDIA GPU (Windows/Linux):** Automatically activates CUDA acceleration "
                "if a compatible NVIDIA GPU and up-to-date NVIDIA Driver (531+) are installed "
                "on this PC.\n"
                "* **Apple Silicon (macOS):** Automatically activates Apple Metal (MPS) "
                "acceleration.\n"
                "* **Standard PC (Intel / AMD Graphics):** Runs safely in CPU mode. All features "
                "work identically, though neural network segmentation takes slightly longer per "
                "image.\n"
            )

    # ⏱️ Pipeline Runtime (v1.7.8) — the placeholder sits directly under the hardware
    # badge and is filled at the END of this run, once the four stages (decode → AI →
    # metrics → render) have actually executed. Streamlit keeps placeholders at their
    # original position, so the numbers appear in the sidebar above the settings even
    # though they are produced much later in the script.
    pipeline_runtime_placeholder = st.empty()

    st.divider()

    st.subheader("0. Imaging Modality")
    imaging_mode = st.radio(
        "Microscopy Mode",
        options=[
            "🔬 SEM Micrograph",
            "💡 Light Microscopy",
            "🔦 Confocal Fluorescence",
        ],
        index=0,
        horizontal=True,
        key="imaging_modality_radio",
        help=(
            "**SEM Micrograph** — electron micrographs with an embedded databar / scale bar.  \n"
            "**Light Microscopy** — transmitted-light images (e.g. emulsion fat droplets) "
            "calibrated from a stored objective preset instead of the SEM scale bar.  \n"
            "**Confocal Fluorescence** — multi-channel CLSM stacks; colour channels are "
            "preserved for rendering and calibrated from a CLSM objective preset."
        ),
    )
    is_light_mode = (imaging_mode == "💡 Light Microscopy")
    is_clsm_mode = (imaging_mode == "🔦 Confocal Fluorescence")

    # Shared preprocessing toggles keep different physical defaults per modality
    # (CLAHE helps recover shadowed SEM craters but amplifies brightfield halos).
    # Reset them only when the modality actually changes and no pending recipe
    # from the advisor / preset loader explicitly supplied a value.
    if st.session_state.get("_last_imaging_modality") != imaging_mode:
        st.session_state["_last_imaging_modality"] = imaging_mode
        # A snapshot from the other modality cannot be applied here.
        st.session_state.pop("_previous_parameter_snapshot", None)
        if not (
            _pending_parameter_updates
            and "shared_clahe_checkbox" in _pending_parameter_updates
        ):
            st.session_state["shared_clahe_checkbox"] = not is_light_mode

    st.divider()

    st.subheader("1. Image Input")
    available_images, images_primary_dir, images_used_fallback = get_modality_images(
        is_light_mode, is_clsm_mode
    )
    if is_clsm_mode:
        _folder_hint = "CLSM confocal micrographs"
    elif is_light_mode:
        _folder_hint = "light micrographs"
    else:
        _folder_hint = "SEM micrographs"
    st.caption(f"📁 Folder: {images_primary_dir}/ (drop {_folder_hint} here)")
    if images_used_fallback and available_images:
        st.caption(
            f"↳ `{images_primary_dir}/` is empty — listing images from `images/` (legacy folder)."
        )

    input_source = st.radio(
        "Source Method",
        ["From 'images/' folder", "Upload via Browser"],
        horizontal=True,
    )

    image_bytes: Optional[bytes] = None
    image_name = "SEM Micrograph"

    if input_source == "From 'images/' folder":
        if available_images:
            _img_select_key = f"image_file_selectbox_{images_primary_dir}"
            _pending_img = st.session_state.pop("_pending_switch_image_path", None)
            if _pending_img is not None and _pending_img in available_images:
                st.session_state[_img_select_key] = _pending_img
            selected_path = st.selectbox(
                f"Choose File ({len(available_images)} found)",
                options=available_images,
                format_func=lambda p: p.name,
                key=_img_select_key,
                help=f"Automatically lists all micrographs located in the '{images_primary_dir}/' directory.",
            )
            if selected_path:
                image_bytes = selected_path.read_bytes()
                image_name = selected_path.name
        else:
            st.warning(
                f"No images found in `{images_primary_dir}/` or `images/`. "
                "Drop your micrographs there to begin."
            )
            if st.button(f"Generate Demo Sample in '{images_primary_dir}/'", use_container_width=True):
                demo_bytes = create_sample_sem_image()
                Path(images_primary_dir).mkdir(parents=True, exist_ok=True)
                (Path(images_primary_dir) / "demo_sem_sample.png").write_bytes(demo_bytes)
                st.rerun()
    else:
        uploaded_file = st.file_uploader(
            "Upload SEM Image",
            type=["jpg", "jpeg", "png", "tif", "tiff"],
            help="Select a SEM micrograph in JPG, PNG, or TIFF format.",
        )
        if uploaded_file is not None:
            image_bytes = uploaded_file.getvalue()
            image_name = uploaded_file.name
        elif st.button("Load Demo SEM Image", use_container_width=True):
            image_bytes = create_sample_sem_image()
            image_name = "Synthetic_SEM_Micrograph.png"

    # ── 🔒 Parameter isolation between micrographs ────────────────────────────
    # Section 4 & 5 controls are keyed in st.session_state, so a recipe tuned for
    # Image #1 would otherwise leak into Image #2. That leak is not cosmetic: in
    # SEM Air-Bubble / Two-Pass mode min_air_size & max_air_size drive both the
    # Cellpose target diameter (sqrt(min * max)) and the geometric fallback gates
    # (0.85 * min .. 1.15 * max) inside cached_segment_air_bubbles_auto, so a stale
    # range silently biases the very first segmentation of the newly loaded image.
    keep_params_on_switch = st.checkbox(
        "🔒 Keep current parameters when switching images",
        value=False,
        key="keep_params_on_image_switch",
        help=(
            "When unchecked (default), loading a new micrograph automatically "
            "resets Section 4 & 5 segmentation parameters to clean defaults so "
            "previous image adjustments never bias the new image. Check this box "
            "only when batch-analyzing a uniform series with identical settings."
        ),
    )

    _previous_image_for_params = st.session_state.get("_last_loaded_image_for_params")
    if _previous_image_for_params != image_name:
        st.session_state["_last_loaded_image_for_params"] = image_name
        if _previous_image_for_params is not None:
            # Per-image analysis artefacts must never survive an image switch:
            # a proposal / undo snapshot / manual correction measured on Image #1
            # is meaningless for Image #2 and would be silently applied to it.
            st.session_state.pop("autotune_proposal", None)
            st.session_state.pop("_previous_parameter_snapshot", None)
            st.session_state["manual_phase_overrides"] = {}
            st.session_state["interactive_excluded_ids"] = set()
            for _stale_editor_key in [
                _k
                for _k in list(st.session_state.keys())
                if str(_k).startswith("particle_data_editor")
            ]:
                del st.session_state[_stale_editor_key]

            if not keep_params_on_switch:
                # Written BEFORE any Section 4 / 5 widget is instantiated in this
                # run, so the controls below render with the clean defaults on this
                # very run - an image switch therefore behaves exactly like opening
                # that micrograph as the first image of a fresh session.
                _active_light_profile = st.session_state.get(
                    "light_emulsion_profile_radio"
                ) or st.session_state.get("_persisted_light_emulsion_profile")
                for _default_key, _default_value in build_default_parameter_state(
                    is_light_mode, _active_light_profile, is_clsm_mode
                ).items():
                    st.session_state[_default_key] = _default_value
                if is_light_mode:
                    # Keep the profile tracker aligned with the freshly rendered
                    # profile radio so the polarity default is not re-applied twice.
                    _reset_prof = st.session_state.get(
                        "light_emulsion_profile_radio", LIGHT_PROFILE_CRYSTALLIZED
                    )
                    st.session_state["light_profile_tracker"] = _reset_prof
                    st.session_state["_persisted_light_emulsion_profile"] = _reset_prof
                st.session_state["force_class_refresh"] = True
                st.toast(
                    "♻️ New micrograph loaded — parameters reset to clean defaults.",
                    icon="♻️",
                )

    st.divider()

    st.subheader("2. Footer Panel Exclusion")
    if is_light_mode or is_clsm_mode:
        # Light / confocal micrographs have no SEM databar — keep the panel
        # collapsed and default the crop to 0 px so the full frame is analysed.
        _banner_mode_label = "Light" if is_light_mode else "CLSM"
        with st.expander(
            f"Optional Banner Crop ({_banner_mode_label} Mode)", expanded=False
        ):
            footer_height = int(
                st.number_input(
                    "Footer Height (pixels)",
                    min_value=0,
                    value=0,
                    step=5,
                    help=(
                        f"Optional: crop a bottom banner from the "
                        f"{'light micrograph' if is_light_mode else 'CLSM frame'}. "
                        "Leave at 0 for standard microscope camera images."
                    ),
                    key=(
                        "light_footer_height_input"
                        if is_light_mode
                        else "clsm_footer_height_input"
                    ),
                )
            )
    else:
        footer_height = int(
            st.number_input(
                "Footer Height (pixels)",
                min_value=0,
                value=70,
                step=5,
                help=(
                    "Height in pixels of the bottom SEM information panel. "
                    "Also used to locate the scale bar in the upper half of the banner."
                ),
                key="footer_height_input",
            )
        )

    st.divider()

    st.subheader("3. Spatial Calibration")

    # Objective preset chosen in Light / CLSM mode (None while in SEM mode)
    selected_objective: Optional[str] = None

    if is_light_mode:
        # ── Light Microscopy: objective-preset calibration ───────────────────
        # Light micrographs carry no SEM databar/scale-bar line, therefore
        # detect_scale_bar() is never invoked in this mode.
        detected_bar_pixels = 0
        scale_preview = None
        use_auto_scale = False

        light_presets = load_light_presets()
        preset_names = list(light_presets.keys())
        _default_objective = "40x Objective"
        _default_objective_idx = (
            preset_names.index(_default_objective) if _default_objective in preset_names else 0
        )

        selected_objective = st.selectbox(
            "Microscope Objective Preset",
            options=preset_names,
            index=_default_objective_idx,
            key="light_objective_preset",
            help=(
                "Laboratory-validated objective calibration (µm per pixel). "
                "Pick 'Custom Calibration' for an arbitrary coefficient."
            ),
        )

        _active_preset = light_presets.get(
            selected_objective, DEFAULT_LIGHT_OBJECTIVES["Custom Calibration"]
        )
        _preset_um_per_px = float(_active_preset.get("um_per_px", 0.2))
        _preset_bar_um = float(_active_preset.get("scale_bar_um", 10.0))
        _preset_bar_px = float(_active_preset.get("scale_bar_px", 50.0))

        # Widget state for keys that disappear from the layout (e.g. after
        # switching to SEM mode and back) is discarded by Streamlit, therefore
        # both the objective change AND missing keys are handled here.
        calib_input_style = st.radio(
            "Calibration Input Method",
            ["Direct Ratio (µm/px)", "Known Scale (µm / pixels)"],
            horizontal=True,
            key="light_calib_input_style",
        )

        _objective_changed = st.session_state.get("light_preset_tracker") != selected_objective
        if _objective_changed:
            st.session_state["light_preset_tracker"] = selected_objective
            st.session_state["light_um_per_px_input"] = _preset_um_per_px
            st.session_state["light_scale_bar_um_input"] = _preset_bar_um
            st.session_state["light_scale_bar_px_input"] = _preset_bar_px

        if calib_input_style == "Direct Ratio (µm/px)":
            if "light_um_per_px_input" not in st.session_state:
                st.session_state["light_um_per_px_input"] = _preset_um_per_px
            pixel_to_um_ratio = float(
                st.number_input(
                    "Calibration Factor (µm / pixel)",
                    min_value=0.001,
                    max_value=100.0,
                    step=0.001,
                    format="%.5f",
                    help="Physical size represented by a single pixel at the selected objective.",
                    key="light_um_per_px_input",
                )
            )
            pixels_per_um = 1.0 / pixel_to_um_ratio if pixel_to_um_ratio > 0 else 5.0
            # Manifest compatibility: emulate a nominal 10 µm reference scale bar
            scale_bar_um = 10.0
            scale_bar_length_px = (
                scale_bar_um / pixel_to_um_ratio if pixel_to_um_ratio > 0 else 50.0
            )
        else:
            if "light_scale_bar_um_input" not in st.session_state:
                st.session_state["light_scale_bar_um_input"] = _preset_bar_um
            if "light_scale_bar_px_input" not in st.session_state:
                st.session_state["light_scale_bar_px_input"] = _preset_bar_px
            scale_bar_um = float(
                st.number_input(
                    "Real Stage Micrometer / Scale Size (µm)",
                    min_value=0.1,
                    max_value=5000.0,
                    step=0.5,
                    help="Known physical length of the stage micrometer division or embedded scale bar.",
                    key="light_scale_bar_um_input",
                )
            )
            scale_bar_length_px = float(
                st.number_input(
                    "Measured Length (pixels)",
                    min_value=1.0,
                    max_value=20000.0,
                    step=1.0,
                    help="Length of that same reference distance measured in pixels.",
                    key="light_scale_bar_px_input",
                )
            )
            if scale_bar_length_px > 0 and scale_bar_um > 0:
                pixel_to_um_ratio = float(scale_bar_um) / float(scale_bar_length_px)
                pixels_per_um = float(scale_bar_length_px) / float(scale_bar_um)
            else:
                pixel_to_um_ratio = 1.0 / 5.0
                pixels_per_um = 5.0
                st.warning("Enter valid reference size (µm) and measured length (pixels).")

        st.info(
            f"Active Scale: **{pixels_per_um:.3f} px/µm** ({pixel_to_um_ratio:.4f} µm/px)"
        )

        if st.button(
            "💾 Save Current Value to Objective Preset",
            use_container_width=True,
            key="light_save_preset_btn",
        ):
            light_presets[selected_objective] = {
                "um_per_px": float(pixel_to_um_ratio),
                "scale_bar_um": float(scale_bar_um),
                "scale_bar_px": float(scale_bar_length_px),
            }
            try:
                save_light_presets(light_presets)
                st.success(
                    f"Saved **{selected_objective}** → "
                    f"{float(pixel_to_um_ratio):.5f} µm/px "
                    f"({pixels_per_um:.3f} px/µm → `{LIGHT_PRESETS_FILE}`)",
                    icon="💾",
                )
                st.toast(f"Preset saved: {selected_objective}", icon="💾")
            except OSError as exc:
                st.error(f"Could not write `{LIGHT_PRESETS_FILE}`: {exc}")

    elif is_clsm_mode:
        # ── Confocal Fluorescence (CLSM): objective-preset calibration ───────
        # CLSM acquisitions carry no SEM databar/scale-bar line, therefore
        # detect_scale_bar() is never invoked in this mode either; the physical
        # scale comes from the laboratory-calibrated objective preset.
        detected_bar_pixels = 0
        scale_preview = None
        use_auto_scale = False

        clsm_presets = load_clsm_presets()
        clsm_preset_names = list(clsm_presets.keys())

        # Auto-select the lab-validated objective from the frame geometry: the
        # 20x CLSM acquisition is saved as 400x400 px, the 63x one as
        # 1024x1024 px. Other frame sizes keep the default / previous choice.
        _clsm_size_target: Optional[str] = None
        if image_bytes is not None:
            try:
                _clsm_probe_shape = decode_image_rgb_bytes(image_bytes).shape
                _clsm_probe_wh = (int(_clsm_probe_shape[1]), int(_clsm_probe_shape[0]))
                if _clsm_probe_wh == (400, 400):
                    _clsm_size_target = "20x CLSM Objective (400×400)"
                elif _clsm_probe_wh == (1024, 1024):
                    _clsm_size_target = "63x CLSM Objective (1024×1024)"
            except Exception:
                _clsm_size_target = None

        # Apply the geometry default only once per newly loaded frame, so a
        # manual objective choice for the current image is never overridden.
        if (
            _clsm_size_target
            and st.session_state.get("clsm_autoselect_image") != image_name
        ):
            st.session_state["clsm_autoselect_image"] = image_name
            st.session_state["clsm_objective_preset"] = _clsm_size_target

        _default_clsm_objective = _clsm_size_target or "20x CLSM Objective (400×400)"
        _default_clsm_idx = (
            clsm_preset_names.index(_default_clsm_objective)
            if _default_clsm_objective in clsm_preset_names
            else 0
        )

        selected_objective = st.selectbox(
            "CLSM Objective Preset",
            options=clsm_preset_names,
            index=_default_clsm_idx,
            key="clsm_objective_preset",
            help=(
                "Laboratory-validated confocal objective calibration (µm per pixel). "
                "Pick 'Custom CLSM Calibration' for an arbitrary coefficient."
            ),
        )

        _active_clsm_preset = clsm_presets.get(
            selected_objective, DEFAULT_CLSM_OBJECTIVES["Custom CLSM Calibration"]
        )
        _clsm_um_per_px = float(_active_clsm_preset.get("um_per_px", 0.799))
        _clsm_bar_um = float(_active_clsm_preset.get("scale_bar_um", 50.0))
        _clsm_bar_px = float(_active_clsm_preset.get("scale_bar_px", 62.58))

        # Widget state for keys that disappear from the layout (e.g. after
        # switching to SEM mode and back) is discarded by Streamlit, therefore
        # both the objective change AND missing keys are handled here.
        clsm_calib_input_style = st.radio(
            "Calibration Input Method",
            ["Direct Ratio (µm/px)", "Known Scale (µm / pixels)"],
            horizontal=True,
            key="clsm_calib_input_style",
        )

        _clsm_objective_changed = (
            st.session_state.get("clsm_preset_tracker") != selected_objective
        )
        if _clsm_objective_changed:
            st.session_state["clsm_preset_tracker"] = selected_objective
            st.session_state["clsm_um_per_px_input"] = _clsm_um_per_px
            st.session_state["clsm_scale_bar_um_input"] = _clsm_bar_um
            st.session_state["clsm_scale_bar_px_input"] = _clsm_bar_px

        if clsm_calib_input_style == "Direct Ratio (µm/px)":
            if "clsm_um_per_px_input" not in st.session_state:
                st.session_state["clsm_um_per_px_input"] = _clsm_um_per_px
            pixel_to_um_ratio = float(
                st.number_input(
                    "Calibration Factor (µm/px)",
                    min_value=0.0001,
                    max_value=100.0,
                    value=float(_clsm_um_per_px),
                    step=0.001,
                    format="%.5f",
                    help=(
                        "Physical size represented by a single pixel at the "
                        "selected CLSM objective."
                    ),
                    key="clsm_um_per_px_input",
                )
            )
            pixels_per_um = 1.0 / pixel_to_um_ratio if pixel_to_um_ratio > 0 else 5.0
            # Manifest compatibility: emulate a nominal 10 µm reference scale bar
            scale_bar_um = 10.0
            scale_bar_length_px = (
                scale_bar_um / pixel_to_um_ratio if pixel_to_um_ratio > 0 else 50.0
            )
        else:
            if "clsm_scale_bar_um_input" not in st.session_state:
                st.session_state["clsm_scale_bar_um_input"] = _clsm_bar_um
            if "clsm_scale_bar_px_input" not in st.session_state:
                st.session_state["clsm_scale_bar_px_input"] = _clsm_bar_px
            scale_bar_um = float(
                st.number_input(
                    "Real Stage Micrometer / Scale Size (µm)",
                    min_value=0.1,
                    max_value=5000.0,
                    step=0.5,
                    help=(
                        "Known physical length of the stage micrometer division "
                        "or embedded scale bar."
                    ),
                    key="clsm_scale_bar_um_input",
                )
            )
            scale_bar_length_px = float(
                st.number_input(
                    "Measured Length (pixels)",
                    min_value=1.0,
                    max_value=20000.0,
                    step=1.0,
                    help="Length of that same reference distance measured in pixels.",
                    key="clsm_scale_bar_px_input",
                )
            )
            if scale_bar_length_px > 0 and scale_bar_um > 0:
                pixel_to_um_ratio = float(scale_bar_um) / float(scale_bar_length_px)
                pixels_per_um = float(scale_bar_length_px) / float(scale_bar_um)
            else:
                pixel_to_um_ratio = 1.0 / 5.0
                pixels_per_um = 5.0
                st.warning("Enter valid reference size (µm) and measured length (pixels).")

        st.info(
            f"Active Scale: **{pixels_per_um:.3f} px/µm** ({pixel_to_um_ratio:.4f} µm/px)"
        )

        if st.button(
            "💾 Save Current Value to CLSM Preset",
            use_container_width=True,
            key="clsm_save_preset_btn",
        ):
            clsm_presets[selected_objective] = {
                "um_per_px": float(pixel_to_um_ratio),
                "scale_bar_um": float(scale_bar_um),
                "scale_bar_px": float(scale_bar_length_px),
            }
            try:
                save_clsm_presets(clsm_presets)
                st.success(
                    f"Saved **{selected_objective}** → "
                    f"{float(pixel_to_um_ratio):.5f} µm/px "
                    f"({pixels_per_um:.3f} px/µm → `{CLSM_PRESETS_FILE}`)",
                    icon="💾",
                )
                st.toast(f"Preset saved: {selected_objective}", icon="💾")
            except OSError as exc:
                st.error(f"Could not write `{CLSM_PRESETS_FILE}`: {exc}")

    else:
        # ── SEM Mode: unchanged automatic scale-bar detection ────────────────
        # Detect scale bar in UPPER-RIGHT banner only (avoids table separator line)
        detected_bar_pixels = 0
        scale_preview = None
        if image_bytes is not None:
            try:
                # Cached decode + morphological probe: the sidebar reruns on every
                # widget interaction but the scale bar never changes.
                detected_bar_pixels, scale_preview, _ = cached_detect_scale_bar(
                    image_bytes, max(10, int(footer_height) or 70)
                )
            except Exception:
                detected_bar_pixels = 0
                scale_preview = None

        # Auto-fill Real Scale Bar Size (µm) from filename patterns like _5um_ / _200um_
        filename_scale_um = extract_scale_um_from_filename(image_name)
        default_scale_um = float(filename_scale_um) if filename_scale_um > 0 else 200.0

        # Reset widget defaults when the active image changes
        if st.session_state.get("calib_image_name") != image_name:
            st.session_state["calib_image_name"] = image_name
            st.session_state["scale_bar_um_input"] = default_scale_um
            st.session_state["scale_bar_length_px_input"] = (
                float(detected_bar_pixels) if detected_bar_pixels > 0 else 200.0
            )

        if "scale_bar_um_input" not in st.session_state:
            st.session_state["scale_bar_um_input"] = default_scale_um
        if "scale_bar_length_px_input" not in st.session_state:
            st.session_state["scale_bar_length_px_input"] = (
                float(detected_bar_pixels) if detected_bar_pixels > 0 else 200.0
            )

        if detected_bar_pixels > 0:
            st.success(f"Detected scale bar: **{detected_bar_pixels} pixels**", icon="📏")
        elif image_bytes is not None:
            st.caption("No prominent scale bar line detected in bottom-right region.")

        if filename_scale_um > 0:
            st.caption(f"Filename scale hint: **{filename_scale_um:g} µm** parsed from `{image_name}`")

        if scale_preview is not None and detected_bar_pixels > 0:
            st.image(
                scale_preview,
                caption=f"Detected scale-bar line preview ({detected_bar_pixels} px)",
                **_FULL_WIDTH_IMAGE_KWARGS,
            )

        scale_bar_um = st.number_input(
            "Real Scale Bar Size (µm)",
            min_value=0.1,
            max_value=5000.0,
            step=0.5,
            help="Physical length corresponding to the scale bar marked on the SEM micrograph. Auto-filled from filename when possible (e.g. _5um_).",
            key="scale_bar_um_input",
        )

        scale_bar_length_px = st.number_input(
            "Scale Bar Length (pixels)",
            min_value=1.0,
            max_value=20000.0,
            step=1.0,
            help="Detected (or manually corrected) length of the scale bar line in pixels.",
            key="scale_bar_length_px_input",
        )

        # Calibration: pixel_to_um_ratio = scale_bar_um / scale_bar_length_px
        if float(scale_bar_length_px) > 0 and float(scale_bar_um) > 0:
            pixel_to_um_ratio = float(scale_bar_um) / float(scale_bar_length_px)
            pixels_per_um = float(scale_bar_length_px) / float(scale_bar_um)
            use_auto_scale = detected_bar_pixels > 0 and abs(
                float(scale_bar_length_px) - float(detected_bar_pixels)
            ) < 0.5
            st.info(
                f"Active Scale: **{pixels_per_um:.3f} px/µm** ({pixel_to_um_ratio:.4f} µm/px)  \n"
                f"`pixel_to_um_ratio = {float(scale_bar_um):g} / {float(scale_bar_length_px):g}`"
            )
        else:
            use_auto_scale = False
            pixels_per_um = 5.0
            pixel_to_um_ratio = 1.0 / pixels_per_um
            st.warning("Enter valid Real Scale Bar Size (µm) and Scale Bar Length (pixels).")

    st.divider()

    st.subheader("4. Phase Classification")

    if is_light_mode or is_clsm_mode:
        # Single dispersed phase in Light / CLSM modes: the SEM sample-type radio
        # is irrelevant (CLSM always analyses colloidal silica microspheres).
        sample_type = "Emulsion"
    else:
        sample_type = st.radio(
            "Sample Type",
            options=["Emulsion", "Whipped Emulsion", "Foam"],
            index=1,
            help="Select 'Emulsion' for single-phase fat droplets, 'Whipped Emulsion' for multi-phase air and fat sorting, or 'Foam' for single-phase air bubbles.",
            key="sem_sample_type_radio",
        )

    def _apply_morphological_floor(floor_um: float) -> None:
        """Update Self-Shaping min particle size before the next run without mid-sidebar st.rerun()."""
        st.session_state["light_min_fat_size_input"] = round(float(floor_um), 2)

    _sec4_is_self_shaping = False
    _ss_min_size_diag_slot = None
    if is_light_mode:
        _pending_ss_sync = st.session_state.pop("_pending_self_shaping_size_sync", None)
        if _pending_ss_sync == "to_ss":
            st.session_state["light_min_fat_size_input"] = 0.50
            if float(st.session_state.get("light_max_fat_size_input", 50.0)) <= 60.0:
                st.session_state["light_max_fat_size_input"] = 150.0
            st.session_state["shared_clahe_checkbox"] = False
            st.session_state["show_particle_labels_toggle"] = False
        elif _pending_ss_sync == "from_ss":
            if float(st.session_state.get("light_max_fat_size_input", 150.0)) == 150.0:
                st.session_state["light_max_fat_size_input"] = 50.0

        _persisted_prof = str(
            st.session_state.get(
                "_persisted_light_emulsion_profile", LIGHT_PROFILE_CRYSTALLIZED
            )
        )
        if "light_emulsion_profile_radio" not in st.session_state:
            st.session_state["light_emulsion_profile_radio"] = _persisted_prof
        _active_light_prof_sec4 = str(
            st.session_state.get("light_emulsion_profile_radio", _persisted_prof)
        )
        _sec4_is_self_shaping = _active_light_prof_sec4.startswith("🔷")

        # ── Light Microscopy: phase locked to single-phase Emulsion ──────────
        detection_focus = None
        if _sec4_is_self_shaping:
            st.info(
                "🔷 **Self-Shaping Emulsion: Active Size & Debris Filter** — "
                "objects outside `[Min, Max]` µm are excluded as debris "
                "(omitted from `Unclassified`, counts, tables, and overlays).",
                icon="🔷",
            )
            st.markdown("**Particle Size Range (µm):**")
            col_fat1, col_fat2 = st.columns(2)
            with col_fat1:
                min_fat_size = float(st.number_input(
                    "Min Particle Size (µm)",
                    min_value=0.0,
                    max_value=5000.0,
                    value=0.50,
                    step=0.05,
                    help="Minimum equivalent diameter in micrometers for geometric droplets.",
                    key="light_min_fat_size_input",
                ))
            with col_fat2:
                max_fat_size = float(st.number_input(
                    "Max Particle Size (µm)",
                    min_value=0.0,
                    max_value=5000.0,
                    value=150.0,
                    step=1.0,
                    help="Maximum equivalent diameter in micrometers for geometric droplets.",
                    key="light_max_fat_size_input",
                ))
            _floor_8px_um = round(8.0 * float(pixel_to_um_ratio), 2)
            _floor_5px_um = round(5.0 * float(pixel_to_um_ratio), 2)
            with st.container(border=True):
                st.caption(
                    f"💡 **Min Size Advisor** · Morphological floor: **8 px = {_floor_8px_um:.2f} µm** "
                    f"· Diffraction/sizing floor: **5 px = {_floor_5px_um:.2f} µm**"
                )
                _ss_min_size_diag_slot = st.empty()
                st.button(
                    f"🎯 Apply 8-px Morphological Floor ({_floor_8px_um:.2f} µm)",
                    use_container_width=True,
                    key="ss_apply_8px_floor_btn",
                    on_click=_apply_morphological_floor,
                    args=(float(_floor_8px_um),),
                    help=(
                        "Sets Min Particle Size (µm) to 8 px for the active objective calibration "
                        "so sub-resolution pixel slivers are excluded as debris. Lock one consistent "
                        "minimum cutoff across an entire experimental series for fair comparisons."
                    ),
                )
        else:
            st.info(
                "🟠 **Light Microscopy Mode: Emulsion (Fat Droplets Analysis)** — "
                "phase classification is locked to fat droplet sizing.",
                icon="🔒",
            )
            st.markdown("**Fat Particle Size Range (µm):**")
            col_fat1, col_fat2 = st.columns(2)
            with col_fat1:
                min_fat_size = float(st.number_input(
                    "Min Fat Particle Size (µm)",
                    min_value=0.0,
                    max_value=5000.0,
                    value=0.50,
                    step=0.05,
                    help="Minimum equivalent diameter in micrometers for fat droplets.",
                    key="light_min_fat_size_input",
                ))
            with col_fat2:
                max_fat_size = float(st.number_input(
                    "Max Fat Particle Size (µm)",
                    min_value=0.0,
                    max_value=5000.0,
                    value=50.0,
                    step=0.5,
                    help="Maximum equivalent diameter in micrometers for fat droplets.",
                    key="light_max_fat_size_input",
                ))
        # Internal defaults for hidden air bubble settings
        min_air_size = 10.0
        max_air_size = 100.0
        overlap_priority = "Air Bubbles"
        out_of_range_handling = "Unclassified"
        if _sec4_is_self_shaping:
            st.caption(f"🔷 Active Size Window: [{min_fat_size:.2f}, {max_fat_size:.2f}] µm (applies live)")
            _debris_n_sec4 = int(st.session_state.get("_ss_debris_excluded_count", 0))
            if _debris_n_sec4 > 0:
                st.caption(
                    f"🧹 Excluded by size range (< {min_fat_size:.2f} or > {max_fat_size:.2f} µm): "
                    f"{_debris_n_sec4:,} debris objects"
                )
        else:
            st.caption(f"🟧 Fat: [{min_fat_size:.2f}, {max_fat_size:.2f}] µm")

    elif is_clsm_mode:
        # ── Confocal Fluorescence: colloidal silica microspheres ─────────────
        detection_focus = None  # Single dispersed phase - no SEM air/fat split
        st.info(
            "🟣 **Confocal Fluorescence Mode: Colloidal Microspheres** — every "
            "segmented object inside the size range is counted as one microsphere; "
            "air-bubble and adsorbed-fat phases do not exist in this analysis.",
            icon="🔒",
        )
        clsm_dispersed_system = st.radio(
            "Dispersed System Type",
            options=[CLSM_DISPERSED_SYSTEM],
            index=0,
            key="clsm_dispersed_system_radio",
            help=(
                "Dispersed phase analysed in CLSM mode. **Colloidal Microspheres & "
                "Aggregates (Silica)** segments compact silica spheres and their "
                "aggregates (composite RGB, c1 negative contrast and c0 "
                "fluorescent-shell channels alike)."
            ),
        )
        st.markdown("**Microsphere Size Range (µm):**")
        col_ms1, col_ms2 = st.columns(2)
        with col_ms1:
            min_fat_size = float(st.number_input(
                "Min Particle Size (µm)",
                min_value=0.0,
                max_value=5000.0,
                value=0.50,
                step=0.1,
                help="Minimum equivalent diameter in micrometers for silica microspheres.",
                key="clsm_min_particle_size_input",
            ))
        with col_ms2:
            max_fat_size = float(st.number_input(
                "Max Particle Size (µm)",
                min_value=0.0,
                max_value=5000.0,
                value=80.0,
                step=1.0,
                help="Maximum equivalent diameter in micrometers for silica microspheres.",
                key="clsm_max_particle_size_input",
            ))
        # Internal defaults for the phases that do not exist in a dispersed
        # colloidal system (keeps the shared classification maths untouched).
        min_air_size = 10.0
        max_air_size = 100.0
        overlap_priority = "Air Bubbles"
        out_of_range_handling = "Unclassified"
        st.caption(f"🟣 Microspheres: [{min_fat_size:.2f}, {max_fat_size:.2f}] µm")

    elif sample_type == "Emulsion":
        detection_focus = None  # Not applicable for single-phase Emulsion
        st.info(
            "🟠 **Sample Type: Emulsion** — Objects within Min/Max Fat size become Fat Particles; "
            "out-of-range objects become Unclassified (Air phase search disabled)."
        )
        st.markdown("**Fat Particle Size Range (µm):**")
        col_fat1, col_fat2 = st.columns(2)
        with col_fat1:
            min_fat_size = float(st.number_input(
                "Min Fat Particle Size (µm)",
                min_value=0.0,
                max_value=5000.0,
                value=0.20,
                step=0.1,
                help="Minimum equivalent diameter in micrometers for fat particles.",
                key="sem_min_fat_um",
            ))
        with col_fat2:
            max_fat_size = float(st.number_input(
                "Max Fat Particle Size (µm)",
                min_value=0.0,
                max_value=5000.0,
                value=5.0,
                step=0.5,
                help="Maximum equivalent diameter in micrometers for fat particles.",
                key="sem_max_fat_um",
            ))
        # Internal defaults for hidden air bubble settings
        min_air_size = 10.0
        max_air_size = 100.0
        overlap_priority = "Air Bubbles"
        out_of_range_handling = "Unclassified"
        st.caption(f"🟧 Fat: [{min_fat_size:.1f}, {max_fat_size:.1f}] µm")

    elif sample_type == "Foam":
        detection_focus = "🫧 Air Bubbles Only (Fast & Precise)"  # Foam always uses air-bubble detector
        st.info(
            "🫧 **Sample Type: Foam** — Objects within Min/Max Air size become Air Bubbles; "
            "out-of-range objects become Unclassified (Fat phase search disabled)."
        )
        st.markdown("**Air Bubble Size Range (µm):**")
        col_air1, col_air2 = st.columns(2)
        with col_air1:
            min_air_size = float(st.number_input(
                "Min Air Bubble Size (µm)",
                min_value=0.0,
                max_value=5000.0,
                value=10.0,
                step=1.0,
                help="Minimum equivalent diameter in micrometers for air bubbles.",
                key="sem_min_air_um",
            ))
        with col_air2:
            max_air_size = float(st.number_input(
                "Max Air Bubble Size (µm)",
                min_value=0.0,
                max_value=5000.0,
                value=100.0,
                step=5.0,
                help="Maximum equivalent diameter in micrometers for air bubbles.",
                key="sem_max_air_um",
            ))
        # Internal defaults for hidden fat particle settings
        min_fat_size = 0.20
        max_fat_size = 5.0
        overlap_priority = "Air Bubbles"
        out_of_range_handling = "Unclassified"
        st.caption(f"🟦 Air: [{min_air_size:.1f}, {max_air_size:.1f}] µm")

    else:
        detection_focus = st.radio(
            "AI Detection Target",
            options=[
                "🫧 Air Bubbles Only (Fast & Precise)",
                "🫧+🟠 Both Air Bubbles & Fat Particles (Two-Pass)",
            ],
            index=0,
            help=(
                "**Air Bubbles Only** — focuses AI strictly on your Min/Max Air Bubble "
                "size range using the specialized dark-crater detector (fastest, most accurate "
                "for large pores).  "
                "**Two-Pass** — dedicated pass for large air bubbles + second pass for fine "
                "fat globules; both layers shown simultaneously on the overlay."
            ),
            key="sem_detection_focus_radio",
        )

        st.markdown("**Air Bubble Size Range (µm):**")
        col_air1, col_air2 = st.columns(2)
        with col_air1:
            min_air_size = float(st.number_input(
                "Min Air Bubble Size (µm)",
                min_value=0.0,
                max_value=5000.0,
                value=10.0,
                step=1.0,
                help="Minimum equivalent diameter in micrometers for air bubbles.",
                key="sem_min_air_um",
            ))
        with col_air2:
            max_air_size = float(st.number_input(
                "Max Air Bubble Size (µm)",
                min_value=0.0,
                max_value=5000.0,
                value=100.0,
                step=5.0,
                help="Maximum equivalent diameter in micrometers for air bubbles.",
                key="sem_max_air_um",
            ))

        st.markdown("**Fat Particle Size Range (µm):**")
        col_fat1, col_fat2 = st.columns(2)
        with col_fat1:
            min_fat_size = float(st.number_input(
                "Min Fat Particle Size (µm)",
                min_value=0.0,
                max_value=5000.0,
                value=0.20,
                step=0.1,
                help="Minimum equivalent diameter in micrometers for fat particles.",
                key="sem_min_fat_um",
            ))
        with col_fat2:
            max_fat_size = float(st.number_input(
                "Max Fat Particle Size (µm)",
                min_value=0.0,
                max_value=5000.0,
                value=5.0,
                step=0.5,
                help="Maximum equivalent diameter in micrometers for fat particles.",
                key="sem_max_fat_um",
            ))

        overlap_priority = "Air Bubbles"
        out_of_range_handling = "Unclassified"

        st.caption(
            f"🟦 Air: [{min_air_size:.1f}, {max_air_size:.1f}] µm | "
            f"🟧 Fat: [{min_fat_size:.1f}, {max_fat_size:.1f}] µm"
        )


    if not _sec4_is_self_shaping:
        if st.button("🔄 Apply Size Ranges & Classification", use_container_width=True):
            # Force clear sticky table/editor state so classification refreshes immediately
            editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
            for k in editor_keys:
                del st.session_state[k]
            st.session_state["manual_phase_overrides"] = {}
            st.session_state["force_class_refresh"] = True
            st.rerun()

    st.divider()

    st.subheader("5. Cellpose AI Segmentation")

    # Emulsion optical profile (Light Microscopy only)
    emulsion_profile = "N/A (SEM Mode)"
    is_crystallized_mode = False
    is_self_shaping_mode = False
    ss_min_px = 13
    ss_rod_ar = 2.15
    ss_tri_min = 0.78
    ss_quad_min = 0.80
    ss_min_solidity = 0.82
    ss_engine_mode = "📐 Rule-Based Physics + FFT (Zero-Shot)"
    ss_selected_model_path: Optional[str] = None
    ss_selected_model_meta: Optional[dict] = None
    ss_ml_min_conf = 0.45
    if is_light_mode:
        emulsion_profile = st.radio(
            "Emulsion Droplet Profile",
            options=[
                LIGHT_PROFILE_LIQUID,
                LIGHT_PROFILE_CRYSTALLIZED,
                LIGHT_PROFILE_SELF_SHAPING,
            ],
            index=1,
            help=(
                "**Liquid Fat:** Standard inference for smooth, homogeneous droplets.\n"
                "**Crystallized Fat:** Applies edge-preserving smoothing to erase internal crystal lines "
                "so Cellpose does not split globules into fragments, and enforces stricter convexity (Solidity).\n"
                "**Self-Shaping Emulsion (Geometric Shapes):** Vertex-preserving hybrid extractor + "
                "5-class invariant geometric classifier (Sphere, Triangle, Rod, Quadrilateral, Polygon)."
            ),
            key="light_emulsion_profile_radio",
        )
        st.session_state["_persisted_light_emulsion_profile"] = str(emulsion_profile)
        is_crystallized_mode = emulsion_profile.startswith("❄️")
        is_self_shaping_mode = emulsion_profile.startswith("🔷")
        if _sec4_is_self_shaping != is_self_shaping_mode:
            st.session_state["_pending_self_shaping_size_sync"] = (
                "to_ss" if is_self_shaping_mode else "from_ss"
            )
            st.rerun()

    # CLSM optical channel (Confocal Fluorescence only). ``None`` outside CLSM so
    # the cached segmentation call and the classification tracker stay valid.
    # Auto-detection handles every real acquisition (RGB composite / c1 / c0), so
    # Section 5 stays clean: the manual override lives in a collapsed expander.
    clsm_channel_mode: Optional[str] = None
    if is_clsm_mode:
        emulsion_profile = "N/A (CLSM Mode)"
        clsm_channel_mode = "🔄 Auto-Detect (RGB Composite / c1 Negative / c0 Shell)"
        with st.expander("Advanced CLSM Channel Override", expanded=False):
            clsm_channel_mode = st.radio(
                "🔬 CLSM Channel / Optical Mode",
                options=[
                    "🔄 Auto-Detect (RGB Composite / c1 Negative / c0 Shell)",
                    "🎨 Composite RGB (Green Matrix + Magenta Shell)",
                    "⚫ Channel c1 (Dark Spheres in Bright Matrix)",
                    "⚪ Channel c0 (Bright Fluorescent Shells on Dark Background)",
                ],
                index=0,
                key="clsm_channel_mode_radio",
                help=(
                    "Leave on **Auto-Detect**: a 3-channel RGB stack is treated as the "
                    "composite (green matrix + magenta shell), a single plane with "
                    "median > 90 grey levels as the bright-background **c1** "
                    "negative-contrast matrix, and anything darker as the **c0** "
                    "fluorescent-shell channel.  \n"
                    "**Composite RGB** — ``255 − G`` with the magenta shell ridge "
                    "subtracted, so the shell separates touching cores instead of "
                    "gluing them into peanut blobs.  \n"
                    "**Channel c1** — inverted so the dark spheres become bright discs.  \n"
                    "**Channel c0** — hollow bright rings are hole-filled and given a "
                    "distance-transform dome so they are measured as whole solid spheres."
                ),
            )

    model_type = st.selectbox(
        "Pretrained Model",
        options=["cyto3", "cyto2", "nuclei", "Custom Model File..."],
        index=1,
        key="shared_model_type_select",
        help=(
            "**cyto3:** Super-generalist model trained on a massive multi-modality "
            "dataset (best for complex/textured micrographs).  \n"
            "**cyto2:** Classic high-speed baseline for standard SEM & emulsions.  \n"
            "**nuclei:** Optimized for round, high-contrast spherical droplets."
        ),
    )

    custom_model_path: Optional[str] = None
    if model_type == "Custom Model File...":
        uploaded_custom_file = st.file_uploader(
            "Upload Custom .pth File",
            type=None,
            help="Select a custom Cellpose weights file (.pth or checkpoint).",
        )
        if uploaded_custom_file is not None:
            models_cache_dir = Path("models_cache")
            models_cache_dir.mkdir(parents=True, exist_ok=True)
            saved_custom_path = models_cache_dir / uploaded_custom_file.name
            saved_custom_path.write_bytes(uploaded_custom_file.getvalue())
            custom_model_path = str(saved_custom_path.resolve())
            st.success(f"Custom weights loaded: `{uploaded_custom_file.name}`", icon="📦")
        else:
            st.info("Upload a .pth or custom weights file above to run inference.")

    # Smart automatic calculation of Cellpose effective diameter from physical size boundaries
    # For Air Bubbles Only / Foam: diameter computed inside segment_air_bubbles_auto
    # For Emulsion / Two-Pass fat pass: fat-optimised small diameter
    _whipped_air_only = (
        sample_type == "Whipped Emulsion"
        and detection_focus == "\U0001fae7 Air Bubbles Only (Fast & Precise)"
    )
    _whipped_two_pass = (
        sample_type == "Whipped Emulsion"
        and detection_focus == "\U0001fae7+\U0001f7e0 Both Air Bubbles & Fat Particles (Two-Pass)"
    )

    expected_droplet_um: Optional[float] = None

    if sample_type == "Emulsion":
        if is_clsm_mode:
            # CLSM: physical microsphere diameter (µm) -> pixels via the active
            # objective preset.  The residual catcher below Cellpose's receptive
            # field is scaled from this same value (0.8 x base), so raising it
            # trades fine-sphere recall for large-sphere stability.
            expected_droplet_um = float(
                st.slider(
                    "🎯 Typical Microsphere Diameter for AI (µm)",
                    min_value=1.0,
                    max_value=60.0,
                    value=CLSM_DEFAULT_MICROSPHERE_UM,
                    step=0.5,
                    help=(
                        "Physical diameter (µm) of the silica microspheres AI should "
                        "focus on (default 8 µm ≈ the dominant 5–10 µm population on "
                        "20x CLSM frames). Converted to pixels with the active CLSM "
                        "objective calibration; smaller spheres below Cellpose's "
                        "receptive field are recovered by the distance-transform "
                        "watershed catchers."
                    ),
                    key="clsm_microsphere_um",
                )
            )
            eff_diameter = float(
                np.clip(expected_droplet_um / max(pixel_to_um_ratio, 1e-6), 8.0, 220.0)
            )
            st.caption(
                f"🎯 AI Target Scale: **{expected_droplet_um:.1f} µm** → **{eff_diameter:.0f} px** "
                f"(at {pixels_per_um:.2f} px/µm) | residual catcher "
                f"**5–{max(6.0, 0.8 * eff_diameter):.0f} px**"
            )
        elif is_light_mode:
            # Physical (µm) target scale — automatically converted to pixels using the
            # active objective calibration, and no longer capped at 45 px so large
            # crystallized globules are captured whole instead of split into shards.
            default_cp_um = (
                7.0
                if is_self_shaping_mode
                else (9.0 if is_crystallized_mode else 5.0)
            )
            expected_droplet_um = float(
                st.slider(
                    "🎯 Typical Droplet Diameter for AI (µm)",
                    min_value=1.0,
                    max_value=40.0,
                    value=default_cp_um,
                    step=0.5,
                    help=(
                        "Physical diameter (µm) of typical droplets you want AI to focus on. "
                        "Automatically converted to pixels using your active objective calibration. "
                        "Set higher (e.g., 8–14 µm) for large crystallized globules so AI captures them whole instead of splitting internal crystal lines."
                    ),
                    key="light_expected_droplet_um",
                )
            )
            eff_diameter = float(np.clip(expected_droplet_um / max(pixel_to_um_ratio, 1e-6), 12.0, 220.0))
            st.caption(
                f"🎯 AI Target Scale: **{expected_droplet_um:.1f} µm** → **{eff_diameter:.0f} px** (at {pixels_per_um:.2f} px/µm)"
            )
        else:
            ref_um = float(min_fat_size) * 1.25 if float(min_fat_size) > 0 else 1.0
            calc_px = ref_um / pixel_to_um_ratio if pixel_to_um_ratio > 0 else 30.0
            eff_diameter = float(np.clip(calc_px, 18.0, 45.0))
            st.caption(f"\U0001f3af Auto Cellpose diameter: **{eff_diameter:.1f} px** (fat-optimised)")
    elif sample_type == "Foam" or _whipped_air_only:
        _air_target = float(np.clip(
            math.sqrt(max(float(min_air_size), 0.5) * max(float(max_air_size), 1.0))
            / (pixel_to_um_ratio if pixel_to_um_ratio > 0 else 0.2),
            25.0, 220.0,
        ))
        eff_diameter = _air_target
        st.caption(
            f"\U0001fae7 Air bubble target: **~{_air_target:.1f} px** "
            f"(geometric mean [{min_air_size:.1f}\u2013{max_air_size:.1f} \u00b5m])"
        )
    elif _whipped_two_pass:
        _air_target = float(np.clip(
            math.sqrt(max(float(min_air_size), 0.5) * max(float(max_air_size), 1.0))
            / (pixel_to_um_ratio if pixel_to_um_ratio > 0 else 0.2),
            25.0, 220.0,
        ))
        fat_ref_um = float(min_fat_size) * 1.25 if float(min_fat_size) > 0 else 1.0
        fat_calc_px = float(np.clip(
            fat_ref_um / pixel_to_um_ratio if pixel_to_um_ratio > 0 else 25.0,
            15.0, 45.0,
        ))
        eff_diameter = fat_calc_px
        st.caption(
            f"\U0001fae7 Air pass: **~{_air_target:.1f} px** | \U0001f7e0 Fat pass: **{fat_calc_px:.1f} px**"
        )
    else:
        ref_um = float(min_fat_size) * 1.25 if float(min_fat_size) > 0 else 1.0
        calc_px = ref_um / pixel_to_um_ratio if pixel_to_um_ratio > 0 else 30.0
        eff_diameter = float(np.clip(calc_px, 18.0, 45.0))
        st.caption(f"\U0001f3af Auto Cellpose diameter: **{eff_diameter:.1f} px** (derived from size boundaries)")

    flow_threshold = st.slider(
        "flow_threshold",
        min_value=0.1,
        max_value=1.0,
        value=0.7,
        step=0.05,
        help="Maximum allowed flow error. Higher values detect more irregular or faint boundaries (default: 0.7).",
        key="shared_flow_slider",
    )

    cellprob_threshold = st.slider(
        "cellprob_threshold",
        min_value=-6.0,
        max_value=6.0,
        value=-1.0,
        step=0.5,
        help="Cell probability detection threshold. Negative values (e.g. -1.0 to -2.0) drastically increase detection of low-contrast pores and bubbles (default: -1.0).",
        key="shared_cellprob_slider",
    )

    fat_min_solidity = 0.0
    crystal_smooth_strength = 0
    enable_multiscale_crystal = False
    # Pickering corona rim band (µm) - SEM Whipped Emulsion only, inert elsewhere.
    corona_capture_um = 0.0

    if is_clsm_mode:
        # CLSM (single-phase colloidal dispersion): no air / adsorbed-fat /
        # corona controls exist, so they stay hidden with inert internal values.
        air_min_circularity = 0.50
        ads_min_circularity = 0.30
        enable_deepscan = False
        fat_min_circularity = st.slider(
            "🟣 Microsphere Min Circularity", 0.0, 1.0, 0.55, 0.01,
            help=(
                "Shape gate for segmented silica microspheres. Compact spheres "
                "score 0.8-1.0; aggregate debris, crescent fragments and merged "
                "clusters fall below this value and are rejected."
            ),
            key="clsm_microsphere_circ_slider",
        )
        st.caption(
            "ℹ️ CLSM: only the microsphere circularity gate is applied — every "
            "detected object inside the Section 4 size range is one sphere."
        )
    elif is_light_mode and is_self_shaping_mode:
        # Self-Shaping Emulsion (5 geometric shape classes): replace crystal
        # smoothing and strict-circularity filters with geometric shape controls.
        air_min_circularity = 0.50
        ads_min_circularity = 0.30
        enable_deepscan = False
        fat_min_circularity = 0.0
        crystal_smooth_strength = 0
        enable_multiscale_crystal = False

        _ss_engine_options = [
            "📐 Rule-Based Physics + FFT (Zero-Shot)",
            "🧠 Trained Lab ML Model (.joblib)",
        ]
        _saved_ss_models = list_saved_models(DEFAULT_SELF_SHAPING_MODELS_DIR)
        _bundled_model_path = get_model_path(
            "Self_Shaping_Emulsion", DEFAULT_SELF_SHAPING_MODELS_DIR
        )
        _has_bundled_model = bool(
            SHAPE_ML_AVAILABLE and _bundled_model_path.exists()
        )
        if st.session_state.pop("_pending_activate_ss_ml_model", None) is not None:
            st.session_state["ss_classification_engine_radio"] = _ss_engine_options[1]
        _pending_sel_path = st.session_state.pop("_pending_ss_ml_model_path", None)
        if _pending_sel_path is not None:
            st.session_state["ss_ml_model_select"] = str(_pending_sel_path)

        ss_engine_mode = st.radio(
            "Classification Engine",
            options=_ss_engine_options,
            index=(1 if _has_bundled_model else 0),
            key="ss_classification_engine_radio",
            help=(
                "**Rule-Based Physics + FFT:** Zero-shot geometric + radial harmonic classifier.\n"
                "**Trained Lab ML Model (.joblib):** Calibrated Soft-Voting Ensemble "
                "(ExtraTrees + RobustScaler/RBF-SVM + StandardScaler/LogisticRegression) "
                "over 31 scale-, rotation-, and contrast-invariant descriptors."
            ),
        )
        if ss_engine_mode.startswith("🧠"):
            if not SHAPE_ML_AVAILABLE:
                st.warning("Install `scikit-learn` and `joblib` to use Trained Lab ML Models.", icon="⚠️")
            elif not _saved_ss_models:
                st.info(
                    "No `.joblib` models saved yet in `self_shaping_models/`. "
                    "Collect examples & train one in **📊 Interactive Dashboard → "
                    "🖼️ Visual QC & Few-Shot Shape Training Studio**.",
                    icon="🧠",
                )
            else:
                _model_paths = [m["model_path"] for m in _saved_ss_models]
                _model_map = {m["model_path"]: m for m in _saved_ss_models}
                _default_model_idx = 0
                for _mi, _mp in enumerate(_model_paths):
                    if (
                        Path(_mp).name == "Self_Shaping_Emulsion.joblib"
                        or _model_map[_mp].get("model_name") == "Self_Shaping_Emulsion"
                    ):
                        _default_model_idx = _mi
                        break
                ss_selected_model_path = st.selectbox(
                    "Saved Lab ML Model (.joblib)",
                    options=_model_paths,
                    index=_default_model_idx,
                    format_func=lambda p: (
                        f"{_model_map[p]['model_name']} "
                        f"(F1={_model_map[p]['macro_f1']:.2f}, N={_model_map[p]['n_samples']})"
                    ),
                    key="ss_ml_model_select",
                )
                ss_selected_model_meta = _model_map.get(ss_selected_model_path)
                if ss_selected_model_meta:
                    st.caption(
                        f"Macro-F1: **{ss_selected_model_meta['macro_f1']:.2f}** | "
                        f"N={ss_selected_model_meta['n_samples']:,} across "
                        f"{ss_selected_model_meta['n_images']} image(s)"
                    )
                    if ss_selected_model_meta.get("readiness"):
                        st.caption(ss_selected_model_meta["readiness"])
                ss_ml_min_conf = float(
                    st.slider(
                        "🧠 Min ML Confidence",
                        min_value=0.30,
                        max_value=0.85,
                        value=0.45,
                        step=0.05,
                        key="ss_ml_min_conf_slider",
                        help="Predictions below this class probability are routed to Unclassified for Active Learning.",
                    )
                )

        ss_min_px = int(
            st.slider(
                "🔵 Min Shape Classification Diameter (px)",
                min_value=6,
                max_value=35,
                value=13,
                step=1,
                help=(
                    "Droplets smaller than this diameter in pixels fall back to the "
                    "anti-pixelation gate (Sphere vs. Rod) because polygon vertices "
                    "cannot be resolved reliably on small raster blobs."
                ),
                key="self_shaping_min_px_slider",
            )
        )
        st.caption(
            f"↳ **{ss_min_px} px ≈ {ss_min_px * float(pixel_to_um_ratio):.2f} µm** "
            f"(at {float(pixel_to_um_ratio):.4f} µm/px)"
        )
        if ss_engine_mode.startswith("🧠"):
            st.caption(
                f"🧠 Trained ML mode uses an **8 px** ({8.0 * float(pixel_to_um_ratio):.2f} µm) "
                "morphological gate so the model classifies small crystals down to ~8 px."
            )
        ss_rod_ar = float(
            st.slider(
                "🔴 Rod Min Aspect Ratio (L/W)",
                min_value=1.6,
                max_value=4.0,
                value=2.15,
                step=0.05,
                help="Minimum rotated-box length-to-width ratio L/W required for elongated rods.",
                key="self_shaping_rod_ar_slider",
            )
        )
        ss_tri_min = float(
            st.slider(
                "🟢 Triangle Min Triangularity",
                min_value=0.65,
                max_value=0.95,
                value=0.78,
                step=0.01,
                help=(
                    "Evaluates convex-hull triangularity T_hull and 3-fold radial FFT "
                    "symmetry S_3 so cooling triangles with slightly concave inward-bowed "
                    "edges are captured cleanly."
                ),
                key="self_shaping_tri_slider",
            )
        )
        ss_quad_min = float(
            st.slider(
                "🟠 Quadrilateral Min Rectangularity",
                min_value=0.70,
                max_value=0.95,
                value=0.80,
                step=0.01,
                help="Minimum ratio of contour area to minimum-area rotated rectangle (diamonds also qualify via S_4).",
                key="self_shaping_quad_slider",
            )
        )
        ss_min_solidity = float(
            st.slider(
                "🟣 Min Convexity / Solidity (rejects gaps)",
                min_value=0.70,
                max_value=0.95,
                value=0.82,
                step=0.01,
                help="Rejects concave inter-droplet background gaps; true geometric droplets are convex.",
                key="self_shaping_solidity_slider",
            )
        )
        fat_min_solidity = ss_min_solidity
        st.caption(
            "ℹ️ Self-Shaping Emulsion: Method 1 scale-invariant Radial FFT (H2–H8) + "
            "soft competitive scoring (no crystal smoothing or circularity cut)."
        )
    elif is_light_mode:
        # Light microscopy (single-phase emulsion): air-bubble / adsorbed-fat
        # controls are irrelevant, so they stay hidden with safe internal values.
        air_min_circularity = 0.50
        ads_min_circularity = 0.30
        enable_deepscan = False
        fat_min_circularity = st.slider(
            "🟧 Matrix Fat Min Circularity", 0.0, 1.0, 0.60, 0.01,
            key="shared_fat_circ_slider",
        )
        default_solidity = 0.84 if is_crystallized_mode else 0.72
        fat_min_solidity = float(
            st.slider(
                "🛡️ Matrix Fat Min Solidity (Convexity — rejects shards)",
                min_value=0.50,
                max_value=0.98,
                value=default_solidity,
                step=0.01,
                help="Ratio of droplet area to its convex hull area. True spherical/oval droplets have Solidity > 0.84; crescent shards and inter-droplet background fragments have low solidity and are rejected.",
                key="light_solidity_slider",
            )
        )
        if is_crystallized_mode:
            crystal_smooth_strength = int(
                st.slider(
                    "❄️ Internal Crystal Smoothing Strength",
                    min_value=0,
                    max_value=4,
                    value=3,
                    help="0 = off. 2–3 smooths out internal crystal needles before AI segmentation so whole globules are detected intact.",
                    key="light_crystal_smooth_slider",
                )
            )
            enable_multiscale_crystal = st.checkbox(
                "🔍 Multi-Scale Globule Detection (Large + Small Globules)",
                value=True,
                help="Runs a coarse AI pass for large crystallized globules (preventing internal splitting) and a fine pass for small globules, merging intact droplets.",
                key="light_multiscale_checkbox",
            )
        st.caption("ℹ️ Light Microscopy: only fat-droplet circularity/convexity filtering is applied.")
    else:
        # ── SEM: show ONLY the controls that belong to the active Sample Type ──
        # Emulsion (single-phase fat) -> fat tools, Foam (single-phase air) -> air
        # tools, Whipped Emulsion -> the full multi-phase set. Hidden controls keep
        # working through their stored / canonical values, so classification is
        # unaffected by the reduced panel.
        _phase_tools = _sem_phase_tool_visibility(sample_type)
        _sem_defaults = PARAMETER_WIDGET_DEFAULTS["SEM"]

        if _phase_tools["air"]:
            air_min_circularity = st.slider(
                "🫧 Air Bubbles Min Circularity", 0.0, 1.0, 0.50, 0.05,
                key="sem_air_circ_slider",
            )
        else:
            # Emulsion has no air phase: reuse the stored / canonical value.
            air_min_circularity = float(
                st.session_state.get(
                    "sem_air_circ_slider", _sem_defaults["sem_air_circ_slider"]
                )
            )

        if _phase_tools["fat"]:
            fat_min_circularity = st.slider(
                "🟧 Matrix Fat Min Circularity", 0.0, 1.0, 0.60, 0.01,
                key="shared_fat_circ_slider",
            )
        else:
            # Foam has no fat phase: reuse the stored / canonical value.
            fat_min_circularity = float(
                st.session_state.get(
                    "shared_fat_circ_slider", _sem_defaults["shared_fat_circ_slider"]
                )
            )

        if _phase_tools["adsorbed"]:
            ads_min_circularity = st.slider(
                "🟨 Adsorbed Fat Min Circularity (in Bubbles)", 0.0, 1.0, 0.30, 0.05,
                key="sem_ads_circ_slider",
            )
            enable_deepscan = st.checkbox(
                "🔬 Deep-Scan Adsorbed Fat inside Bubbles",
                value=False,
                help="Runs localized shadow-recovery Cellpose inside confirmed air bubbles. Keep unchecked for fast preview.",
                key="sem_deepscan_checkbox",
            )
        else:
            # No air–fat interface in this mode: the adsorbed-fat filter and the
            # in-bubble deep scan cannot act on anything, so they stay hidden.
            ads_min_circularity = float(
                st.session_state.get(
                    "sem_ads_circ_slider", _sem_defaults["sem_ads_circ_slider"]
                )
            )
            enable_deepscan = False

        # ── 👑 Pickering corona capture ───────────────────────────────────────
        # Corona globules sit ON the interface, so their centroid can fall a few
        # pixels outside the segmented air-bubble contour. This band captures them
        # as adsorbed_fat instead of demoting them to orange matrix fat.
        if sample_type == "Whipped Emulsion":
            corona_capture_um = float(
                st.slider(
                    "👑 Corona Rim Capture Distance (µm)",
                    min_value=0.0,
                    max_value=5.0,
                    value=CORONA_CAPTURE_UM_DEFAULT,
                    step=0.1,
                    help=(
                        "Fat globules forming the Pickering corona straddle the bubble "
                        "boundary, so the segmented blue contour often runs along their "
                        "inner edge and their centroid falls outside the bubble mask. "
                        "Every fat globule within this distance of the bubble rim (centroid "
                        "inside the band, or ≥ 15 % of its own area overlapping it) is "
                        "classified as gold **adsorbed_fat** and counted in the interfacial "
                        "coverage / contact-angle metrics. 0.0 keeps a minimal 2 px "
                        "anti-aliasing margin."
                    ),
                    key="sem_corona_Capture_um",
                )
            )
        else:
            # Emulsion / Foam have no air–fat interface: the band is unused, but the
            # user's stored setting is preserved for their next Whipped Emulsion run.
            corona_capture_um = float(
                st.session_state.get("sem_corona_Capture_um", CORONA_CAPTURE_UM_DEFAULT)
            )

        # ── 👑 Corona shape gate ──────────────────────────────────────────────
        # A Pickering corona globule is a compact, roundish globule on the fractured
        # rim. Elongated rim-wall shards touch the interface purely by geometry, so
        # they are rejected unless their circularity reaches this threshold.
        if sample_type == "Whipped Emulsion":
            corona_min_circularity = float(
                st.slider(
                    "👑 Corona Fat Min Circularity",
                    min_value=0.30,
                    max_value=0.90,
                    value=float(CORONA_MIN_CIRCULARITY_DEFAULT),
                    step=0.05,
                    help=(
                        "Shape gate for the equatorial Pickering corona. Only globules "
                        "with circularity ≥ this value are classified as corona rim "
                        "globules (`corona_fat`), so round globules (default 0.60) are "
                        "kept while irregular rim-wall shards (~0.30) are rejected and "
                        "fall back to the interior crater population. Since v1.8.4 it is "
                        "combined with two further gates measured on the raw pixel mask — "
                        "solidity ≥ 0.78 (rejects curved crescent rim strips) and "
                        "aspect ratio ≤ 1.65 (rejects elongated rim-wall segments) — and "
                        "an elongated shard sitting on the outer rim band is dropped from "
                        "the interior population as well. It also sets the threshold "
                        "above which an auto-detected corona globule is promoted to the "
                        "`corona_fat` phase and is counted as *intact* in the "
                        "👑 Include Intact Corona Fat in Fat PSD option."
                    ),
                    key="sem_corona_circ_slider",
                )
            )
        else:
            # Emulsion / Foam have no corona population; keep the stored value so the
            # user's Whipped Emulsion recipe is restored on their next run.
            corona_min_circularity = float(
                st.session_state.get(
                    "sem_corona_circ_slider", CORONA_MIN_CIRCULARITY_DEFAULT
                )
            )

        if sample_type == "Emulsion":
            st.caption(
                "ℹ️ **Single-phase Emulsion** — only Matrix Fat tools are shown; "
                "air-bubble, adsorbed-fat and deep-scan controls are hidden and keep "
                "their stored values."
            )
        elif sample_type == "Foam":
            st.caption(
                "ℹ️ **Foam** — only Air Bubble tools are shown; matrix-fat, "
                "adsorbed-fat and deep-scan controls are hidden and keep their stored "
                "values."
            )
        else:
            st.caption(
                "ℹ️ Colloid Chemistry: Fat within bubble regions is classified as adsorbed_fat."
            )

    min_circularity = fat_min_circularity  # Fallback alias for backward compatibility

    # Optical preprocessing for transmitted-light (brightfield) micrographs
    invert_brightfield = False
    if is_light_mode and is_self_shaping_mode:
        # Hybrid vertex-preserving extractor manages brightfield flattening and
        # polarity internally for both Stream A and Stream B.
        invert_brightfield = False
    elif is_light_mode:
        # Keep the widget's polarity default in sync with the selected optical
        # profile, unless the user (or the AI advisor) explicitly overrode it.
        if st.session_state.get("light_profile_tracker") != emulsion_profile:
            st.session_state["light_profile_tracker"] = emulsion_profile
            st.session_state["light_invert_bf_checkbox"] = not is_crystallized_mode
        invert_brightfield = st.checkbox(
            "💡 Invert Brightfield (Dark-Rim Droplets)",
            value=not is_crystallized_mode,
            help=(
                "Inverts the image before segmentation. Essential for brightfield light "
                "microscopy where fat droplets have a dark refraction halo against a bright "
                "background. This helps Cellpose capture the true outer boundary. "
                "Crystallized profiles default to OFF because packed globules have bright "
                "bodies separated by dark borders."
            ),
            key="light_invert_bf_checkbox",
        )

    enable_clahe = st.checkbox(
        "Enable CLAHE Preprocessing",
        value=not is_light_mode,
        help="Applies Contrast Limited Adaptive Histogram Equalization with OpenCV (clipLimit=2.0, tileGridSize=(8,8)) to boost contrast for faint pores before segmentation.",
        key="shared_clahe_checkbox",
    )

    # ── 🪄 AI Parameter Advisor (controlled apply) ────────────────────────────
    st.divider()
    st.markdown("**🪄 AI Parameter Advisor**")
    st.caption(
        "Measures the current micrograph in physical µm and *proposes* Section 4/5 "
        "settings. Nothing changes until you review the diagnostics and apply."
    )
    if not is_light_mode and not is_clsm_mode:
        st.info(
            "ℹ️ **Reminder:** Please ensure the correct **Sample Type** "
            "(Emulsion, Whipped Emulsion, or Foam) is selected in **Section 4** before "
            "running the advisor. Recommendations are tailored strictly to your active "
            f"Sample Type — currently **{sample_type}**.",
            icon="ℹ️",
        )

    # Single source of truth for "current" values (also used by preset saving).
    _live_parameter_values = {
        "sem_sample_type_radio": sample_type,
        "sem_detection_focus_radio": detection_focus,
        "sem_min_air_um": float(min_air_size),
        "sem_max_air_um": float(max_air_size),
        "sem_min_fat_um": float(min_fat_size),
        "sem_max_fat_um": float(max_fat_size),
        "light_min_fat_size_input": float(min_fat_size),
        "light_max_fat_size_input": float(max_fat_size),
        "light_emulsion_profile_radio": emulsion_profile if is_light_mode else None,
        "light_expected_droplet_um": expected_droplet_um,
        "light_crystal_smooth_slider": int(crystal_smooth_strength),
        "light_multiscale_checkbox": bool(enable_multiscale_crystal),
        "light_invert_bf_checkbox": bool(invert_brightfield) if is_light_mode else None,
        "light_solidity_slider": float(fat_min_solidity) if is_light_mode else None,
        "self_shaping_min_px_slider": int(ss_min_px) if is_self_shaping_mode else None,
        "self_shaping_rod_ar_slider": float(ss_rod_ar) if is_self_shaping_mode else None,
        "self_shaping_tri_slider": float(ss_tri_min) if is_self_shaping_mode else None,
        "self_shaping_quad_slider": float(ss_quad_min) if is_self_shaping_mode else None,
        "self_shaping_solidity_slider": float(ss_min_solidity) if is_self_shaping_mode else None,
        "shared_fat_circ_slider": float(fat_min_circularity),
        "shared_flow_slider": float(flow_threshold),
        "shared_cellprob_slider": float(cellprob_threshold),
        "shared_clahe_checkbox": bool(enable_clahe),
        "shared_model_type_select": model_type,
        "sem_air_circ_slider": float(air_min_circularity) if not is_light_mode else None,
        "sem_ads_circ_slider": float(ads_min_circularity) if not is_light_mode else None,
        "sem_deepscan_checkbox": bool(enable_deepscan) if not is_light_mode else None,
        "sem_corona_Capture_um": float(corona_capture_um) if not is_light_mode else None,
    }

    if is_clsm_mode:
        # Confocal Fluorescence keys: without them ``collect_parameter_snapshot``
        # filled the CLSM bucket from PARAMETER_WIDGET_DEFAULTS, so "↩️ Undo Last
        # Apply" and preset saving silently reverted the microsphere recipe to
        # factory values instead of the settings the user was actually running.
        _live_parameter_values.update(
            {
                "clsm_dispersed_system_radio": st.session_state.get(
                    "clsm_dispersed_system_radio", CLSM_DISPERSED_SYSTEM
                ),
                "clsm_min_particle_size_input": float(min_fat_size),
                "clsm_max_particle_size_input": float(max_fat_size),
                "clsm_microsphere_um": float(
                    expected_droplet_um
                    if expected_droplet_um is not None
                    else CLSM_DEFAULT_MICROSPHERE_UM
                ),
                "clsm_microsphere_circ_slider": float(fat_min_circularity),
            }
        )

    if st.button(
        "🪄 Analyze Image & Recommend Parameters",
        type="primary",
        use_container_width=True,
        key="autotune_analyze_btn",
        help=(
            "Runs optical and morphological diagnostics on the current image and opens a "
            "review card with measured µm ranges, a parameter comparison table and the "
            "scientific rationale for every suggestion. The active Sample Type is always "
            "respected and never overwritten."
        ),
    ):
        if image_bytes is None:
            st.warning("Load a micrograph before running the AI Parameter Advisor.")
        else:
            try:
                _advisor_raw = decode_image_bytes(image_bytes)
                _advisor_footer = max(0, min(int(footer_height), _advisor_raw.shape[0] - 1))
                _advisor_img = (
                    _advisor_raw[:-_advisor_footer, :]
                    if _advisor_footer > 0
                    else _advisor_raw
                )
                _advisor_proposal = diagnose_and_recommend_parameters(
                    _advisor_img,
                    float(pixel_to_um_ratio),
                    bool(is_light_mode),
                    dict(_live_parameter_values),
                    sample_type=str(sample_type),
                    is_clsm_mode=bool(is_clsm_mode),
                )
                _advisor_proposal["image_name"] = image_name
                _advisor_proposal["is_light_mode"] = bool(is_light_mode)
                _advisor_proposal["is_clsm_mode"] = bool(is_clsm_mode)
                _advisor_proposal["light_profile"] = str(emulsion_profile)
                _advisor_proposal["sample_type"] = str(sample_type)
                _advisor_proposal["calibration_um_per_px"] = float(pixel_to_um_ratio)
                st.session_state["autotune_proposal"] = _advisor_proposal
            except Exception as exc:
                st.error(f"AI Parameter Advisor could not analyse this image: {exc}")

    # ── ↩️ Undo Last Apply / 🔄 Reset to Defaults (one-click recovery) ─────────
    _undo_col, _reset_col = st.columns(2)
    with _undo_col:
        if st.button(
            "↩️ Undo Last Apply",
            use_container_width=True,
            key="autotune_undo_btn",
            disabled=not bool(st.session_state.get("_previous_parameter_snapshot")),
            help=(
                "Restore the parameter values that were active before the last "
                "Apply, preset load, or reset."
            ),
        ):
            _undo_snapshot = st.session_state.pop("_previous_parameter_snapshot", None)
            if _undo_snapshot:
                st.session_state["_pending_parameter_updates"] = dict(_undo_snapshot)
                st.session_state.pop("autotune_proposal", None)
                st.toast("↩️ Reverted to previous parameters!")
                st.rerun()

    with _reset_col:
        if st.button(
            "🔄 Reset to Defaults",
            use_container_width=True,
            key="autotune_reset_btn",
            help=(
                "Restore the clean defaults for the active modality and optical profile "
                "(9.0 µm target, cyto2, 0.50-50.0 µm, smoothing 3, solidity 0.84 for "
                "crystallized fat)."
            ),
        ):
            st.session_state["_previous_parameter_snapshot"] = collect_parameter_snapshot(
                "CLSM" if is_clsm_mode else ("Light" if is_light_mode else "SEM"),
                _live_parameter_values,
            )
            st.session_state["_pending_parameter_updates"] = build_default_parameter_state(
                is_light_mode,
                emulsion_profile if is_light_mode else None,
                is_clsm_mode,
            )
            # Clear manual classification/exclusion state so the reset recipe is
            # evaluated against a clean object set.
            st.session_state["manual_phase_overrides"] = {}
            st.session_state["interactive_excluded_ids"] = set()
            st.session_state.pop("autotune_proposal", None)
            st.toast("🔄 Parameters reset to defaults!")
            st.rerun()

    # ── 📂 Custom Parameter Preset Manager ────────────────────────────────────
    with st.expander("📂 Parameter Presets (Save / Load Recipes)", expanded=False):
        _preset_modality = (
            "CLSM" if is_clsm_mode else ("Light" if is_light_mode else "SEM")
        )
        _parameter_presets = load_parameter_presets()
        _modality_presets = _parameter_presets.get(_preset_modality, {})
        st.caption(
            f"Recipes for **{_preset_modality}** mode are stored in "
            f"`{PARAMETER_PRESETS_FILE}` in the project root."
        )

        if _modality_presets:
            _preset_names = list(_modality_presets.keys())
            _selected_preset_name = st.selectbox(
                "Saved Recipe",
                options=_preset_names,
                key=f"parameter_preset_select_{_preset_modality.lower()}",
                help="Built-in laboratory recipes plus every preset you saved yourself.",
            )
            _preset_select_key = f"parameter_preset_select_{_preset_modality.lower()}"
            # Load / delete side-by-side so stale recipes can be pruned from the UI
            p_col1, p_col2 = st.columns(2)
            with p_col1:
                _load_preset_clicked = st.button(
                    "📂 Load Preset",
                    use_container_width=True,
                    key=f"load_parameter_preset_{_preset_modality.lower()}",
                )
            with p_col2:
                _delete_preset_clicked = st.button(
                    "🗑️ Delete Preset",
                    use_container_width=True,
                    key=f"delete_parameter_preset_{_preset_modality.lower()}",
                    help=(
                        f"Permanently removes '{_selected_preset_name}' from "
                        f"`{PARAMETER_PRESETS_FILE}`."
                    ),
                )

            if _load_preset_clicked:
                st.session_state["_previous_parameter_snapshot"] = collect_parameter_snapshot(
                    _preset_modality, _live_parameter_values
                )
                st.session_state["_pending_parameter_updates"] = dict(
                    _modality_presets[_selected_preset_name]
                )
                st.session_state.pop("autotune_proposal", None)
                st.session_state["_preset_loaded_flash"] = _selected_preset_name
                st.rerun()
            elif _delete_preset_clicked:
                _parameter_presets[_preset_modality] = {
                    _name: _values
                    for _name, _values in _modality_presets.items()
                    if _name != _selected_preset_name
                }
                try:
                    save_parameter_presets(_parameter_presets)
                    # Discard the stale widget value so the selectbox re-seeds from
                    # the remaining recipes instead of a deleted entry.
                    if st.session_state.get(_preset_select_key) == _selected_preset_name:
                        del st.session_state[_preset_select_key]
                    st.session_state["_preset_deleted_flash"] = _selected_preset_name
                    st.rerun()
                except OSError as exc:
                    st.error(f"Could not write `{PARAMETER_PRESETS_FILE}`: {exc}")
        else:
            st.info(
                "No presets stored for this modality yet — the file now holds the exact "
                "recipe list, so deleted presets stay deleted. Use "
                "**🔄 Restore Built-in Presets** below to bring the built-ins back."
            )

        _new_preset_name = st.text_input(
            "New preset name",
            placeholder="Student Lab - Coconut Bar Emulsion 40x",
            key=f"parameter_preset_name_{_preset_modality.lower()}",
            help="Saves every Section 4 & Section 5 control for the active modality.",
        )
        if st.button(
            "💾 Save Current Settings as Preset",
            use_container_width=True,
            key=f"save_parameter_preset_{_preset_modality.lower()}",
        ):
            _clean_preset_name = str(_new_preset_name or "").strip()
            if not _clean_preset_name:
                st.warning("Type a preset name before saving.")
            else:
                _preset_snapshot = collect_parameter_snapshot(
                    _preset_modality, _live_parameter_values
                )
                _parameter_presets.setdefault(_preset_modality, {})[
                    _clean_preset_name
                ] = _preset_snapshot
                try:
                    save_parameter_presets(_parameter_presets)
                    st.session_state["_preset_saved_flash"] = _clean_preset_name
                    st.rerun()
                except OSError as exc:
                    st.error(f"Could not write `{PARAMETER_PRESETS_FILE}`: {exc}")

        if st.button(
            "🔄 Restore Built-in Presets",
            use_container_width=True,
            key=f"restore_parameter_presets_{_preset_modality.lower()}",
            help=(
                "Re-adds the built-in laboratory recipes for this modality. Custom "
                "presets you saved are kept."
            ),
        ):
            try:
                save_parameter_presets(restore_builtin_parameter_presets(_preset_modality))
                st.session_state["_preset_restored_flash"] = _preset_modality
                st.rerun()
            except OSError as exc:
                st.error(f"Could not write `{PARAMETER_PRESETS_FILE}`: {exc}")

        st.caption(
            "ℹ️ Presets capture the full Section 4 & 5 recipe so a lab protocol can be "
            "reproduced exactly on another image or microscope."
        )

    st.divider()

    st.subheader("6. Visualization Settings")

    if is_clsm_mode:
        # 🖼️ Backdrop: composite RGB acquisition vs. the pure c1 matrix / c0 shell
        # channels decoded from the same frame. Shared with the Dashboard and the
        # Cluster & Coalescence tab through one canonical session-state slot.
        clsm_backdrop_selector("sidebar")

    self_shaping_visibility: Optional[dict] = None
    outline_only_spheres: bool = False
    if sample_type == "Foam":
        show_air = st.checkbox("Show Air Bubbles", value=True)
        show_fat = False
        show_adsorbed = False
        show_corona = False
        show_unclassified = st.checkbox(
            "Show Unclassified (Green)",
            value=True,
            key="show_unclassified_toggle",
            help="Toggles the green Unclassified underlay in the overlay and the 🎨 canvas.",
        )
        adsorbed_opacity = 0.0
        air_opacity = st.slider(
            "Air Bubbles Opacity",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.05,
            help="Transparency level for air bubbles overlay layer (0.0=fully transparent, 1.0=fully opaque).",
        )
        fat_opacity = 0.0
        z_order = "Air over Fat"

    elif sample_type == "Emulsion" and is_self_shaping_mode:
        show_air = False
        show_adsorbed = False
        show_corona = False
        air_opacity = 0.0
        adsorbed_opacity = 0.0
        z_order = "Fat over Air"

        if "ss_outline_only_spheres" not in st.session_state:
            st.session_state["ss_outline_only_spheres"] = False
        if "ss_outline_only_spheres_sidebar" not in st.session_state:
            st.session_state["ss_outline_only_spheres_sidebar"] = bool(
                st.session_state["ss_outline_only_spheres"]
            )

        outline_only_spheres = st.checkbox(
            "🔍 Highlight Non-Spherical Shapes (Outline-Only Spheres)",
            key="ss_outline_only_spheres_sidebar",
            on_change=_sync_ss_outline_from_sidebar,
            help=(
                "Renders Spheres as crisp thin blue outlines only (no opaque interior fill) "
                "while Triangles, Rods, Quadrilaterals, Polygons, and Unclassified stay filled."
            ),
        )
        st.session_state["ss_outline_only_spheres"] = bool(outline_only_spheres)

        col_ss1, col_ss2 = st.columns(2)
        with col_ss1:
            _ss_show_sphere = st.checkbox("🔵 Show Spheres", value=True, key="ss_show_sphere")
            _ss_show_rod = st.checkbox("🔴 Show Rods", value=True, key="ss_show_rod")
            _ss_show_poly = st.checkbox("🟣 Show Polygons", value=True, key="ss_show_polygon")
        with col_ss2:
            _ss_show_tri = st.checkbox("🟢 Show Triangles", value=True, key="ss_show_triangle")
            _ss_show_quad = st.checkbox("🟠 Show Quadrilaterals", value=True, key="ss_show_quad")
            show_unclassified = st.checkbox(
                "🟤 Show Unclassified",
                value=True,
                key="show_unclassified_toggle",
                help="Toggles the warm brown Unclassified underlay.",
            )

        self_shaping_visibility = {
            "sphere": bool(_ss_show_sphere),
            "triangle": bool(_ss_show_tri),
            "rod": bool(_ss_show_rod),
            "quadrilateral": bool(_ss_show_quad),
            "polygon": bool(_ss_show_poly),
        }
        show_fat = any(self_shaping_visibility.values())
        fat_opacity = st.slider(
            "Shape Overlay Opacity",
            min_value=0.0,
            max_value=1.0,
            value=0.35,
            step=0.05,
            key="ss_overlay_opacity_slider",
            help="Transparency level for the 5 geometric shape overlay layers.",
        )

    elif sample_type == "Emulsion":
        show_air = False
        show_fat = st.checkbox(
            "Show Silica" if is_clsm_mode else "Show Fat Particles", value=True
        )
        show_adsorbed = False
        show_corona = False
        show_unclassified = st.checkbox(
            "Show Unclassified (Yellow)" if is_clsm_mode else "Show Unclassified (Green)",
            value=True,
            key="show_unclassified_toggle",
            help=(
                "Toggles the bright lemon-yellow (#FFE600) Unclassified underlay in "
                "the overlay and the 🎨 canvas — yellow stays visible on the bright "
                "green CLSM matrix and never clashes with the sky-cyan silica spheres."
                if is_clsm_mode
                else "Toggles the green Unclassified underlay in the overlay and the 🎨 canvas."
            ),
        )
        adsorbed_opacity = 0.0
        air_opacity = 0.0
        fat_opacity = st.slider(
            "Silica Opacity" if is_clsm_mode else "Fat Particles Opacity",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.05,
            help=(
                "Transparency level for the sky-cyan silica microsphere overlay "
                "layer (0.0=fully transparent, 1.0=fully opaque)."
                if is_clsm_mode
                else "Transparency level for fat particles overlay layer (0.0=fully transparent, 1.0=fully opaque)."
            ),
        )
        z_order = "Fat over Air"

    else:
        # Four particle layers are shown for a Whipped Emulsion. Stacking them in one
        # row squeezed every label into an unreadable caption, so they are laid out in
        # TWO rows of two columns each (air + matrix fat on top, adsorbed + corona fat
        # below). "Show Unclassified" keeps its own full-width row, because it is an
        # underlay rather than a particle population.
        col_vis1, col_vis2 = st.columns(2)
        with col_vis1:
            show_air = st.checkbox("Show Air Bubbles", value=True)
        with col_vis2:
            show_fat = st.checkbox("Show Fat Particles", value=True)

        col_vis3, col_vis4 = st.columns(2)
        with col_vis3:
            show_adsorbed = st.checkbox("Show Adsorbed Fat (in Bubbles)", value=True)
        with col_vis4:
            # 🌕 Pickering corona rim globules: their own phase (corona_fat) and their own
            # pure lemon-yellow tint with a warm golden-amber edge, so they are told apart
            # from the honey-gold interior adsorbed globules at a glance — and can be hidden
            # on demand for clean exports. 100% independent of "Show Adsorbed Fat".
            show_corona = st.checkbox(
                "Show Corona Fat",
                value=True,
                key="show_corona_toggle",
                help=(
                    "Renders the equatorial Pickering corona globules — phase_class "
                    "`corona_fat`, or every globule flagged `is_corona_globule == True` in "
                    "the interfacial analysis — in pure lemon-yellow (RGB 255, 242, 32) with "
                    "a warm golden-amber contour (RGB 255, 190, 0). Fully independent of "
                    "`Show Adsorbed Fat`: interior crater globules keep the honey-gold "
                    "(230, 175, 0) tint and stay visible even when this layer is off."
                ),
            )

        show_unclassified = st.checkbox(
            "Show Unclassified (Green)",
            value=True,
            key="show_unclassified_toggle",
            help=(
                "Toggles the green Unclassified underlay in the dashboard overlay and "
                "in the 🎨 Click-to-Reclassify canvas."
            ),
        )

        air_opacity = st.slider(
            "Air Bubbles Opacity",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.05,
            help="Transparency level for air bubbles overlay layer (0.0=fully transparent, 1.0=fully opaque).",
        )

        fat_opacity = st.slider(
            "Fat Particles Opacity",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.05,
            help="Transparency level for fat particles overlay layer (0.0=fully transparent, 1.0=fully opaque).",
        )

        adsorbed_opacity = st.slider(
            "Adsorbed Fat Opacity",
            min_value=0.0,
            max_value=1.0,
            value=0.45,
            step=0.05,
            help="Transparency level for adsorbed fat particles on bubble walls (0.0=fully transparent, 1.0=fully opaque).",
        )

        z_order = st.radio(
            "Z-Order (Layering)",
            options=["Fat over Air", "Air over Fat"],
            index=0,
            help="Layering priority: 'Fat over Air' renders fat particles on top of air bubbles; 'Air over Fat' renders air bubbles on top.",
        )

    # Universal for all sample types (Foam / Emulsion / Whipped Emulsion)
    show_labels = st.checkbox(
        "🔢 Show Particle ID Numbers",
        value=not is_self_shaping_mode,
        key="show_particle_labels_toggle",
        help="Uncheck to hide ID numbers and get a clean color-coded phase distribution map for publications/reports."
    )

    st.markdown("**📏 Burn-in Scale Bar (Image Export)**")
    draw_scale_bar = st.checkbox("Draw Scale Bar on Images", value=False)

    if draw_scale_bar:
        col_sb1, col_sb2, col_sb3 = st.columns([1.2, 1.2, 1.0])
        with col_sb1:
            sb_length = st.number_input("Length (µm)", min_value=0.1, max_value=5000.0, value=10.0, step=1.0)
        with col_sb2:
            sb_color = st.selectbox("Color", ["White", "Black", "Yellow", "Red"], index=0)
        with col_sb3:
            sb_thick = st.slider("Thickness", min_value=1, max_value=10, value=3)

    # ── ❓ Quick SOP, Docs & Updates (Documentation Hub entry point, v2.0.1) ──
    # Deliberately the LAST sidebar block: it is reachable from every tab and it
    # always reflects the modality selected in Section 0.  The two download
    # buttons serve the curated Word files from ``docs/`` (a missing or stale one
    # is generated from its Markdown twin on the spot), the viewer button opens
    # the wide "📚 SOP & Methodology" modal, and the final button fast-forwards a
    # USB-drive copy of the project from ``origin/main``.
    st.divider()
    quick_docs_status = st.empty()
    # One-shot confirmation that the zero-touch boot updater moved this PC to a
    # newer build (set by the startup block, consumed exactly once here).
    auto_update_notice = st.session_state.pop("_auto_update_notice", None)
    if auto_update_notice:
        with quick_docs_status.container():
            st.success(auto_update_notice)
    pending_git_report = st.session_state.pop("_git_pull_report", None)
    if pending_git_report:
        with quick_docs_status.container():
            render_git_pull_report(pending_git_report)

    with st.expander("❓ Quick SOP, Docs & Updates", expanded=False):
        active_doc_modality = normalize_document_modality(imaging_mode)
        st.caption(
            f"Active modality: **{DOC_MODALITY_LABELS.get(active_doc_modality, active_doc_modality)}** "
            f"— served from `docs/` and versioned in Git."
        )
        render_document_download_buttons(active_doc_modality, "sidebar_quick_docs")

        if st.button(
            "📖 Open Interactive SOP & Methodology",
            use_container_width=True,
            key="sidebar_open_sop_hub_btn",
            help=(
                "Opens the full SOP and Methodology of the active modality in a "
                "wide viewer with native LaTeX equations."
            ),
        ):
            if render_sop_methodology_dialog is not None:
                render_sop_methodology_dialog(active_doc_modality)
            else:
                # No ``st.dialog`` in this Streamlit release: ask the navigation
                # bar (rendered further down) to switch to the Hub tab. The
                # request is only honoured when that tab exists.
                st.session_state["_pending_navigation_tab"] = SOP_HUB_TAB_LABEL
                st.rerun()

        st.divider()
        st.caption(
            "🔄 **One-click update** — fast-forwards this folder (code, SOPs and "
            "Methodology files) from `origin/main`. Offline machines are unaffected."
        )
        if st.button(
            "🔄 Check for Updates (Git Pull)",
            use_container_width=True,
            key="sidebar_git_pull_btn",
            help=(
                f"Runs `git pull --ff-only origin main` in `{PHASEPIX_REPO_DIR.name}/` "
                f"with a {GIT_PULL_TIMEOUT_S} s timeout; local changes are never discarded."
            ),
        ):
            with st.spinner("Checking origin/main..."):
                git_pull_result = run_git_pull()
            st.session_state["_git_pull_report"] = git_pull_result
            st.rerun()


# ---------------- MAIN APPLICATION DISPLAY ----------------
if is_light_mode and is_self_shaping_mode:
    st.title("PhasePix: Quantitative Light Microscopy Emulsion Analyzer")
    st.markdown(
        "Automated brightfield geometric morphometry, vertex-preserving 5-class shape classification (Spheres, Triangles, Rods, Quadrilaterals, Polygons), and phase-resolved size analytics."
    )
elif is_light_mode:
    st.title("PhasePix: Quantitative Light Microscopy Emulsion Analyzer")
    st.markdown(
        "Automated brightfield & crystallized fat droplet segmentation, granulometry ($D[3,2], D[4,3]$), and coalescence network analytics."
    )
elif is_clsm_mode:
    st.title("PhasePix: Quantitative Confocal Fluorescence Analyzer")
    st.markdown(
        "Multi-channel CLSM segmentation with preserved RGB colour data, objective-preset calibration, and granulometry ($D[3,2], D[4,3]$) of fluorescent phases."
    )
else:
    st.title("PhasePix: Quantitative SEM Microstructure Analyzer")
    st.markdown(
        "High-throughput segmentation of SEM phases using Cellpose deep learning with instant phase sorting and size distribution."
    )

if image_bytes is None:
    st.info("👆 Please select an image from the 'images/' folder or upload one via the sidebar to begin analysis.")
    # The Documentation Hub needs no segmentation data, so it stays fully usable
    # before any micrograph is selected: the reader, the downloads and the LaTeX
    # formula bank are rendered directly here (they also live in their own tab
    # once an image is loaded).
    render_sop_methodology_tab(imaging_mode)
else:
    clean_stem = Path(image_name).stem

    # Single-phase Emulsion (incl. Light Microscopy) hides all air-bubble /
    # adsorbed-fat UI controls, since those phases cannot exist in this mode.
    is_emulsion_ui = (sample_type == "Emulsion") or is_light_mode

    # ⏱️ Runtime profiler (v1.7.8): stage 1/4 — image decoding & cropping.
    pipeline_timing = pipeline_timing_template()
    _stage_started = time.perf_counter()

    # 1. Decode original full micrograph. CLSM acquisitions are often
    #    multi-channel RGB stacks, so the colour frame is kept for rendering
    #    while every quantitative stage runs on its luminance projection
    #    (single 2D intensity plane, identical maths to SEM / Light modes).
    clsm_color_img: Optional[np.ndarray] = None
    if is_clsm_mode:
        clsm_color_img = decode_image_rgb_bytes(image_bytes)
        original_img = (
            clsm_color_img
            if clsm_color_img.ndim == 2
            else to_grayscale_2d(clsm_color_img)
        )
    else:
        original_img = decode_image_bytes(image_bytes)
    img_h, img_w = original_img.shape[:2]

    # Guard against invalid footer height exceeding image bounds
    effective_footer = footer_height
    if effective_footer >= img_h:
        st.error(
            f"Footer Height ({effective_footer}px) cannot exceed total image height ({img_h}px). Footer exclusion disabled."
        )
        effective_footer = 0

    # Cropping: Prepare analysis image excluding bottom information banner AFTER scale detection
    analysis_img = (
        original_img[:-effective_footer, :]
        if effective_footer > 0
        else original_img
    )
    pipeline_timing["decode"] = time.perf_counter() - _stage_started
    # ⏱️ Stage 2/4 — AI segmentation (Cellpose single/two-pass + bubble deep-scan).
    _stage_started = time.perf_counter()

    # 2. Run / Retrieve cached Cellpose segmentation on cropped analysis_img
    #    Mode selection controls which detector(s) fire:
    #      • Emulsion / None          → standard Cellpose (fat-optimised diameter)
    #      • Foam / Air Bubbles Only  → segment_air_bubbles_auto only
    #      • Two-Pass                 → air pass first, then fat pass; results merged

    _is_air_only = (
        sample_type == "Foam"
        or detection_focus == "🫧 Air Bubbles Only (Fast & Precise)"
    )
    _is_two_pass = (detection_focus == "🫧+🟠 Both Air Bubbles & Fat Particles (Two-Pass)")

    air_masks: Optional[np.ndarray] = None
    filtered_air_masks: Optional[np.ndarray] = None
    _air_df_pass: pd.DataFrame = pd.DataFrame()

    # Additive persistent storage for manually drawn objects (read globally for bubble mask building)
    manual_items_key = f"saved_manual_items_{image_name}"
    if manual_items_key not in st.session_state:
        st.session_state[manual_items_key] = []
    saved_manual_items = st.session_state.get(manual_items_key, [])
    active_excl = set(st.session_state.get("interactive_excluded_ids", set()))
    confirmed_air_ids = set()
    manual_air_ids = set()
    combined_bubble_mask = np.zeros(analysis_img.shape[:2], dtype=bool)
    # Pickering corona rim band, recomputed once the bubble mask is final ("3d").
    corona_px = 0
    corona_bubble_mask = combined_bubble_mask
    manual_air_canvas = _rasterize_manual_air_bubbles(
        saved_manual_items,
        analysis_img.shape[:2],
        st.session_state.get("manual_phase_overrides", {}),
    )

    def compute_cumulative_bubble_mask(auto_air_layer: Optional[np.ndarray]) -> np.ndarray:
        """
        Build cumulative binary mask of all confirmed air bubbles.
        Combines:
        1. Binary mask of confirmed automatically detected bubbles (LUT gather, no
           ``np.isin`` sorting pass): if auto_air_layer is not None and confirmed_air_ids:
               c_mask = c_mask | (_lut_label_filter(auto_air_layer, confirmed_air_ids) > 0)
        2. Filled polygon masks of active manual objects from saved_manual_items marked
           as 'air_bubbles' via cv2.fillPoly.
        If no confirmed auto air bubbles and no manual air bubbles, mask is completely False.
        """
        c_mask = np.zeros(analysis_img.shape[:2], dtype=bool)
        if auto_air_layer is not None and confirmed_air_ids:
            c_mask = c_mask | (_lut_label_filter(auto_air_layer, confirmed_air_ids, keep=True) > 0)

        cur_saved = st.session_state.get(manual_items_key, [])
        if cur_saved:
            manual_layer = np.zeros(analysis_img.shape[:2], dtype=np.uint8)
            overrides = st.session_state.get("manual_phase_overrides", {})
            has_manual = False
            for itm in cur_saved:
                m_id = itm.get("id")
                if m_id in active_excl:
                    continue
                m_phase = str(overrides.get(m_id, itm.get("assigned_class", "air_bubbles"))).lower()
                if m_phase == "air_bubbles":
                    pts = np.asarray(itm.get("polygon", {}).get("points", []), dtype=np.float32)
                    if len(pts) >= 3:
                        pts_int = np.round(pts).astype(np.int32)
                        cv2.fillPoly(manual_layer, [pts_int], 1)
                        has_manual = True
            if has_manual:
                c_mask = c_mask | (manual_layer > 0)
        return c_mask

    if model_type == "Custom Model File..." and not custom_model_path:
        st.warning("⚠️ Please upload a custom .pth model file in the sidebar to run segmentation.")
        masks = np.zeros(analysis_img.shape[:2], dtype=np.int32)
        _air_df_pass = pd.DataFrame()
    elif _is_air_only:
        # ── Air Bubbles Only / Foam ───────────────────────────────────────────
        min_air_px = float(min_air_size) / float(pixel_to_um_ratio) if pixel_to_um_ratio > 0 else 20.0
        max_air_px = float(max_air_size) / float(pixel_to_um_ratio) if pixel_to_um_ratio > 0 else 200.0
        masks = cached_segment_air_bubbles_auto(
            image=analysis_img,
            min_diam_px=min_air_px,
            max_diam_px=max_air_px,
            model_type=model_type,
            custom_model_path=custom_model_path,
            flow_threshold=float(flow_threshold),
            cellprob_threshold=float(cellprob_threshold),
        )
        air_masks = masks
        if masks is not None and np.any(masks > 0):
            _air_df_raw = cached_extract_metrics(
                original_image=analysis_img,
                mask=masks,
                pixel_to_um_ratio=pixel_to_um_ratio,
            )
            if not _air_df_raw.empty:
                _in_air = (
                    (_air_df_raw["diameter_um"] >= float(min_air_size))
                    & (_air_df_raw["diameter_um"] <= float(max_air_size))
                    & (_air_df_raw["circularity"] >= float(air_min_circularity))
                )
                _air_df_pass = _air_df_raw[_in_air].copy()
                _air_df_pass["phase_class"] = "air_bubbles"
                confirmed_air_ids = set(_air_df_pass[~_air_df_pass["id"].isin(active_excl)]["id"].tolist())
            else:
                _air_df_pass = pd.DataFrame()
        else:
            _air_df_pass = pd.DataFrame()

        # Pass 1 cleanup: no air bubble may live inside a bigger air bubble/manual bubble
        (
            _air_df_pass,
            air_masks,
            _air_occupied,
        ) = cached_remove_nested_matryoshka_masks(
            _air_df_pass,
            air_masks,
            prior_occupied=manual_air_canvas,
            overlap_thresh=0.50,
        )
        masks = air_masks
        confirmed_air_ids = (
            set(
                _air_df_pass[~_air_df_pass["id"].isin(active_excl)]["id"].tolist()
            )
            if not _air_df_pass.empty
            else set()
        )
        combined_bubble_mask = compute_cumulative_bubble_mask(air_masks)
    elif _is_two_pass:
        # ── Two-Pass: air first, fat second ──────────────────────────────────
        min_air_px = float(min_air_size) / float(pixel_to_um_ratio) if pixel_to_um_ratio > 0 else 20.0
        max_air_px = float(max_air_size) / float(pixel_to_um_ratio) if pixel_to_um_ratio > 0 else 200.0
        with st.spinner("🫧 Pass 1/2 — Detecting air bubbles (multi-scale + dark crater)..."):
            air_masks = cached_segment_air_bubbles_auto(
                image=analysis_img,
                min_diam_px=min_air_px,
                max_diam_px=max_air_px,
                model_type=model_type,
                custom_model_path=custom_model_path,
                flow_threshold=float(flow_threshold),
                cellprob_threshold=float(cellprob_threshold),
            )
        # Extract air metrics immediately so we can label them 'air_bubbles'
        _air_df_raw = cached_extract_metrics(
            original_image=analysis_img,
            mask=air_masks,
            pixel_to_um_ratio=pixel_to_um_ratio,
        )
        if not _air_df_raw.empty:
            _in_air = (
                (_air_df_raw["diameter_um"] >= float(min_air_size))
                & (_air_df_raw["diameter_um"] <= float(max_air_size))
                & (_air_df_raw["circularity"] >= float(air_min_circularity))
            )
            _air_df_pass = _air_df_raw[_in_air].copy()
            _air_df_pass["phase_class"] = "air_bubbles"
            confirmed_air_ids = set(_air_df_pass[~_air_df_pass["id"].isin(active_excl)]["id"].tolist())
        else:
            _air_df_pass = pd.DataFrame()

        # Pass 1 cleanup: air_masks and _air_df_pass must contain no nested bubbles
        (
            _air_df_pass,
            air_masks,
            _air_occupied,
        ) = cached_remove_nested_matryoshka_masks(
            _air_df_pass,
            air_masks,
            prior_occupied=manual_air_canvas,
            overlap_thresh=0.50,
        )
        confirmed_air_ids = (
            set(
                _air_df_pass[~_air_df_pass["id"].isin(active_excl)]["id"].tolist()
            )
            if not _air_df_pass.empty
            else set()
        )

        # Build cumulative bubble mask (Rule 1): combines automated air_masks > 0 and ALL manual air_bubbles
        combined_bubble_mask = compute_cumulative_bubble_mask(air_masks)

        # Fat pass: optimise diameter for small globules
        fat_eff_diameter = float(np.clip(
            (float(min_fat_size) * 1.25) / float(pixel_to_um_ratio) if pixel_to_um_ratio > 0 else 25.0,
            15.0, 45.0,
        ))
        with st.spinner("🟠 Pass 2/2 — Detecting fat particles..."):
            masks = cached_segmentation(
                image=analysis_img,
                model_name=model_type,
                custom_model_path=custom_model_path,
                diameter=fat_eff_diameter,
                flow_threshold=float(flow_threshold),
                cellprob_threshold=float(cellprob_threshold),
                enable_clahe=enable_clahe,
            )

        # Shift fat mask labels so fat and air IDs never collide and stay strictly positive (> 0)
        fat_id_offset = int(air_masks.max()) + 100 if air_masks is not None else 100
        masks = np.where(masks > 0, masks + fat_id_offset, 0).astype(np.int32)

        # Pass 3: Deep-scan for hidden fat globules inside bubble craters (including manual bubbles)
        if enable_deepscan and np.any(combined_bubble_mask):
            min_fat_px = float(min_fat_size) / float(pixel_to_um_ratio) if pixel_to_um_ratio > 0 else 4.0
            max_fat_px = float(max_fat_size) / float(pixel_to_um_ratio) if pixel_to_um_ratio > 0 else 50.0
            with st.spinner("🔬 Pass 3/3 — Deep-scanning bubble craters for hidden fat globules..."):
                masks = cached_segment_fat_in_bubbles_deepscan(
                    image=analysis_img,
                    bubble_region_mask=combined_bubble_mask.astype(np.int32),
                    base_fat_masks=masks,
                    min_fat_px=min_fat_px,
                    max_fat_px=max_fat_px,
                    model_type=model_type,
                    custom_model_path=custom_model_path,
                    flow_threshold=float(flow_threshold),
                    cellprob_threshold=-2.0,
                )
    elif is_clsm_mode:
        # ── Confocal Fluorescence: silica microspheres (all 3 CLSM file types) ──
        # The colour stack is passed through untouched so the composite mode can
        # use the green matrix + magenta shell channels; c1/c0 exports reach the
        # same entry point as a single plane and are routed by auto-detection.
        if clsm_color_img is not None:
            clsm_seg_source = (
                clsm_color_img[:-effective_footer, :]
                if effective_footer > 0
                else clsm_color_img
            )
        else:
            clsm_seg_source = analysis_img
        with st.spinner("🔦 Segmenting silica microspheres (CLSM)..."):
            masks = cached_segment_clsm_microspheres(
                image=clsm_seg_source,
                base_diameter_px=float(eff_diameter),
                channel_mode=str(clsm_channel_mode or "auto"),
                model_name=model_type,
                custom_model_path=custom_model_path,
                flow_threshold=float(flow_threshold),
                cellprob_threshold=float(cellprob_threshold),
                enable_clahe=enable_clahe,
            )
        _air_df_pass = pd.DataFrame()
        air_masks = None
        combined_bubble_mask = compute_cumulative_bubble_mask(None)
    else:
        # ── Standard single-pass (Emulsion) ──────────────────────────────────
        with st.spinner("Executing AI particle segmentation..."):
            if is_light_mode and is_self_shaping_mode:
                masks = cached_segment_self_shaping_hybrid(
                    image=analysis_img,
                    base_diameter_px=eff_diameter,
                    model_name=model_type,
                    custom_model_path=custom_model_path,
                    flow_threshold=float(flow_threshold),
                    cellprob_threshold=float(cellprob_threshold),
                    enable_clahe=enable_clahe,
                )
            elif is_light_mode and is_crystallized_mode and enable_multiscale_crystal:
                # Two-scale hierarchical pass: intact large crystallized globules +
                # small droplets, merged with shard rejection.
                masks = cached_segment_crystallized_multiscale(
                    image=analysis_img,
                    base_diameter_px=eff_diameter,
                    model_name=model_type,
                    custom_model_path=custom_model_path,
                    flow_threshold=float(flow_threshold),
                    cellprob_threshold=float(cellprob_threshold),
                    enable_clahe=enable_clahe,
                    smooth_strength=int(crystal_smooth_strength),
                    invert_brightfield=bool(invert_brightfield),
                )
            else:
                seg_input = analysis_img.copy()
                if is_light_mode and is_crystallized_mode and crystal_smooth_strength > 0:
                    from cellpose_model import smooth_internal_crystals
                    seg_input = smooth_internal_crystals(
                        seg_input, strength=int(crystal_smooth_strength)
                    )
                if is_light_mode and invert_brightfield:
                    seg_input = cv2.bitwise_not(seg_input)

                masks = cached_segmentation(
                    image=seg_input,
                    model_name=model_type,
                    custom_model_path=custom_model_path,
                    diameter=eff_diameter,
                    flow_threshold=float(flow_threshold),
                    cellprob_threshold=float(cellprob_threshold),
                    enable_clahe=enable_clahe,
                    # v1.8.8: Light Microscopy requests span 7-220 px, so the diameter is
                    # clamped to 28-45 px (no Cellpose upscaling) and the frame capped at
                    # 1024 px -- one pass stays at ~1 Mpx (single-digit seconds).  SEM
                    # keeps v1.8.5.
                    allow_downscale=bool(is_light_mode),
                )
        _air_df_pass = pd.DataFrame()
        air_masks = None
        combined_bubble_mask = compute_cumulative_bubble_mask(None)

    # Ensure manual air bubbles are included for all modes
    combined_bubble_mask = compute_cumulative_bubble_mask(air_masks)
    pipeline_timing["ai"] = time.perf_counter() - _stage_started
    # ⏱️ Stage 3/4 — metrics extraction, matryoshka pruning & phase classification.
    _stage_started = time.perf_counter()

    # 3. Extract morphological and photometric metrics on analysis_img
    raw_df = cached_extract_metrics(
        original_image=analysis_img,
        mask=masks,
        pixel_to_um_ratio=pixel_to_um_ratio,
    )

    # 3b. Reject nested "matryoshka" double detections (small objects inside bigger ones).
    #     The occupied canvas stores hole-filled footprints, so a smaller detection sitting
    #     inside the hole of a donut-shaped parent is correctly flagged as an artifact.
    #     Delegated to the memoised helper: one cv2.findContours + fill pass per particle
    #     must never be repeated just because a slider or tab changed.
    if not raw_df.empty and masks is not None and np.any(masks > 0):
        raw_df, masks = cached_prune_nested_auto_objects(
            raw_df,
            masks,
            overlap_thresh=0.60,
        )

    if is_self_shaping_mode and not raw_df.empty and masks is not None and np.any(masks > 0):
        _ss_desc_df = cached_compute_shape_descriptors(
            mask=masks,
            pixel_to_um_ratio=float(pixel_to_um_ratio),
            raw_img=analysis_img,
            schema_version=CURRENT_FEATURE_SCHEMA,
        )
        if not _ss_desc_df.empty and any(c not in _ss_desc_df.columns for c in SHAPE_DESCRIPTOR_COLUMNS):
            _ss_desc_df = compute_shape_descriptors(
                mask=masks,
                pixel_to_um_ratio=float(pixel_to_um_ratio),
                raw_img=analysis_img,
            )
        if not _ss_desc_df.empty:
            raw_df = raw_df.merge(_ss_desc_df, on="id", how="left")

    # 3c. Two-Pass safety net: Pass 2 (fat detector) must never recreate air bubbles.
    #     Any auto Pass-2 object larger than max_fat_size that overlaps the cumulative
    #     bubble mask by >=35% of its own area is a duplicate of the bubble floor.
    if (
        _is_two_pass
        and not raw_df.empty
        and masks is not None
        and np.any(combined_bubble_mask)
    ):
        bubble_binary = combined_bubble_mask.astype(bool)
        pass2_rejected_ids = set()
        masks_int = (
            masks if np.issubdtype(masks.dtype, np.integer) else masks.astype(np.int32)
        )
        try:
            pass2_slices = find_objects(masks_int)
        except Exception:
            pass2_slices = None

        # Only oversized Pass-2 leftovers are candidates: filtering the frame up front
        # keeps the Python loop over a handful of rows instead of thousands.
        pass2_candidates = raw_df[
            (raw_df["id"] < 10000) & (raw_df["diameter_um"] > float(max_fat_size))
        ]
        for _, row in pass2_candidates.iterrows():
            obj_id = int(row["id"])
            sl = None
            if pass2_slices is not None and 0 < obj_id <= len(pass2_slices):
                sl = pass2_slices[obj_id - 1]
            if sl is None:
                full_mask = masks_int == obj_id
                if not np.any(full_mask):
                    continue
                ys, xs = np.nonzero(full_mask)
                sl = (
                    slice(int(ys.min()), int(ys.max()) + 1),
                    slice(int(xs.min()), int(xs.max()) + 1),
                )
            local = masks_int[sl] == obj_id
            local_area = float(np.count_nonzero(local))
            if local_area <= 0:
                continue
            overlap_area = float(np.count_nonzero(local & bubble_binary[sl]))
            if overlap_area / local_area >= 0.35:
                pass2_rejected_ids.add(obj_id)

        if pass2_rejected_ids:
            raw_df = (
                raw_df[~raw_df["id"].isin(pass2_rejected_ids)]
                .copy()
                .reset_index(drop=True)
            )
            masks = _lut_label_filter(masks, pass2_rejected_ids, keep=False)

    # Re-synchronize manual objects with current spatial calibration
    saved_manual_items = st.session_state.get(manual_items_key, [])
    manual_metrics_rows = []
    manual_polys = []
    for item in saved_manual_items:
        m = dict(item["metrics"])
        area_px = m.get("area_px")
        if area_px is not None and area_px > 0:
            m["area_um2"] = float(area_px) * (float(pixel_to_um_ratio) ** 2)
            m["diameter_um"] = (
                math.sqrt(4.0 * m["area_um2"] / math.pi) if m["area_um2"] > 0 else 0.0
            )
        if m.get("rot_length_px"):
            m["rot_length_um"] = float(m["rot_length_px"]) * float(pixel_to_um_ratio)
        if m.get("rot_width_px"):
            m["rot_width_um"] = float(m["rot_width_px"]) * float(pixel_to_um_ratio)
        manual_metrics_rows.append(m)
        manual_polys.append(item["polygon"])

    st.session_state["manual_objects_list"] = manual_metrics_rows
    st.session_state["manual_polygons_list"] = manual_polys

    # Add manual objects directly into raw_df as new rows (no deletion of existing masks)
    if manual_metrics_rows:
        manual_df = pd.DataFrame(manual_metrics_rows)
        raw_df = pd.concat([raw_df, manual_df], ignore_index=True)

    # Refresh cumulative bubble mask to ensure all latest manual items are integrated (Rule 1)
    combined_bubble_mask = compute_cumulative_bubble_mask(air_masks)

    # 3d. Pickering corona rim band (SEM Whipped Emulsion only).
    #     Corona globules straddle the interface, so the segmented air contour often
    #     follows their inner edge and their centroid lands a few px OUTSIDE the
    #     bubble mask. Legitimate globules are therefore captured on a dilated band
    #     instead of being demoted to matrix fat. The 2 px floor absorbs the
    #     anti-aliased contour edge even at a 0.0 µm capture distance.
    if not is_light_mode and corona_capture_um >= 0.0 and sample_type == "Whipped Emulsion":
        corona_px = max(
            CORONA_PX_FLOOR,
            int(round(float(corona_capture_um) / max(float(pixel_to_um_ratio), 1e-6))),
        )
    else:
        corona_px = 0
    corona_bubble_mask = _dilate_bubble_mask(combined_bubble_mask, corona_px)

    # 👑 Corona shape gate (Sidebar Section 5). Read from the widget state so the value
    # is always available, even when the control itself is hidden by the active
    # modality (Light microscopy / Emulsion / Foam keep their stored Whipped recipe).
    corona_min_circularity = float(
        st.session_state.get("sem_corona_circ_slider", CORONA_MIN_CIRCULARITY_DEFAULT)
    )

    # 4. Spatial Phase Filtering & Classification (Colloid Chemistry Rules)
    # Self-Shaping Emulsion retains elongated rods and sharp triangles (low circularity),
    # so its solidity & geometry gates are evaluated inside classify_self_shaping_morphologies.
    partial_ids = set()
    if is_self_shaping_mode:
        filtered_df = raw_df.copy()
        filtered_masks = masks.copy()
        in_bubble_vec = pd.Series(dtype=bool)
    elif not raw_df.empty:
        overrides_dict = st.session_state.get("manual_phase_overrides", {})
        manual_air_ids = set()
        for item in saved_manual_items:
            m_id = item.get("id")
            if m_id in active_excl:
                continue
            m_phase = str(overrides_dict.get(m_id, item.get("assigned_class", "air_bubbles"))).lower()
            if m_phase == "air_bubbles":
                manual_air_ids.add(m_id)

        all_air_ids = confirmed_air_ids | manual_air_ids

        # Rule 2: Coordinate centroid (centroid_x, centroid_y) of each automated object (id < 10000)
        # is tested against cumulative bubble mask (combined_bubble_mask).
        # Fully vectorised: a row-wise DataFrame.apply() costs ~100x more than a single
        # fancy-index gather into the boolean bubble mask.
        if combined_bubble_mask.any() and not raw_df.empty:
            cx_arr = np.clip(
                np.rint(raw_df["centroid_x"].to_numpy(dtype=float)).astype(np.intp),
                0,
                combined_bubble_mask.shape[1] - 1,
            )
            cy_arr = np.clip(
                np.rint(raw_df["centroid_y"].to_numpy(dtype=float)).astype(np.intp),
                0,
                combined_bubble_mask.shape[0] - 1,
            )
            # Corona band: a globule on the rim is accepted when its centroid sits in
            # the dilated band OR >= 15 % of its own area overlaps that band.
            corona_flags = _corona_rim_flags(raw_df, masks, corona_bubble_mask)
            in_bub = (
                combined_bubble_mask[cy_arr, cx_arr] | corona_flags
            ) & (~raw_df["id"].isin(all_air_ids).to_numpy())
            in_bubble_vec = pd.Series(in_bub, index=raw_df.index)
        else:
            in_bubble_vec = pd.Series(False, index=raw_df.index)

        raw_df["in_bubble"] = in_bubble_vec

        is_manual = raw_df["id"] >= 10000
        is_auto = raw_df["id"] < 10000
        is_air_bubble_obj = raw_df["id"].isin(all_air_ids)

        in_fat_size_range = (
            (raw_df["diameter_um"] >= float(min_fat_size))
            & (raw_df["diameter_um"] <= float(max_fat_size))
        )
        in_air_size_range = (
            (raw_df["diameter_um"] >= float(min_air_size))
            & (raw_df["diameter_um"] <= float(max_air_size))
        )

        # Rule 3 & Rule 4:
        # If the centroid of an automated object lies inside the cumulative bubble mask,
        # its size falls into fat range [min_fat_size, max_fat_size], and its circularity >= ads_min_circularity,
        # it is identified as adsorbed fat.
        is_partial = (
            is_auto
            & (~is_air_bubble_obj)
            & in_bubble_vec
            & in_fat_size_range
            & (raw_df["circularity"] >= float(ads_min_circularity))
        )
        partial_ids = set(raw_df.loc[is_partial, "id"].tolist())

        # Outside bubbles: standard shape filtering by circularity threshold.
        # Light Microscopy additionally enforces a convexity (solidity) gate for
        # fat-range objects, which rejects crescent shards and inter-droplet wedges.
        # v1.8.7: small discrete droplets (< 20 px) get a pixel-grid relief on both
        # gates, because rasterising a round 8-22 px droplet already costs it several
        # hundredths of circularity/solidity (see ``small_droplet_shape_gates``).
        # v2.0: CLSM microspheres are 5-20 px objects too, so they receive the same
        # pixel-grid relief.
        circ_gate, solidity_gate = small_droplet_shape_gates(
            raw_df["diameter_um"] if "diameter_um" in raw_df.columns else pd.Series(dtype=float),
            pixel_to_um_ratio,
            fat_min_circularity,
            fat_min_solidity,
            bool(is_light_mode or is_clsm_mode),
        )
        if is_light_mode and float(fat_min_solidity) > 0 and "solidity" in raw_df.columns:
            solidity_ok = np.where(
                in_fat_size_range,
                raw_df["solidity"].to_numpy() >= solidity_gate,
                True,
            )
        else:
            solidity_ok = True

        circ_ok_outside = np.where(
            in_fat_size_range,
            (raw_df["circularity"].to_numpy() >= circ_gate) & solidity_ok,
            np.where(
                in_air_size_range,
                raw_df["circularity"] >= float(air_min_circularity),
                raw_df["circularity"].to_numpy() >= circ_gate,
            ),
        )

        circ_ok = np.where(
            is_manual,
            True,
            np.where(
                is_partial,
                True,  # Adsorbed fat inside bubbles that meets ads_min_circularity passes
                np.where(
                    is_air_bubble_obj,
                    raw_df["circularity"] >= float(air_min_circularity),
                    circ_ok_outside,
                ),
            ),
        )

        filtered_df = raw_df[circ_ok].copy().reset_index(drop=True)
        valid_ids = set(filtered_df["id"].tolist())
        # Zero out rejected object IDs from segmentation mask (non-destructive copy)
        filtered_masks = _lut_label_filter(masks, valid_ids, keep=True)
    else:
        filtered_df = raw_df.copy()
        filtered_masks = masks.copy()
        partial_ids = set()
        in_bubble_vec = pd.Series(dtype=bool)

    # 5. Exclude particle IDs via interactive table deletions only
    if "interactive_excluded_ids" not in st.session_state:
        st.session_state["interactive_excluded_ids"] = set()
    if st.session_state.get("active_image_name") != image_name:
        st.session_state["active_image_name"] = image_name
        st.session_state["interactive_excluded_ids"] = set()

    active_excluded_ids = set(st.session_state.get("interactive_excluded_ids", set()))

    if active_excluded_ids:
        if not filtered_df.empty:
            filtered_df = filtered_df[~filtered_df["id"].isin(active_excluded_ids)].copy().reset_index(drop=True)
        # Zero out excluded IDs in mask array
        filtered_masks = _lut_label_filter(filtered_masks, active_excluded_ids, keep=False)

    # Filter air pass masks and dataframe in Two-Pass mode
    if _is_two_pass and air_masks is not None and not _air_df_pass.empty:
        valid_air_ids = set(_air_df_pass["id"].tolist()) - active_excluded_ids
        _air_df_pass = _air_df_pass[_air_df_pass["id"].isin(valid_air_ids)].copy()
        filtered_air_masks = _lut_label_filter(air_masks, valid_air_ids, keep=True)
    else:
        filtered_air_masks = None

    # 6. Track classification-parameter changes to clear sticky data_editor / overrides
    #    v1.8.8: the AI segmentation parameters are part of this tuple too.  Changing
    #    "🎯 Typical Droplet Diameter for AI (µm)" (or the crystal smoothing / multi-scale
    #    toggles) produces a mask with *different object ids*, so the sticky
    #    ``particle_data_editor*`` state and the stale ``manual_phase_overrides`` pointed
    #    at ids that no longer exist -- the yellow/orange droplet overlay silently
    #    disappeared until a browser refresh.  Listing them here forces that exact run to
    #    rebuild the editor state and re-seed the overlays.
    current_seg_or_range_params = (
        sample_type,
        float(min_air_size),
        float(max_air_size),
        float(min_fat_size),
        float(max_fat_size),
        str(overlap_priority),
        str(out_of_range_handling),
        round(float(eff_diameter), 1) if eff_diameter else 0.0,
        int(crystal_smooth_strength),
        bool(enable_multiscale_crystal),
        # Switching the CLSM optical mode / circularity gate produces a mask with
        # different object ids, so the sticky editor state must be rebuilt.
        str(clsm_channel_mode or ""),
        round(float(fat_min_circularity), 3) if is_clsm_mode else 0.0,
        str(emulsion_profile),
    )
    current_ss_threshold_params = (
        (
            str(ss_engine_mode),
            str(ss_selected_model_path or ""),
            round(float(ss_ml_min_conf), 3),
            int(ss_min_px),
            round(float(ss_rod_ar), 3),
            round(float(ss_tri_min), 3),
            round(float(ss_quad_min), 3),
            round(float(ss_min_solidity), 3),
        )
        if is_self_shaping_mode
        else ()
    )
    _seg_id_params = (
        sample_type,
        round(float(eff_diameter), 1) if eff_diameter else 0.0,
        int(crystal_smooth_strength),
        bool(enable_multiscale_crystal),
        str(clsm_channel_mode or ""),
        str(emulsion_profile),
    )
    _seg_changed = st.session_state.get("last_class_params") != current_seg_or_range_params
    _ss_id_seg_changed = st.session_state.get("last_ss_id_seg_params") != _seg_id_params
    _ss_thresh_changed = st.session_state.get("last_ss_thresh_params") != current_ss_threshold_params
    if _seg_changed or _ss_thresh_changed or st.session_state.pop("force_class_refresh", False):
        st.session_state["last_class_params"] = current_seg_or_range_params
        st.session_state["last_ss_id_seg_params"] = _seg_id_params
        st.session_state["last_ss_thresh_params"] = current_ss_threshold_params
        editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
        for k in editor_keys:
            del st.session_state[k]
        # In Self-Shaping mode, adjusting min/max size debris filters alone does
        # not regenerate segmentation IDs, so preserve auto-particle clicks.
        _clear_auto_overrides = _ss_id_seg_changed if is_self_shaping_mode else _seg_changed
        if _clear_auto_overrides:
            # Keep overrides belonging to explicitly saved manual objects; clear stale auto overrides
            _saved_mids = {
                int(it["id"])
                for it in st.session_state.get(manual_items_key, [])
                if isinstance(it, dict) and it.get("id") is not None
            }
            st.session_state["manual_phase_overrides"] = {
                k: v
                for k, v in (st.session_state.get("manual_phase_overrides") or {}).items()
                if int(k) in _saved_mids
            }
        st.session_state["particle_editor_rev"] = int(st.session_state.get("particle_editor_rev", 0)) + 1

    # 7. Classify objects into phases based on Sample Type & Size Ranges
    # CLSM analyses a single dispersed silica phase, so its in-range label is
    # ``"silica"`` - never ``"fat_particles"`` - and out-of-range objects stay
    # ``"Unclassified"``.
    _dispersed_phase = CLSM_PHASE_KEY if is_clsm_mode else "fat_particles"
    _active_ss_ml_bundle: Optional[dict] = None
    _active_ss_engine_label = "Rule-Based Physics + FFT (Zero-Shot)"
    if is_self_shaping_mode:
        if _ss_min_size_diag_slot is not None:
            _sub_diag = compute_sub_resolution_diagnostics(
                filtered_df,
                pixel_to_um_ratio=float(pixel_to_um_ratio),
                floor_px=8.0,
            )
            if _sub_diag["sub_floor_count"] == 0:
                _ss_min_size_diag_slot.caption(
                    "📊 Current image: **0** objects < 8 px."
                )
            else:
                _rod_note = (
                    f", {_sub_diag['tiny_rod_count']:,} tiny rods"
                    if _sub_diag["tiny_rod_count"] > 0
                    else ""
                )
                _ss_min_size_diag_slot.caption(
                    f"📊 Current image: **{_sub_diag['sub_floor_count']:,}** objects < 8 px "
                    f"(**{_sub_diag['irregular_sliver_pct']:.0f}%** irregular/unclassified slivers{_rod_note})"
                )
        if (
            ss_engine_mode.startswith("🧠")
            and ss_selected_model_path
            and Path(ss_selected_model_path).exists()
            and SHAPE_ML_AVAILABLE
        ):
            try:
                _ml_mtime = float(Path(ss_selected_model_path).stat().st_mtime)
                _active_ss_ml_bundle = get_cached_shape_ml_bundle(str(ss_selected_model_path), _ml_mtime)
                classified_df = predict_with_shape_model(
                    bundle=_active_ss_ml_bundle,
                    df=filtered_df,
                    min_size_um=float(min_fat_size),
                    max_size_um=float(max_fat_size),
                    pixel_to_um_ratio=float(pixel_to_um_ratio),
                    min_classify_px=8.0,
                    rod_min_ar=float(ss_rod_ar),
                    min_confidence=float(ss_ml_min_conf),
                )
                _active_ss_engine_label = f"Trained Lab ML Model ({_active_ss_ml_bundle.get('model_name', 'custom')})"
            except Exception as _ml_err:
                st.warning(f"Lab ML model fallback to Zero-Shot rules: {_ml_err}", icon="⚠️")
                _active_ss_ml_bundle = None
                classified_df = classify_self_shaping_morphologies(
                    filtered_df,
                    pixel_to_um_ratio=float(pixel_to_um_ratio),
                    min_size_um=float(min_fat_size),
                    max_size_um=float(max_fat_size),
                    min_classify_px=float(ss_min_px),
                    min_solidity=float(ss_min_solidity),
                    rod_min_ar=float(ss_rod_ar),
                    tri_min_triangularity=float(ss_tri_min),
                    quad_min_rectangularity=float(ss_quad_min),
                    per_shape_min_um=None,
                )
        else:
            classified_df = classify_self_shaping_morphologies(
                filtered_df,
                pixel_to_um_ratio=float(pixel_to_um_ratio),
                min_size_um=float(min_fat_size),
                max_size_um=float(max_fat_size),
                min_classify_px=float(ss_min_px),
                min_solidity=float(ss_min_solidity),
                rod_min_ar=float(ss_rod_ar),
                tri_min_triangularity=float(ss_tri_min),
                quad_min_rectangularity=float(ss_quad_min),
                per_shape_min_um=None,
            )
    elif sample_type == "Emulsion":
        classified_df = filtered_df.copy()
        if not classified_df.empty:
            in_fat = (
                (classified_df["diameter_um"] >= float(min_fat_size))
                & (classified_df["diameter_um"] <= float(max_fat_size))
            )
            oor = str(out_of_range_handling).lower()
            if is_clsm_mode:
                # A silica dispersion has no "fat" out-of-range policy: objects
                # outside the microsphere size window are simply Unclassified.
                oor_label = "Unclassified"
            else:
                oor_label = "fat_particles" if "fat" in oor else "Unclassified"
            classified_df["phase_class"] = np.where(in_fat, _dispersed_phase, oor_label)
        else:
            classified_df["phase_class"] = pd.Series(dtype=str)

    elif sample_type == "Foam" or _is_air_only:
        # Air Bubbles Only: strict size-range gate on air-bubble detector output
        classified_df = filtered_df.copy()
        if not classified_df.empty:
            in_air = (
                (classified_df["diameter_um"] >= float(min_air_size))
                & (classified_df["diameter_um"] <= float(max_air_size))
            )
            oor = str(out_of_range_handling).lower()
            oor_label = "air_bubbles" if "air" in oor else "Unclassified"
            classified_df["phase_class"] = np.where(in_air, "air_bubbles", oor_label)
        else:
            classified_df["phase_class"] = pd.Series(dtype=str)

    elif _is_two_pass:
        # Two-Pass: Pass 2 detects fat only — it may NEVER create 'air_bubbles'.
        # All air bubbles come from Pass 1 (_air_df_pass); Pass-2 objects outside the
        # fat size range are labelled 'Unclassified' (or fat if the user chose that).
        if not filtered_df.empty:
            in_fat_size_pass2 = (
                (filtered_df["diameter_um"] >= float(min_fat_size))
                & (filtered_df["diameter_um"] <= float(max_fat_size))
            )
            oor = str(out_of_range_handling).lower()
            oor_label = "fat_particles" if "fat" in oor else "Unclassified"
            fat_classified = filtered_df.copy()
            fat_classified["phase_class"] = np.where(
                in_fat_size_pass2, "fat_particles", oor_label
            )
        else:
            fat_classified = filtered_df.copy()
            fat_classified["phase_class"] = pd.Series(dtype=str)

        # Merge air and fat dataframes with positive IDs (fat IDs already offset by fat_id_offset)
        if not _air_df_pass.empty:
            classified_df = pd.concat(
                [_air_df_pass, fat_classified],
                ignore_index=True,
            )
        else:
            classified_df = fat_classified

    else:
        classified_df = classify_by_size(
            filtered_df,
            min_air_size=min_air_size,
            max_air_size=max_air_size,
            min_fat_size=min_fat_size,
            max_fat_size=max_fat_size,
            overlap_priority=overlap_priority,
            out_of_range_class=out_of_range_handling,
        )

    # Normalize phase_class naming to standard options ('air_bubbles', 'fat_particles', 'adsorbed_fat', 'Unclassified')
    if not classified_df.empty:
        classified_df["phase_class"] = classified_df["phase_class"].replace({
            "unclassified": "Unclassified",
            "partial_fat": "adsorbed_fat",
        })

    # Step 7 (After classify_by_size):
    # Rule 3 & Rule 4: Enforce 'adsorbed_fat' for all partial_ids inside bubbles, forbid outside
    if not classified_df.empty and not is_self_shaping_mode:
        if "in_bubble" not in classified_df.columns:
            # Recompute in_bubble if not already attached (vectorised centroid gather)
            cx_arr = np.clip(
                np.rint(classified_df["centroid_x"].to_numpy(dtype=float)).astype(np.intp),
                0,
                combined_bubble_mask.shape[1] - 1,
            )
            cy_arr = np.clip(
                np.rint(classified_df["centroid_y"].to_numpy(dtype=float)).astype(np.intp),
                0,
                combined_bubble_mask.shape[0] - 1,
            )
            not_air_row = (
                classified_df["phase_class"].astype(str).str.lower().to_numpy() != "air_bubbles"
            )
            # Include the Pickering corona band so rim-straddling globules stay inside
            corona_flags_cls = _corona_rim_flags(
                classified_df, masks, corona_bubble_mask
            )
            classified_df["in_bubble"] = not_air_row & (
                combined_bubble_mask[cy_arr, cx_arr] | corona_flags_cls
            )

        # Rule 3: Forcibly assign 'adsorbed_fat' to all partial_ids
        if partial_ids:
            classified_df.loc[classified_df["id"].isin(partial_ids), "phase_class"] = "adsorbed_fat"

        # Also catch any automated fat particles inside combined_bubble_mask within fat size range and circularity
        is_auto_obj = classified_df["id"] < 10000
        in_bub_obj = classified_df["in_bubble"] == True
        is_in_fat_size = (
            (classified_df["diameter_um"] >= float(min_fat_size))
            & (classified_df["diameter_um"] <= float(max_fat_size))
        )
        circ_ads_ok = classified_df["circularity"] >= float(ads_min_circularity)
        not_air_phase = classified_df["phase_class"] != "air_bubbles"
        auto_bubble_fat = is_auto_obj & in_bub_obj & is_in_fat_size & circ_ads_ok & not_air_phase
        if auto_bubble_fat.any():
            classified_df.loc[auto_bubble_fat, "phase_class"] = "adsorbed_fat"

        # Rule 4: Outside bubble field, status 'adsorbed_fat' is strictly FORBIDDEN —
        # but ONLY for automatic classifications. A particle the researcher explicitly
        # assigned to 'adsorbed_fat' (table, bulk buttons or the Click-to-Reclassify
        # tool) is never demoted here; those rows carry in_bubble = True already.
        _manual_override_ids = set(
            (st.session_state.get("manual_phase_overrides") or {}).keys()
        )
        outside_partial = (
            (~classified_df["in_bubble"].fillna(False).astype(bool))
            & classified_df["phase_class"].astype(str).str.lower().isin(["adsorbed_fat"])
            & (~classified_df["id"].isin(_manual_override_ids))
        )
        if outside_partial.any():
            # The in-range label must follow the active dispersed phase: ``silica``
            # in CLSM mode, ``fat_particles`` for SEM emulsions. A hardcoded
            # "fat_particles" resurrected a phase that does not exist in a confocal
            # silica dispersion and corrupted every downstream table.
            classified_df.loc[outside_partial, "phase_class"] = np.where(
                is_in_fat_size[outside_partial], _dispersed_phase, "Unclassified"
            )

        classified_df["is_partial_in_bubble"] = classified_df["phase_class"].astype(str).str.lower().eq("adsorbed_fat")

    # State synchronization: Apply manual phase reclassifications from st.session_state
    if "manual_phase_overrides" not in st.session_state:
        st.session_state["manual_phase_overrides"] = {}
    if st.session_state.get("active_image_name_overrides") != image_name:
        st.session_state["active_image_name_overrides"] = image_name
        st.session_state["manual_phase_overrides"] = {}

    if st.session_state.get("manual_phase_overrides") and not classified_df.empty:
        # A manual phase assignment (table, bulk buttons, Click-to-Reclassify) is
        # authoritative: an explicit 'adsorbed_fat' is never demoted, and such rows
        # are forced to in_bubble/in_partial so they render gold and reach metrics.
        classified_df, _kept_overrides = _respect_manual_adsorbed_overrides(
            classified_df,
            st.session_state["manual_phase_overrides"],
            float(min_fat_size),
            float(max_fat_size),
        )
        st.session_state["manual_phase_overrides"] = _kept_overrides

    # Final air-bubble deduplication: drop smaller air bubbles that sit inside bigger ones
    # (auto Pass 1, Pass 2 leftovers and manual bubbles; overlap >= 45% of filled area).
    if not classified_df.empty and "phase_class" in classified_df.columns:
        air_bubble_rows = classified_df[
            classified_df["phase_class"].astype(str).str.lower() == "air_bubbles"
        ].sort_values(by="area_um2", ascending=False)
        if len(air_bubble_rows) > 1:
            analysis_shape = analysis_img.shape[:2]
            manual_poly_lookup = {}
            for polygon in st.session_state.get("manual_polygons_list", []) or []:
                if not isinstance(polygon, dict):
                    continue
                try:
                    poly_id = int(polygon.get("id"))
                except (TypeError, ValueError):
                    continue
                pts = polygon.get("points")
                if pts is None:
                    continue
                try:
                    pts_arr = np.asarray(pts, dtype=np.float32)
                except (TypeError, ValueError):
                    continue
                if pts_arr.ndim == 2 and pts_arr.shape[0] >= 3:
                    manual_poly_lookup[poly_id] = pts_arr[:, :2]

            def _bubble_binary_mask(bubble_id: int) -> Optional[np.ndarray]:
                if bubble_id >= 10000:
                    poly_pts = manual_poly_lookup.get(int(bubble_id))
                    if poly_pts is None:
                        return None
                    canvas = np.zeros(analysis_shape, dtype=np.uint8)
                    cv2.fillPoly(canvas, [np.round(poly_pts).astype(np.int32)], 1)
                    return canvas
                if filtered_air_masks is not None:
                    air_mask = filtered_air_masks == bubble_id
                    if np.any(air_mask):
                        return air_mask.astype(np.uint8)
                if filtered_masks is not None:
                    fat_mask = filtered_masks == bubble_id
                    if np.any(fat_mask):
                        return fat_mask.astype(np.uint8)
                return None

            occupied_air = np.zeros(analysis_shape, dtype=bool)
            rejected_air_ids = set()
            for _, air_row in air_bubble_rows.iterrows():
                air_id = int(air_row["id"])
                air_mask = _bubble_binary_mask(air_id)
                if air_mask is None:
                    continue
                filled_air = np.zeros(analysis_shape, dtype=np.uint8)
                air_contours, _ = cv2.findContours(
                    air_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if air_contours:
                    cv2.drawContours(
                        filled_air, air_contours, -1, 1, thickness=cv2.FILLED
                    )
                filled_bool = filled_air.astype(bool)
                filled_area = float(np.count_nonzero(filled_bool))
                if filled_area <= 0:
                    continue
                overlap_fraction = (
                    float(np.count_nonzero(filled_bool & occupied_air)) / filled_area
                )
                if overlap_fraction >= 0.45:
                    rejected_air_ids.add(air_id)
                else:
                    occupied_air |= filled_bool

            if rejected_air_ids:
                classified_df = (
                    classified_df[~classified_df["id"].isin(rejected_air_ids)]
                    .copy()
                    .reset_index(drop=True)
                )
                if filtered_masks is not None:
                    filtered_masks = _lut_label_filter(
                        filtered_masks, rejected_air_ids, keep=False
                    )
                if filtered_air_masks is not None:
                    filtered_air_masks = _lut_label_filter(
                        filtered_air_masks, rejected_air_ids, keep=False
                    )
                confirmed_air_ids = set(confirmed_air_ids) - rejected_air_ids
                manual_air_ids = set(manual_air_ids) - rejected_air_ids
                if not _air_df_pass.empty:
                    _air_df_pass = _air_df_pass[
                        ~_air_df_pass["id"].isin(rejected_air_ids)
                    ].copy()

    # Exclude Self-Shaping size-filtered debris BEFORE KPIs, tables, overlays, and exports
    size_filtered_debris_count = 0
    if is_self_shaping_mode and not classified_df.empty:
        _sf_col = (
            classified_df["size_filtered"].fillna(False).astype(bool)
            if "size_filtered" in classified_df.columns
            else pd.Series(False, index=classified_df.index)
        )
        _ex_col = (
            classified_df["excluded"].fillna(False).astype(bool)
            if "excluded" in classified_df.columns
            else pd.Series(False, index=classified_df.index)
        )
        _sf_phase = (
            classified_df["phase_class"].astype(str).str.strip().str.lower().eq("size_filtered")
            if "phase_class" in classified_df.columns
            else pd.Series(False, index=classified_df.index)
        )
        _debris_mask = _sf_col | _ex_col | _sf_phase
        if bool(_debris_mask.any()):
            size_filtered_debris_count = int(_debris_mask.sum())
            _debris_ids = {int(v) for v in classified_df.loc[_debris_mask, "id"].tolist()}
            classified_df = classified_df.loc[~_debris_mask].copy().reset_index(drop=True)
            if filtered_masks is not None and isinstance(filtered_masks, np.ndarray) and _debris_ids:
                filtered_masks = _lut_label_filter(filtered_masks, _debris_ids, keep=False)
    st.session_state["_ss_debris_excluded_count"] = int(size_filtered_debris_count)

    # High-level statistics.  In CLSM the single dispersed phase is ``"silica"``;
    # it is counted through the same ``fat_count`` slot so every KPI card, PSD path
    # and export keeps working, while the label says "Silica Microspheres".
    total_objects = len(classified_df)
    air_count = int((classified_df["phase_class"] == "air_bubbles").sum()) if not classified_df.empty else 0
    if not classified_df.empty:
        _phase_series = classified_df["phase_class"].astype(str).str.lower()
        fat_count = int(_phase_series.isin(["fat_particles", CLSM_PHASE_KEY]).sum())
        silica_count = int(_phase_series.eq(CLSM_PHASE_KEY).sum())
    else:
        fat_count = 0
        silica_count = 0
    adsorbed_fat_count = int((classified_df["phase_class"] == "adsorbed_fat").sum()) if not classified_df.empty else 0
    unclass_count = int(classified_df["phase_class"].astype(str).str.lower().eq("unclassified").sum()) if not classified_df.empty else 0

    # Visualization preparations: Dimming & Padding
    # Apply translucent dimming to footer panel on full-size display image.
    # CLSM frames keep their original colour mix (only the analysis plane is
    # grayscale), so the overlay is rendered on the true acquisition colours -
    # unless the analyst picked a grayscale c1 / c0 backdrop in Section 6, in
    # which case the same TIFF is decoded into its single physical channel here,
    # BEFORE create_mask_overlay / burn_in_scale_bar /
    # render_coalescence_network_overlay run.
    _clsm_backdrop_mode = str(
        st.session_state.get(CLSM_BACKDROP_STATE_KEY, CLSM_BACKDROP_COMPOSITE)
    )
    _display_source_img = (
        extract_clsm_backdrop_rgb(clsm_color_img, _clsm_backdrop_mode)
        if (is_clsm_mode and clsm_color_img is not None)
        else original_img
    )
    base_display_img = (
        apply_footer_dimming(_display_source_img, footer_height=effective_footer, dim_factor=0.4)
        if effective_footer > 0
        else (
            _display_source_img
            if _display_source_img.ndim == 3
            else np.stack([_display_source_img, _display_source_img, _display_source_img], axis=-1)
        )
    )

    # Zero-pad filtered masks along the bottom to match full micrograph dimensions
    padded_masks = (
        np.pad(filtered_masks, ((0, effective_footer), (0, 0)), mode="constant")
        if effective_footer > 0
        else filtered_masks
    )

    padded_air_masks = (
        (
            np.pad(filtered_air_masks, ((0, effective_footer), (0, 0)), mode="constant")
            if effective_footer > 0
            else filtered_air_masks
        )
        if filtered_air_masks is not None
        else None
    )

    # Create full-resolution translucent color overlay with particle ID numbers
    active_manual_ids = set(classified_df["id"].tolist()) if not classified_df.empty else set()
    active_manual_polygons = [
        p for p in st.session_state.get("manual_polygons_list", [])
        if p.get("id") in active_manual_ids
    ]

    # Apparent contact angles for every confirmed/manual bubble (dashboard theta labels)
    _classified_air_ids = set()
    if not classified_df.empty and "phase_class" in classified_df.columns:
        _classified_air_ids = {
            int(value)
            for value in classified_df.loc[
                classified_df["phase_class"].astype(str).str.lower() == "air_bubbles",
                "id",
            ].tolist()
        }
    selected_bubble_ids_for_ads = sorted({
        int(value)
        for value in (set(confirmed_air_ids) | set(manual_air_ids) | _classified_air_ids)
    })

    # 🌕 The interfacial table drives the corona_fat overlay, its θ labels and every
    # adsorption metric, so it must NEVER be gated on the visual toggles
    # (``show_adsorbed`` / ``show_labels``). Gating it there left
    # ``ads_particles_df_global`` empty, which silently hid every corona globule as soon
    # as the researcher unchecked "Show Adsorbed Fat (in Bubbles)" or
    # "Show Particle ID Numbers". It now runs whenever a bubble is selected and there is
    # at least one adsorbed *or* already-promoted corona globule to analyse.
    _corona_fat_count = (
        int(
            classified_df["phase_class"]
            .astype(str)
            .str.lower()
            .eq("corona_fat")
            .sum()
        )
        if (not classified_df.empty and "phase_class" in classified_df.columns)
        else 0
    )
    ads_particles_df_global = pd.DataFrame()
    if selected_bubble_ids_for_ads and (
        adsorbed_fat_count > 0 or _corona_fat_count > 0
    ):
        try:
            _, ads_particles_df_global, _ = compute_interfacial_adsorption_metrics(
                df=classified_df,
                selected_bubble_ids=selected_bubble_ids_for_ads,
                air_masks=padded_air_masks,
                fat_masks=padded_masks,
                manual_polygons=active_manual_polygons,
                image_shape=base_display_img.shape[:2],
                pixel_to_um_ratio=float(pixel_to_um_ratio),
                corona_margin_px=int(corona_px),
                corona_min_circularity=float(corona_min_circularity),
                # Dashboard theta labels respect the researcher's per-image
                # exclusions made in the 🔍 Single Bubble Crop Inspector.
                excluded_theta_particle_ids=sorted(get_theta_excluded_ids(image_name)),
            )
        except Exception:
            # Keep the dashboard renderable even if contact-angle estimation fails
            ads_particles_df_global = pd.DataFrame()

    # 👑 Auto-promote every detected, intact corona rim globule to its own phase class
    # (`corona_fat`) so the lemon-yellow rendering, the tables and every export agree.
    # Manual phase assignments always win: an id the researcher reclassified is never
    # promoted automatically.
    classified_df = _promote_corona_rim_globules(
        classified_df,
        ads_particles_df_global,
        float(corona_min_circularity),
        manual_override_ids=set(
            (st.session_state.get("manual_phase_overrides") or {}).keys()
        ),
    )

    pipeline_timing["metrics"] = time.perf_counter() - _stage_started
    # ⏱️ Stage 4/4 — overlay & visualization rendering.
    _stage_started = time.perf_counter()

    try:
        overlay = create_mask_overlay(
            image=base_display_img,
            masks=padded_masks,
            air_masks=padded_air_masks,
            df=classified_df,
            air_opacity=float(air_opacity),
            fat_opacity=float(fat_opacity),
            show_air=bool(show_air),
            show_fat=bool(show_fat),
            show_adsorbed=bool(show_adsorbed),
            show_corona=bool(show_corona),
            show_unclassified=bool(show_unclassified),
            adsorbed_opacity=float(adsorbed_opacity),
            z_order=str(z_order),
            manual_polygons=active_manual_polygons,
            show_labels=bool(show_labels),
            ads_particles_df=ads_particles_df_global,
            is_clsm_mode=bool(is_clsm_mode),
            self_shaping_visibility=self_shaping_visibility,
            is_self_shaping_mode=bool(is_self_shaping_mode),
            outline_only_spheres=bool(st.session_state.get("ss_outline_only_spheres", False)),
        )
    except TypeError:
        import importlib
        import visualizer as vis_mod
        importlib.reload(vis_mod)
        overlay = vis_mod.create_mask_overlay(
            image=base_display_img,
            masks=padded_masks,
            air_masks=padded_air_masks,
            df=classified_df,
            air_opacity=float(air_opacity),
            fat_opacity=float(fat_opacity),
            show_air=bool(show_air),
            show_fat=bool(show_fat),
            show_adsorbed=bool(show_adsorbed),
            show_corona=bool(show_corona),
            show_unclassified=bool(show_unclassified),
            adsorbed_opacity=float(adsorbed_opacity),
            z_order=str(z_order),
            manual_polygons=active_manual_polygons,
            show_labels=bool(show_labels),
            ads_particles_df=ads_particles_df_global,
            is_clsm_mode=bool(is_clsm_mode),
            self_shaping_visibility=self_shaping_visibility,
            is_self_shaping_mode=bool(is_self_shaping_mode),
            outline_only_spheres=bool(st.session_state.get("ss_outline_only_spheres", False)),
        )

    # Apply burn-in scale bar if requested
    if draw_scale_bar:
        try:
            try:
                from visualizer import burn_in_scale_bar
            except ImportError:
                # A Streamlit server already running before visualizer.py gained this
                # helper keeps the old module cached in sys.modules; reload it once.
                import importlib
                import visualizer as _vis_sb
                importlib.reload(_vis_sb)
                burn_in_scale_bar = _vis_sb.burn_in_scale_bar

            base_display_img = burn_in_scale_bar(
                image=base_display_img,
                length_um=float(sb_length),
                pixels_per_um=float(pixels_per_um),
                color_name=sb_color,
                thickness=int(sb_thick),
                footer_height=effective_footer
            )
            overlay = burn_in_scale_bar(
                image=overlay,
                length_um=float(sb_length),
                pixels_per_um=float(pixels_per_um),
                color_name=sb_color,
                thickness=int(sb_thick),
                footer_height=effective_footer
            )
        except Exception as e:
            st.warning(f"Could not draw scale bar: {e}")

    pipeline_timing["overlay"] = time.perf_counter() - _stage_started
    # Publish the completed profile to the sidebar placeholder created above.
    render_pipeline_runtime(pipeline_runtime_placeholder, pipeline_timing)

    # Summary KPI Metric cards
    def _phase_mean_diameter(phase_key: str) -> float:
        if classified_df.empty:
            return 0.0
        subset = classified_df.loc[classified_df["phase_class"] == phase_key, "diameter_um"]
        return float(subset.mean()) if len(subset) else 0.0

    def _format_shape_summary_for_ui(summary_frame: pd.DataFrame) -> pd.DataFrame:
        """Format NaN moment diameters (D[3,2], D[4,3]) as '—' for UI display."""
        if summary_frame is None or summary_frame.empty:
            return summary_frame
        disp = summary_frame.copy()
        for _col in ("D[3,2] (µm)", "D[4,3] (µm)"):
            if _col in disp.columns:
                disp[_col] = disp[_col].apply(
                    lambda v: f"{float(v):.2f}" if pd.notna(v) and np.isfinite(float(v)) else "—"
                )
        return disp

    shape_summary_df = (
        summarize_self_shaping_classes(classified_df)
        if is_self_shaping_mode
        else pd.DataFrame()
    )

    if is_self_shaping_mode:
        _ss_phase_lower = (
            classified_df["phase_class"].astype(str).str.strip().str.lower()
            if (not classified_df.empty and "phase_class" in classified_df.columns)
            else pd.Series(dtype=str)
        )
        _ss_counts = {
            cls_key: int((_ss_phase_lower == cls_key).sum())
            for cls_key in SELF_SHAPING_CLASSES
        }
        _ss_card_specs = [
            ("🔵 Spheres", _ss_counts["sphere"]),
            ("🟢 Triangles", _ss_counts["triangle"]),
            ("🔴 Rods", _ss_counts["rod"]),
            ("🟠 Quadrilaterals", _ss_counts["quadrilateral"]),
            ("🟣 Polygons", _ss_counts["polygon"]),
        ]
        n_ss_cols = 6 + (1 if unclass_count > 0 else 0)
        ss_cols = st.columns(n_ss_cols)
        ss_cols[0].metric("Total Objects", f"{total_objects:,}")
        for idx, (card_lbl, card_cnt) in enumerate(_ss_card_specs, start=1):
            ss_cols[idx].metric(
                card_lbl,
                f"{card_cnt:,}",
                f"{(card_cnt / max(total_objects, 1) * 100):.1f}%",
            )
        if unclass_count > 0:
            ss_cols[6].metric(
                "🟤 Unclassified",
                f"{unclass_count:,}",
                f"{(unclass_count / max(total_objects, 1) * 100):.1f}%",
            )
        if size_filtered_debris_count > 0:
            st.caption(
                f"🧹 Excluded by size range (< {min_fat_size:.2f} or > {max_fat_size:.2f} µm): "
                f"{size_filtered_debris_count:,} debris objects"
            )
        show_mean_diam = False
        avg_diam = 0.0
        show_adsorbed_card = False
    else:
        show_mean_diam = sample_type in ("Emulsion", "Foam")
        if sample_type == "Emulsion":
            avg_diam = _phase_mean_diameter(CLSM_PHASE_KEY if is_clsm_mode else "fat_particles")
        elif sample_type == "Foam":
            avg_diam = _phase_mean_diameter("air_bubbles")
        else:
            avg_diam = 0.0

        show_adsorbed_card = (adsorbed_fat_count > 0)

        # Dynamic column counting (Drop Air Bubbles card for Emulsion entirely)
        base_cols = 2 if sample_type in ("Emulsion", "Foam") else 3
        metric_cols = base_cols + (1 if unclass_count > 0 else 0) + (1 if show_mean_diam else 0) + (1 if show_adsorbed_card else 0)
        cols = st.columns(metric_cols)

        c_idx = 0
        cols[c_idx].metric("Total Objects", f"{total_objects:,}")
        c_idx += 1

        if sample_type == "Emulsion":
            if is_clsm_mode:
                fat_label = "Silica Microspheres"
            elif is_light_mode:
                fat_label = "Fat Droplets"
            else:
                fat_label = "Fat Particles"
            cols[c_idx].metric(
                fat_label,
                f"{fat_count:,}",
                f"{(fat_count / max(total_objects, 1) * 100):.1f}%",
            )
            c_idx += 1
        elif sample_type == "Foam":
            cols[c_idx].metric(
                "Air Bubbles",
                f"{air_count:,}",
                f"{(air_count / max(total_objects, 1) * 100):.1f}%",
            )
            c_idx += 1
        else:
            cols[c_idx].metric(
                "Air Bubbles",
                f"{air_count:,}",
                f"{(air_count / max(total_objects, 1) * 100):.1f}%",
            )
            c_idx += 1
            cols[c_idx].metric(
                "Fat Particles",
                f"{fat_count:,}",
                f"{(fat_count / max(total_objects, 1) * 100):.1f}%",
            )
            c_idx += 1

        if unclass_count > 0:
            cols[c_idx].metric(
                "Unclassified",
                f"{unclass_count:,}",
                f"{(unclass_count / max(total_objects, 1) * 100):.1f}%",
            )
            c_idx += 1

        if show_adsorbed_card:
            cols[c_idx].metric(
                "Adsorbed Fat",
                f"{adsorbed_fat_count:,}",
                "Excluded from PSD",
            )
            c_idx += 1

        if show_mean_diam:
            cols[c_idx].metric("Mean Diameter", f"{avg_diam:.2f} µm")
            c_idx += 1

    # ---------------- 🪄 AI PARAMETER ADVISOR REVIEW CARD ----------------
    _autotune_proposal = st.session_state.get("autotune_proposal")
    if _autotune_proposal is not None:
        _proposal_matches_image = (
            _autotune_proposal.get("image_name") == image_name
            and bool(_autotune_proposal.get("is_light_mode")) == bool(is_light_mode)
            and bool(_autotune_proposal.get("is_clsm_mode")) == bool(is_clsm_mode)
            # Recommendations are scoped to the Sample Type they were computed for,
            # so switching the mode invalidates the card instead of applying
            # parameters that belong to a different phase recipe.
            and (
                (
                    bool(_autotune_proposal.get("is_light_mode"))
                    and bool(str(_autotune_proposal.get("light_profile", "")).startswith("🔷"))
                    == bool(is_self_shaping_mode)
                )
                or (
                    not bool(_autotune_proposal.get("is_light_mode"))
                    and str(_autotune_proposal.get("sample_type", sample_type)) == str(sample_type)
                )
            )
        )
        if not _proposal_matches_image:
            # Stale proposal from another image/modality/sample type: discard it.
            st.session_state.pop("autotune_proposal", None)
        else:
            with st.container(border=True):
                st.markdown(
                    "### 🪄 AI Microstructure Diagnostics & Recommended Parameters "
                    f"({_autotune_proposal.get('modality', 'Micrograph')})"
                )
                st.caption(
                    f"Measured on `{image_name}` at **"
                    f"{float(_autotune_proposal.get('calibration_um_per_px', pixel_to_um_ratio)):.4f} µm/px**. "
                    "Review the physical evidence below before applying — no sidebar "
                    "parameter has been changed yet."
                )
                if not bool(_autotune_proposal.get("is_light_mode")) and not bool(
                    _autotune_proposal.get("is_clsm_mode")
                ):
                    st.info(
                        "ℹ️ **Reminder:** Please ensure the correct **Sample Type** "
                        "(Emulsion, Whipped Emulsion, or Foam) is selected in **Section 4** "
                        "before running the advisor. Recommendations are tailored strictly "
                        "to your active Sample Type — this proposal was computed for "
                        f"**{_autotune_proposal.get('sample_type', sample_type)}** and "
                        "never changes it.",
                        icon="ℹ️",
                    )

                _proposal_metrics = _autotune_proposal.get("summary_metrics", {})
                if _proposal_metrics:
                    _badge_cols = st.columns(len(_proposal_metrics))
                    for _badge_col, (_metric_label, _metric_value) in zip(
                        _badge_cols, _proposal_metrics.items()
                    ):
                        _badge_col.metric(_metric_label, _metric_value)

                st.markdown("**📊 Parameter Comparison & Scientific Rationale**")
                _proposal_rows = _autotune_proposal.get("comparison_rows", [])
                if _proposal_rows:
                    st.dataframe(
                        pd.DataFrame(_proposal_rows),
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Parameter": st.column_config.TextColumn(
                                "Parameter", width="medium"
                            ),
                            "Current": st.column_config.TextColumn("Current", width="small"),
                            "Recommended": st.column_config.TextColumn(
                                "Recommended", width="small"
                            ),
                            "Why (Educational Rationale)": st.column_config.TextColumn(
                                "Why (Educational Rationale)", width="large"
                            ),
                        },
                    )
                else:
                    st.info("No parameter changes are required for this micrograph.")

                _apply_col, _dismiss_col = st.columns(2)
                if _apply_col.button(
                    "✅ Apply Recommended Parameters",
                    type="primary",
                    use_container_width=True,
                    key="autotune_apply_btn",
                ):
                    st.session_state["_previous_parameter_snapshot"] = collect_parameter_snapshot(
                        "CLSM" if is_clsm_mode else ("Light" if is_light_mode else "SEM"),
                        _live_parameter_values,
                    )
                    st.session_state["_pending_parameter_updates"] = dict(
                        _autotune_proposal.get("recommended_widget_state", {})
                    )
                    st.session_state.pop("autotune_proposal", None)
                    st.toast("✅ Optimal parameters applied!")
                    st.rerun()
                if _dismiss_col.button(
                    "✖️ Dismiss (Keep Current Settings)",
                    use_container_width=True,
                    key="autotune_dismiss_btn",
                ):
                    st.session_state.pop("autotune_proposal", None)
                    st.rerun()

    # Navigation View Bar
    tab_options = [
        "📊 Interactive Dashboard",
        "🖌️ Manual Correction",
        "🔬 Metrics",
        "🛡️ Interfacial Analytics",
        "🍇 Cluster & Coalescence Analytics",
        "💾 Reproducibility & Export",
        # Documentation Hub — always available (never filtered out below), so the
        # SOP / Methodology library can be opened at any point of an analysis.
        SOP_HUB_TAB_LABEL,
    ]
    if is_light_mode or is_clsm_mode:
        # Single-phase Light / CLSM acquisitions contain no air bubbles, so the
        # interfacial (bubble-rim) analytics have nothing to measure.
        tab_options = [t for t in tab_options if t != "🛡️ Interfacial Analytics"]
    # Streamlit 1.39 has no `st.segmented_control` (added in 1.40), so the tab bar
    # is a horizontal radio group - same look, same "always one tab active"
    # semantics, supported by every Streamlit release from 1.10 onwards.
    _default_tab = "📊 Interactive Dashboard"
    # Deferred UI navigation requests (e.g. the dashboard
    # "🎨 Click-to-Reclassify on Image" shortcut). Applied BEFORE the widgets are
    # created, otherwise Streamlit rejects the session-state assignment.
    _pending_nav = st.session_state.pop("_pending_navigation_tab", None)
    if _pending_nav and _pending_nav in tab_options:
        st.session_state["navigation_tab"] = _pending_nav
    _pending_manual_mode = st.session_state.pop("_pending_manual_mode", None)
    if _pending_manual_mode in MANUAL_SELECTION_METHODS:
        st.session_state[MANUAL_MODE_WIDGET_KEY] = _pending_manual_mode

    active_tab = st.radio(
        "Navigation",
        options=tab_options,
        index=tab_options.index(_default_tab) if _default_tab in tab_options else 0,
        horizontal=True,
        label_visibility="collapsed",
        key="navigation_tab",
    )
    if not active_tab:
        active_tab = _default_tab

    # Track active tab without bumping manual_canvas_ver (bumping the version on tab
    # entry triggers Fabric loadFromJSON/clear and causes the 2-click canvas bug).
    if st.session_state.get("_last_active_tab") != active_tab:
        st.session_state["_last_active_tab"] = active_tab

    # Active Smart Box SAM backbone (persisted across tabs for the session manifest).
    _sam_backbone_state = str(st.session_state.get("sam_backbone_select", "vit_b"))
    active_sam_type = _sam_backbone_state.split(" ")[0].strip() or "vit_b"
    if active_sam_type not in ("vit_b", "vit_l", "vit_h"):
        active_sam_type = "vit_b"

    # ---------------- TAB 1: DASHBOARD (COLUMNS) ----------------
    if active_tab == "📊 Interactive Dashboard":
        col_img, col_df = st.columns([1.15, 1.0])

        # Column 1: Original Image & Segmentation Overlay
        with col_img:
            st.subheader("1. Micrograph & Overlay")
            # The 🖼️ CLSM Image Backdrop selector lives ONLY in Sidebar Section 6
            # (single source of truth) - no duplicate control here, but this view
            # (overlay, raw, ruler, PNG exports) still follows the sidebar choice.
            view_mode = st.radio(
                "Display Mode",
                ["Segmentation Overlay", "Raw Micrograph", "📏 Interactive Ruler"],
                horizontal=True,
                label_visibility="collapsed",
            )
            if "Ruler" in view_mode:
                # Interactive HTML5 caliper rendered inside the same column as
                # the two standard views, so any bubble, pore or fat globule can
                # be measured directly on the dashboard and the suggested
                # Min/Max size pasted into Section 4 of the sidebar.
                ruler_base_mode = st.radio(
                    "Ruler Base Image",
                    ["Raw Micrograph", "Segmentation Overlay"],
                    horizontal=True,
                    key="dashboard_ruler_base_mode",
                )
                ruler_base_img = (
                    base_display_img
                    if ruler_base_mode == "Raw Micrograph"
                    else overlay
                )
                try:
                    (
                        ruler_data_url,
                        ruler_bitmap_w,
                        ruler_bitmap_h,
                    ) = encode_image_data_url(ruler_base_img, max_width=1600)
                    ruler_native_h, ruler_native_w = ruler_base_img.shape[:2]
                    # The component resizes its own iframe from the inside
                    # (streamlit:setFrameHeight); this is only the initial
                    # fallback height for a typical wide-layout column.
                    _ruler_est_w = max(320, min(int(ruler_bitmap_w), 800))
                    _ruler_est_canvas_h = int(
                        round(
                            _ruler_est_w
                            * ruler_bitmap_h
                            / float(max(1, ruler_bitmap_w))
                        )
                    )
                    components.html(
                        build_visual_ruler_html(
                            image_src=ruler_data_url,
                            native_w=int(ruler_native_w),
                            native_h=int(ruler_native_h),
                            bitmap_w=int(ruler_bitmap_w),
                            bitmap_h=int(ruler_bitmap_h),
                            um_per_px=float(pixel_to_um_ratio),
                        ),
                        height=int(_ruler_est_canvas_h + 250),
                        scrolling=False,
                    )
                    st.caption(
                        f"Drag a line across any bubble, pore or fat globule. Calibration: "
                        f"**{pixels_per_um:.2f} px/µm** ({pixel_to_um_ratio:.4f} µm/px) — copy the "
                        "suggested Min/Max size into **Section 4** of the sidebar. Measurements "
                        "reset whenever the app re-runs (any sidebar change)."
                    )
                except Exception as ruler_ex:
                    st.warning(f"Interactive ruler unavailable: {ruler_ex}")
            elif "Segmentation" in view_mode:
                st.image(
                    overlay,
                    caption=f"{image_name} — Labeled Objects: {total_objects}"
                    + (f" ({effective_footer}px footer excluded)" if effective_footer > 0 else ""),
                    **_FULL_WIDTH_IMAGE_KWARGS,
                )
                # Export segmented overlay button(s) directly beneath
                buf_overlay = io.BytesIO()
                Image.fromarray(overlay).save(buf_overlay, format="PNG", compress_level=1)
                if effective_footer > 0:
                    # Publication workflow: full micrograph (dimmed databar) next to a
                    # footer-free crop, which keeps a burned-in scale bar intact.
                    dl_c1, dl_c2 = st.columns(2)
                    with dl_c1:
                        st.download_button(
                            label="📥 Download Full Overlay (PNG)",
                            data=buf_overlay.getvalue(),
                            file_name=f"segmented_overlay_{clean_stem}.png",
                            mime="image/png",
                            use_container_width=True,
                            help=(
                                "Complete micrograph including the dimmed SEM databar "
                                f"({effective_footer}px) for traceability."
                            ),
                        )
                    with dl_c2:
                        buf_overlay_crop = io.BytesIO()
                        Image.fromarray(overlay[:-effective_footer, :]).save(
                            buf_overlay_crop, format="PNG", compress_level=1
                        )
                        st.download_button(
                            label="✂️ Download Cropped Overlay — No Footer (PNG)",
                            data=buf_overlay_crop.getvalue(),
                            file_name=f"segmented_overlay_cropped_{clean_stem}.png",
                            mime="image/png",
                            use_container_width=True,
                            help=(
                                "Publication-ready micrograph with the bottom SEM databar "
                                "cropped out (preserves burned-in scale bar if enabled)."
                            ),
                        )
                else:
                    st.download_button(
                        label="📥 Download Segmented Overlay (PNG)",
                        data=buf_overlay.getvalue(),
                        file_name=f"segmented_overlay_{clean_stem}.png",
                        mime="image/png",
                        use_container_width=True,
                    )
            else:
                st.image(
                    base_display_img,
                    caption=f"{image_name} (Full SEM Micrograph"
                    + (f", {effective_footer}px Footer Dimmed)" if effective_footer > 0 else ")"),
                    **_FULL_WIDTH_IMAGE_KWARGS,
                )
                # Export raw micrograph (with the burned-in scale bar when enabled)
                buf_raw = io.BytesIO()
                Image.fromarray(base_display_img).save(buf_raw, format="PNG", compress_level=1)
                if effective_footer > 0:
                    dl_r1, dl_r2 = st.columns(2)
                    with dl_r1:
                        st.download_button(
                            label="📥 Download Full Raw Micrograph (PNG)",
                            data=buf_raw.getvalue(),
                            file_name=f"raw_micrograph_{clean_stem}.png",
                            mime="image/png",
                            use_container_width=True,
                            help=(
                                "Complete micrograph including the dimmed SEM databar "
                                f"({effective_footer}px) for traceability."
                            ),
                        )
                    with dl_r2:
                        buf_raw_crop = io.BytesIO()
                        Image.fromarray(base_display_img[:-effective_footer, :]).save(
                            buf_raw_crop, format="PNG", compress_level=1
                        )
                        st.download_button(
                            label="✂️ Download Cropped Raw — No Footer (PNG)",
                            data=buf_raw_crop.getvalue(),
                            file_name=f"raw_micrograph_cropped_{clean_stem}.png",
                            mime="image/png",
                            use_container_width=True,
                            help=(
                                "Publication-ready raw micrograph with the bottom SEM "
                                "databar cropped out (preserves burned-in scale bar if enabled)."
                            ),
                        )
                else:
                    st.download_button(
                        label="📥 Download Raw Micrograph (PNG)",
                        data=buf_raw.getvalue(),
                        file_name=f"raw_micrograph_{clean_stem}.png",
                        mime="image/png",
                        use_container_width=True,
                    )

        # Column 2: Filtered Metrics Table & Interactive Exclusion
        with col_df:
            st.subheader("2. Phase Classifications")
            editor_rev = int(st.session_state.get("particle_editor_rev", 0))
            if classified_df.empty:
                st.warning("No particles passed the circularity and segmentation filter.")
                if st.session_state.get("interactive_excluded_ids"):
                    if st.button("Reset Interactive Deletions", use_container_width=True):
                        st.session_state["interactive_excluded_ids"] = set()
                        editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
                        for k in editor_keys:
                            del st.session_state[k]
                        st.rerun()
            else:
                if is_self_shaping_mode:
                    _ed_cols = [
                        c
                        for c in (
                            "id",
                            "phase_class",
                            "shape_confidence",
                            "diameter_um",
                            "area_um2",
                            "rot_aspect_ratio",
                            "circularity",
                            "solidity",
                            "mean_intensity",
                        )
                        if c in classified_df.columns
                    ]
                    editor_df = classified_df[_ed_cols].copy()
                else:
                    editor_df = classified_df[[
                        "id", "phase_class", "diameter_um", "area_um2", "circularity", "mean_intensity"
                    ]].copy()
                editor_df.insert(0, "Excluded", False)

                # Single-phase modes only expose their physically possible phases
                if is_clsm_mode:
                    # CLSM: the dispersed phase is silica, never fat.
                    phase_class_options = [CLSM_PHASE_KEY, "Unclassified"]
                elif is_self_shaping_mode:
                    phase_class_options = [*SELF_SHAPING_CLASSES, "Unclassified"]
                elif is_emulsion_ui:
                    phase_class_options = ["fat_particles", "Unclassified"]
                elif sample_type == "Foam":
                    phase_class_options = ["air_bubbles", "Unclassified"]
                else:
                    phase_class_options = [
                        "air_bubbles",
                        "fat_particles",
                        "adsorbed_fat",
                        "corona_fat",
                        "Unclassified",
                    ]

                # ── 🔍 Search / Filter by Particle ID + ⚠️ QC filter ──────────
                # Hundreds of rows make marking a single artifact slow; the filters
                # narrow the *editable view* only, so "Apply Changes" still writes
                # exclusively the rows the user actually sees and touches.
                _col_id_filter, _col_qc_filter = st.columns([1.2, 1.0])
                with _col_id_filter:
                    id_filter_raw = st.text_input(
                        "🔍 Search / Filter by Particle ID",
                        value="",
                        placeholder="e.g. 142 · 12, 45, 142 · 100-120",
                        key=f"particle_id_filter_{clean_stem}",
                        help=(
                            "Shows only the matching particles in the table below. Accepts a "
                            "single ID (142), a comma/semicolon/space separated list "
                            "(12, 45, 142) or an inclusive range (100-120). Clear the field "
                            "to bring every particle back - applied exclusions and phase "
                            "changes are never lost."
                        ),
                    )
                with _col_qc_filter:
                    qc_borderline_only = st.checkbox(
                        "⚠️ QC Filter: Show Only Borderline / Unclassified Particles",
                        value=False,
                        key=f"qc_borderline_filter_{clean_stem}",
                        help=(
                            "Narrows the table to the particles that need a human quality "
                            "check: **Unclassified** objects, objects whose circularity sits "
                            f"within {QC_BORDERLINE_CIRC_MARGIN:.2f} of their phase's minimum, "
                            "and objects whose diameter sits within 10 % of the active "
                            "Min/Max size limits. Hidden rows keep their exclusions and "
                            "phase overrides."
                        ),
                    )
                filtered_ids = _parse_particle_id_filter(id_filter_raw)
                editor_view = editor_df
                if filtered_ids is not None:
                    editor_view = editor_df[
                        editor_df["id"].isin(filtered_ids)
                    ].reset_index(drop=True)

                # ⚠️ QC filter (v1.7.8): keep only the particles a human must inspect.
                if qc_borderline_only:
                    editor_view = _filter_qc_borderline_particles(
                        editor_view,
                        min_circ_by_phase={
                            "air_bubbles": float(air_min_circularity),
                            "fat_particles": float(fat_min_circularity),
                            CLSM_PHASE_KEY: float(fat_min_circularity),
                            "adsorbed_fat": float(ads_min_circularity),
                        },
                        size_bounds_by_phase={
                            "air_bubbles": (float(min_air_size), float(max_air_size)),
                            "fat_particles": (float(min_fat_size), float(max_fat_size)),
                            CLSM_PHASE_KEY: (float(min_fat_size), float(max_fat_size)),
                            "adsorbed_fat": (float(min_fat_size), float(max_fat_size)),
                        },
                    )

                if filtered_ids is None:
                    filter_signature = "all"
                    if str(id_filter_raw).strip():
                        st.warning(
                            "No numeric particle IDs were recognised in "
                            f"`{str(id_filter_raw).strip()}` — showing all particles. "
                            "Use e.g. `142`, `12, 45, 142` or `100-120`."
                        )
                else:
                    filter_signature = hashlib.md5(
                        ",".join(map(str, sorted(filtered_ids))).encode("utf-8")
                    ).hexdigest()[:8]
                    st.caption(
                        f"🔍 Filter active — showing **{len(editor_view):,}** of "
                        f"**{len(editor_df):,}** particles (IDs: "
                        f"`{str(id_filter_raw).strip()}`)."
                    )

                if qc_borderline_only:
                    # The QC view is a different row subset, so it must not share the
                    # editor widget state of the unfiltered table.
                    filter_signature = f"{filter_signature}-qc"
                    st.caption(
                        f"⚠️ QC filter active — showing **{len(editor_view):,}** of "
                        f"**{len(editor_df):,}** particles that need human inspection "
                        f"(unclassified, circularity within "
                        f"{QC_BORDERLINE_CIRC_MARGIN:.2f} of the phase minimum, or diameter "
                        f"within {QC_BORDERLINE_SIZE_FRACTION:.0%} of a Min/Max size limit)."
                    )

                # The editor key carries the filter signature so switching filters
                # never re-applies positional edits from a different row subset.
                editor_key = f"particle_data_editor_{editor_rev}_{filter_signature}"
                for _stale_key in [
                    k
                    for k in list(st.session_state.keys())
                    if str(k).startswith("particle_data_editor") and k != editor_key
                ]:
                    del st.session_state[_stale_key]

                editor_view_empty = editor_view.empty
                if editor_view_empty:
                    st.info(
                        "No particles match the active table filter (ID filter"
                        + (" and/or ⚠️ QC filter" if qc_borderline_only else "")
                        + "). Clear the `🔍 Search / Filter by Particle ID` field"
                        + (" and uncheck `⚠️ QC Filter`" if qc_borderline_only else "")
                        + " to see all particles again."
                    )
                    edited_table = editor_view
                else:
                    _ed_col_cfg = {
                        "Excluded": st.column_config.CheckboxColumn(
                            "Excluded",
                            help="Check to mark this particle for deletion as an artifact.",
                            default=False,
                        ),
                        "id": st.column_config.NumberColumn("ID", format="%d", disabled=True),
                        "phase_class": st.column_config.SelectboxColumn(
                            "Phase Class",
                            help="Manually reclassify this object (options depend on the selected Sample Type).",
                            options=phase_class_options,
                            required=True,
                        ),
                        "diameter_um": st.column_config.NumberColumn("Diameter (µm)", format="%.2f", disabled=True),
                        "area_um2": st.column_config.NumberColumn("Area (µm²)", format="%.2f", disabled=True),
                        "circularity": st.column_config.NumberColumn("Circularity", format="%.2f", disabled=True),
                        "mean_intensity": st.column_config.NumberColumn("Intensity", format="%.1f", disabled=True),
                    }
                    if "shape_confidence" in editor_view.columns:
                        _ed_col_cfg["shape_confidence"] = st.column_config.NumberColumn(
                            "Confidence (%)",
                            format="%.1f%%",
                            disabled=True,
                            help="Method 1 soft competitive shape classification confidence (0–100%).",
                        )
                    if "rot_aspect_ratio" in editor_view.columns:
                        _ed_col_cfg["rot_aspect_ratio"] = st.column_config.NumberColumn(
                            "AR (L/W)", format="%.2f", disabled=True
                        )
                    if "solidity" in editor_view.columns:
                        _ed_col_cfg["solidity"] = st.column_config.NumberColumn(
                            "Solidity", format="%.2f", disabled=True
                        )
                    _ed_disabled = [
                        c for c in editor_view.columns if c not in ("Excluded", "phase_class")
                    ]
                    edited_table = st.data_editor(
                        editor_view,
                        column_config=_ed_col_cfg,
                        disabled=_ed_disabled,
                        hide_index=True,
                        height=320,
                        use_container_width=True,
                        key=editor_key,
                    )

                if unclass_count > 0:
                    unclass_mask = classified_df["phase_class"].astype(str).str.lower().eq("unclassified")
                    unclass_df = classified_df[unclass_mask]

                    if "in_bubble" in unclass_df.columns:
                        unclass_in_bub = unclass_df[unclass_df["in_bubble"] == True]
                        unclass_out_bub = unclass_df[unclass_df["in_bubble"] == False]
                    elif (
                        not unclass_df.empty
                        and isinstance(combined_bubble_mask, np.ndarray)
                        and combined_bubble_mask.any()
                        and {"centroid_x", "centroid_y"}.issubset(unclass_df.columns)
                    ):
                        _u_cx = np.clip(
                            np.rint(
                                pd.to_numeric(unclass_df["centroid_x"], errors="coerce")
                                .fillna(0.0)
                                .to_numpy(dtype=float)
                            ).astype(np.intp),
                            0,
                            combined_bubble_mask.shape[1] - 1,
                        )
                        _u_cy = np.clip(
                            np.rint(
                                pd.to_numeric(unclass_df["centroid_y"], errors="coerce")
                                .fillna(0.0)
                                .to_numpy(dtype=float)
                            ).astype(np.intp),
                            0,
                            combined_bubble_mask.shape[0] - 1,
                        )
                        in_bub_mask_unclass = combined_bubble_mask[_u_cy, _u_cx]
                        unclass_in_bub = unclass_df[in_bub_mask_unclass]
                        unclass_out_bub = unclass_df[~in_bub_mask_unclass]
                    else:
                        unclass_in_bub = unclass_df.iloc[0:0]
                        unclass_out_bub = unclass_df

                    n_unclass_in_bub = len(unclass_in_bub)
                    n_unclass_out_bub = len(unclass_out_bub)

                    st.markdown(f"**⚡ Smart Group Bulk Actions for {unclass_count} Unclassified Particles:**")
                    if st.button(
                        "🎨 Click-to-Reclassify on Image",
                        use_container_width=True,
                        help=(
                            "Opens 🖌️ Manual Correction with the 🎨 Click to Reclassify "
                            "(Group Click) mode pre-selected, so individual Unclassified "
                            "particles can be clicked straight on the micrograph."
                        ),
                    ):
                        st.session_state["_pending_manual_mode"] = MANUAL_MODE_RECLASSIFY
                        st.session_state["_pending_navigation_tab"] = "🖌️ Manual Correction"
                        st.rerun()
                    if is_clsm_mode:
                        # CLSM: single silica phase - no air/adsorbed phases exist.
                        c_col1, c_col2 = st.columns(2)
                        with c_col1:
                            if st.button(
                                f"🟣 Assign All Unclassified ({unclass_count}) → Silica",
                                use_container_width=True,
                                help="Reclassifies every Unclassified object as a silica microsphere.",
                            ):
                                if "manual_phase_overrides" not in st.session_state:
                                    st.session_state["manual_phase_overrides"] = {}
                                for u_id in unclass_df["id"]:
                                    st.session_state["manual_phase_overrides"][int(u_id)] = CLSM_PHASE_KEY
                                editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
                                for k in editor_keys:
                                    del st.session_state[k]
                                st.rerun()
                        with c_col2:
                            if st.button(
                                f"🗑️ Delete All Unclassified ({unclass_count})",
                                use_container_width=True,
                                help="Removes all Unclassified particles as artifacts.",
                            ):
                                unclass_ids = set(unclass_df["id"].tolist())
                                if "interactive_excluded_ids" not in st.session_state:
                                    st.session_state["interactive_excluded_ids"] = set()
                                st.session_state["interactive_excluded_ids"].update(unclass_ids)
                                editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
                                for k in editor_keys:
                                    del st.session_state[k]
                                st.rerun()
                    elif is_self_shaping_mode:
                        ss_col0, ss_col1, ss_col2 = st.columns([1.0, 1.3, 1.0])
                        with ss_col0:
                            _ss_bulk_target = st.selectbox(
                                "Target Shape",
                                options=list(SELF_SHAPING_CLASSES),
                                index=0,
                                key="ss_bulk_unclass_target",
                            )
                        with ss_col1:
                            st.write("")
                            if st.button(
                                f"🔷 Assign All Unclassified ({unclass_count}) → {_ss_bulk_target}",
                                use_container_width=True,
                                help="Reclassifies every Unclassified object to the selected geometric class.",
                            ):
                                if "manual_phase_overrides" not in st.session_state:
                                    st.session_state["manual_phase_overrides"] = {}
                                for u_id in unclass_df["id"]:
                                    st.session_state["manual_phase_overrides"][int(u_id)] = _ss_bulk_target
                                editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
                                for k in editor_keys:
                                    del st.session_state[k]
                                st.rerun()
                        with ss_col2:
                            st.write("")
                            if st.button(
                                f"🗑️ Delete All Unclassified ({unclass_count})",
                                use_container_width=True,
                                help="Removes all Unclassified particles as artifacts.",
                            ):
                                unclass_ids = set(unclass_df["id"].tolist())
                                if "interactive_excluded_ids" not in st.session_state:
                                    st.session_state["interactive_excluded_ids"] = set()
                                st.session_state["interactive_excluded_ids"].update(unclass_ids)
                                editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
                                for k in editor_keys:
                                    del st.session_state[k]
                                st.rerun()
                    elif is_emulsion_ui:
                        # Single-phase Emulsion: no air/adsorbed phases exist
                        e_col1, e_col2 = st.columns(2)
                        with e_col1:
                            if st.button(
                                f"🟧 Assign All Unclassified ({unclass_count}) → Fat Droplets",
                                use_container_width=True,
                                help="Reclassifies every Unclassified object as a fat droplet.",
                            ):
                                if "manual_phase_overrides" not in st.session_state:
                                    st.session_state["manual_phase_overrides"] = {}
                                for u_id in unclass_df["id"]:
                                    st.session_state["manual_phase_overrides"][int(u_id)] = "fat_particles"
                                editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
                                for k in editor_keys:
                                    del st.session_state[k]
                                st.rerun()
                        with e_col2:
                            if st.button(
                                f"🗑️ Delete All Unclassified ({unclass_count})",
                                use_container_width=True,
                                help="Removes all Unclassified particles as artifacts.",
                            ):
                                unclass_ids = set(unclass_df["id"].tolist())
                                if "interactive_excluded_ids" not in st.session_state:
                                    st.session_state["interactive_excluded_ids"] = set()
                                st.session_state["interactive_excluded_ids"].update(unclass_ids)
                                editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
                                for k in editor_keys:
                                    del st.session_state[k]
                                st.rerun()
                    else:
                        # Row 1: Smart Spatial 1-Click Actions (4 buttons)
                        b_col1, b_col2, b_col3, b_col4 = st.columns(4)
                        with b_col1:
                            if st.button(
                                f"✨ Smart Auto-Split All ({unclass_count})",
                                use_container_width=True,
                                help="Reclassifies all Unclassified inside bubbles to adsorbed_fat and outside bubbles to fat_particles.",
                            ):
                                if "manual_phase_overrides" not in st.session_state:
                                    st.session_state["manual_phase_overrides"] = {}
                                for u_id in unclass_in_bub["id"]:
                                    st.session_state["manual_phase_overrides"][int(u_id)] = "adsorbed_fat"
                                for u_id in unclass_out_bub["id"]:
                                    st.session_state["manual_phase_overrides"][int(u_id)] = "fat_particles"
                                editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
                                for k in editor_keys:
                                    del st.session_state[k]
                                st.rerun()

                        with b_col2:
                            if st.button(
                                f"🟨 In Bubbles ({n_unclass_in_bub}) → Adsorbed Fat",
                                use_container_width=True,
                                help="Reclassifies only Unclassified particles whose centroid is inside an air bubble to adsorbed_fat.",
                            ):
                                if "manual_phase_overrides" not in st.session_state:
                                    st.session_state["manual_phase_overrides"] = {}
                                for u_id in unclass_in_bub["id"]:
                                    st.session_state["manual_phase_overrides"][int(u_id)] = "adsorbed_fat"
                                editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
                                for k in editor_keys:
                                    del st.session_state[k]
                                st.rerun()

                        with b_col3:
                            if st.button(
                                f"🟧 Outside ({n_unclass_out_bub}) → Matrix Fat",
                                use_container_width=True,
                                help="Reclassifies only Unclassified particles outside air bubble regions to fat_particles.",
                            ):
                                if "manual_phase_overrides" not in st.session_state:
                                    st.session_state["manual_phase_overrides"] = {}
                                for u_id in unclass_out_bub["id"]:
                                    st.session_state["manual_phase_overrides"][int(u_id)] = "fat_particles"
                                editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
                                for k in editor_keys:
                                    del st.session_state[k]
                                st.rerun()

                        with b_col4:
                            if st.button(
                                "🗑️ Delete All Unclassified",
                                use_container_width=True,
                                help="Removes all Unclassified particles as artifacts.",
                            ):
                                unclass_ids = set(unclass_df["id"].tolist())
                                if "interactive_excluded_ids" not in st.session_state:
                                    st.session_state["interactive_excluded_ids"] = set()
                                st.session_state["interactive_excluded_ids"].update(unclass_ids)
                                editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
                                for k in editor_keys:
                                    del st.session_state[k]
                                st.rerun()

                    # Row 2: Grouping Unclassified by Size Range in a compact expander
                    with st.expander("📏 Group & Assign Unclassified by Size Range (µm)"):
                        col_g1, col_g2, col_g3, col_g4 = st.columns([1, 1, 1.2, 1.2])
                        with col_g1:
                            def_min_um = float(unclass_df["diameter_um"].min()) if not unclass_df.empty else 0.0
                            grp_min_um = float(st.number_input(
                                "Min Diam (µm)",
                                min_value=0.0,
                                max_value=5000.0,
                                value=round(def_min_um, 2),
                                step=0.1,
                                key="grp_unclass_min",
                            ))
                        with col_g2:
                            def_max_um = float(unclass_df["diameter_um"].max()) if not unclass_df.empty else 10.0
                            grp_max_um = float(st.number_input(
                                "Max Diam (µm)",
                                min_value=0.0,
                                max_value=5000.0,
                                value=round(def_max_um, 2),
                                step=0.1,
                                key="grp_unclass_max",
                            ))
                        with col_g3:
                            grp_target = st.selectbox(
                                "Assign to",
                                options=(
                                    [*SELF_SHAPING_CLASSES, "Delete"]
                                    if is_self_shaping_mode
                                    else (
                                        ["fat_particles", "Delete"]
                                        if is_emulsion_ui
                                        else ["fat_particles", "adsorbed_fat", "air_bubbles", "Delete"]
                                    )
                                ),
                                index=0,
                                key="grp_unclass_target",
                            )
                        with col_g4:
                            st.write("")
                            st.write("")
                            if st.button("Apply to Unclassified in Range", use_container_width=True, key="btn_apply_unclass_range"):
                                in_range_ids = unclass_df.loc[
                                    (unclass_df["diameter_um"] >= grp_min_um) & (unclass_df["diameter_um"] <= grp_max_um),
                                    "id",
                                ].tolist()
                                if in_range_ids:
                                    if grp_target == "Delete":
                                        if "interactive_excluded_ids" not in st.session_state:
                                            st.session_state["interactive_excluded_ids"] = set()
                                        st.session_state["interactive_excluded_ids"].update(set(in_range_ids))
                                    else:
                                        if "manual_phase_overrides" not in st.session_state:
                                            st.session_state["manual_phase_overrides"] = {}
                                        for t_id in in_range_ids:
                                            st.session_state["manual_phase_overrides"][int(t_id)] = grp_target
                                    editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
                                    for k in editor_keys:
                                        del st.session_state[k]
                                    st.rerun()

                col_btn1, col_btn2 = st.columns([1.2, 1.0])
                with col_btn1:
                    if st.button(
                        "Apply Changes",
                        type="primary",
                        use_container_width=True,
                        disabled=editor_view_empty,
                        help=(
                            "Applies deletions and phase reclassifications for the rows "
                            "currently shown in the table. Particles hidden by the ID filter "
                            "keep their existing state."
                        ),
                    ):
                        # Only the visible (possibly filtered) rows are written: rows the
                        # user never saw keep their current exclusions/overrides.
                        _apply_particle_editor_changes(
                            edited_view=edited_table,
                            classified_df=classified_df,
                            excluded_ids=st.session_state["interactive_excluded_ids"],
                            phase_overrides=st.session_state["manual_phase_overrides"],
                        )

                        editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
                        for k in editor_keys:
                            del st.session_state[k]
                        st.rerun()

                with col_btn2:
                    has_modifications = bool(st.session_state.get("interactive_excluded_ids")) or bool(st.session_state.get("manual_phase_overrides"))
                    if has_modifications:
                        if st.button("Reset Modifications", use_container_width=True, help="Reset all manual deletions and reclassifications"):
                            st.session_state["interactive_excluded_ids"] = set()
                            st.session_state["manual_phase_overrides"] = {}
                            editor_keys = [k for k in list(st.session_state.keys()) if str(k).startswith("particle_data_editor")]
                            for k in editor_keys:
                                del st.session_state[k]
                            st.rerun()

                if st.session_state.get("interactive_excluded_ids"):
                    st.caption(
                        f"🗑️ Excluded {len(st.session_state['interactive_excluded_ids'])} particles: "
                        f"`{sorted(list(st.session_state['interactive_excluded_ids']))}`"
                    )
                if st.session_state.get("manual_phase_overrides"):
                    st.caption(
                        f"✏️ Reclassified {len(st.session_state['manual_phase_overrides'])} particles: "
                        f"`{dict(list(st.session_state['manual_phase_overrides'].items())[:4])}`"
                    )

        if is_self_shaping_mode and not classified_df.empty:
            _studio_expanded = bool(
                st.session_state.get("open_shape_training_studio", False)
            )
            with st.expander(
                "🖼️ Visual QC & Few-Shot Shape Training Studio",
                expanded=_studio_expanded,
            ):
                if not st.session_state.get("ss_ml_active_series_name"):
                    st.session_state["ss_ml_active_series_name"] = get_latest_series_name(
                        DEFAULT_SELF_SHAPING_MODELS_DIR
                    )
                st.session_state["ss_ml_studio_series_input"] = str(
                    st.session_state["ss_ml_active_series_name"]
                )

                _folder_paths = (
                    available_images
                    if (input_source == "From 'images/' folder" and available_images)
                    else []
                )
                _curr_folder_idx = -1
                for _fi, _fp in enumerate(_folder_paths):
                    if _fp.name == image_name:
                        _curr_folder_idx = _fi
                        break

                _top_c1, _top_c2, _top_c3, _top_c4 = st.columns([1.5, 1.15, 0.7, 0.7])
                with _top_c1:
                    st.text_input(
                        "Model / Emulsion Series Name",
                        key="ss_ml_studio_series_input",
                        on_change=_sync_ss_series_from_studio,
                        help=(
                            "Persists across image switches. Saves verified particles to "
                            "`self_shaping_models/<name>_bank.csv` and trains `<name>.joblib`."
                        ),
                    )
                _safe_series_name = sanitize_model_name(
                    st.session_state.get("ss_ml_active_series_name")
                    or get_latest_series_name(DEFAULT_SELF_SHAPING_MODELS_DIR)
                )
                _bank_path = get_bank_path(_safe_series_name, DEFAULT_SELF_SHAPING_MODELS_DIR)
                _bank_df, _n_auto_backfilled = backfill_image_features_in_bank(
                    _bank_path, image_name, classified_df
                )
                _verified_map = get_verified_ids_for_image(_bank_df, image_name)
                _bank_img_info = summarize_bank_images(
                    _bank_df,
                    folder_image_names=[p.name for p in _folder_paths],
                )
                _missing_by_img = find_images_missing_features(_bank_df)

                with _top_c2:
                    st.write("")
                    _pop_label = (
                        f"📁 Images in Bank: {_bank_img_info['n_folder_images_in_bank']} / {_bank_img_info['n_folder_images_total']}"
                        if _folder_paths
                        else f"📁 Images in Bank: {_bank_img_info['n_bank_images_total']}"
                    )
                    with st.popover(_pop_label, use_container_width=True):
                        st.caption(f"Bank: `{_bank_path.name}`")
                        if _bank_img_info["per_image_counts"]:
                            st.dataframe(
                                pd.DataFrame(_bank_img_info["per_image_counts"]).rename(
                                    columns={"image_name": "Image", "samples": "Samples"}
                                ),
                                use_container_width=True,
                                hide_index=True,
                            )
                        else:
                            st.info("No verified images saved in this bank yet.")
                with _top_c3:
                    st.write("")
                    if st.button(
                        "⬅️ Prev Image",
                        use_container_width=True,
                        disabled=(_curr_folder_idx <= 0),
                        key="ss_studio_prev_img",
                        help="Load the previous micrograph in the folder without resetting your bank name.",
                    ):
                        st.session_state["_pending_switch_image_path"] = _folder_paths[_curr_folder_idx - 1]
                        st.rerun()
                with _top_c4:
                    st.write("")
                    if st.button(
                        "Next Image ➡️",
                        use_container_width=True,
                        disabled=(_curr_folder_idx < 0 or _curr_folder_idx >= len(_folder_paths) - 1),
                        key="ss_studio_next_img",
                        help="Load the next micrograph in the folder without resetting your bank name.",
                    ):
                        st.session_state["_pending_switch_image_path"] = _folder_paths[_curr_folder_idx + 1]
                        st.rerun()

                # Live compact horizontal Class Readiness Counter across all 6 classes
                _readiness_df = build_class_readiness_table(_bank_df)
                _cls_icon_map = {
                    "sphere": "🔵 Sphere",
                    "triangle": "🟢 Triangle",
                    "rod": "🔴 Rod",
                    "quadrilateral": "🟠 Quad",
                    "polygon": "🟣 Polygon",
                    "Unclassified": "🟤 Unclassified",
                }
                _badge_parts = []
                for _, _rr in _readiness_df.iterrows():
                    _ck = str(_rr["Class Key"])
                    _cn = int(_rr["Samples (n)"])
                    _tl = "🟢" if _cn >= 20 else ("🟡" if _cn >= 10 else "🔴")
                    _badge_parts.append(f"{_cls_icon_map.get(_ck, _ck)}: **{_cn}** {_tl}")
                st.markdown(
                    " | ".join(_badge_parts)
                    + f" &nbsp;·&nbsp; **Total: {len(_bank_df):,}** across **{_bank_img_info['n_bank_images_total']}** image(s)"
                )
                st.caption(
                    "Note: Segmentation (Cellpose cyto2 + Dark-Rim) stays fixed; here you verify "
                    "particle shapes to train a calibrated **Soft-Voting Ensemble** "
                    "(ExtraTrees + RBF-SVM + LogisticRegression, `.joblib`) on **31** geometric, facet & optical descriptors."
                )
                with st.container():
                    if _n_auto_backfilled > 0:
                        st.info(
                            f"⚡ Auto-refreshed **{_n_auto_backfilled}** bank row(s) for `{image_name}` "
                            "with **P95–P5** optical/facet features (verified labels preserved)!",
                            icon="⚡",
                        )
                    if _missing_by_img:
                        _miss_parts = [
                            f"**{cnt}** in `{fn}`" for fn, cnt in _missing_by_img.items()
                        ]
                        st.info(
                            "⚡ Bank rows needing 1-click visit to upgrade to **P95–P5** optical/facet scaling: "
                            + ", ".join(_miss_parts)
                            + " — open each image once to auto-refresh (verified labels preserved)!",
                            icon="ℹ️",
                        )

                    _studio_flash = st.session_state.pop("_ss_ml_hub_flash", None)
                    if _studio_flash:
                        st.success(_studio_flash, icon="✅")

                # Filter & Pagination Row
                _f_c1, _f_c2, _f_c3, _f_c4 = st.columns([1.65, 0.7, 0.85, 1.25])
                with _f_c1:
                    qc_target_opt = st.selectbox(
                        "Shape / QC Subset",
                        options=[
                            "🟢 Triangles",
                            "🔴 Rods",
                            "🟠 Quadrilaterals",
                            "🟣 Polygons",
                            "🟤 Unclassified (Largest)",
                            "⚠️ Lowest Confidence (Best for Active Learning)",
                            "🔵 Spheres",
                        ],
                        index=0,
                        key="ss_qc_target",
                    )
                with _f_c2:
                    cards_per_page = int(
                        st.selectbox(
                            "Cards per Page",
                            options=[12, 18, 24],
                            index=0,
                            key="ss_studio_per_page",
                        )
                    )
                with _f_c4:
                    st.write("")
                    hide_verified_bank = st.checkbox(
                        "Hide particles already in Training Bank",
                        value=True,
                        key="ss_studio_hide_verified",
                        help="Hides particles already saved in this bank so each verification pass advances cleanly.",
                    )

                _qc_work = classified_df.copy()
                if "size_filtered" in _qc_work.columns:
                    _qc_work = _qc_work[~_qc_work["size_filtered"].fillna(False).astype(bool)]
                if "excluded" in _qc_work.columns:
                    _qc_work = _qc_work[~_qc_work["excluded"].fillna(False).astype(bool)]
                _qc_phases_l = _qc_work["phase_class"].astype(str).str.lower()
                _qc_work = _qc_work[_qc_phases_l != "size_filtered"].copy()
                _qc_phases_l = _qc_work["phase_class"].astype(str).str.lower()
                _tc_low = str(qc_target_opt).lower()

                if "lowest" in _tc_low or "conf" in _tc_low:
                    _in_ss = _qc_phases_l.isin(list(SELF_SHAPING_RGB.keys()))
                    _qc_sub = _qc_work[_in_ss].copy() if bool(_in_ss.any()) else _qc_work.copy()
                    if "shape_confidence" in _qc_sub.columns:
                        _scols = ["shape_confidence", "area_um2"] if "area_um2" in _qc_sub.columns else ["shape_confidence"]
                        _sasc = [True, False] if "area_um2" in _qc_sub.columns else [True]
                        _qc_sub = _qc_sub.sort_values(by=_scols, ascending=_sasc)
                elif "unclassified" in _tc_low:
                    _qc_sub = _qc_work[_qc_phases_l == "unclassified"].copy()
                    if "area_um2" in _qc_sub.columns:
                        _qc_sub = _qc_sub.sort_values(by="area_um2", ascending=False)
                else:
                    _matched_k = next(
                        (sk for sk in SELF_SHAPING_CLASSES if sk in _tc_low),
                        "triangle",
                    )
                    _qc_sub = _qc_work[_qc_phases_l == _matched_k].copy()
                    if "area_um2" in _qc_sub.columns:
                        _qc_sub = _qc_sub.sort_values(by="area_um2", ascending=False)

                _total_subset_all = int(len(_qc_sub))
                if hide_verified_bank and _verified_map and not _qc_sub.empty:
                    _qc_sub = _qc_sub[~_qc_sub["id"].isin(_verified_map.keys())].copy()
                _qc_sub = _qc_sub.reset_index(drop=True)

                _total_pages = max(1, int(math.ceil(max(len(_qc_sub), 1) / float(cards_per_page))))
                _page_state_key = f"ss_studio_page_{clean_stem}"
                _filter_tracker_key = f"_last_ss_studio_filter_{clean_stem}"
                _curr_filter_sig = (str(qc_target_opt), bool(hide_verified_bank), int(cards_per_page))
                if st.session_state.get(_filter_tracker_key) != _curr_filter_sig:
                    st.session_state[_filter_tracker_key] = _curr_filter_sig
                    st.session_state[_page_state_key] = 1
                elif int(st.session_state.get(_page_state_key, 1)) > _total_pages:
                    st.session_state[_page_state_key] = _total_pages

                with _f_c3:
                    _curr_page = int(
                        st.selectbox(
                            "Page",
                            options=list(range(1, _total_pages + 1)),
                            format_func=lambda p_i: f"Page {p_i} of {_total_pages}",
                            key=_page_state_key,
                        )
                    )

                _start_idx = (_curr_page - 1) * cards_per_page
                _page_df = _qc_sub.iloc[_start_idx : _start_idx + cards_per_page].reset_index(drop=True)

                _OVERLAY_UI_TO_MODE = {
                    "🎨 Fill + Outline": "fill_and_outline",
                    "⭕ Outline Only": "outline_only",
                    "👁️ Raw": "raw",
                }
                _overlay_ui_choice = st.radio(
                    "👁️ Card Overlay",
                    options=list(_OVERLAY_UI_TO_MODE.keys()),
                    index=1,
                    horizontal=True,
                    key="ss_studio_card_overlay_radio",
                    help="Instantly toggle interior tint and contour lines on all verification cards without losing current dropdown selections.",
                )
                _studio_overlay_mode = _OVERLAY_UI_TO_MODE.get(
                    _overlay_ui_choice, "outline_only"
                )
                if _studio_overlay_mode == "raw":
                    st.caption(
                        "⚠️ **Raw mode hides mask boundaries** — verify contours in **Outline Only** "
                        "before saving labels so broken masks are skipped."
                    )
                st.caption(
                    "Labeling rule: pick one of the 5 shapes for cleanly segmented particles • "
                    "pick **Unclassified (Artifact)** for background pockets, debris, or fused blobs "
                    "(teaches the model to reject them) • pick **Skip** if a real particle has a broken/cut mask."
                )

                _CARD_DISPLAY_TO_KEY = {
                    "🔵 sphere": "sphere",
                    "🟢 triangle": "triangle",
                    "🔴 rod": "rod",
                    "🟠 quadrilateral": "quadrilateral",
                    "🟣 polygon": "polygon",
                    "🟤 Unclassified (Artifact / Train to Reject)": "Unclassified",
                    "⏭️ Skip (Bad Contour / Don't Train)": "__skip__",
                }
                _KEY_TO_CARD_DISPLAY = {
                    v: k for k, v in _CARD_DISPLAY_TO_KEY.items() if v != "__skip__"
                }
                _CARD_LABEL_OPTIONS = list(_CARD_DISPLAY_TO_KEY.keys())

                if _page_df.empty:
                    if _total_subset_all > 0 and hide_verified_bank:
                        st.info(
                            f"All {_total_subset_all:,} particle(s) in `{qc_target_opt}` on `{image_name}` "
                            "are already verified in the Training Bank. Uncheck `Hide particles already in Training Bank` "
                            "or switch subset / image."
                        )
                    else:
                        st.info(f"No particles currently match `{qc_target_opt}` on `{image_name}`.")
                else:
                    # Precompute find_objects slices once for O(page) fast crop extraction
                    _studio_slices = None
                    if isinstance(padded_masks, np.ndarray) and padded_masks.size > 0:
                        _m2d_st = padded_masks.squeeze() if padded_masks.ndim == 3 else padded_masks
                        _m2d_int = _m2d_st if np.issubdtype(_m2d_st.dtype, np.integer) else _m2d_st.astype(np.int32)
                        if int(_m2d_int.max()) > 0:
                            _studio_slices = find_objects(_m2d_int)
                    else:
                        _m2d_int = None

                    _cols_per_row = 4 if cards_per_page == 12 else 6
                    _page_records = _page_df.to_dict(orient="records")

                    with st.form(key="ss_qc_verify_form"):
                        _card_selections: dict[int, Tuple[str, str, dict]] = {}
                        for _row_start in range(0, len(_page_records), _cols_per_row):
                            _grid_cols = st.columns(_cols_per_row)
                            for _c_i, _rec in enumerate(_page_records[_row_start : _row_start + _cols_per_row]):
                                _pid = int(_rec["id"])
                                _curr_cls = str(_rec.get("phase_class", "Unclassified"))
                                _curr_norm = (
                                    _curr_cls.lower()
                                    if _curr_cls.lower() in SELF_SHAPING_CLASSES
                                    else "Unclassified"
                                )
                                _d_um = float(_rec.get("diameter_um", 0.0) or 0.0)
                                _conf_v = float(_rec.get("shape_confidence", 0.0) or 0.0)
                                _cx_f = _rec.get("centroid_x")
                                _cy_f = _rec.get("centroid_y")
                                _fb_cent = (
                                    (float(_cx_f), float(_cy_f))
                                    if (_cx_f is not None and _cy_f is not None and pd.notna(_cx_f) and pd.notna(_cy_f))
                                    else None
                                )
                                _thumb = render_single_particle_crop(
                                    raw_img=base_display_img,
                                    mask=_m2d_int,
                                    pid=_pid,
                                    phase_class=_curr_norm,
                                    crop_size=140,
                                    pad_ratio=0.45,
                                    slices=_studio_slices,
                                    manual_polygons=active_manual_polygons,
                                    fallback_centroid=_fb_cent,
                                    overlay_mode=_studio_overlay_mode,
                                )
                                with _grid_cols[_c_i]:
                                    st.image(_thumb, **_FULL_WIDTH_IMAGE_KWARGS)
                                    _ver_tag = " · ✅ Verified" if _pid in _verified_map else ""
                                    st.caption(f"**#{_pid}** · {_d_um:.1f} µm · {_conf_v:.0f}%{_ver_tag}")
                                    _def_disp = _KEY_TO_CARD_DISPLAY.get(
                                        _curr_norm,
                                        "🟤 Unclassified (Artifact / Train to Reject)",
                                    )
                                    _def_idx = _CARD_LABEL_OPTIONS.index(_def_disp)
                                    _chosen_lbl = st.selectbox(
                                        f"Label #{_pid}",
                                        options=_CARD_LABEL_OPTIONS,
                                        index=_def_idx,
                                        key=f"ss_card_sel_{clean_stem}_{_pid}_{_curr_norm}",
                                        label_visibility="collapsed",
                                    )
                                    _card_selections[_pid] = (_curr_norm, str(_chosen_lbl), _rec)

                        _submit_verify = st.form_submit_button(
                            f"✅ Verify & Save All {len(_page_records)} Cards on This Page to Training Bank",
                            type="primary",
                            use_container_width=True,
                        )

                    if _submit_verify:
                        _n_changed = 0
                        _n_confirmed = 0
                        _n_skipped = 0
                        _rows_for_bank: list[dict] = []
                        if "manual_phase_overrides" not in st.session_state:
                            st.session_state["manual_phase_overrides"] = {}

                        for _pid, (_orig_cls, _chosen_cls, _rec) in _card_selections.items():
                            _mapped_cls = _CARD_DISPLAY_TO_KEY.get(_chosen_cls, "__skip__")
                            if _mapped_cls == "__skip__":
                                _n_skipped += 1
                                continue

                            if _mapped_cls != _orig_cls:
                                st.session_state["manual_phase_overrides"][int(_pid)] = _mapped_cls
                                _n_changed += 1
                            else:
                                _n_confirmed += 1

                            _row_copy = dict(_rec)
                            _row_copy["label"] = _mapped_cls
                            _rows_for_bank.append(_row_copy)

                        _n_saved_bank = 0
                        if _rows_for_bank:
                            _bank_sub_df = _attach_missing_shape_features(
                                pd.DataFrame(_rows_for_bank),
                                active_manual_polygons,
                                float(pixel_to_um_ratio),
                            )
                            _, _n_saved_bank = upsert_training_samples(
                                _bank_path, image_name, _bank_sub_df, label_col="label"
                            )

                        if _n_changed > 0:
                            for _ek in [
                                _k for _k in list(st.session_state.keys())
                                if str(_k).startswith("particle_data_editor")
                            ]:
                                del st.session_state[_ek]

                        _msg_parts = [
                            f"corrected: {_n_changed}",
                            f"confirmed: {_n_confirmed}",
                        ]
                        if _n_skipped > 0:
                            _msg_parts.append(f"skipped: {_n_skipped}")
                        st.session_state["_ss_ml_hub_flash"] = (
                            f"✅ Verified & added {_n_saved_bank} particle(s) to `{_bank_path.name}` "
                            f"({', '.join(_msg_parts)})."
                        )
                        st.rerun()

                # Action Bar right below the Verification Grid
                _act1, _act2, _act3, _act4, _act5 = st.columns([1.2, 1.1, 1.25, 1.0, 0.9])
                with _act1:
                    if st.button(
                        "🔵 Auto-Add 25 Clean Spheres from This Image",
                        use_container_width=True,
                        key="ss_studio_add_spheres",
                    ):
                        _sph_sub = sample_clean_spheres_for_bank(classified_df, n_samples=25)
                        if _sph_sub.empty:
                            st.warning("No high-confidence clean spheres found in this image.")
                        else:
                            _updated_b, _n_up = upsert_training_samples(
                                _bank_path, image_name, _sph_sub, label_col="label"
                            )
                            st.session_state["_ss_ml_hub_flash"] = (
                                f"Added {_n_up} clean spheres from `{image_name}` to `{_bank_path.name}` "
                                f"(bank total: {len(_updated_b):,})."
                            )
                            st.rerun()

                with _act2:
                    if st.button(
                        "➕ Also Save Manual Canvas Edits",
                        use_container_width=True,
                        key="ss_studio_save_canvas",
                    ):
                        _n_up, _tot_b = _save_manual_canvas_edits_to_bank(
                            classified_df,
                            manual_items_key,
                            active_manual_polygons,
                            float(pixel_to_um_ratio),
                            _bank_path,
                            image_name,
                        )
                        if _n_up == 0:
                            st.info("No manual canvas reclassifications or drawn objects on this image yet.")
                        else:
                            st.session_state["_ss_ml_hub_flash"] = (
                                f"Saved {_n_up} manual edit(s) from `{image_name}` to `{_bank_path.name}` "
                                f"(bank total: {_tot_b:,})."
                            )
                            st.rerun()

                with _act3:
                    if st.button(
                        "🧠 Train / Retrain Lab Shape Model",
                        type="primary",
                        use_container_width=True,
                        key="ss_studio_train_btn",
                        disabled=(not SHAPE_ML_AVAILABLE or _bank_df.empty),
                    ):
                        try:
                            _trained_bundle = train_shape_classifier(
                                _bank_df,
                                model_name=_safe_series_name,
                                save_dir=DEFAULT_SELF_SHAPING_MODELS_DIR,
                            )
                            st.session_state["_ss_last_train_report"] = {
                                "model_name": _trained_bundle["model_name"],
                                "model_path": _trained_bundle["model_path"],
                                "n_samples": _trained_bundle["n_samples"],
                                "n_images": _trained_bundle["n_images"],
                                "cv_metrics": _trained_bundle["cv_metrics"],
                            }
                            st.rerun()
                        except Exception as _train_err:
                            st.error(f"Could not train model yet: {_train_err}")

                with _act4:
                    _dl_sheet_rgb = render_shape_qc_contact_sheet(
                        raw_img=base_display_img,
                        mask=padded_masks,
                        df=_qc_work,
                        target_class=qc_target_opt,
                        max_items=24,
                        cols=6,
                        manual_polygons=active_manual_polygons,
                        overlay_mode=_studio_overlay_mode,
                    )
                    if _dl_sheet_rgb is not None:
                        _buf_cs_dl = io.BytesIO()
                        Image.fromarray(_dl_sheet_rgb).save(_buf_cs_dl, format="PNG", compress_level=1)
                        st.download_button(
                            "📥 Download Contact Sheet (PNG)",
                            data=_buf_cs_dl.getvalue(),
                            file_name=f"phasepix_qc_contact_sheet_{clean_stem}.png",
                            mime="image/png",
                            use_container_width=True,
                            key="ss_studio_dl_cs",
                        )
                    else:
                        st.button(
                            "📥 Download Contact Sheet (PNG)",
                            disabled=True,
                            use_container_width=True,
                            key="ss_studio_dl_cs_disabled",
                        )

                with _act5:
                    with st.popover("🗑️ Manage / Clear Bank", use_container_width=True):
                        st.caption(f"Bank file: `{_bank_path.name}`")
                        if st.button(
                            f"Remove `{image_name}` Samples Only",
                            use_container_width=True,
                            key="ss_studio_rm_img",
                            disabled=_bank_df.empty,
                        ):
                            remove_image_from_bank(_bank_path, image_name)
                            st.session_state["_ss_ml_hub_flash"] = (
                                f"Removed all samples from `{image_name}` in `{_bank_path.name}`."
                            )
                            st.rerun()
                        _confirm_wipe_studio = st.checkbox(
                            "Confirm reset entire training bank",
                            value=False,
                            key="ss_studio_confirm_wipe",
                        )
                        if st.button(
                            "Reset Entire Training Bank",
                            type="secondary",
                            use_container_width=True,
                            disabled=not _confirm_wipe_studio,
                            key="ss_studio_clear_bank",
                        ):
                            clear_training_bank(_bank_path)
                            st.session_state.pop("_ss_last_train_report", None)
                            st.session_state["_ss_ml_hub_flash"] = (
                                f"Cleared training bank `{_bank_path.name}`."
                            )
                            st.rerun()

                _last_rep = st.session_state.get("_ss_last_train_report")
                if (
                    SHAPE_ML_AVAILABLE
                    and (
                        not isinstance(_last_rep, dict)
                        or str(_last_rep.get("model_name", "")) != _safe_series_name
                    )
                ):
                    _disk_model_path = get_model_path(
                        _safe_series_name, DEFAULT_SELF_SHAPING_MODELS_DIR
                    )
                    if _disk_model_path.exists():
                        try:
                            _disk_bundle = get_cached_shape_ml_bundle(
                                str(_disk_model_path),
                                float(_disk_model_path.stat().st_mtime),
                            )
                            if isinstance(_disk_bundle, dict) and _disk_bundle.get("cv_metrics"):
                                _last_rep = {
                                    "model_name": str(_disk_bundle.get("model_name", _safe_series_name)),
                                    "model_path": str(_disk_model_path),
                                    "n_samples": int(_disk_bundle.get("n_samples", 0)),
                                    "n_images": int(_disk_bundle.get("n_images", 0)),
                                    "cv_metrics": _disk_bundle["cv_metrics"],
                                }
                                st.session_state["_ss_last_train_report"] = _last_rep
                        except Exception:
                            pass

                if isinstance(_last_rep, dict) and _last_rep.get("cv_metrics"):
                    _cv = _last_rep["cv_metrics"]
                    _rep_c1, _rep_c2, _rep_c3 = st.columns(3)
                    _rep_c1.metric("CV Macro-F1", f"{_cv['macro_f1']:.3f}")
                    _rep_c2.metric("Balanced Accuracy", f"{_cv['balanced_accuracy']:.3f}")
                    _rep_c3.metric("Samples / Images", f"{_last_rep['n_samples']} / {_last_rep['n_images']}")
                    st.info(f"**Readiness Verdict:** {_cv['readiness']}")

                    _pf1_col, _cm_col = st.columns([0.8, 1.4])
                    with _pf1_col:
                        st.markdown("**Per-Class F1 (Stratified k-Fold CV):**")
                        _pf1_df = pd.DataFrame(
                            [{"Class": k, "F1": v} for k, v in (_cv.get("per_class_f1") or {}).items()]
                        )
                        st.dataframe(_pf1_df, use_container_width=True, hide_index=True)
                    with _cm_col:
                        st.markdown("**Out-of-Fold Confusion Matrix (rows=true, cols=pred):**")
                        if isinstance(_cv.get("confusion_matrix"), pd.DataFrame):
                            st.dataframe(_cv["confusion_matrix"], use_container_width=True)

                    _audit_df = _cv.get("audit_df")
                    if isinstance(_audit_df, pd.DataFrame):
                        _show_audit_panel = st.toggle(
                            f"🔍 Audit Conflicting Bank Labels ({len(_audit_df)} conflicts out of {_last_rep['n_samples']})",
                            value=bool(len(_audit_df) > 0),
                            key="ss_studio_show_audit_toggle",
                        )
                        if _show_audit_panel:
                            with st.container(border=True):
                                if _audit_df.empty:
                                    st.success("Zero out-of-fold disagreements across the Training Bank!")
                                else:
                                    _audit_disp = _audit_df.head(20).rename(
                                        columns={
                                            "image_name": "Image",
                                            "particle_id": "#ID",
                                            "label": "Your Label",
                                            "oof_pred": "Model Predicts",
                                            "oof_pred_prob": "Model Conf %",
                                            "tri_fill_hull": "T_hull",
                                            "hull_circularity": "hCirc",
                                            "rot_aspect_ratio": "AR",
                                            "opt_rim_contrast": "Rim Contrast",
                                        }
                                    )
                                    _aud_show_cols = [
                                        c for c in (
                                            "Image",
                                            "#ID",
                                            "Your Label",
                                            "Model Predicts",
                                            "Model Conf %",
                                            "T_hull",
                                            "hCirc",
                                            "AR",
                                            "Rim Contrast",
                                        )
                                        if c in _audit_disp.columns
                                    ]
                                    st.dataframe(
                                        _audit_disp[_aud_show_cols],
                                        use_container_width=True,
                                        hide_index=True,
                                    )

                                    _audit_curr = _audit_df[
                                        _audit_df["image_name"].astype(str) == str(image_name)
                                    ].head(12)
                                    if _audit_curr.empty:
                                        _other_imgs = sorted(
                                            {str(x) for x in _audit_df["image_name"].tolist()}
                                        )
                                        st.caption(
                                            "No conflicts on the currently open image. Switch with "
                                            "**⬅️ Prev Image / Next Image ➡️** to review: "
                                            + ", ".join(f"`{fn}`" for fn in _other_imgs[:6])
                                        )
                                    else:
                                        _AUDIT_DISPLAY_TO_ACTION = {
                                            "✅ Keep Current Label": "__keep__",
                                            "🔵 sphere": "sphere",
                                            "🟢 triangle": "triangle",
                                            "🔴 rod": "rod",
                                            "🟠 quadrilateral": "quadrilateral",
                                            "🟣 polygon": "polygon",
                                            "🟤 Unclassified": "Unclassified",
                                            "🗑️ Remove from Bank (Bad Mask)": "__delete__",
                                        }
                                        _AUDIT_OPTS = list(_AUDIT_DISPLAY_TO_ACTION.keys())
                                        _aud_m2d_int = None
                                        _aud_slices = None
                                        if isinstance(padded_masks, np.ndarray) and padded_masks.size > 0:
                                            _am = padded_masks.squeeze() if padded_masks.ndim == 3 else padded_masks
                                            _aud_m2d_int = (
                                                _am if np.issubdtype(_am.dtype, np.integer) else _am.astype(np.int32)
                                            )
                                            if int(_aud_m2d_int.max()) > 0:
                                                _aud_slices = find_objects(_aud_m2d_int)

                                        st.markdown(
                                            f"**Review conflicts on `{image_name}` ({len(_audit_curr)} shown, Outline Only):**"
                                        )
                                        with st.form(key="ss_audit_fix_form"):
                                            _aud_choices: dict[int, Tuple[str, str]] = {}
                                            _aud_recs = _audit_curr.to_dict(orient="records")
                                            for _ar_start in range(0, len(_aud_recs), 4):
                                                _aud_cols = st.columns(4)
                                                for _ac_i, _arec in enumerate(_aud_recs[_ar_start : _ar_start + 4]):
                                                    _apid = int(_arec["particle_id"])
                                                    _acur_lbl = str(_arec["label"])
                                                    _apred_lbl = str(_arec["oof_pred"])
                                                    _aprob = float(_arec.get("oof_pred_prob", 0.0) or 0.0)
                                                    _athumb = render_single_particle_crop(
                                                        raw_img=base_display_img,
                                                        mask=_aud_m2d_int,
                                                        pid=_apid,
                                                        phase_class=_acur_lbl,
                                                        crop_size=140,
                                                        pad_ratio=0.45,
                                                        slices=_aud_slices,
                                                        manual_polygons=active_manual_polygons,
                                                        overlay_mode="outline_only",
                                                    )
                                                    with _aud_cols[_ac_i]:
                                                        st.image(_athumb, **_FULL_WIDTH_IMAGE_KWARGS)
                                                        st.caption(
                                                            f"**#{_apid}** · Your: `{_acur_lbl}` → "
                                                            f"Model: `{_apred_lbl}` ({_aprob:.0f}%)"
                                                        )
                                                        _achosen = st.selectbox(
                                                            f"Audit #{_apid}",
                                                            options=_AUDIT_OPTS,
                                                            index=0,
                                                            key=f"ss_audit_sel_{clean_stem}_{_apid}_{_acur_lbl}",
                                                            label_visibility="collapsed",
                                                        )
                                                        _aud_choices[_apid] = (_acur_lbl, str(_achosen))

                                            _submit_audit = st.form_submit_button(
                                                "🔧 Apply Audit Fixes to Training Bank",
                                                type="primary",
                                                use_container_width=True,
                                            )

                                        if _submit_audit:
                                            _to_delete: list[Tuple[str, int]] = []
                                            _to_relabel: dict[Tuple[str, int], str] = {}
                                            _resolved_pids: set[int] = set()
                                            if "manual_phase_overrides" not in st.session_state:
                                                st.session_state["manual_phase_overrides"] = {}
                                            for _apid, (_old_l, _act_disp) in _aud_choices.items():
                                                _act_val = _AUDIT_DISPLAY_TO_ACTION.get(_act_disp, "__keep__")
                                                if _act_val == "__keep__":
                                                    continue
                                                if _act_val == "__delete__":
                                                    _to_delete.append((str(image_name), int(_apid)))
                                                    _resolved_pids.add(int(_apid))
                                                elif _act_val != _old_l:
                                                    _to_relabel[(str(image_name), int(_apid))] = _act_val
                                                    st.session_state["manual_phase_overrides"][int(_apid)] = _act_val
                                                    _resolved_pids.add(int(_apid))
                                            if _to_delete:
                                                delete_bank_samples(_bank_path, _to_delete)
                                            _n_rel = 0
                                            if _to_relabel:
                                                _, _n_rel = relabel_bank_samples(_bank_path, _to_relabel)
                                            if _resolved_pids:
                                                _rem_aud = _audit_df[
                                                    ~(
                                                        (_audit_df["image_name"].astype(str) == str(image_name))
                                                        & (_audit_df["particle_id"].isin(_resolved_pids))
                                                    )
                                                ].reset_index(drop=True)
                                                st.session_state["_ss_last_train_report"]["cv_metrics"]["audit_df"] = _rem_aud
                                            st.session_state["_ss_ml_hub_flash"] = (
                                                f"🔧 Applied audit fixes (relabelled: {_n_rel}, removed: {len(_to_delete)}) — "
                                                "click **🧠 Train / Retrain Lab Shape Model** to update Macro-F1."
                                            )
                                            st.rerun()

                    else:
                        st.caption(
                            "🔍 **Audit Conflicting Bank Labels:** Click **🧠 Train / Retrain Lab Shape Model** "
                            "above to run Stratified k-Fold CV and review out-of-fold disagreements here."
                        )

                    if st.button(
                        f"✅ Activate This Trained Model ({_last_rep['model_name']})",
                        type="primary",
                        use_container_width=True,
                        key="ss_studio_activate_btn",
                    ):
                        st.session_state["_pending_activate_ss_ml_model"] = True
                        st.session_state["_pending_ss_ml_model_path"] = _last_rep["model_path"]
                        st.rerun()
                else:
                    st.caption(
                        "🔍 **Audit Conflicting Bank Labels:** Click **🧠 Train / Retrain Lab Shape Model** "
                        "above to run Stratified k-Fold CV and review out-of-fold disagreements here."
                    )

        # Full-width Size Distribution section beneath image + table
        st.subheader("3. Size Distribution")

        # 👑 Opt-in: pool the INTACT equatorial corona globules into the matrix-fat PSD.
        # A corona globule cleaved through its equator shows its true diameter, so it may
        # legitimately join the fat population; cleaved fragments stay excluded.
        include_corona_in_fat_psd = False
        if sample_type == "Whipped Emulsion":
            include_corona_in_fat_psd = st.checkbox(
                "👑 Include Intact Corona Fat in Fat PSD",
                value=False,
                key="include_corona_in_fat_psd",
                help=(
                    "Pools every intact corona globule (phase_class = corona_fat with "
                    f"circularity ≥ {float(corona_min_circularity):.2f}) into the Fat "
                    "Particles size distribution below. Cleaved / incomplete fragments stay "
                    "excluded, exactly like the warm-gold interior adsorbed globules."
                ),
            )

        # Fixed physical bar width (∆µm): every bar covers the same diameter interval, so
        # bar heights (% of that phase) stay directly comparable between micrographs with
        # very different particle counts (e.g. n = 3176 fat particles).
        if sample_type == "Emulsion":
            # Single-phase: only one histogram exists — no unused air column.
            # CLSM labels it as silica (the dispersed phase actually measured).
            fat_bin_width = st.select_slider(
                (
                    "🟣 Silica Histogram Step (∆µm)"
                    if is_clsm_mode
                    else "🟧 Fat Histogram Step (∆µm)"
                ),
                options=[
                    0.2, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5,
                    5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0,
                ],
                value=0.5,
                key=f"fat_bin_width_{clean_stem}",
                help=(
                    (
                        "Width of each silica-microsphere histogram bar. 0.5 µm resolves "
                        "the 3–30 µm sphere population while keeping every bar comparable "
                        "(all bars sum to 100%)."
                    )
                    if is_clsm_mode
                    else (
                        "Width of each fat-particle histogram bar. 0.5 µm resolves fine emulsion "
                        "globules while keeping every bar comparable (all bars sum to 100%)."
                    )
                ),
            )
            air_bin_width = 10.0
        else:
            col_bin_fat, col_bin_air = st.columns(2)
            with col_bin_fat:
                fat_bin_width = st.select_slider(
                    "🟧 Fat Histogram Step (∆µm)",
                    options=[
                        0.2, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5,
                        5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0,
                    ],
                    value=0.5,
                    key=f"fat_bin_width_{clean_stem}",
                    help=(
                        "Width of each fat-particle histogram bar. 0.5 µm resolves fine emulsion "
                        "globules while keeping every bar comparable (all bars sum to 100%)."
                    ),
                )
            with col_bin_air:
                air_bin_width = st.select_slider(
                    "🟦 Air Histogram Step (∆µm)",
                    options=[2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0],
                    value=10.0,
                    key=f"air_bin_width_{clean_stem}",
                    help=(
                        "Width of each air-bubble histogram bar. Bubble diameters span a much "
                        "wider range, so a coarser step (10 µm by default) avoids hundreds of bins."
                    ),
                )

        def _render_phase_distribution(phase_key: str, title: str, png_name: str, dl_prefix: str):
            """Render one phase PSD and export exactly the data behind the bars."""
            _fat_slot_phases = ("fat_particles", CLSM_PHASE_KEY)
            bin_width = float(
                fat_bin_width if phase_key in _fat_slot_phases else air_bin_width
            )
            # 👑 Fat PSD source: optionally pooled with the intact corona globules.
            psd_df = classified_df
            if phase_key == "fat_particles" and include_corona_in_fat_psd:
                psd_df = _include_intact_corona_in_fat_psd(
                    classified_df, float(corona_min_circularity)
                )
            fig_phase, _ = plot_single_phase_distribution(
                psd_df,
                phase_class=phase_key,
                title=title,
                color=PALETTE_COLORS.get(phase_key),
                bin_width=bin_width,
            )
            st.pyplot(fig_phase, use_container_width=True)

            # Exact binned plot table (Σ = 100%) mirroring the rendered bars: this is
            # the only thing needed to re-create the chart in Excel / Origin / Prism.
            binned_table = compute_phase_histogram_table(
                psd_df,
                phase_class=phase_key,
                bin_width=bin_width,
            )

            buf_png = io.BytesIO()
            fig_phase.savefig(buf_png, format="png", dpi=300, bbox_inches="tight")
            plt.close(fig_phase)

            col_png, col_csv = st.columns(2)
            with col_png:
                st.download_button(
                    label=f"📥 Download {dl_prefix} Plot (PNG)",
                    data=buf_png.getvalue(),
                    file_name=png_name,
                    mime="image/png",
                    use_container_width=True,
                    key=f"dl_png_{phase_key}_{clean_stem}",
                )
            with col_csv:
                st.download_button(
                    label=f"📥 Download {dl_prefix} Plot Data (CSV)",
                    data=binned_table.to_csv(index=False).encode("utf-8"),
                    file_name=f"phasepix_{phase_key}_plot_data_{clean_stem}.csv",
                    mime="text/csv",
                    use_container_width=True,
                    disabled=binned_table.empty,
                    key=f"dl_plot_data_{phase_key}_{clean_stem}",
                    help=(
                        "Clean binned histogram series (bin interval, numeric bin centre, "
                        "bin bounds, count, percentage, cumulative %) — ready to re-plot "
                        "the bars in Excel, Origin or GraphPad Prism."
                    ),
                )

            # Same table on screen, so the exported CSV is verifiable at a glance
            with st.expander(
                f"📊 View Exact Binned Percentage Table — {dl_prefix} (Σ = 100%)",
                expanded=False,
            ):
                if binned_table.empty:
                    st.info(
                        f"No {dl_prefix.lower()} objects are available for a binned percentage table."
                    )
                else:
                    st.caption(
                        f"∆ = {bin_width:g} µm · "
                        f"n = {int(binned_table['Count (n)'].sum()):,} · "
                        f"Σ = 100% of the {dl_prefix.lower()} population · "
                        f"{len(binned_table)} intervals · "
                        f"this is exactly the `📥 Download {dl_prefix} Plot Data (CSV)` table"
                    )
                    st.dataframe(
                        binned_table,
                        use_container_width=True,
                        hide_index=True,
                        height=260,
                    )

        if sample_type == "Whipped Emulsion":
            col_plot_fat, col_plot_air = st.columns(2)
            with col_plot_fat:
                _render_phase_distribution(
                    "fat_particles",
                    "Fat Particles Size Distribution",
                    f"phasepix_fat_distribution_{clean_stem}.png",
                    "Fat",
                )
            with col_plot_air:
                _render_phase_distribution(
                    "air_bubbles",
                    "Air Bubbles Size Distribution",
                    f"phasepix_air_distribution_{clean_stem}.png",
                    "Air",
                )
        elif sample_type == "Emulsion":
            if is_clsm_mode:
                _render_phase_distribution(
                    CLSM_PHASE_KEY,
                    "Silica Size Distribution",
                    f"phasepix_silica_distribution_{clean_stem}.png",
                    "Silica",
                )
            elif is_self_shaping_mode:
                st.markdown("#### 🔷 Geometric Shape Composition & Per-Class Summary")
                fig_shape_dash, _ = plot_shape_composition(shape_summary_df, dpi=130)
                st.pyplot(fig_shape_dash, use_container_width=True)
                buf_shape_dash = io.BytesIO()
                fig_shape_dash.savefig(buf_shape_dash, format="png", dpi=300, bbox_inches="tight")
                plt.close(fig_shape_dash)

                col_ss_png, col_ss_csv = st.columns(2)
                with col_ss_png:
                    st.download_button(
                        label="📥 Download Shape Composition Plot (PNG)",
                        data=buf_shape_dash.getvalue(),
                        file_name=f"phasepix_shape_composition_{clean_stem}.png",
                        mime="image/png",
                        use_container_width=True,
                        key=f"dl_shape_comp_png_dash_{clean_stem}",
                    )
                with col_ss_csv:
                    st.download_button(
                        label="📥 Download Shape Summary Table (CSV)",
                        data=shape_summary_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"phasepix_shape_summary_{clean_stem}.csv",
                        mime="text/csv",
                        use_container_width=True,
                        key=f"dl_shape_sum_csv_dash_{clean_stem}",
                    )
                st.dataframe(
                    _format_shape_summary_for_ui(shape_summary_df),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "*Note: Moment diameters D[3,2] and D[4,3] assume spherical 3D geometry "
                    "and are therefore reported strictly for Spheres; anisotropic shapes "
                    "are characterized by projected area, equivalent 2D diameter d_eq, "
                    "major/minor axes (L, W), and aspect ratio.*"
                )

                _ss_psd_choice = st.selectbox(
                    "Equivalent Diameter PSD Subset",
                    options=["All Classified Shapes", *SELF_SHAPING_CLASSES],
                    index=0,
                    key=f"ss_psd_subset_{clean_stem}",
                )
                if _ss_psd_choice == "All Classified Shapes":
                    _ss_psd_df = classified_df.copy()
                    if not _ss_psd_df.empty and "phase_class" in _ss_psd_df.columns:
                        _in_ss = _ss_psd_df["phase_class"].astype(str).str.lower().isin(SELF_SHAPING_CLASSES)
                        _ss_psd_df.loc[_in_ss, "phase_class"] = "fat_particles"
                    fig_ss_psd, _ = plot_single_phase_distribution(
                        _ss_psd_df,
                        phase_class="fat_particles",
                        title="Equivalent Diameter Distribution (All Classified Shapes)",
                        color="#37AFFF",
                        bin_width=float(fat_bin_width),
                    )
                    st.pyplot(fig_ss_psd, use_container_width=True)
                    _ss_binned = compute_phase_histogram_table(
                        _ss_psd_df, phase_class="fat_particles", bin_width=float(fat_bin_width)
                    )
                    _buf_ss_psd = io.BytesIO()
                    fig_ss_psd.savefig(_buf_ss_psd, format="png", dpi=300, bbox_inches="tight")
                    plt.close(fig_ss_psd)
                    c_p1, c_p2 = st.columns(2)
                    with c_p1:
                        st.download_button(
                            "📥 Download All-Shapes PSD Plot (PNG)",
                            data=_buf_ss_psd.getvalue(),
                            file_name=f"phasepix_all_shapes_psd_{clean_stem}.png",
                            mime="image/png",
                            use_container_width=True,
                            key=f"dl_ss_psd_png_{clean_stem}",
                        )
                    with c_p2:
                        st.download_button(
                            "📥 Download All-Shapes PSD Data (CSV)",
                            data=_ss_binned.to_csv(index=False).encode("utf-8"),
                            file_name=f"phasepix_all_shapes_psd_{clean_stem}.csv",
                            mime="text/csv",
                            use_container_width=True,
                            disabled=_ss_binned.empty,
                            key=f"dl_ss_psd_csv_{clean_stem}",
                        )
                else:
                    _render_phase_distribution(
                        _ss_psd_choice,
                        f"{_ss_psd_choice.title()} Equivalent Diameter Distribution",
                        f"phasepix_{_ss_psd_choice}_distribution_{clean_stem}.png",
                        _ss_psd_choice.title(),
                    )
            else:
                _render_phase_distribution(
                    "fat_particles",
                    "Fat Particles Size Distribution",
                    f"phasepix_fat_distribution_{clean_stem}.png",
                    "Fat",
                )
        else:
            _render_phase_distribution(
                "air_bubbles",
                "Air Bubbles Size Distribution",
                f"phasepix_air_distribution_{clean_stem}.png",
                "Air",
            )

    # ---------------- TAB 2: MANUAL CORRECTION ----------------
    elif active_tab == "🖌️ Manual Correction":
        st.subheader("🖌️ Manual Object Addition & Overlapping Pore Correction")
        st.markdown(
            "Draw missed features (e.g. large air bubbles or pores) directly on the micrograph. "
            "**Additive Workflow**: Drawn objects are permanently saved to your session dataset and rendered "
            "directly on the canvas background, so switching tabs will never erase your manual corrections."
        )

        manual_items_key = f"saved_manual_items_{image_name}"
        if manual_items_key not in st.session_state:
            st.session_state[manual_items_key] = []
        saved_items = st.session_state[manual_items_key]

        # Flash message for actions that are followed by st.rerun() (e.g. the
        # Click-to-Reclassify batch), so the user actually sees what happened.
        _manual_flash = st.session_state.pop("_manual_flash", None)
        if _manual_flash:
            st.success(_manual_flash, icon="✅")

        # Inject modern sticky CSS for toolbar
        st.markdown(
            """
<style>
div[data-testid="stVerticalBlock"] > div:has(div.sticky-toolbar-marker) {
    position: sticky;
    top: 2.8rem;
    z-index: 999;
    background-color: rgba(255, 255, 255, 0.96);
    padding: 10px 14px;
    border-radius: 10px;
    border: 1px solid #e0e0e0;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    backdrop-filter: blur(6px);
}
@media (prefers-color-scheme: dark) {
    div[data-testid="stVerticalBlock"] > div:has(div.sticky-toolbar-marker) {
        background-color: rgba(26, 28, 36, 0.96);
        border: 1px solid #3a3f50;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }
}
</style>
""",
            unsafe_allow_html=True,
        )

        # Micrograph PIL conversion
        if len(analysis_img.shape) == 2:
            manual_pil = Image.fromarray(analysis_img).convert("RGB")
        else:
            manual_pil = Image.fromarray(analysis_img)
        m_img_w, m_img_h = manual_pil.size

        # Sticky Floating Toolbar
        with st.container():
            st.markdown('<div class="sticky-toolbar-marker"></div>', unsafe_allow_html=True)

            # Row 1: Selection Method (short labels -> all four fit on one row)
            assist_mode = st.radio(
                "Selection Method",
                MANUAL_SELECTION_METHODS,
                index=0,
                horizontal=True,
                key=MANUAL_MODE_WIDGET_KEY,
                format_func=(
                    lambda m: (
                        "🪄 1-Click Enclosed Shape"
                        if (is_self_shaping_mode and m == MANUAL_MODE_ONE_CLICK)
                        else m
                    )
                ),
                help=(
                    "📦 AI Smart Box (SAM): Draw a rectangle around a bubble/particle — SAM AI "
                    "(or vertex-preserving brightfield extractor in Self-Shaping mode) fits the true boundary.\n"
                    "🎨 Click to Reclassify (Group Click): Every segmented particle is painted on the "
                    "canvas; pick a target phase and click particles one by one to reassign them in bulk.\n"
                    "📐 Exact Smooth Curve (Points): Click points around the object — connects corners "
                    "with straight polygon segments or a periodic spline (0.0 px shift).\n"
                    "🪄 1-Click Dark Pore / Enclosed Shape: Click inside the object — PhasePix auto-detects "
                    "the boundary."
                ),
            )

            straight_polygon_edges = False
            if is_self_shaping_mode:
                if "ss_outline_only_spheres" not in st.session_state:
                    st.session_state["ss_outline_only_spheres"] = False
                if "ss_outline_only_spheres_canvas" not in st.session_state:
                    st.session_state["ss_outline_only_spheres_canvas"] = bool(
                        st.session_state["ss_outline_only_spheres"]
                    )
                if assist_mode.startswith("📐 Exact Smooth"):
                    _tb_c1, _tb_c2 = st.columns(2)
                    with _tb_c1:
                        straight_polygon_edges = st.checkbox(
                            "📐 Straight Polygon Edges (ideal for triangles/quads)",
                            value=True,
                            key="self_shaping_straight_edges_chk",
                            help=(
                                "Connects clicked corners with straight polygon segments instead of "
                                "a rounded periodic B-spline so triangles and quadrilaterals keep sharp vertices."
                            ),
                        )
                    with _tb_c2:
                        _canvas_outline_spheres = st.checkbox(
                            "🔍 Highlight Non-Spherical Shapes (Outline-Only Spheres)",
                            key="ss_outline_only_spheres_canvas",
                            on_change=_sync_ss_outline_from_canvas,
                            help=(
                                "Keeps Spheres as crisp thin blue outlines only so non-spherical "
                                "shapes and Unclassified artifacts stand out immediately."
                            ),
                        )
                else:
                    _canvas_outline_spheres = st.checkbox(
                        "🔍 Highlight Non-Spherical Shapes (Outline-Only Spheres)",
                        key="ss_outline_only_spheres_canvas",
                        on_change=_sync_ss_outline_from_canvas,
                        help=(
                            "Keeps Spheres as crisp thin blue outlines only so non-spherical "
                            "shapes and Unclassified artifacts stand out immediately."
                        ),
                    )
                st.session_state["ss_outline_only_spheres"] = bool(_canvas_outline_spheres)

            # Row 1b: SAM backbone selector (Smart Box only). Heavier backbones trade
            # loading time / unified memory for maximum boundary precision.
            active_sam_type = "vit_b"
            if assist_mode.startswith("📦 AI Smart Box"):
                sam_model_choice = st.selectbox(
                    "🧠 SAM Backbone (Smart Box AI)",
                    options=[
                        "vit_b — Base (375 MB, Instant)",
                        "vit_l — Large (1.25 GB, Balanced)",
                        "vit_h — Huge (2.56 GB, Max Precision for Complex Edges)",
                    ],
                    index=0,
                    key="sam_backbone_select",
                    help=(
                        "Select 'vit_h' (2.56 GB) to leverage your 48 GB RAM for maximum "
                        "boundary accuracy on faint, blurry, or crystallized droplets/pores. "
                        "vit_l is the balanced option; vit_b loads instantly."
                    ),
                )
                active_sam_type = sam_model_choice.split(" ")[0].strip()

            # Row 2: Target Phase Assignment (Col 1) and Action Buttons (Col 2)
            click_target_phase = ""
            t_row2_col1, t_row2_col2 = st.columns([1.6, 1.2])
            with t_row2_col1:
                if assist_mode.startswith("🎨"):
                    # Group Click Mode: pick what the clicked EXISTING particles become.
                    if is_clsm_mode:
                        click_phase_options = [
                            CLSM_PHASE_KEY,
                            "Unclassified",
                            "🗑️ Delete (Exclude)",
                        ]
                    elif is_self_shaping_mode:
                        click_phase_options = [
                            *SELF_SHAPING_CLASSES,
                            "Unclassified",
                            "🗑️ Delete (Exclude)",
                        ]
                    elif is_emulsion_ui:
                        click_phase_options = ["fat_particles", "Unclassified", "🗑️ Delete (Exclude)"]
                    else:
                        click_phase_options = [
                            "adsorbed_fat",
                            "corona_fat",
                            "fat_particles",
                            "air_bubbles",
                            "Unclassified",
                            "🗑️ Delete (Exclude)",
                        ]
                    click_target_phase = st.radio(
                        "Assign Clicked Particles As",
                        options=click_phase_options,
                        index=0,
                        horizontal=True,
                        help=(
                            "Choose the target phase, then click directly on as many existing "
                            "particles as you want (one click each). Yellow particles are the AI's "
                            "Unclassified detections, sky-cyan are silica microspheres, orange "
                            "are matrix fat, gold adsorbed fat and blue air bubbles. Every dot is "
                            "drawn in the target colour; press "
                            "'✅ Apply Phase to Clicked Particles' to commit. "
                            "'🗑️ Delete (Exclude)' removes the clicked particles from the analysis."
                        ),
                    )
                    default_manual_phase = (
                        CLSM_PHASE_KEY
                        if is_clsm_mode
                        else (
                            "sphere"
                            if is_self_shaping_mode
                            else ("fat_particles" if is_emulsion_ui else "air_bubbles")
                        )
                    )
                elif is_clsm_mode:
                    default_manual_phase = st.radio(
                        "Assign New Manual Objects As",
                        options=[CLSM_PHASE_KEY, "Auto (by Min/Max Size)"],
                        index=0,
                        horizontal=True,
                        help=(
                            "Confocal Fluorescence: manually added objects are silica "
                            "microspheres, or classified automatically by the Min/Max "
                            "Microsphere size range."
                        ),
                    )
                elif is_self_shaping_mode:
                    default_manual_phase = st.radio(
                        "Assign New Manual Objects As",
                        options=[
                            "Auto (5-Class Geometry)",
                            *SELF_SHAPING_CLASSES,
                            "Unclassified",
                        ],
                        index=0,
                        horizontal=True,
                        help=(
                            "Self-Shaping Emulsion: Auto (5-Class Geometry) runs the "
                            "geometric shape classifier on the drawn contour automatically."
                        ),
                    )
                elif is_emulsion_ui:
                    default_manual_phase = st.radio(
                        "Assign New Manual Objects As",
                        options=["fat_particles", "Auto (by Min/Max Size)"],
                        index=0,
                        horizontal=True,
                        help=(
                            "Single-phase emulsion: manual objects are fat droplets, or classified "
                            "automatically by the Min/Max Fat size range."
                        ),
                    )
                else:
                    default_manual_phase = st.radio(
                        "Assign New Manual Objects As",
                        options=[
                            "air_bubbles",
                            "fat_particles",
                            "adsorbed_fat",
                            "corona_fat",
                            "Auto (by Min/Max Size)",
                        ],
                        index=0,
                        horizontal=True,
                        help=(
                            "By default, manually added pores/bubbles are locked as air_bubbles regardless of their size, "
                            "so small or huge pores are never misclassified as fat or Unclassified. "
                            "Use `corona_fat` to draw a missed equatorial Pickering globule: it is rendered in "
                            "pure lemon-yellow (RGB 255, 242, 32) and feeds the coronal/interfacial metrics, while "
                            "`adsorbed_fat` stays the warm-gold interior crater population."
                        ),
                    )
            with t_row2_col2:
                if assist_mode.startswith("🎨"):
                    btn_add_label = "✅ Apply Phase to Clicked Particles"
                elif assist_mode.startswith("📦 AI Smart Box"):
                    btn_add_label = "➕ Detect & Add from Box(es)"
                elif assist_mode.startswith("🪄 1-Click"):
                    if is_clsm_mode:
                        btn_add_label = "➕ Add Silica"
                    elif is_self_shaping_mode:
                        btn_add_label = "➕ Add Shape"
                    else:
                        btn_add_label = "➕ Add Droplet" if is_emulsion_ui else "➕ Add Bubble"
                else:
                    if is_clsm_mode:
                        btn_add_label = "➕ Add Manual Silica"
                    elif is_self_shaping_mode:
                        btn_add_label = "➕ Add Manual Shape"
                    else:
                        btn_add_label = "➕ Add Manual Droplet" if is_emulsion_ui else "➕ Add Manual Bubble"

                col_btn1, col_btn2, col_btn3 = st.columns([1.5, 1.0, 1.0])
                with col_btn1:
                    add_drawn_btn = st.button(btn_add_label, type="primary", use_container_width=True)
                with col_btn2:
                    undo_last_btn = st.button(
                        "↩️ Undo Last Added",
                        type="secondary",
                        use_container_width=True,
                        disabled=not saved_items,
                        help="Removes the most recently added manual object and clears its phase override.",
                    )
                with col_btn3:
                    clear_canvas_btn = st.button("🔄 Clear Unsaved Drawing", type="secondary", use_container_width=True)

            # Row 3: Canvas Phase Visibility — 🎨 Group Click Mode only.
            canvas_show_unclassified = bool(show_unclassified)
            canvas_show_fat = bool(show_fat)
            canvas_show_adsorbed = bool(show_adsorbed)
            canvas_show_air = bool(show_air)
            canvas_show_corona = bool(show_corona)
            canvas_ss_visibility = dict(self_shaping_visibility) if isinstance(self_shaping_visibility, dict) else {
                "sphere": True,
                "triangle": True,
                "rod": True,
                "quadrilateral": True,
                "polygon": True,
            }
            isolate_unclassified_only = False
            if assist_mode.startswith("🎨") and is_self_shaping_mode:
                ss_c1, ss_c2, ss_c3, ss_c4, ss_c5, ss_c6 = st.columns(6)
                with ss_c1:
                    canvas_ss_vis_sphere = st.checkbox(
                        "🔵 Show Spheres",
                        value=True,
                        key="canvas_ss_show_sphere",
                    )
                with ss_c2:
                    canvas_ss_vis_tri = st.checkbox(
                        "🟢 Show Triangles",
                        value=True,
                        key="canvas_ss_show_triangle",
                    )
                with ss_c3:
                    canvas_ss_vis_rod = st.checkbox(
                        "🔴 Show Rods",
                        value=True,
                        key="canvas_ss_show_rod",
                    )
                with ss_c4:
                    canvas_ss_vis_quad = st.checkbox(
                        "🟠 Show Quadrilaterals",
                        value=True,
                        key="canvas_ss_show_quadrilateral",
                    )
                with ss_c5:
                    canvas_ss_vis_poly = st.checkbox(
                        "🟣 Show Polygons",
                        value=True,
                        key="canvas_ss_show_polygon",
                    )
                with ss_c6:
                    canvas_show_unclassified = st.checkbox(
                        "🟤 Show Unclassified",
                        value=True,
                        key="canvas_ss_show_unclassified",
                    )
                canvas_ss_visibility = {
                    "sphere": bool(canvas_ss_vis_sphere),
                    "triangle": bool(canvas_ss_vis_tri),
                    "rod": bool(canvas_ss_vis_rod),
                    "quadrilateral": bool(canvas_ss_vis_quad),
                    "polygon": bool(canvas_ss_vis_poly),
                }
                isolate_unclassified_only = st.checkbox(
                    "🎯 Isolate Unclassified Only (Hide Classified Shapes on Canvas)",
                    value=False,
                    key="canvas_isolate_unclassified",
                    help=(
                        "Hides all 5 classified geometric classes so only the brown "
                        "Unclassified droplets/fragments remain on the clean raw micrograph."
                    ),
                )
            elif assist_mode.startswith("🎨"):
                vis_col1, vis_col2, vis_col3, vis_col4, vis_col5 = st.columns(5)
                with vis_col1:
                    canvas_show_unclassified = st.checkbox(
                        (
                            "🟨 Show Unclassified"
                            if is_clsm_mode
                            else "🟢 Show Unclassified"
                        ),
                        value=bool(show_unclassified),
                        key="canvas_show_unclassified",
                        help=(
                            "Paint the bright lemon-yellow Unclassified particles onto the canvas."
                            if is_clsm_mode
                            else "Paint the green Unclassified particles onto the canvas."
                        ),
                    )
                with vis_col2:
                    canvas_show_fat = st.checkbox(
                        (
                            "🟣 Show Silica"
                            if is_clsm_mode
                            else "🟧 Show Matrix Fat"
                        ),
                        value=bool(show_fat),
                        key="canvas_show_fat",
                        help=(
                            "Paint the sky-cyan silica microspheres (synced with "
                            "Sidebar → Section 6)."
                            if is_clsm_mode
                            else "Paint the orange matrix-fat particles (synced with Sidebar → Section 6)."
                        ),
                    )
                with vis_col3:
                    canvas_show_adsorbed = st.checkbox(
                        "🟨 Show Adsorbed Fat",
                        value=bool(show_adsorbed),
                        key="canvas_show_adsorbed",
                        help="Paint the gold adsorbed-fat globules (synced with Sidebar → Section 6).",
                    )
                with vis_col4:
                    canvas_show_air = st.checkbox(
                        "🟦 Show Air Bubbles",
                        value=bool(show_air),
                        key="canvas_show_air",
                        help="Paint the sky-blue air bubbles (synced with Sidebar → Section 6).",
                    )
                with vis_col5:
                    canvas_show_corona = st.checkbox(
                        "👑 Show Corona Fat",
                        value=bool(show_corona),
                        key="canvas_show_corona",
                        help=(
                            "Paint the pure lemon-yellow equatorial Pickering corona globules "
                            "(phase_class = corona_fat, synced with Sidebar → Section 6)."
                        ),
                    )
                isolate_unclassified_only = st.checkbox(
                    "🎯 Isolate Unclassified Only (Hide Fat & Air on Canvas)",
                    value=False,
                    key="canvas_isolate_unclassified",
                    help=(
                        "Hides every already-classified phase (orange fat, gold adsorbed fat, blue "
                        "air bubbles) so only the green Unclassified particles remain on the clean "
                        "raw micrograph — the fastest way to click through them."
                    ),
                )

        # Fixed 100% Native 1:1 Canvas Size to prevent coordinate shifting on clicks
        canvas_scale_ratio = 1.0
        target_w = m_img_w
        target_h = m_img_h
        base_canvas_img = manual_pil.copy()

        # Pre-render existing saved manual objects and automated air bubbles onto canvas background
        canvas_bg_np = np.array(base_canvas_img)

        manual_id_set = {
            int(it["id"])
            for it in (saved_items or [])
            if isinstance(it, dict) and it.get("id") is not None
        }

        # Phase visibility map for the canvas (🎨 Group Click Mode only). Outside that
        # mode every phase is painted cleanly so other Selection Methods stay readable.
        _canvas_phase_visible = _canvas_phase_visibility(
            reclassify_mode=assist_mode.startswith("🎨"),
            show_unclassified=bool(canvas_show_unclassified),
            show_fat=bool(canvas_show_fat),
            show_adsorbed=bool(canvas_show_adsorbed),
            show_air=bool(canvas_show_air),
            show_corona=bool(canvas_show_corona),
            isolate_unclassified=bool(isolate_unclassified_only),
            self_shaping_visibility=(
                canvas_ss_visibility if is_self_shaping_mode else self_shaping_visibility
            ),
        )

        # 1. Automated phase overlay on canvas
        if is_self_shaping_mode:
            # Vectorized O(H*W) NumPy LUT rendering (~15 ms for 12,000+ objects)
            if isinstance(filtered_masks, np.ndarray) and filtered_masks.size and not classified_df.empty:
                _in_reclassify = assist_mode.startswith("🎨")
                _ss_outline_flag = bool(st.session_state.get("ss_outline_only_spheres", False))
                canvas_bg_np = render_self_shaping_lut_overlay(
                    base_rgb=canvas_bg_np,
                    mask_2d=filtered_masks,
                    df=classified_df,
                    visibility=(canvas_ss_visibility if _in_reclassify else None),
                    show_unclassified=(bool(canvas_show_unclassified) if _in_reclassify else True),
                    isolate_unclassified=(bool(isolate_unclassified_only) if _in_reclassify else False),
                    shape_opacity=(0.34 if (_in_reclassify or _ss_outline_flag) else 0.0),
                    unclassified_opacity=(0.55 if (_in_reclassify or _ss_outline_flag) else 0.0),
                    draw_edges=True,
                    exclude_ids=manual_id_set,
                    outline_only_spheres=_ss_outline_flag,
                )
        else:
            # Thin teal outline around already detected automated air bubbles
            auto_air_binary = np.zeros(analysis_img.shape[:2], dtype=np.uint8)
            if filtered_air_masks is not None and isinstance(filtered_air_masks, np.ndarray) and filtered_air_masks.size > 0:
                auto_air_binary = (filtered_air_masks > 0).astype(np.uint8)
            elif not classified_df.empty and filtered_masks is not None and isinstance(filtered_masks, np.ndarray):
                air_ids = classified_df[
                    (classified_df["phase_class"] == "air_bubbles") & (~classified_df["id"].isin(manual_id_set))
                ]["id"].tolist()
                if air_ids:
                    # Fast LUT gather instead of an np.isin() sort over the whole mask
                    auto_air_binary = (
                        _lut_label_filter(filtered_masks, air_ids, keep=True) > 0
                    ).astype(np.uint8)

            if np.any(auto_air_binary > 0) and _canvas_phase_visible["air_bubbles"]:
                auto_cnts, _ = cv2.findContours(auto_air_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                for acnt in auto_cnts:
                    if len(acnt) >= 8:
                        try:
                            from analyzer import _smooth_contour_fourier
                            smoothed_acnt = _smooth_contour_fourier(acnt.reshape(-1, 2).astype(np.float32), n_harmonics=8, num_points=160)
                            pts_scaled = (smoothed_acnt * canvas_scale_ratio).round().astype(np.int32)
                            cv2.polylines(canvas_bg_np, [pts_scaled], isClosed=True, color=(0, 230, 180), thickness=1, lineType=cv2.LINE_AA)
                        except Exception:
                            pts_scaled = (acnt.reshape(-1, 2).astype(np.float32) * canvas_scale_ratio).round().astype(np.int32)
                            cv2.polylines(canvas_bg_np, [pts_scaled], isClosed=True, color=(0, 230, 180), thickness=1, lineType=cv2.LINE_AA)
                    elif len(acnt) >= 3:
                        pts_scaled = (acnt.reshape(-1, 2).astype(np.float32) * canvas_scale_ratio).round().astype(np.int32)
                        cv2.polylines(canvas_bg_np, [pts_scaled], isClosed=True, color=(0, 230, 180), thickness=1, lineType=cv2.LINE_AA)

        # 2. Pre-render saved manual objects (color-coded by phase class with border and ID)
        manual_phase_lookup = {}
        if not classified_df.empty and "phase_class" in classified_df.columns and manual_id_set:
            for _, r in classified_df[classified_df["id"].isin(manual_id_set)].iterrows():
                manual_phase_lookup[int(r["id"])] = str(r["phase_class"])

        if saved_items:
            for item in saved_items:
                poly = item.get("polygon", {})
                pts = poly.get("points")
                if pts is not None and len(pts) >= 3:
                    item_id = int(item.get("id", 10000))
                    item_phase = manual_phase_lookup.get(
                        item_id,
                        st.session_state.get("manual_phase_overrides", {}).get(item_id, "air_bubbles"),
                    )

                    # Color coding: Sky blue for air_bubbles, Orange for fat_particles,
                    # Honey-gold for adsorbed_fat, lemon-yellow for corona_fat,
                    # Green for Unclassified
                    _phase_l = str(item_phase).lower()
                    if _phase_l in SELF_SHAPING_RGB:
                        obj_color = SELF_SHAPING_RGB[_phase_l]
                    elif _phase_l == "fat_particles":
                        obj_color = (255, 165, 0)
                    elif _phase_l == "adsorbed_fat":
                        obj_color = (230, 175, 0)
                    elif _phase_l == "corona_fat":
                        obj_color = CORONA_FAT_RGB
                    elif _phase_l == "unclassified":
                        obj_color = (
                            SELF_SHAPING_UNCLASSIFIED_RGB
                            if is_self_shaping_mode
                            else (50, 205, 50)
                        )
                    else:
                        obj_color = (0, 191, 255)

                    pts_scaled = (np.asarray(pts, dtype=np.float32) * canvas_scale_ratio).round().astype(np.int32)
                    _item_phase_key = str(item_phase).lower()
                    if not _canvas_phase_visible.get(_item_phase_key, True):
                        # 🎨 mode: this manual object's phase is hidden -> skip it entirely
                        continue
                    tint_layer = canvas_bg_np.copy()
                    cv2.fillPoly(tint_layer, [pts_scaled], obj_color)
                    cv2.addWeighted(tint_layer, 0.35, canvas_bg_np, 0.65, 0, dst=canvas_bg_np)
                    cv2.polylines(canvas_bg_np, [pts_scaled], isClosed=True, color=obj_color, thickness=2, lineType=cv2.LINE_AA)
                    
                    m = item.get("metrics", {})
                    cx_raw = m.get("centroid_x", float(pts_scaled[:, 0].mean()))
                    cy_raw = m.get("centroid_y", float(pts_scaled[:, 1].mean()))
                    cx_canv = int(round(cx_raw * canvas_scale_ratio))
                    cy_canv = int(round(cy_raw * canvas_scale_ratio))
                    lbl = str(item_id)
                    cv2.putText(canvas_bg_np, lbl, (cx_canv - 12, cy_canv + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, lineType=cv2.LINE_AA)
                    cv2.putText(canvas_bg_np, lbl, (cx_canv - 12, cy_canv + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, lineType=cv2.LINE_AA)

        # 3. 🎨 Group Click Mode (SEM / CLSM / standard Light — Self-Shaping already rendered in Step 1)
        if assist_mode.startswith("🎨") and not is_self_shaping_mode and not classified_df.empty:
            _phase_palette = {
                "air_bubbles": (0, 191, 255),
                "fat_particles": (255, 165, 0),
                CLSM_PHASE_KEY: CLSM_PHASE_COLOR,
                "adsorbed_fat": (230, 175, 0),
                "corona_fat": CORONA_FAT_RGB,
                "unclassified": CLSM_UNCLASSIFIED_COLOR if is_clsm_mode else (50, 205, 50),
            }
            _phase_norm = classified_df["phase_class"].astype(str).str.lower()
            for _phase_key, _color in _phase_palette.items():
                if not _canvas_phase_visible.get(_phase_key, True):
                    # Phase hidden by the Canvas Phase Visibility toggles / isolation.
                    continue
                _phase_ids = classified_df.loc[
                    (_phase_norm == _phase_key) & (~classified_df["id"].isin(manual_id_set)), "id"
                ].tolist()
                if not _phase_ids:
                    continue
                if isinstance(filtered_masks, np.ndarray) and filtered_masks.size:
                    _phase_mask = (
                        _lut_label_filter(filtered_masks, _phase_ids, keep=True) > 0
                    )
                else:
                    _phase_mask = np.zeros(canvas_bg_np.shape[:2], dtype=bool)
                if _phase_mask.shape[:2] != canvas_bg_np.shape[:2]:
                    continue
                if np.any(_phase_mask):
                    _alpha = 0.55 if _phase_key == "unclassified" else 0.32
                    canvas_bg_np[_phase_mask] = (
                        canvas_bg_np[_phase_mask].astype(np.float32) * (1.0 - _alpha)
                        + np.array(_color, dtype=np.float32) * _alpha
                    ).clip(0, 255).astype(np.uint8)
                    _edges = cv2.morphologyEx(
                        _phase_mask.astype(np.uint8),
                        cv2.MORPH_GRADIENT,
                        np.ones((3, 3), np.uint8),
                    ) > 0
                    canvas_bg_np[_edges] = _color

        # Clean RGB PIL image passed natively to `background_image` (#backgroundimage-canvas).
        canvas_bg = Image.fromarray(np.asarray(canvas_bg_np)).convert("RGB")

        # Informative captions and full-size tips
        if is_self_shaping_mode:
            st.caption(
                "🔵 **sphere** | 🟢 **triangle** | 🔴 **rod** | 🟠 **quadrilateral** | 🟣 **polygon** | "
                "🟤 **Unclassified** &nbsp;|&nbsp; 💡 **Pro-Tip:** Collapse the left sidebar (**<<** at top-left) "
                "to view the micrograph in full native 100% resolution."
            )
            if assist_mode.startswith("🎨"):
                st.caption(
                    "💡 **Tip:** Every segmented droplet is highlighted using the Self-Shaping palette above "
                    "(**🟤 brown = Unclassified**). Pick a target shape in the toolbar, click directly on droplets "
                    "to queue them, and press **✅ Apply Phase to Clicked Particles** to commit (or **🗑️ Delete** to exclude)."
                )
            elif assist_mode.startswith("📦 AI Smart Box"):
                st.caption(
                    "💡 **Tip:** Drag a rectangle around a missed triangle, rod, quadrilateral, or sphere, pick "
                    "the target shape (or **Auto (5-Class Geometry)**), and click **➕ Detect & Add from Box(es)**. "
                    "Vertex-preserving extraction keeps corners sharp without circular smoothing."
                )
            elif assist_mode.startswith("🪄 1-Click"):
                st.caption(
                    "💡 **Tip:** Click once inside the interior of a missed enclosed shape, then press **➕ Add Shape**."
                )
            else:
                st.caption(
                    "💡 **Tip:** Click corners around a missed triangle/quadrilateral/droplet and press "
                    "**➕ Add Manual Shape** (`📐 Straight Polygon Edges` keeps exact straight edges between clicks)."
                )
        elif is_emulsion_ui:
            st.caption(
                "🟢 **Thin Teal Outline** = Already detected by AI &nbsp;|&nbsp; "
                "🟠/🟢 **Solid Fill** = Manual Additions (Orange: Fat Droplets, Green: Unclassified) &nbsp;|&nbsp; "
                "💡 **Pro-Tip:** Collapse the left sidebar (**<<** at top-left) to view the micrograph in full native 100% resolution. The floating toolbar stays pinned to the top as you scroll!"
            )
            if assist_mode.startswith("🎨"):
                st.caption(
                    "💡 **Tip:** Every segmented particle is painted on the canvas — **green = Unclassified**, "
                    "orange = fat droplets. Pick a target on the toolbar, click each particle you want to change, "
                    "then press **✅ Apply Phase to Clicked Particles**."
                )
            elif assist_mode.startswith("📦 AI Smart Box"):
                st.caption("💡 **Tip:** Drag one or more rectangles around droplets, then click **Detect & Add from Box(es)**.")
            elif assist_mode.startswith("🪄 1-Click"):
                st.caption("💡 **Tip:** Click once in the center of each missed droplet, then click **Add Droplet**.")
            else:
                st.caption("💡 **Tip:** Click points around the droplet. PhasePix will smoothly interpolate exactly through your points (0.0 px shift).")
        else:
            st.caption(
                "🟢 **Thin Teal Outline** = Already detected by AI &nbsp;|&nbsp; "
                "🔵/🟠/🟡/🟢 **Solid Fill** = Manual Additions (Blue: Air, Orange: Fat, Gold: Adsorbed Fat, Green: Unclassified) &nbsp;|&nbsp; "
                "💡 **Pro-Tip:** Collapse the left sidebar (**<<** at top-left) to view the micrograph in full native 100% resolution. The floating toolbar stays pinned to the top as you scroll!"
            )
            if assist_mode.startswith("🎨"):
                st.caption(
                    "💡 **Tip:** Every segmented particle is painted on the canvas — **green = Unclassified**, "
                    "orange = matrix fat, gold = adsorbed fat, sky-blue = air bubbles. Pick a target on the "
                    "toolbar, click each particle you want to change, then press "
                    "**✅ Apply Phase to Clicked Particles**. The dots take the target colour, and "
                    "**🗑️ Delete (Exclude)** removes the clicked particles from the analysis."
                )
            elif assist_mode.startswith("📦 AI Smart Box"):
                st.caption("💡 **Tip:** Drag one or more rectangles around bubbles/particles, then click **Detect & Add from Box(es)**. SAM AI (or the Scale-Normalized Cellpose fallback) fits the real SEM boundary.")
            elif assist_mode.startswith("🪄 1-Click"):
                st.caption(
                    "💡 **Tip:** Click once in the dark center of each missed bubble/pore, then click **Add Bubble**."
                )
            else:
                st.caption("💡 **Tip:** Click points around the particle. PhasePix will smoothly interpolate exactly through your points (0.0 px shift).")

        # Drawing mode: rectangles for Smart Box (SAM), clicks for point-based modes
        # Toggling Straight Polygon Edges must NEVER change drawing_mode or hide point markers.
        canvas_drawing_mode = "rect" if assist_mode.startswith("📦 AI Smart Box") else "point"
        canvas_point_radius = max(5, int(round(min(target_w, target_h) / 230.0)))
        canvas_stroke_width = 2 if canvas_drawing_mode == "rect" else 3

        # Full-width Canvas: keep high-contrast visible point markers across ALL point modes
        if assist_mode.startswith("🎨"):
            # Group Click Mode: the click dots take the colour of the target phase.
            if str(click_target_phase).lower() in PALETTE_COLORS and str(click_target_phase).lower() in SELF_SHAPING_RGB:
                _ss_rgb = SELF_SHAPING_RGB[str(click_target_phase).lower()]
                canvas_fill_color = f"rgba({_ss_rgb[0]}, {_ss_rgb[1]}, {_ss_rgb[2]}, 0.85)"
                canvas_stroke_color = "#111111" if is_self_shaping_mode else PALETTE_COLORS[str(click_target_phase).lower()]
            elif click_target_phase == "adsorbed_fat":
                canvas_fill_color = "rgba(230, 175, 0, 0.45)"
                canvas_stroke_color = "#E6AF00"
            elif click_target_phase == "corona_fat":
                canvas_fill_color = "rgba(255, 242, 32, 0.45)"
                canvas_stroke_color = "#FFF220"
            elif click_target_phase == "fat_particles":
                canvas_fill_color = "rgba(255, 165, 0, 0.45)"
                canvas_stroke_color = "#FFA500"
            elif click_target_phase == CLSM_PHASE_KEY:
                canvas_fill_color = "rgba(0, 200, 255, 0.45)"
                canvas_stroke_color = "#00C8FF"
            elif click_target_phase == "air_bubbles":
                canvas_fill_color = "rgba(0, 191, 255, 0.45)"
                canvas_stroke_color = "#00BFFF"
            elif "Delete" in str(click_target_phase):
                canvas_fill_color = "rgba(255, 75, 75, 0.88)" if is_self_shaping_mode else "rgba(255, 75, 75, 0.55)"
                canvas_stroke_color = "#FFFFFF" if is_self_shaping_mode else "#FF4B4B"
            elif is_self_shaping_mode:
                canvas_fill_color = "rgba(150, 82, 45, 0.88)"
                canvas_stroke_color = "#FFFFFF"
            elif is_clsm_mode:
                canvas_fill_color = "rgba(255, 230, 0, 0.45)"
                canvas_stroke_color = "#FFE600"
            else:
                canvas_fill_color = "rgba(50, 205, 50, 0.45)"
                canvas_stroke_color = "#32CD32"
        elif str(default_manual_phase).lower() in SELF_SHAPING_RGB:
            _ss_rgb = SELF_SHAPING_RGB[str(default_manual_phase).lower()]
            _ss_alpha = 0.28 if canvas_drawing_mode == "rect" else 0.88
            canvas_fill_color = f"rgba({_ss_rgb[0]}, {_ss_rgb[1]}, {_ss_rgb[2]}, {_ss_alpha})"
            canvas_stroke_color = (
                PALETTE_COLORS[str(default_manual_phase).lower()]
                if canvas_drawing_mode == "rect"
                else "#111111"
            )
        elif default_manual_phase == "Auto (5-Class Geometry)":
            if canvas_drawing_mode == "rect":
                canvas_fill_color = "rgba(255, 0, 170, 0.22)"
                canvas_stroke_color = "#FF00AA"
            else:
                canvas_fill_color = "rgba(255, 0, 170, 0.90)"
                canvas_stroke_color = "#111111"
        elif default_manual_phase == "fat_particles":
            canvas_fill_color = "rgba(255, 165, 0, 0.4)"
            canvas_stroke_color = "#FFA500"
        elif default_manual_phase == CLSM_PHASE_KEY:
            canvas_fill_color = "rgba(0, 200, 255, 0.4)"
            canvas_stroke_color = "#00C8FF"
        elif default_manual_phase == "adsorbed_fat":
            canvas_fill_color = "rgba(230, 175, 0, 0.4)"
            canvas_stroke_color = "#E6AF00"
        elif default_manual_phase == "corona_fat":
            canvas_fill_color = "rgba(255, 242, 32, 0.4)"
            canvas_stroke_color = "#FFF220"
        elif default_manual_phase == "Unclassified":
            if is_self_shaping_mode:
                _u_alpha = 0.28 if canvas_drawing_mode == "rect" else 0.88
                canvas_fill_color = f"rgba(150, 82, 45, {_u_alpha})"
                canvas_stroke_color = "#96522D" if canvas_drawing_mode == "rect" else "#FFFFFF"
            elif is_clsm_mode:
                canvas_fill_color = "rgba(255, 230, 0, 0.4)"
                canvas_stroke_color = "#FFE600"
            else:
                canvas_fill_color = "rgba(50, 205, 50, 0.4)"
                canvas_stroke_color = "#32CD32"
        else:
            canvas_fill_color = "rgba(0, 191, 255, 0.4)"
            canvas_stroke_color = "#00BFFF"

        curr_ver = int(st.session_state.get("manual_canvas_ver", 0))
        # STABLE component key + clean empty initial_drawing (no embedded
        # backgroundImage, because loading backgroundImage inside initial_drawing
        # triggers Fabric's async loadFromJSON/clear race on first-attempt clicks).
        canvas_widget_key = f"manual_correction_canvas_{image_name}"
        canvas_initial_drawing = {
            "version": "4.4.0",
            "objects": [],
        }
        if curr_ver:
            canvas_initial_drawing["pp_reset_rev"] = int(curr_ver)
        canvas_result = safe_st_canvas(
            fill_color=canvas_fill_color,
            stroke_width=canvas_stroke_width,
            stroke_color=canvas_stroke_color,
            background_image=canvas_bg,
            update_streamlit=True,
            height=target_h,
            width=target_w,
            drawing_mode=canvas_drawing_mode,
            point_display_radius=canvas_point_radius,
            display_toolbar=False,
            initial_drawing=canvas_initial_drawing,
            key=canvas_widget_key,
        )

        if clear_canvas_btn:
            st.session_state["manual_canvas_ver"] = curr_ver + 1
            st.rerun()

        if undo_last_btn:
            live_items = st.session_state.get(manual_items_key, [])
            if live_items:
                removed_item = live_items.pop()
                try:
                    removed_id = int(removed_item.get("id"))
                except (TypeError, ValueError):
                    removed_id = None
                if removed_id is not None:
                    st.session_state.get("manual_phase_overrides", {}).pop(removed_id, None)
                st.session_state[manual_items_key] = live_items
                st.session_state["manual_canvas_ver"] = curr_ver + 1
                st.rerun()

        if add_drawn_btn:
            if assist_mode.startswith("🎨"):
                # ── 🎨 Group Click Mode: reclassify/exclude the clicked particles ──
                clicked_points = _canvas_click_points(
                    canvas_result, scale_ratio=canvas_scale_ratio
                )
                if not clicked_points:
                    st.info(
                        "Click directly on the particles you want to reclassify, then press "
                        "'✅ Apply Phase to Clicked Particles'.",
                        icon="💡",
                    )
                else:
                    clicked_ids, unmatched_points = _resolve_clicked_particles(
                        click_points=clicked_points,
                        masks=filtered_masks,
                        classified_df=classified_df,
                        manual_polygons=st.session_state.get("manual_polygons_list", []),
                        pixel_to_um_ratio=float(pixel_to_um_ratio),
                    )
                    if not clicked_ids:
                        st.warning(
                            f"Clicked {len(clicked_points)} point(s) but no segmented particle "
                            "was found there. Click directly on a coloured particle.",
                            icon="⚠️",
                        )
                    else:
                        _is_delete = "Delete" in str(click_target_phase)
                        if _is_delete:
                            if "interactive_excluded_ids" not in st.session_state:
                                st.session_state["interactive_excluded_ids"] = set()
                            st.session_state["interactive_excluded_ids"].update(
                                int(value) for value in clicked_ids
                            )
                            for _pid in clicked_ids:
                                st.session_state.get("manual_phase_overrides", {}).pop(
                                    int(_pid), None
                                )
                            _flash = (
                                f"🗑️ Excluded {len(clicked_ids)} clicked particle(s): "
                                f"`{sorted(clicked_ids)}`"
                            )
                        else:
                            if "manual_phase_overrides" not in st.session_state:
                                st.session_state["manual_phase_overrides"] = {}
                            for _pid in clicked_ids:
                                st.session_state["manual_phase_overrides"][int(_pid)] = str(
                                    click_target_phase
                                )
                            _flash = (
                                f"✅ Assigned {len(clicked_ids)} clicked particle(s) → "
                                f"**{click_target_phase}**: `{sorted(clicked_ids)}`"
                            )
                        if unmatched_points:
                            _flash += f" · {len(unmatched_points)} click(s) hit no particle"
                        # Refresh the Phase Classifications table + the canvas overlay.
                        for _stale_editor in [
                            k
                            for k in list(st.session_state.keys())
                            if str(k).startswith("particle_data_editor")
                        ]:
                            del st.session_state[_stale_editor]
                        st.session_state["_manual_flash"] = _flash
                        st.session_state["manual_canvas_ver"] = curr_ver + 1
                        st.rerun()
            else:
                # The micrograph is embedded inside the fabric canvas, so the
                # raster snapshot always contains the background. Drawn objects are
                # always serialised in json_data (rect / point / polygon / path), so
                # the legacy raster fallback would only ever re-detect the
                # background itself — it is disabled on purpose.
                has_raster = False
                has_json = (
                    canvas_result is not None
                    and canvas_result.json_data is not None
                    and bool(canvas_result.json_data.get("objects"))
                )

                if has_raster or has_json:
                    existing_ids = [int(item["id"]) for item in saved_items if item.get("id") is not None]
                    _max_auto_mask_id = (
                        int(masks.max())
                        if (isinstance(masks, np.ndarray) and masks.size)
                        else 0
                    )
                    _manual_id_floor = max(10000, ((_max_auto_mask_id // 10000) + 1) * 10000)
                    start_new_id = max(existing_ids, default=_manual_id_floor) + 1

                    cp_model = None
                    if assist_mode.startswith("📦 AI Smart Box") or assist_mode.startswith("🪄 1-Click"):
                        try:
                            cp_model = get_cellpose_model(
                                model_type=model_type,
                                custom_model_path=custom_model_path,
                            )
                        except Exception as e:
                            st.warning(f"Could not load Cellpose model for AI assistance: {e}")
                            cp_model = None

                    parsed_metrics, parsed_polys = parse_canvas_manual_objects(
                        canvas_json=canvas_result.json_data if has_json else None,
                        scale_ratio=canvas_scale_ratio,
                        original_image=analysis_img,
                        pixel_to_um_ratio=pixel_to_um_ratio,
                        start_id=start_new_id,
                        image_data=canvas_result.image_data if has_raster else None,
                        # Exact Smooth Curve mode -> straight polygon or periodic spline through clicks
                        assist_mode=(
                            "exact_manual"
                            if assist_mode.startswith("📐 Exact Smooth")
                            else assist_mode
                        ),
                        cellpose_model=cp_model,
                        max_air_size_um=max_air_size,
                        target_phase=default_manual_phase,
                        invert_brightfield=bool(
                            (invert_brightfield if "invert_brightfield" in locals() else False)
                            or is_self_shaping_mode
                        ),
                        sam_model_type=active_sam_type,
                        preserve_vertices=bool(is_self_shaping_mode),
                        straight_polygon_edges=bool(straight_polygon_edges),
                    )

                    if parsed_metrics:
                        for m, p in zip(parsed_metrics, parsed_polys):
                            if "area_px" not in m:
                                m["area_px"] = (
                                    m["area_um2"] / (pixel_to_um_ratio ** 2)
                                    if pixel_to_um_ratio > 0
                                    else 0.0
                                )
                            if is_self_shaping_mode:
                                try:
                                    _poly_pts = np.asarray(p.get("points"), dtype=np.float32)
                                    if _poly_pts.ndim == 2 and _poly_pts.shape[0] >= 3:
                                        _ss_man_desc = _contour_shape_descriptors(
                                            _poly_pts,
                                            area_px_fallback=float(m.get("area_px", 0.0)),
                                            pixel_to_um_ratio=float(pixel_to_um_ratio),
                                        )
                                        m.update(_ss_man_desc)
                                except Exception:
                                    pass
                            st.session_state[manual_items_key].append({
                                "id": m["id"],
                                "metrics": m,
                                "polygon": p,
                                "assigned_class": (
                                    default_manual_phase
                                    if default_manual_phase not in ("Auto (by Min/Max Size)", "Auto (5-Class Geometry)")
                                    else ("sphere" if is_self_shaping_mode else "air_bubbles")
                                ),
                            })

                            if default_manual_phase not in ("Auto (by Min/Max Size)", "Auto (5-Class Geometry)"):
                                if "manual_phase_overrides" not in st.session_state:
                                    st.session_state["manual_phase_overrides"] = {}
                                st.session_state["manual_phase_overrides"][m["id"]] = default_manual_phase

                        st.session_state["manual_canvas_ver"] = curr_ver + 1
                        st.success(f"Added {len(parsed_metrics)} object(s) to dataset!", icon="✅")
                        st.rerun()
                    else:
                        if assist_mode.startswith("📦 AI Smart Box"):
                            st.warning("Could not extract an object from the drawn box(es). Draw a larger rectangle around a single bubble/particle and try again.", icon="⚠️")
                        elif assist_mode.startswith("🪄 1-Click"):
                            st.warning("Could not detect bubble boundaries from the clicked center(s). Try clicking closer to the center of the dark pore.", icon="⚠️")
                        else:
                            st.warning("Please click at least 2 points to form a closed manual shape.", icon="⚠️")
                else:
                    if assist_mode.startswith("📦 AI Smart Box"):
                        st.info("Canvas is empty. Draw a rectangle around a bubble/particle, then click '➕ Detect & Add from Box(es)'.", icon="💡")
                    elif assist_mode.startswith("🪄 1-Click"):
                        st.info(
                            f"Canvas is empty. Click in the center of one or more {'droplets' if is_emulsion_ui else 'dark bubbles'}, "
                            f"then click '➕ {'Add Droplet' if is_emulsion_ui else 'Add Bubble'}'.",
                            icon="💡",
                        )
                    else:
                        st.info(
                            f"Canvas is empty. Click points on the image, then click "
                            f"'➕ {'Add Manual Droplet' if is_emulsion_ui else 'Add Manual Bubble'}'.",
                            icon="💡",
                        )

        # Two-column layout beneath the full-width canvas
        st.markdown("---")
        col_sum, col_prev = st.columns([1.0, 1.2])

        with col_sum:
            st.markdown("### Manual Objects Summary")
            current_saved_items = st.session_state.get(manual_items_key, [])
            st.metric("Total Manual Objects", f"{len(current_saved_items):,}")

            if current_saved_items:
                # Lookup current metrics and phase classifications from classified_df
                cf_lookup = {}
                _summary_manual_ids = {
                    int(it["id"])
                    for it in current_saved_items
                    if isinstance(it, dict) and it.get("id") is not None
                }
                if not classified_df.empty and _summary_manual_ids:
                    cf_manual = classified_df[classified_df["id"].isin(_summary_manual_ids)]
                    for _, r in cf_manual.iterrows():
                        cf_lookup[int(r["id"])] = {
                            "diameter_um": float(r["diameter_um"]),
                            "area_um2": float(r["area_um2"]),
                            "phase_class": str(r["phase_class"]),
                        }

                rows = []
                for it in current_saved_items:
                    obj_id = int(it["id"])
                    m = it.get("metrics", {})
                    diam = cf_lookup.get(obj_id, {}).get("diameter_um", float(m.get("diameter_um", 0.0)))
                    area = cf_lookup.get(obj_id, {}).get("area_um2", float(m.get("area_um2", 0.0)))
                    curr_phase = cf_lookup.get(obj_id, {}).get(
                        "phase_class",
                        st.session_state.get("manual_phase_overrides", {}).get(
                            obj_id,
                            (
                                CLSM_PHASE_KEY
                                if is_clsm_mode
                                else ("fat_particles" if is_emulsion_ui else "air_bubbles")
                            ),
                        ),
                    )
                    if str(curr_phase).lower() == "unclassified":
                        curr_phase = "Unclassified"
                    elif is_clsm_mode:
                        # Confocal Fluorescence only allows silica / Unclassified.
                        if curr_phase not in [CLSM_PHASE_KEY, "Unclassified"]:
                            curr_phase = CLSM_PHASE_KEY
                    elif is_self_shaping_mode:
                        if curr_phase not in [*SELF_SHAPING_CLASSES, "Unclassified"]:
                            curr_phase = "Unclassified"
                    elif is_emulsion_ui:
                        # Single-phase Emulsion only allows fat droplets / Unclassified
                        if curr_phase not in ["fat_particles", "Unclassified"]:
                            curr_phase = "fat_particles"
                    elif curr_phase not in [
                        "air_bubbles",
                        "fat_particles",
                        "adsorbed_fat",
                        "corona_fat",
                        "Unclassified",
                    ]:
                        curr_phase = "air_bubbles"

                    rows.append({
                        "Delete": False,
                        "id": obj_id,
                        "diameter_um": diam,
                        "area_um2": area,
                        "phase_class": curr_phase,
                    })

                edit_df = pd.DataFrame(rows)

                edited_data = st.data_editor(
                    edit_df,
                    column_config={
                        "Delete": st.column_config.CheckboxColumn(
                            "Delete",
                            help="Check to delete this manual object",
                            default=False,
                        ),
                        "id": st.column_config.NumberColumn(
                            "ID",
                            disabled=True,
                            format="%d",
                        ),
                        "diameter_um": st.column_config.NumberColumn(
                            "Diam (µm)",
                            disabled=True,
                            format="%.2f",
                        ),
                        "area_um2": st.column_config.NumberColumn(
                            "Area (µm²)",
                            disabled=True,
                            format="%.2f",
                        ),
                        "phase_class": st.column_config.SelectboxColumn(
                            "Phase Class",
                            options=(
                                [CLSM_PHASE_KEY, "Unclassified"]
                                if is_clsm_mode
                                else (
                                    [*SELF_SHAPING_CLASSES, "Unclassified"]
                                    if is_self_shaping_mode
                                    else (
                                        ["fat_particles", "Unclassified"]
                                        if is_emulsion_ui
                                        else [
                                            "air_bubbles",
                                            "fat_particles",
                                            "adsorbed_fat",
                                            "corona_fat",
                                            "Unclassified",
                                        ]
                                    )
                                )
                            ),
                            required=True,
                            help=(
                                "Select phase class for this manual object (options depend "
                                "on the selected Sample Type). `corona_fat` = equatorial "
                                "Pickering rim globule (lemon-yellow, feeds the contact "
                                "angle θ population and every interfacial metric)."
                            ),
                        ),
                    },
                    disabled=["id", "diameter_um", "area_um2"],
                    hide_index=True,
                    use_container_width=True,
                    key=f"manual_data_editor_{image_name}_{curr_ver}",
                )

                col_apply, col_clear = st.columns([1.5, 1.0])
                with col_apply:
                    if st.button("✅ Apply Table Changes", type="primary", use_container_width=True):
                        if edited_data is not None and isinstance(edited_data, pd.DataFrame):
                            if "manual_phase_overrides" not in st.session_state:
                                st.session_state["manual_phase_overrides"] = {}

                            deleted_ids = set()
                            for _, row in edited_data.iterrows():
                                obj_id = int(row["id"])
                                if bool(row.get("Delete", False)):
                                    deleted_ids.add(obj_id)
                                else:
                                    new_phase = str(row["phase_class"])
                                    st.session_state["manual_phase_overrides"][obj_id] = new_phase

                            if deleted_ids:
                                st.session_state[manual_items_key] = [
                                    it for it in current_saved_items if int(it["id"]) not in deleted_ids
                                ]
                                for d_id in deleted_ids:
                                    st.session_state["manual_phase_overrides"].pop(d_id, None)

                            st.session_state["manual_canvas_ver"] = curr_ver + 1
                            st.rerun()

                with col_clear:
                    if st.button("🗑️ Clear All Manual", type="secondary", use_container_width=True):
                        _cleared_manual_ids = {
                            int(it["id"])
                            for it in current_saved_items
                            if isinstance(it, dict) and it.get("id") is not None
                        }
                        st.session_state[manual_items_key] = []
                        if "manual_phase_overrides" in st.session_state:
                            st.session_state["manual_phase_overrides"] = {
                                k: v
                                for k, v in st.session_state["manual_phase_overrides"].items()
                                if int(k) not in _cleared_manual_ids
                            }
                        st.session_state["manual_canvas_ver"] = curr_ver + 1
                        st.rerun()
            else:
                st.info("No manual objects added yet. Draw on the canvas above to add.")

            st.markdown("#### 💾 Manual Mask Persistence")
            save_path = Path("images") / f"{clean_stem}_manual_masks.json"

            load_notice = st.session_state.pop("manual_load_notice", None)
            if load_notice:
                st.success(load_notice)

            def _manual_json_default(value):
                """Serialize NumPy values stored inside manual object records."""
                if isinstance(value, np.ndarray):
                    return value.tolist()
                if isinstance(value, np.generic):
                    return value.item()
                if isinstance(value, Path):
                    return str(value)
                if isinstance(value, (set, tuple)):
                    return list(value)
                return str(value)

            col_s1, col_s2 = st.columns(2)
            with col_s1:
                if st.button("💾 Save Manual Objects to Disk", use_container_width=True):
                    Path("images").mkdir(parents=True, exist_ok=True)
                    with open(save_path, "w", encoding="utf-8") as f:
                        json.dump(
                            current_saved_items,
                            f,
                            default=_manual_json_default,
                            indent=2,
                        )
                    st.success(
                        f"Saved {len(current_saved_items)} objects to {save_path.name}"
                    )
            with col_s2:
                if save_path.exists():
                    if st.button("📂 Load Saved Manual Objects", use_container_width=True):
                        with open(save_path, "r", encoding="utf-8") as f:
                            loaded_items = json.load(f)
                        if isinstance(loaded_items, list):
                            restored_items = [
                                item
                                for item in loaded_items
                                if isinstance(item, dict)
                                and "id" in item
                                and "polygon" in item
                            ]
                            st.session_state[manual_items_key] = restored_items
                            st.session_state["manual_canvas_ver"] = (
                                st.session_state.get("manual_canvas_ver", 0) + 1
                            )
                            st.session_state["manual_load_notice"] = (
                                f"Loaded {len(restored_items)} manual objects from {save_path.name}"
                            )
                            st.rerun()
                        else:
                            st.error("Saved manual-masks file has an unexpected format.")
                else:
                    st.caption(
                        "No saved manual-mask file for this image yet — use Save above."
                    )

        with col_prev:
            st.markdown("### Live Composite Preview")
            st.image(
                overlay,
                caption=f"Composite Preview with {len(current_saved_items)} manual objects",
                **_FULL_WIDTH_IMAGE_KWARGS,
            )

        if is_self_shaping_mode:
            st.markdown("---")
            _active_series = sanitize_model_name(
                st.session_state.get("ss_ml_active_series_name")
                or get_latest_series_name(DEFAULT_SELF_SHAPING_MODELS_DIR)
            )
            _mc_bank_path = get_bank_path(_active_series, DEFAULT_SELF_SHAPING_MODELS_DIR)
            _mc_bank_df = load_training_bank(_mc_bank_path)
            st.info(
                f"🧠 **Visual Verification & Few-Shot Model Training Studio** (`{_active_series}`, "
                f"**{len(_mc_bank_df):,}** samples) lives in **📊 Interactive Dashboard → "
                "🖼️ Visual QC & Few-Shot Shape Training Studio**.",
                icon="🧠",
            )
            _mc_flash = st.session_state.pop("_ss_ml_hub_flash", None)
            if _mc_flash:
                st.success(_mc_flash, icon="✅")
            _mc_b1, _mc_b2 = st.columns(2)
            with _mc_b1:
                if st.button(
                    "🖼️ Open Visual QC & Shape Training Studio",
                    use_container_width=True,
                    key="ss_mc_open_studio_btn",
                ):
                    st.session_state["open_shape_training_studio"] = True
                    st.session_state["_pending_navigation_tab"] = "📊 Interactive Dashboard"
                    st.rerun()
            with _mc_b2:
                if st.button(
                    "➕ Save Manual Canvas Edits to Training Bank",
                    use_container_width=True,
                    disabled=(not SHAPE_ML_AVAILABLE or classified_df.empty),
                    key="ss_mc_save_edits_btn",
                ):
                    _n_up, _tot_b = _save_manual_canvas_edits_to_bank(
                        classified_df,
                        manual_items_key,
                        active_manual_polygons,
                        float(pixel_to_um_ratio),
                        _mc_bank_path,
                        image_name,
                    )
                    if _n_up == 0:
                        st.info(
                            "No manual corrections or added objects on this image yet. "
                            "Use 🎨 Click to Reclassify, 📦 AI Smart Box, or 📐 Exact Smooth Curve first.",
                            icon="💡",
                        )
                    else:
                        st.session_state["_ss_ml_hub_flash"] = (
                            f"Saved {_n_up} manual edit(s) from `{image_name}` to `{_mc_bank_path.name}` "
                            f"(bank total: {_tot_b:,})."
                        )
                        st.rerun()

    # ---------------- TAB 3: DETAILED METRICS & TABLES ----------------
    elif active_tab == "🔬 Metrics":
        st.subheader("Granulometry & Phase Metrics")
        if classified_df.empty:
            st.warning("No data available.")
        else:
            if is_self_shaping_mode:
                st.markdown("#### 🔷 Geometric Shape Composition & Summary")
                shape_sum_metrics = summarize_self_shaping_classes(classified_df)
                fig_shape_met, _ = plot_shape_composition(shape_sum_metrics, dpi=130)
                st.pyplot(fig_shape_met, use_container_width=True)
                buf_shape_met = io.BytesIO()
                fig_shape_met.savefig(buf_shape_met, format="png", dpi=300, bbox_inches="tight")
                plt.close(fig_shape_met)

                col_met_png, col_met_csv = st.columns(2)
                with col_met_png:
                    st.download_button(
                        label="📥 Download Shape Composition Plot (PNG)",
                        data=buf_shape_met.getvalue(),
                        file_name=f"phasepix_shape_composition_{clean_stem}.png",
                        mime="image/png",
                        use_container_width=True,
                        key=f"dl_shape_comp_png_met_{clean_stem}",
                    )
                with col_met_csv:
                    st.download_button(
                        label="📥 Download Shape Summary Table (CSV)",
                        data=shape_sum_metrics.to_csv(index=False).encode("utf-8"),
                        file_name=f"phasepix_shape_summary_{clean_stem}.csv",
                        mime="text/csv",
                        use_container_width=True,
                        key=f"dl_shape_sum_csv_met_{clean_stem}",
                    )
                st.dataframe(
                    _format_shape_summary_for_ui(shape_sum_metrics),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "*Note: Moment diameters D[3,2] and D[4,3] assume spherical 3D geometry "
                    "and are therefore reported strictly for Spheres; anisotropic shapes "
                    "are characterized by projected area, equivalent 2D diameter d_eq, "
                    "major/minor axes (L, W), and aspect ratio.*"
                )
                st.divider()

            st.markdown("#### 📐 Advanced Granulometry Metrics ($D[3,2], D[4,3], D_{10}, D_{50}, D_{90}$)")
            st.markdown(
                "Key colloidal and microstructural dispersion metrics calculated per phase and overall: "
                "Sauter surface mean diameter $D[3,2]$, De Brouckere volume mean diameter $D[4,3]$, "
                "cumulative percentiles ($D_{10}, D_{50}, D_{90}$), and Polydispersity Span."
            )
            granulo_df = calculate_granulometry_metrics(classified_df)
            st.dataframe(
                granulo_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Phase": st.column_config.TextColumn("Phase"),
                    "Count": st.column_config.NumberColumn("Object Count", format="%d"),
                    "D[3,2] (µm)": st.column_config.NumberColumn("D[3,2] (µm)", format="%.2f"),
                    "D[4,3] (µm)": st.column_config.NumberColumn("D[4,3] (µm)", format="%.2f"),
                    "D10 (µm)": st.column_config.NumberColumn("D10 (µm)", format="%.2f"),
                    "D50 (µm)": st.column_config.NumberColumn("D50 / Median (µm)", format="%.2f"),
                    "D90 (µm)": st.column_config.NumberColumn("D90 (µm)", format="%.2f"),
                    "Span": st.column_config.NumberColumn("Span", format="%.2f"),
                },
            )

            # Export button directly below the metrics table
            csv_granulo = granulo_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Results Table (CSV)",
                data=csv_granulo,
                file_name=f"phasepix_granulometry_metrics_{clean_stem}.csv",
                mime="text/csv",
                help="Export the granulometry results table (D[3,2], D[4,3], D10, D50, D90, Span) as a CSV file.",
            )

            st.divider()

            c_left, c_right = st.columns([1.6, 1.0])
            with c_left:
                st.markdown("#### Individual Particle Measurements")
                st.dataframe(classified_df, use_container_width=True, height=340)
                st.download_button(
                    label="📥 Download Individual Particle Metrics (CSV)",
                    data=classified_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"phasepix_morphology_metrics_{clean_stem}.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key=f"dl_indiv_metrics_csv_{clean_stem}",
                )
            with c_right:
                st.markdown("#### Morphological Summary")
                stats_summary = classified_df.groupby("phase_class").agg(
                    Count=("id", "count"),
                    Mean_Diameter_um=("diameter_um", "mean"),
                    Std_Diameter_um=("diameter_um", "std"),
                    Mean_Circularity=("circularity", "mean"),
                    Total_Area_um2=("area_um2", "sum"),
                    Mean_Intensity=("mean_intensity", "mean"),
                ).round(2)
                st.dataframe(stats_summary, use_container_width=True)

    # ---------------- TAB: INTERFACIAL ADSORPTION ANALYTICS ----------------
    elif active_tab == "🛡️ Interfacial Analytics":
        st.subheader("🛡️ Interfacial Adsorption Analytics (Pickering Stabilization)")

        def _safe_ui_float(value, default: float = 0.0) -> float:
            """Convert a widget/table value to a finite float for captions and metrics."""
            try:
                converted = float(value)
            except (TypeError, ValueError):
                return float(default)
            return converted if np.isfinite(converted) else float(default)

        def _theta_caption(value) -> str:
            """Render a per-bubble mean contact angle, or 'n/a' when no corona globule."""
            try:
                converted = float(value)
            except (TypeError, ValueError):
                return "n/a"
            return f"{converted:.1f}°" if np.isfinite(converted) else "n/a (no corona globule)"

        if classified_df.empty or "phase_class" not in classified_df.columns:
            st.warning("No classified objects are available yet. Run the segmentation first.")
        else:
            bubble_df = classified_df[
                classified_df["phase_class"].astype(str).str.lower() == "air_bubbles"
            ].copy()
            bubble_ids_numeric = (
                pd.to_numeric(bubble_df["id"], errors="coerce").dropna()
                if "id" in bubble_df.columns
                else pd.Series(dtype=float)
            )
            all_bubble_ids = sorted({int(value) for value in bubble_ids_numeric.tolist()})

            if not all_bubble_ids:
                st.info(
                    "💡 No air bubbles are available for interfacial analysis. "
                    "Add a bubble in the **🖌️ Manual Correction** tab, or enable air-bubble "
                    "detection in the sidebar (Foam / Two-Pass mode)."
                )
            else:
                scope_col, mode_col = st.columns([1.35, 1.0])
                with scope_col:
                    selected_bubble_ids = st.multiselect(
                        "🎯 Select Verified Air Bubbles for Interfacial Analysis (ID):",
                        options=all_bubble_ids,
                        default=all_bubble_ids,
                        help=(
                            "Choose only the air bubbles where you have verified that all "
                            "adsorbed fat particles are properly segmented."
                        ),
                    )
                with mode_col:
                    inspection_mode = st.radio(
                        "🔬 Interfacial Inspection Mode:",
                        list(INSPECTION_MODE_LABELS),
                        help=(
                            "**🫧 Surface Coverage Mode** draws only the *interior crater "
                            "globules* (`is_corona_globule = False`) on the overlay, crop "
                            "and table, so the 2D areal crater coverage is verified without "
                            "perimeter clutter; particle IDs can be toggled on.\n\n"
                            "**👑 Contact Angle θ Mode** draws only the *equatorial corona "
                            "globules* (`is_corona_globule = True`), so θ and the rim ring "
                            "can be inspected and individual fractured corona globules can "
                            "be excluded from θ."
                        ),
                    )
                coverage_mode = inspection_mode == INSPECTION_MODE_COVERAGE_LABEL
                globule_role = (
                    GLOBULE_ROLE_INTERIOR if coverage_mode else GLOBULE_ROLE_CORONA
                )
                st.caption(
                    f"**{INTERFACIAL_COVERAGE_SCOPE_LABEL}** → *Surface Coverage (%)* and "
                    "*Packing Density (glob/µm²)* are 2D areal metrics of the inner crater "
                    "floor: $|\\Omega_b \\cap \\bigcup A_i^{interior}| / |\\Omega_b|$ and "
                    "$n_{interior} / |\\Omega_b|$. "
                    f"**{INTERFACIAL_THETA_SCOPE_LABEL}** → *Rim Coverage (%)* and the "
                    "three-phase contact angle $\\theta_i = \\arcsin(L_{c,i} / D_i)$, each "
                    "corona globule with its own measured diameter $D_i$ and interfacial "
                    "chord $L_{c,i}$. Corona globules straddle the fractured rim and never "
                    "enter areal crater coverage; interior globules expose only a 2D cap "
                    "projection and never enter θ (NaN). The θ recipe is locked in v1.8.0."
                )

                # The mean matrix-fat diameter still sizes the equatorial rim band used by
                # Rim Coverage (%) — the contact angle itself no longer depends on a global
                # reference globule (locked to the individual-corona recipe in v1.8.0).
                matrix_fat_diameters = pd.to_numeric(
                    classified_df.loc[
                        classified_df["phase_class"].astype(str).str.lower() == "fat_particles",
                        "diameter_um",
                    ],
                    errors="coerce",
                ).to_numpy(dtype=float)
                matrix_fat_diameters = matrix_fat_diameters[
                    np.isfinite(matrix_fat_diameters) & (matrix_fat_diameters > 0)
                ]
                mean_fat_diameter = (
                    float(matrix_fat_diameters.mean()) if matrix_fat_diameters.size else 0.0
                )
                d_ref_argument = mean_fat_diameter if mean_fat_diameter > 0 else None
                theta_excluded_ids = get_theta_excluded_ids(image_name)

                (
                    per_bubble_df,
                    ads_particles_df,
                    ads_summary,
                ) = compute_interfacial_adsorption_metrics(
                    df=classified_df,
                    selected_bubble_ids=selected_bubble_ids,
                    air_masks=padded_air_masks,
                    fat_masks=padded_masks,
                    manual_polygons=active_manual_polygons,
                    image_shape=base_display_img.shape[:2],
                    pixel_to_um_ratio=float(pixel_to_um_ratio),
                    d_ref_um=d_ref_argument,
                    corona_margin_px=int(corona_px),
                    corona_min_circularity=float(corona_min_circularity),
                    contact_angle_mode=CONTACT_ANGLE_MODE_INDIVIDUAL,
                    excluded_theta_particle_ids=sorted(theta_excluded_ids),
                )
                resolved_d_ref = float(ads_summary.get("d_ref_um", 0.0) or 0.0)
                individual_theta_mode = (
                    str(
                        ads_summary.get(
                            "Contact Angle Mode", CONTACT_ANGLE_MODE_INDIVIDUAL
                        )
                    )
                    == CONTACT_ANGLE_MODE_INDIVIDUAL
                )
                interior_globules_total = int(
                    ads_summary.get("Interior Adsorbed Globules", 0)
                )
                corona_globules_total = int(ads_summary.get("Corona Globules", 0))
                mean_rim_coverage = float(
                    ads_summary.get("Mean Rim Coverage (%)", 0.0)
                )
                corona_valid_for_theta = int(
                    ads_summary.get("Corona Globules (Valid for θ)", 0)
                )
                theta_excluded_total = int(
                    ads_summary.get("Excluded from θ Globules", 0)
                )

                kpi_1, kpi_2, kpi_3, kpi_4, kpi_5 = st.columns(5)
                kpi_1.metric(
                    "Selected Bubbles",
                    f"{int(ads_summary.get('Selected Bubbles', 0)):,}",
                )
                kpi_2.metric(
                    "Interior Globules (Coverage)",
                    f"{interior_globules_total:,}",
                    delta=f"Corona rim globules: {corona_globules_total:,}",
                    delta_color="off",
                )
                kpi_3.metric(
                    "Crater Surface Coverage (%)",
                    f"{float(ads_summary.get('Overall Surface Coverage (%)', 0.0)):.2f}%",
                    delta=(
                        f"Interior globules only · Rim: {mean_rim_coverage:.1f}%"
                    ),
                    delta_color="off",
                )
                kpi_4.metric(
                    "Crater Packing Density (glob/µm²)",
                    f"{float(ads_summary.get('Mean Packing Density (glob/µm²)', 0.0)):.4f}",
                    delta=(
                        "interior globules per µm² of bubble area"
                    ),
                    delta_color="off",
                )
                kpi_5.metric(
                    "Mean Contact Angle θ (°)",
                    f"{float(ads_summary.get('Mean Contact Angle θ (°)', 0.0)):.1f}°",
                    delta=(
                        f"Corona valid for θ: {corona_valid_for_theta:,} · "
                        f"{theta_excluded_total:,} excluded"
                    ),
                    delta_color="off",
                )

                st.caption(
                    f"θ statistics over **{corona_valid_for_theta}** valid globule(s): "
                    f"mean {float(ads_summary.get('Mean Contact Angle θ (°)', 0.0)):.1f}° · "
                    f"median {float(ads_summary.get('Median Contact Angle θ (°)', 0.0)):.1f}° · "
                    f"SD {float(ads_summary.get('Contact Angle SD (°)', 0.0)):.1f}° · "
                    f"{theta_excluded_total} excluded from θ"
                )

                if theta_excluded_ids:
                    st.info(
                        f"🚫 **{len(theta_excluded_ids)}** particle ID(s) excluded from the θ "
                        "statistics in the **🔍 Single Bubble Crop Inspector** below "
                        f"(`{theta_exclusion_state_key(image_name)}`). They remain "
                        "`adsorbed_fat`, so Surface Coverage, Packing Density and the "
                        "adsorbed counts are unaffected."
                    )

                summary_df = pd.DataFrame([ads_summary])
                st.download_button(
                    "📥 Download Overall Adsorption Summary (CSV)",
                    data=summary_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"phasepix_adsorption_summary_{clean_stem}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

                st.divider()

                if per_bubble_df.empty or not selected_bubble_ids:
                    st.warning(
                        "No valid bubble masks were found for the current selection. "
                        "Verify the selected bubble IDs and their segmentation masks."
                    )
                else:
                    col_img, col_data = st.columns([1.15, 1.0])

                    with col_img:
                        st.markdown("#### 🖼️ Selected Bubble Inspection Overlay")
                        st.caption(f"Active inspection mode: **{inspection_mode}**")
                        col_ids_bubble, col_ids_fat = st.columns(2)
                        with col_ids_bubble:
                            show_bubble_ids = st.checkbox(
                                "🫧 Show Air Bubble IDs",
                                value=True,
                                help=(
                                    "Prints the numeric ID of every inspected bubble at "
                                    "its mask centroid, so the overlay can be matched to "
                                    "a row of the per-bubble table."
                                ),
                            )
                        with col_ids_fat:
                            show_fat_ids = st.checkbox(
                                "🟡 Show Fat Particle IDs",
                                value=False,
                                help=(
                                    "Prints only the bare numeric particle ID (e.g. 142) "
                                    "of every gold adsorbed / corona globule. Contact "
                                    "angle values are never drawn on the image."
                                ),
                            )
                        inspection_img = render_selected_bubbles_inspection_overlay(
                            image=base_display_img,
                            df=classified_df,
                            selected_bubble_ids=selected_bubble_ids,
                            air_masks=padded_air_masks,
                            fat_masks=padded_masks,
                            manual_polygons=active_manual_polygons,
                            ads_particles_df=ads_particles_df,
                            # Coverage mode clips strictly to Ω_b, exactly like the areal
                            # Surface Coverage metric; θ mode keeps the corona rim band so
                            # rim-straddling globules are drawn in full.
                            corona_margin_px=0 if coverage_mode else int(corona_px),
                            globule_role=globule_role,
                            show_bubble_ids=bool(show_bubble_ids),
                            show_fat_ids=bool(show_fat_ids),
                        )
                        st.image(
                            inspection_img,
                            caption=(
                                "Cyan: verified bubbles · Gold: interior crater globules "
                                "(Surface Coverage) · Labels: bubble + particle IDs · "
                                "corona rim globules hidden"
                                if coverage_mode
                                else (
                                    "Cyan: verified bubbles · Gold: equatorial corona "
                                    "globules (θ) · Labels: bubble + particle IDs "
                                    "(grey = excluded from θ) · interior crater globules "
                                    "hidden"
                                )
                            ),
                            **_FULL_WIDTH_IMAGE_KWARGS,
                        )
                        buf_insp = io.BytesIO()
                        Image.fromarray(inspection_img).save(buf_insp, format="PNG", compress_level=1)
                        st.download_button(
                            "📥 Download Inspection Overlay (PNG)",
                            data=buf_insp.getvalue(),
                            file_name=f"Selected_Bubble_Inspection_{clean_stem}.png",
                            mime="image/png",
                            use_container_width=True,
                        )

                        st.markdown("#### 🔍 Single Bubble Crop Inspector")
                        inspect_options = per_bubble_df["Bubble ID"].astype(int).tolist()
                        inspect_id = st.selectbox(
                            "Bubble to inspect closely (ID):",
                            options=inspect_options,
                            format_func=lambda value: f"Bubble #{int(value)}",
                        )
                        col_crop_bubble, col_crop_fat = st.columns(2)
                        with col_crop_bubble:
                            crop_show_bubble_ids = st.checkbox(
                                "🫧 Show Air Bubble IDs",
                                value=True,
                                help=(
                                    "Keep the numeric bubble ID printed at the bubble "
                                    "centroid of the close-up crop."
                                ),
                            )
                        with col_crop_fat:
                            crop_show_fat_ids = st.checkbox(
                                "🟡 Show Fat Particle IDs",
                                value=True,
                                help=(
                                    "Prints only the bare numeric particle ID (e.g. 142) "
                                    "of every gold globule, so the crop can be matched to "
                                    "a row of the Exclude from θ editor."
                                ),
                            )
                        inspect_row = per_bubble_df.loc[
                            per_bubble_df["Bubble ID"] == inspect_id
                        ].iloc[0]
                        geometry_rows = bubble_df.loc[
                            pd.to_numeric(bubble_df["id"], errors="coerce") == inspect_id
                        ]
                        if geometry_rows.empty:
                            st.info("Bubble geometry is unavailable for a close-up crop.")
                        else:
                            bubble_cx = _safe_ui_float(
                                geometry_rows.iloc[0].get("centroid_x"), np.nan
                            )
                            bubble_cy = _safe_ui_float(
                                geometry_rows.iloc[0].get("centroid_y"), np.nan
                            )
                            bubble_diam_um = _safe_ui_float(
                                inspect_row.get("Bubble Diam (µm)"), 0.0
                            )
                            if bubble_diam_um <= 0:
                                bubble_area_um2 = _safe_ui_float(
                                    inspect_row.get("Bubble Area (µm²)"), 0.0
                                )
                                bubble_diam_um = (
                                    math.sqrt(4.0 * bubble_area_um2 / math.pi)
                                    if bubble_area_um2 > 0
                                    else 0.0
                                )
                            diameter_px = bubble_diam_um / max(
                                float(pixel_to_um_ratio), 1e-6
                            )
                            half_side = int(max(24, round(diameter_px * 0.9)))
                            full_h, full_w = inspection_img.shape[:2]
                            if np.isfinite(bubble_cx) and np.isfinite(bubble_cy):
                                center_x = int(round(bubble_cx))
                                center_y = int(round(bubble_cy))
                                y0 = max(0, center_y - half_side)
                                y1 = min(full_h, center_y + half_side)
                                x0 = max(0, center_x - half_side)
                                x1 = min(full_w, center_x + half_side)
                                if y1 > y0 and x1 > x0:
                                    # Re-render for the crop so its own ID toggles apply
                                    # independently of the full-size inspection overlay.
                                    crop_source_img = (
                                        render_selected_bubbles_inspection_overlay(
                                            image=base_display_img,
                                            df=classified_df,
                                            selected_bubble_ids=selected_bubble_ids,
                                            air_masks=padded_air_masks,
                                            fat_masks=padded_masks,
                                            manual_polygons=active_manual_polygons,
                                            ads_particles_df=ads_particles_df,
                                            corona_margin_px=(
                                                0 if coverage_mode else int(corona_px)
                                            ),
                                            globule_role=globule_role,
                                            show_bubble_ids=bool(crop_show_bubble_ids),
                                            show_fat_ids=bool(crop_show_fat_ids),
                                        )
                                    )
                                    crop_img = crop_source_img[y0:y1, x0:x1]
                                    crop_caption = f"Bubble #{inspect_id} — close-up"
                                    if not (crop_show_bubble_ids or crop_show_fat_ids):
                                        crop_caption += " (labels hidden)"
                                    crop_caption += (
                                        " · interior crater globules (Surface Coverage)"
                                        if coverage_mode
                                        else " · equatorial corona globules (Contact Angle θ)"
                                    )
                                    st.image(
                                        crop_img,
                                        caption=crop_caption,
                                        **_FULL_WIDTH_IMAGE_KWARGS,
                                    )
                                    st.caption(
                                        f"Interior coverage {_safe_ui_float(inspect_row.get('Surface Coverage (%)')):.1f}% · "
                                        f"Rim {_safe_ui_float(inspect_row.get('Rim Coverage (%)')):.1f}% · "
                                        f"θ = {_theta_caption(inspect_row.get('Mean Contact Angle θ (°)'))} · "
                                        f"{int(_safe_ui_float(inspect_row.get('Corona Globules')))} corona "
                                        f"({int(_safe_ui_float(inspect_row.get('Corona Valid for θ')))} valid for θ, "
                                        f"{int(_safe_ui_float(inspect_row.get('Excluded from θ')))} excluded) · "
                                        f"{int(_safe_ui_float(inspect_row.get('Interior Adsorbed Globules')))} interior"
                                    )

                                    # Adsorbed particles of THIS bubble, split by role, so the
                                    # crop inspector only shows the population of the active
                                    # inspection mode.
                                    inspect_particles = ads_particles_df[
                                        pd.to_numeric(
                                            ads_particles_df.get(
                                                "parent_bubble_id", pd.Series(dtype=float)
                                            ),
                                            errors="coerce",
                                        )
                                        == inspect_id
                                    ].copy()
                                    # Role split of this bubble's adsorbed globules.
                                    if "is_corona_globule" in inspect_particles.columns:
                                        corona_flag = (
                                            inspect_particles["is_corona_globule"]
                                            .fillna(False)
                                            .astype(bool)
                                        )
                                    else:
                                        corona_flag = pd.Series(
                                            False, index=inspect_particles.index
                                        )
                                    inspect_corona_particles = inspect_particles[
                                        corona_flag
                                    ].copy()
                                    inspect_interior_particles = inspect_particles[
                                        ~corona_flag
                                    ].copy()

                                    if coverage_mode:
                                        st.markdown(
                                            f"##### 🫧 Interior Crater Globules on Bubble #{inspect_id}"
                                        )
                                        interior_table = pd.DataFrame(
                                            {
                                                "particle_id": pd.to_numeric(
                                                    inspect_interior_particles.get(
                                                        "id", pd.Series(dtype=float)
                                                    ),
                                                    errors="coerce",
                                                ).astype("Int64"),
                                                "diameter_um": pd.to_numeric(
                                                    inspect_interior_particles.get(
                                                        "diameter_um",
                                                        pd.Series(dtype=float),
                                                    ),
                                                    errors="coerce",
                                                ),
                                                "area_um2": pd.to_numeric(
                                                    inspect_interior_particles.get(
                                                        "area_um2",
                                                        pd.Series(dtype=float),
                                                    ),
                                                    errors="coerce",
                                                ),
                                                "circularity": pd.to_numeric(
                                                    inspect_interior_particles.get(
                                                        "circularity",
                                                        pd.Series(dtype=float),
                                                    ),
                                                    errors="coerce",
                                                ),
                                            }
                                        )
                                        if interior_table.empty:
                                            st.info(
                                                "No interior crater globules were found on this "
                                                "bubble — its Surface Coverage (%) and Packing "
                                                "Density (glob/µm²) are both zero."
                                            )
                                        else:
                                            st.dataframe(
                                                interior_table,
                                                use_container_width=True,
                                                hide_index=True,
                                                height=220,
                                                column_config={
                                                    "particle_id": st.column_config.NumberColumn(
                                                        "particle_id",
                                                        help=(
                                                            "Particle ID printed on the "
                                                            "overlay/crop."
                                                        ),
                                                        format="%d",
                                                        disabled=True,
                                                    ),
                                                    "diameter_um": st.column_config.NumberColumn(
                                                        "diameter_um",
                                                        format="%.3f",
                                                        disabled=True,
                                                    ),
                                                    "area_um2": st.column_config.NumberColumn(
                                                        "area_um2",
                                                        format="%.3f",
                                                        disabled=True,
                                                    ),
                                                    "circularity": st.column_config.NumberColumn(
                                                        "circularity",
                                                        format="%.3f",
                                                        disabled=True,
                                                    ),
                                                },
                                            )

                                    else:
                                        st.markdown(
                                            f"##### 👑 Equatorial Corona Globules on Bubble #{inspect_id}"
                                        )
                                        render_theta_exclusion_editor(
                                            image_name=image_name,
                                            clean_stem=clean_stem,
                                            inspect_id=int(inspect_id),
                                            bubble_particles=inspect_corona_particles,
                                            individual_theta_mode=bool(individual_theta_mode),
                                        )

                                    # Комплексний CSV-протокол (Summary + Detail)
                                    protocol_csv = build_theta_protocol_csv(
                                        inspect_row, inspect_particles
                                    )

                                    buf_crop = io.BytesIO()
                                    Image.fromarray(crop_img).save(buf_crop, format="PNG", compress_level=1)
                                    c1, c2 = st.columns(2)
                                    with c1:
                                        st.download_button(
                                            f"📥 Download Crop #{inspect_id} (PNG)",
                                            data=buf_crop.getvalue(),
                                            file_name=f"Bubble_Crop_{inspect_id}_{clean_stem}.png",
                                            mime="image/png",
                                            use_container_width=True,
                                        )
                                    with c2:
                                        st.download_button(
                                            f"📥 Download Protocol #{inspect_id} (CSV)",
                                            data=protocol_csv.encode("utf-8"),
                                            file_name=f"Bubble_Protocol_{inspect_id}_{clean_stem}.csv",
                                            mime="text/csv",
                                            use_container_width=True,
                                            help="Download a complete protocol containing bubble summary and specific globule data.",
                                        )

                    with col_data:
                        st.markdown("#### 📋 Per-Bubble Interfacial Metrics")
                        st.dataframe(
                            per_bubble_df,
                            use_container_width=True,
                            hide_index=True,
                            height=240,
                            column_config={
                                "Interior Adsorbed Globules": st.column_config.NumberColumn(
                                    "🧪 Interior Globules",
                                    help=(
                                        "Interior adsorbed globules (is_corona_globule = False) "
                                        "on the inner crater floor — the only population behind "
                                        "Surface Coverage (%) and Packing Density (glob/µm²)."
                                    ),
                                    format="%d",
                                ),
                                "Interior Adsorbed Area (µm²)": st.column_config.NumberColumn(
                                    "🧪 Interior Area (µm²)",
                                    help=(
                                        "Union of the interior globule masks intersected with the "
                                        "bubble interior mask Ω_b (overlaps counted once)."
                                    ),
                                    format="%.3f",
                                ),
                                "Surface Coverage (%)": st.column_config.NumberColumn(
                                    "Surface Coverage (%)",
                                    help=(
                                        "2D areal crater coverage: interior globule area / "
                                        "bubble area Ω_b × 100. Corona rim globules never "
                                        "enter this number."
                                    ),
                                    format="%.2f",
                                ),
                                "Packing Density (glob/µm²)": st.column_config.NumberColumn(
                                    "Packing Density (glob/µm²)",
                                    help=(
                                        "n_interior / Bubble Area (µm²). Corona rim globules "
                                        "never enter this number."
                                    ),
                                    format="%.4f",
                                ),
                                "Corona Globules": st.column_config.NumberColumn(
                                    "👑 Corona Globules",
                                    help=(
                                        "Corona rim globules straddling the fractured equatorial "
                                        "perimeter — the only population behind Rim Coverage "
                                        "(%) and the three-phase contact angle θ."
                                    ),
                                    format="%d",
                                ),
                                "Corona Valid for θ": st.column_config.NumberColumn(
                                    "👑 Valid for θ",
                                    help=(
                                        "Corona globules with a measurable θ after researcher "
                                        "exclusions (numerator of the θ statistics)."
                                    ),
                                    format="%d",
                                ),
                                "Rim Coverage (%)": st.column_config.NumberColumn(
                                    "Rim Coverage (%)",
                                    help="Corona union coverage of the equatorial rim band.",
                                    format="%.2f",
                                ),
                                "Mean Contact Angle θ (°)": st.column_config.NumberColumn(
                                    "Mean θ (°)",
                                    help=(
                                        "arcsin(L_c,i / D_i) averaged over the valid corona "
                                        "globules of this bubble (NaN = no corona globule)."
                                    ),
                                    format="%.1f",
                                ),
                                "Total Adsorbed Globules": st.column_config.NumberColumn(
                                    "Total Adsorbed",
                                    help=(
                                        "Interior + corona globules (context only — never used "
                                        "as an areal or θ denominator)."
                                    ),
                                    format="%d",
                                ),
                            },
                        )
                        st.download_button(
                            label="📥 Download Per-Bubble Metrics (CSV)",
                            data=per_bubble_df.to_csv(index=False).encode("utf-8"),
                            file_name=f"phasepix_interfacial_per_bubble_{clean_stem}.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

                        # The θ histogram only belongs to the Contact Angle θ mode:
                        # in Surface Coverage mode there is no corona rim globule to
                        # plot, so the whole section (plot + PNG/CSV downloads + the
                        # binned θ table) is hidden instead of showing empty states.
                        if inspection_mode == INSPECTION_MODE_THETA_LABEL:
                            st.markdown("#### 📈 Contact Angle Distribution")
                            theta_frame = ads_particles_df.copy()
                            if not theta_frame.empty and "excluded_from_theta" in theta_frame.columns:
                                theta_frame = theta_frame[
                                    ~theta_frame["excluded_from_theta"].fillna(False).astype(bool)
                                ]
                            theta_values = pd.to_numeric(
                                theta_frame.get(
                                    "contact_angle_deg", pd.Series(dtype=float)
                                ),
                                errors="coerce",
                            ).dropna()
                            if theta_excluded_total:
                                st.caption(
                                    f"n = {int(theta_values.size)} corona globules valid for θ · "
                                    f"{theta_excluded_total} excluded by the researcher "
                                    "(🚫 not plotted, not averaged)."
                                )
                            if theta_values.empty:
                                if theta_excluded_total:
                                    st.info(
                                        f"All measurable θ values were excluded by the "
                                        f"researcher ({theta_excluded_total} globule(s)). "
                                        "Use **🔄 Reset θ Exclusions** in the crop inspector to "
                                        "bring them back."
                                    )
                                elif individual_theta_mode:
                                    st.info(
                                        "No **corona rim globules** with a measurable "
                                        "contact angle in the selected bubbles — interior "
                                        "crater globules are excluded from θ by design "
                                        "(they only feed Surface Coverage / Packing Density). "
                                        "Check the `👑 Corona Rim Capture Distance (µm)` slider "
                                        "if a visible corona was not captured."
                                    )
                                else:
                                    st.info(
                                        "No adsorbed globules were detected inside the "
                                        "selected bubbles."
                                    )
                            else:
                                # Bins are computed once and handed to seaborn, so the
                                # exported plot-data table matches the drawn bars exactly.
                                theta_bin_count = int(
                                    min(20, max(5, theta_values.size // 2))
                                )
                                theta_bin_edges = np.histogram_bin_edges(
                                    theta_values.to_numpy(dtype=float),
                                    bins=theta_bin_count,
                                )
                                theta_plot_table = compute_histogram_plot_table(
                                    theta_values,
                                    bin_edges=theta_bin_edges,
                                    interval_label="Angle Interval (°)",
                                    center_label="Bin Center (°)",
                                    lower_label="Angle Lower (°)",
                                    upper_label="Angle Upper (°)",
                                )
                                fig_theta, ax_theta = plt.subplots(
                                    figsize=(6.4, 3.0), dpi=130
                                )
                                sns.histplot(
                                    theta_values,
                                    bins=theta_bin_edges,
                                    kde=bool(theta_values.size >= 3),
                                    color="#ffd700",
                                    ax=ax_theta,
                                )
                                ax_theta.set_xlabel(
                                    "Corona globule contact angle θ (°)"
                                    if individual_theta_mode
                                    else "Apparent contact angle θ (°)"
                                )
                                ax_theta.set_ylabel("Globule count")
                                ax_theta.set_title(
                                    (
                                        f"Corona rim globule contact angle "
                                        f"(n = {theta_values.size}, true D_i)"
                                        if individual_theta_mode
                                        else "Adsorbed globule contact-angle distribution"
                                    )
                                )
                                ax_theta.grid(alpha=0.25)
                                fig_theta.tight_layout()
                                st.pyplot(fig_theta, use_container_width=True)
                                buf_theta = io.BytesIO()
                                fig_theta.savefig(
                                    buf_theta, format="png", dpi=300, bbox_inches="tight"
                                )
                                plt.close(fig_theta)

                                col_theta_png, col_theta_csv = st.columns(2)
                                with col_theta_png:
                                    st.download_button(
                                        "📥 Download Contact Angle Plot (PNG)",
                                        data=buf_theta.getvalue(),
                                        file_name=f"Contact_Angle_Distribution_{clean_stem}.png",
                                        mime="image/png",
                                        use_container_width=True,
                                        key=f"dl_theta_png_{clean_stem}",
                                    )
                                with col_theta_csv:
                                    st.download_button(
                                        "📥 Download Contact Angle Plot Data (CSV)",
                                        data=theta_plot_table.to_csv(index=False).encode(
                                            "utf-8"
                                        ),
                                        file_name=f"Contact_Angle_Plot_Data_{clean_stem}.csv",
                                        mime="text/csv",
                                        use_container_width=True,
                                        disabled=theta_plot_table.empty,
                                        key=f"dl_theta_plot_data_{clean_stem}",
                                        help=(
                                            "Clean binned θ histogram (angle interval, numeric "
                                            "bin centre, angle bounds, count, percentage, "
                                            "cumulative %) — ready to re-plot in Excel, Origin "
                                            "or GraphPad Prism."
                                        ),
                                    )
                                with st.expander(
                                    "📊 View Exact Binned θ Table (Σ = 100%)",
                                    expanded=False,
                                ):
                                    theta_rows = (
                                        0 if theta_plot_table.empty
                                        else int(theta_plot_table["Count (n)"].sum())
                                    )
                                    st.caption(
                                        f"{len(theta_plot_table)} intervals · n = {theta_rows:,} · "
                                        "valid (non-excluded) corona globules only · this is "
                                        "exactly the `📥 Download Contact Angle Plot Data "
                                        "(CSV)` table"
                                    )
                                    st.dataframe(
                                        theta_plot_table,
                                        use_container_width=True,
                                        hide_index=True,
                                        height=220,
                                    )

                        st.markdown("#### 🟡 Adsorbed Globule Detail")
                        # Clean, whitelisted scientific columns only — internal flags
                        # (in_bubble / is_partial_in_bubble / area_px) stay in the raw
                        # 🔬 Metrics and 💾 Reproducibility & Export datasets.
                        ads_globules_clean = clean_adsorbed_globule_table(
                            ads_particles_df
                        )
                        # Editable state, aligned row-by-row with the clean table (the
                        # cleaner keeps the analyzer row order). Only corona rim globules
                        # can be excluded from θ — an interior crater globule has no θ at
                        # all, so its checkbox stays unticked and inert.
                        detail_source = (
                            ads_particles_df.reset_index(drop=True)
                            if isinstance(ads_particles_df, pd.DataFrame)
                            else pd.DataFrame()
                        )
                        if len(detail_source) == len(ads_globules_clean):
                            detail_corona_series = (
                                detail_source.get(
                                    "is_corona_globule",
                                    pd.Series(False, index=detail_source.index),
                                )
                                .fillna(False)
                                .astype(bool)
                            )
                            detail_excluded_series = (
                                detail_source.get(
                                    "excluded_from_theta",
                                    pd.Series(False, index=detail_source.index),
                                )
                                .fillna(False)
                                .astype(bool)
                            )
                            detail_corona_flags = detail_corona_series.tolist()
                            detail_theta_flags = (
                                detail_corona_series & detail_excluded_series
                            ).tolist()
                            detail_corona_ids = {
                                int(particle_id)
                                for particle_id, is_corona in zip(
                                    pd.to_numeric(
                                        detail_source.get("id", pd.Series(dtype=float)),
                                        errors="coerce",
                                    ).tolist(),
                                    detail_corona_flags,
                                )
                                if is_corona and pd.notna(particle_id)
                            }
                        else:
                            detail_corona_flags = [False] * len(ads_globules_clean)
                            detail_theta_flags = [False] * len(ads_globules_clean)
                            detail_corona_ids = set()

                        # Interactive detail table: the first four columns are the action
                        # surface — Particle ID / Bubble ID (read-only), the θ-exclusion
                        # checkbox and the tri-state Action selector — followed by every
                        # scientific column of the publication table, unchanged.
                        detail_table = ads_globules_clean.drop(
                            columns=["Excluded from θ"], errors="ignore"
                        ).copy()
                        # ``insert`` with a plain list yields a float64 column when the
                        # table is EMPTY (pandas infers an empty list as float), which made
                        # ``st.data_editor`` raise "configured column type checkbox … is not
                        # compatible for editing ColumnDataKind.FLOAT" and killed the whole
                        # tab. Both editable columns are therefore inserted with an explicit
                        # dtype so an empty globule table renders as an empty editor.
                        detail_table.insert(
                            2,
                            "Excluded from θ",
                            pd.Series(
                                list(detail_theta_flags),
                                index=detail_table.index,
                                dtype=bool,
                            ),
                        )
                        detail_table.insert(
                            3,
                            "Action",
                            pd.Series(
                                [ADSORBED_DETAIL_ACTION_KEEP] * len(detail_table),
                                index=detail_table.index,
                                dtype=object,
                            ),
                        )
                        edited_detail_table = st.data_editor(
                            detail_table,
                            use_container_width=True,
                            hide_index=True,
                            height=260,
                            disabled=["Particle ID", "Bubble ID"],
                            column_config=adsorbed_detail_column_config(),
                            key=(
                                f"ads_globule_detail_editor_{clean_stem}_"
                                f"{int(st.session_state.get(theta_exclusion_rev_key(image_name), 0) or 0)}"
                            ),
                        )
                        if st.button(
                            "✅ Apply Changes",
                            use_container_width=True,
                            key=f"apply_ads_globule_detail_{clean_stem}",
                            help=(
                                "Commits the θ exclusions, phase moves and deletions of "
                                "the table above and recomputes every statistic."
                            ),
                        ):
                            detail_summary = apply_adsorbed_globule_detail_changes(
                                image_name=image_name,
                                baseline_table=detail_table,
                                edited_table=edited_detail_table,
                                corona_particle_ids=detail_corona_ids,
                            )
                            if (
                                detail_summary["theta"]
                                or detail_summary["corona"]
                                or detail_summary["interior"]
                                or detail_summary["moved"]
                                or detail_summary["deleted"]
                            ):
                                st.toast(
                                    f"Applied · θ {detail_summary['theta']} · "
                                    f"corona {detail_summary['corona']} · "
                                    f"interior {detail_summary['interior']} · "
                                    f"moved {detail_summary['moved']} · "
                                    f"deleted {detail_summary['deleted']}"
                                )
                            st.rerun()
                        st.download_button(
                            label="📥 Download Adsorbed Globules (CSV)",
                            data=ads_globules_clean.to_csv(index=False).encode("utf-8"),
                            file_name=f"phasepix_adsorbed_globules_{clean_stem}.csv",
                            mime="text/csv",
                            use_container_width=True,
                            disabled=ads_globules_clean.empty,
                            key=f"dl_ads_globules_{clean_stem}",
                            help=(
                                "Publication-ready globule table (particle ID, bubble ID, "
                                "globule role, diameters, chord, area, circularity, θ and "
                                "the θ cross-check). Full raw particle data stays "
                                "available in 🔬 Metrics and 💾 Reproducibility & Export."
                            ),
                        )

    # ---------------- TAB: MATRIX COALESCENCE NETWORK ----------------
    elif active_tab == "🍇 Cluster & Coalescence Analytics":
        st.subheader("🍇 Cluster & Coalescence Analytics")
        st.markdown(
            "Build the contact network (RAG) of the free dispersed phase (matrix fat "
            "globules in SEM / Light, silica microspheres in CLSM) and quantify "
            "aggregation: coordination number $Z$, agglomeration number $N_{agg}$, the "
            "number- and weight-average cluster sizes, the 2D fractal dimension $D_f$ "
            "and the mean solidity (neck index)."
        )

        # The 🖼️ CLSM Image Backdrop selector lives ONLY in Sidebar Section 6; the
        # Coalescence Network Map below simply inherits that choice.

        if classified_df.empty or "phase_class" not in classified_df.columns:
            st.warning("No classified objects are available yet. Run the segmentation first.")
        else:
            roi_col, tolerance_col = st.columns([1.4, 1.0])
            with roi_col:
                use_roi_crop = st.checkbox(
                    "🎯 Analyze Specific Verified Sub-Region (ROI Box) of Matrix",
                    value=False,
                )
            with tolerance_col:
                contact_tol_px = st.slider(
                    "Inter-Globule Contact Bridge Tolerance (px)",
                    min_value=1,
                    max_value=10,
                    value=3,
                    help="Maximum pixel gap between fat masks to consider two globules partially coalesced.",
                )

            roi_box_px = None
            display_h, display_w = base_display_img.shape[:2]
            if use_roi_crop:
                roi_x_pct = st.slider(
                    "Horizontal ROI Range (% of width)",
                    min_value=0,
                    max_value=100,
                    value=(15, 85),
                )
                roi_y_pct = st.slider(
                    "Vertical ROI Range (% of height)",
                    min_value=0,
                    max_value=100,
                    value=(15, 85),
                )
                roi_box_px = (
                    int(round(display_w * float(roi_x_pct[0]) / 100.0)),
                    int(round(display_h * float(roi_y_pct[0]) / 100.0)),
                    int(round(display_w * float(roi_x_pct[1]) / 100.0)),
                    int(round(display_h * float(roi_y_pct[1]) / 100.0)),
                )
                st.caption(
                    f"ROI box (pixels): x = {roi_box_px[0]}–{roi_box_px[2]}, "
                    f"y = {roi_box_px[1]}–{roi_box_px[3]}"
                )

            (
                particles_coal_df,
                clusters_df,
                coalescence_edges,
                coal_summary,
                cluster_size_dist_df,
            ) = compute_matrix_coalescence_metrics(
                df=classified_df,
                fat_masks=padded_masks,
                roi_box_px=roi_box_px,
                pixel_to_um_ratio=float(pixel_to_um_ratio),
                contact_dilation_px=int(contact_tol_px),
                bubble_mask=combined_bubble_mask,
            )

            kpi_1, kpi_2, kpi_3, kpi_4, kpi_5 = st.columns(5)
            kpi_1.metric(
                "Coalesced Fat Fraction (%)",
                f"{float(coal_summary.get('Coalesced Fraction (%)', 0.0)):.1f}%",
                help="Share of matrix globules with at least one contact (Z >= 1).",
            )
            kpi_2.metric(
                "Mean Coordination (Z)",
                f"{float(coal_summary.get('Mean Coordination Number (Z)', 0.0)):.2f}",
                help="Average number of contacting neighbours per globule.",
            )
            kpi_3.metric(
                "Branching Nodes (Z≥3)",
                f"{float(coal_summary.get('Branching Nodes Z>=3 (%)', 0.0)):.1f}%",
                help="Globules acting as branching nodes of the coalescence network.",
            )
            kpi_4.metric(
                "Mean Cluster Size (N_agg)",
                f"{float(coal_summary.get('Mean Aggregation Number (N_agg)', 0.0)):.2f}",
                help="Average number of globules per multi-globule agglomerate.",
            )
            kpi_5.metric(
                "Mean Solidity / Neck Index",
                f"{float(coal_summary.get('Mean Solidity', 0.0)):.3f}",
                help="Mean convexity of matrix globules; lower values indicate stronger sintering necks.",
            )

            # ── Cluster aggregation KPIs (v2.0.0) ────────────────────────────
            kpi_6, kpi_7, kpi_8 = st.columns(3)
            kpi_6.metric(
                "Weight-Average Cluster Size <N_agg>_w",
                f"{float(coal_summary.get('Weight-Average Cluster Size <N_agg>_w', 0.0)):.2f}",
                help=(
                    "Σ N_k² / Σ N_k over every group (monomers included): the standard "
                    "weight-average aggregation number, which gives large flocs their "
                    "physical weight in the average."
                ),
            )
            kpi_7.metric(
                "Mean Particles / Cluster",
                f"{float(coal_summary.get('Mean Particles per Cluster <N_agg>_n', 0.0)):.2f}",
                help=(
                    "Number-average <N_agg>_n = mean N_agg across multi-particle "
                    "clusters only (free monomers excluded)."
                ),
            )
            _d_f_value = float(coal_summary.get("Estimated 2D Fractal Dimension D_f", 0.0))
            kpi_8.metric(
                "2D Fractal Dimension D_f",
                f"{_d_f_value:.2f}" if _d_f_value > 0 else "n/a",
                help=(
                    "Slope of ln(N_agg) vs ln(R_g / r_0) fitted over clusters with "
                    "N_agg ≥ 3 and clipped to [1.0, 2.0]. Near 1.0 = chain-like / "
                    "linear flocs, near 2.0 = compact, space-filling clusters."
                ),
            )

            coal_summary_df = pd.DataFrame([coal_summary])
            st.download_button(
                "📥 Download Overall Coalescence Summary (CSV)",
                data=coal_summary_df.to_csv(index=False).encode("utf-8"),
                file_name=f"phasepix_coalescence_summary_{clean_stem}.csv",
                mime="text/csv",
                use_container_width=True,
            )

            if particles_coal_df.empty:
                st.info(
                    "💡 No matrix fat globules were found in the analysed region. "
                    "Matrix coalescence requires free fat particles outside the bubbles "
                    "(Emulsion / Whipped Emulsion mode)."
                )

            net_col, stats_col = st.columns([1.15, 0.95])
            with net_col:
                st.markdown("#### 🕸️ Coalescence Network Map")
                st.caption(
                    "🟦 Z = 0 isolated monomer · 🟩 Z = 1 dimer / chain end · "
                    "🟨 Z = 2 chain link · 🟥 Z ≥ 3 branch node"
                )
                network_img = render_coalescence_network_overlay(
                    image=base_display_img,
                    particles_coal_df=particles_coal_df,
                    fat_masks=padded_masks,
                    edges=coalescence_edges,
                    roi_box_px=roi_box_px,
                    show_bridges=True,
                )
                st.image(
                    network_img,
                    caption=(
                        "Contact network of matrix fat globules"
                        + (
                            f" · {len(coalescence_edges)} contact bridges "
                            f"(tolerance {int(contact_tol_px)} px)"
                            if coalescence_edges
                            else ""
                        )
                    ),
                    **_FULL_WIDTH_IMAGE_KWARGS,
                )
                buf_network = io.BytesIO()
                Image.fromarray(network_img).save(buf_network, format="PNG", compress_level=1)
                st.download_button(
                    label="📥 Download Network Map (PNG)",
                    data=buf_network.getvalue(),
                    file_name=f"phasepix_coalescence_network_{clean_stem}.png",
                    mime="image/png",
                    use_container_width=True,
                )

            with stats_col:
                st.markdown("#### 📊 Coordination Number Distribution")
                z_series = pd.to_numeric(
                    particles_coal_df.get(
                        "coordination_number", pd.Series(dtype=float)
                    ),
                    errors="coerce",
                ).dropna()
                if z_series.empty:
                    st.info("No globules are available for a coordination-number distribution.")
                else:
                    # Exact bar-chart series: motif, Z label, raw count and share (%)
                    z_share_df = build_coordination_plot_table(z_series)
                    fig_z, ax_z = plt.subplots(figsize=(6, 3), dpi=130)
                    ax_z.bar(
                        z_share_df["Coordination (Z)"],
                        z_share_df["Share of Globules (%)"],
                        color="#4c78a8",
                    )
                    ax_z.set_ylabel("Share of Globules (%)")
                    ax_z.set_title("Coordination Number Distribution")
                    fig_z.tight_layout()
                    st.pyplot(fig_z, use_container_width=True)
                    buf_z = io.BytesIO()
                    fig_z.savefig(buf_z, format="png", dpi=300, bbox_inches="tight")
                    plt.close(fig_z)

                    col_z_png, col_z_csv = st.columns(2)
                    with col_z_png:
                        st.download_button(
                            "📥 Download Z-Distribution Plot (PNG)",
                            data=buf_z.getvalue(),
                            file_name=f"Coordination_Number_Distribution_{clean_stem}.png",
                            mime="image/png",
                            use_container_width=True,
                            key=f"dl_z_png_{clean_stem}",
                        )
                    with col_z_csv:
                        st.download_button(
                            "📥 Download Z-Distribution Plot Data (CSV)",
                            data=z_share_df.to_csv(index=False).encode("utf-8"),
                            file_name=f"Coordination_Z_Plot_Data_{clean_stem}.csv",
                            mime="text/csv",
                            use_container_width=True,
                            disabled=z_share_df.empty,
                            key=f"dl_z_plot_data_{clean_stem}",
                            help=(
                                "Exact bar-chart series behind this figure (coordination "
                                "motif, Z label, globule count and share of globules %) — "
                                "ready to re-plot in Excel, Origin or GraphPad Prism."
                            ),
                        )
                    st.caption(
                        f"{int(z_series.size)} matrix globules analysed · "
                        f"{len(coalescence_edges)} contact bridges · "
                        "this is exactly the `📥 Download Z-Distribution Plot Data (CSV)` "
                        "table"
                    )

            st.markdown("#### 📊 Cluster Size (N_agg) Distribution")
            # Reconstruct exact per-component aggregation sizes (monomers N=1 +
            # multi-particle clusters N>=2) so interactive re-binning does not
            # re-run the contact-graph analysis.
            _n_monomers = 0
            if not particles_coal_df.empty:
                if "cluster_size" in particles_coal_df.columns:
                    _n_monomers = int(
                        (
                            pd.to_numeric(
                                particles_coal_df["cluster_size"], errors="coerce"
                            )
                            == 1
                        ).sum()
                    )
                elif "coordination_number" in particles_coal_df.columns:
                    _n_monomers = int(
                        (
                            pd.to_numeric(
                                particles_coal_df["coordination_number"], errors="coerce"
                            )
                            == 0
                        ).sum()
                    )
            _multi_sizes: list[int] = []
            if (
                not clusters_df.empty
                and "Particles in Cluster (N_agg)" in clusters_df.columns
            ):
                _multi_sizes = [
                    int(val)
                    for val in pd.to_numeric(
                        clusters_df["Particles in Cluster (N_agg)"], errors="coerce"
                    ).dropna()
                    if int(val) >= 2
                ]
            _component_sizes: list[int] = ([1] * _n_monomers) + _multi_sizes
            _max_n_agg = max(_component_sizes) if _component_sizes else 0

            if not _component_sizes:
                st.info("No clusters are available for an aggregation-size distribution.")
            else:
                _nagg_mode_tag = "clsm" if is_clsm_mode else "std"
                _binning_label_map = {
                    "🔬 Extended Flocs (10–19, 20–49, 50–99, 100+)": "extended",
                    "📏 Custom Step for N ≥ 10 (ΔN)": "custom_step",
                    "📦 Compact (5 Classes: 1, 2, 3, 4–9, ≥10)": "compact",
                }
                _binning_labels = list(_binning_label_map.keys())
                _default_bin_idx = 0 if is_clsm_mode else 2

                ctrl_mode_col, ctrl_metric_col = st.columns([1.25, 1.35])
                with ctrl_mode_col:
                    _selected_bin_label = st.selectbox(
                        "Binning Mode",
                        options=_binning_labels,
                        index=_default_bin_idx,
                        key=f"nagg_binning_mode_{_nagg_mode_tag}",
                        help=(
                            "Extended Flocs splits large N ≥ 10 agglomerates into "
                            "multi-scale intervals (10–19, 20–49, 50–99, …). Custom Step "
                            "bins N ≥ 10 uniformly by ΔN. Compact keeps the 5 summary classes."
                        ),
                    )
                with ctrl_metric_col:
                    _selected_y_metric = st.radio(
                        "Y-Axis Metric",
                        options=[
                            "Share of Particles (%)",
                            "Total Particles (n)",
                            "Cluster Count (n)",
                        ],
                        index=0,
                        horizontal=True,
                        key=f"nagg_y_metric_{_nagg_mode_tag}",
                    )

                _selected_bin_mode = _binning_label_map[_selected_bin_label]
                _custom_step_val = 10
                _custom_cutoff_val: Optional[int] = None

                if _selected_bin_mode == "custom_step":
                    step_col, cutoff_col = st.columns([1.25, 1.0])
                    with step_col:
                        _custom_step_val = int(
                            st.select_slider(
                                "Step ΔN (for N ≥ 10)",
                                options=[5, 10, 20, 25, 50],
                                value=10,
                                key=f"nagg_custom_step_{_nagg_mode_tag}",
                            )
                        )
                    with cutoff_col:
                        _cutoff_raw = int(
                            st.number_input(
                                f"Upper Cutoff (N_max; 0 = Auto → {_max_n_agg})",
                                min_value=0,
                                max_value=max(10000, _max_n_agg * 2),
                                value=0,
                                step=10,
                                key=f"nagg_custom_cutoff_{_nagg_mode_tag}",
                                help=(
                                    "Set 0 for Auto (all clusters shown without truncation). "
                                    "A positive N_max groups clusters with N ≥ N_max into a "
                                    "single overflow bar."
                                ),
                            )
                        )
                        _custom_cutoff_val = _cutoff_raw if _cutoff_raw > 0 else None

                cluster_size_dist_df = build_cluster_size_distribution(
                    _component_sizes,
                    binning_mode=_selected_bin_mode,
                    custom_step=_custom_step_val,
                    max_cutoff=_custom_cutoff_val,
                )

                if _selected_bin_mode == "extended":
                    _nagg_title = "Cluster Size ($N_{\\mathrm{agg}}$) Distribution — Extended Flocs"
                    _mode_caption = "Extended Flocs"
                elif _selected_bin_mode == "custom_step":
                    _cutoff_note = (
                        f", cutoff ≥ {max(_custom_cutoff_val, 10)}"
                        if _custom_cutoff_val is not None and _custom_cutoff_val < _max_n_agg
                        else ""
                    )
                    _nagg_title = (
                        f"Cluster Size ($N_{{\\mathrm{{agg}}}}$) Distribution — "
                        f"Step ΔN = {_custom_step_val} (N ≥ 10{_cutoff_note})"
                    )
                    _mode_caption = f"Custom Step ΔN = {_custom_step_val}{_cutoff_note}"
                else:
                    _nagg_title = "Cluster Size ($N_{\\mathrm{agg}}$) Distribution — Compact (5 Classes)"
                    _mode_caption = "Compact (5 Classes)"

                fig_nagg, _ax_nagg = plot_cluster_size_distribution(
                    cluster_size_dist_df,
                    y_metric=_selected_y_metric,
                    title=_nagg_title,
                    dpi=130,
                )
                st.pyplot(fig_nagg, use_container_width=True)
                buf_nagg = io.BytesIO()
                fig_nagg.savefig(buf_nagg, format="png", dpi=300, bbox_inches="tight")
                plt.close(fig_nagg)

                col_nagg_png, col_nagg_csv = st.columns(2)
                with col_nagg_png:
                    st.download_button(
                        "📥 Download Cluster Size Plot (PNG)",
                        data=buf_nagg.getvalue(),
                        file_name=f"Cluster_Size_Distribution_{clean_stem}.png",
                        mime="image/png",
                        use_container_width=True,
                        key=f"dl_nagg_png_{clean_stem}",
                    )
                with col_nagg_csv:
                    st.download_button(
                        "📥 Download Cluster Size Plot Data (CSV)",
                        data=cluster_size_dist_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"Cluster_Size_Plot_Data_{clean_stem}.csv",
                        mime="text/csv",
                        use_container_width=True,
                        disabled=cluster_size_dist_df.empty,
                        key=f"dl_nagg_plot_data_{clean_stem}",
                        help=(
                            "Exact bar-chart series behind this figure (aggregation "
                            "class, cluster count, particles per class and share of "
                            "particles %) — ready to re-plot in Excel, Origin or "
                            "GraphPad Prism."
                        ),
                    )
                st.caption(
                    f"{int(cluster_size_dist_df['Cluster Count'].sum())} clusters · "
                    f"{int(cluster_size_dist_df['Total Particles in Class'].sum())} "
                    f"particles in the network · max N_agg = {_max_n_agg} · "
                    f"mode: {_mode_caption} · this is exactly the "
                    "`📥 Download Cluster Size Plot Data (CSV)` table"
                )
                with st.expander("📊 View Exact Cluster Size Table", expanded=False):
                    st.dataframe(
                        cluster_size_dist_df,
                        use_container_width=True,
                        hide_index=True,
                    )

            # ── 🔬 Per-cluster aggregation table (v2.0.0) ─────────────────────
            st.markdown(
                "#### 🔬 Individual Multi-Particle Clusters "
                "(How Many Particles Stuck Together)"
            )
            st.caption(
                "One row per connected agglomerate ($N_{agg} \\geq 2$), largest first. "
                "`Particle IDs` lists exactly which segmented particles are cemented "
                "together, $R_g$ is the area-weighted radius of gyration of the "
                "particle centres and `Cluster Aspect Ratio` ≈ 1 for compact clusters, "
                "> 2 for chain-like flocs."
            )
            if clusters_df.empty:
                st.info(
                    "No multi-particle clusters were detected in the analysed region — "
                    "every detected particle is a free monomer."
                )
            else:
                st.dataframe(
                    clusters_df,
                    use_container_width=True,
                    hide_index=True,
                    height=280,
                )
                st.download_button(
                    label="📥 Download Per-Cluster Table (CSV)",
                    data=clusters_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"phasepix_cluster_aggregation_{clean_stem}.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key=f"dl_clusters_table_{clean_stem}",
                )

            st.markdown("#### 🟠 All Matrix Globules in ROI")
            st.dataframe(
                particles_coal_df,
                use_container_width=True,
                hide_index=True,
                height=260,
            )
            st.download_button(
                label="📥 Export Particles (CSV)",
                data=particles_coal_df.to_csv(index=False).encode("utf-8"),
                file_name=f"phasepix_coalescence_particles_{clean_stem}.csv",
                mime="text/csv",
                use_container_width=True,
            )

    # ---------------- TAB 4: REPRODUCIBILITY & EXPORT ----------------
    elif active_tab == "💾 Reproducibility & Export":
        st.subheader("Reproducibility Parameters & Session Manifest")
        st.markdown(
            "Every analysis session parameters can be inspected and exported to ensure rigorous scientific reproducibility."
        )

        # v1.7.8 — provenance pinning: the SHA-256 of the *exact* bytes that were
        # analysed plus the build identity make the manifest a verifiable record.
        sha256_hex = hashlib.sha256(image_bytes).hexdigest()

        session_meta = {
            "Analysis Timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "Source Image": image_name,
            "Source Image SHA-256": sha256_hex,
            "PhasePix Build Version": PHASEPIX_BUILD_VERSION,
            "Imaging Modality": imaging_mode,
            "Objective Preset": (
                selected_objective
                if (is_light_mode or is_clsm_mode)
                else "N/A (SEM Scale Bar)"
            ),
            "Full Micrograph Dimensions (px)": f"{img_w}x{img_h}",
            "Footer Height Excluded (px)": effective_footer,
            "Analysis Region Dimensions (px)": f"{analysis_img.shape[1]}x{analysis_img.shape[0]}",
            "Spatial Scale (px/µm)": pixels_per_um,
            "Pixel to µm Ratio": pixel_to_um_ratio,
            "Scale Bar Detected (px)": detected_bar_pixels if detected_bar_pixels > 0 else "None",
            "Scale Bar Nominal (µm)": scale_bar_um,
            "Auto Scale Used": use_auto_scale,
            "Sample Type": sample_type,
            "Air Bubble Size Range (µm)": (
                f"{min_air_size:.1f} - {max_air_size:.1f}" if sample_type in ["Whipped Emulsion", "Foam"] else "Disabled (Emulsion)"
            ),
            "Fat Particle Size Range (µm)": (
                f"{min_fat_size:.1f} - {max_fat_size:.1f}" if sample_type in ["Whipped Emulsion", "Emulsion"] else "Disabled (Foam)"
            ),
            "Overlap Priority": overlap_priority if sample_type == "Whipped Emulsion" else "N/A",
            "Out-of-Range Handling": out_of_range_handling,
            "Air Bubbles Min Circularity": float(air_min_circularity),
            "Matrix Fat Min Circularity": float(fat_min_circularity),
            "Matrix Fat Min Solidity": float(fat_min_solidity),
            "Emulsion Droplet Profile": emulsion_profile,
            "CLSM Channel / Optical Mode": (
                str(clsm_channel_mode) if is_clsm_mode else "N/A (not CLSM)"
            ),
            "Typical Droplet Diameter for AI (µm)": (
                float(expected_droplet_um) if expected_droplet_um is not None else "N/A (SEM Mode)"
            ),
            "Multi-Scale Globule Detection": (
                bool(enable_multiscale_crystal) if is_light_mode else "N/A (SEM Mode)"
            ),
            "Internal Crystal Smoothing": (
                int(crystal_smooth_strength) if is_light_mode else "N/A (SEM Mode)"
            ),
            "Adsorbed Fat Min Circularity": float(ads_min_circularity),
            "Manual Phase Overrides": st.session_state.get("manual_phase_overrides", {}),
            "Show Air Bubbles": bool(show_air),
            "Show Fat Particles": bool(show_fat),
            "Air Bubbles Opacity": float(air_opacity),
            "Fat Particles Opacity": float(fat_opacity),
            "Z-Order (Layering)": str(z_order),
            "Cellpose Model": model_type,
            "SAM Backbone (Manual Smart Box)": active_sam_type,
            "Particle Diameter Setting (px)": eff_diameter if eff_diameter else "Auto",
            "Flow Threshold": float(flow_threshold),
            "Cell Probability Threshold": float(cellprob_threshold),
            "CLAHE Preprocessing": enable_clahe,
            "Brightfield Inversion": (
                bool(invert_brightfield) if is_light_mode else "N/A (SEM Mode)"
            ),
            "Hardware Accelerator": f"{device} ({accelerator_name}, GPU: {is_gpu})",
            # v1.7.8 ⏱️ Runtime Profiler — identical numbers to the sidebar badge.
            "Pipeline Runtime (s)": round(pipeline_timing_total(pipeline_timing), 3),
            "Pipeline Stage Breakdown (s)": pipeline_timing_breakdown(pipeline_timing),
            "Total Segmented Objects (Raw)": len(raw_df),
            "Retained Objects (After Filters)": total_objects,
            "Air Bubbles Count": air_count,
            "Fat Particles Count": fat_count,
            "Adsorbed Fat Count": adsorbed_fat_count,
            "Unclassified Count": unclass_count,
        }

        if is_clsm_mode:
            # ── CLSM manifest cleanup (v2.0.0) ───────────────────────────────
            # A silica dispersion has no air bubbles, fat globules, emulsion
            # profile, crystal smoothing, brightfield inversion or detected scale
            # bar, so those SEM / Light entries are dropped instead of being
            # reported as "N/A" or, worse, as misleading defaults.
            for _sem_light_key in (
                "Objective Preset",
                "Scale Bar Detected (px)",
                "Scale Bar Nominal (µm)",
                "Auto Scale Used",
                "Sample Type",
                "Air Bubble Size Range (µm)",
                "Fat Particle Size Range (µm)",
                "Overlap Priority",
                "Air Bubbles Min Circularity",
                "Matrix Fat Min Circularity",
                "Matrix Fat Min Solidity",
                "Emulsion Droplet Profile",
                "CLSM Channel / Optical Mode",
                "Typical Droplet Diameter for AI (µm)",
                "Multi-Scale Globule Detection",
                "Internal Crystal Smoothing",
                "Adsorbed Fat Min Circularity",
                "Show Air Bubbles",
                "Show Fat Particles",
                "Air Bubbles Opacity",
                "Fat Particles Opacity",
                "Brightfield Inversion",
                "Air Bubbles Count",
                "Fat Particles Count",
                "Adsorbed Fat Count",
            ):
                session_meta.pop(_sem_light_key, None)
            session_meta.update({
                "Dispersed System Type": str(clsm_dispersed_system),
                "CLSM Objective Preset": selected_objective or "N/A",
                "CLSM Channel / Optical Mode": str(clsm_channel_mode),
                "Min Silica Size (µm)": float(min_fat_size),
                "Max Silica Size (µm)": float(max_fat_size),
                "Target Microsphere Diameter (µm)": (
                    float(expected_droplet_um)
                    if expected_droplet_um is not None
                    else float(CLSM_DEFAULT_MICROSPHERE_UM)
                ),
                "Silica Min Circularity": float(fat_min_circularity),
                "Silica Size Range (µm)": f"{min_fat_size:.2f} - {max_fat_size:.2f}",
                "Silica Count": silica_count,
                "Show Silica": bool(show_fat),
                "Silica Opacity": float(fat_opacity),
            })
        elif is_self_shaping_mode:
            _ss_manifest_df = summarize_self_shaping_classes(classified_df)
            _ss_manifest_summary = {}
            for _, _ss_row in _ss_manifest_df.iterrows():
                _d32_val = _ss_row["D[3,2] (µm)"]
                _d43_val = _ss_row["D[4,3] (µm)"]
                _ss_manifest_summary[str(_ss_row["Shape Class"])] = {
                    "count": int(_ss_row["Count (n)"]),
                    "count_share_pct": float(_ss_row["Count Share (%)"]),
                    "area_share_pct": float(_ss_row["Area Share (%)"]),
                    "mean_d_eq_um": float(_ss_row["Mean d_eq (µm)"]),
                    "mean_area_um2": float(_ss_row["Mean Area (µm²)"]),
                    "d32_um": (
                        float(_d32_val)
                        if pd.notna(_d32_val) and np.isfinite(float(_d32_val))
                        else None
                    ),
                    "d43_um": (
                        float(_d43_val)
                        if pd.notna(_d43_val) and np.isfinite(float(_d43_val))
                        else None
                    ),
                    "mean_length_um": float(_ss_row["Mean Length L (µm)"]),
                    "mean_width_um": float(_ss_row["Mean Width W (µm)"]),
                    "mean_aspect_ratio": float(_ss_row["Mean Aspect Ratio"]),
                }
            _ss_manifest_summary["Unclassified Count"] = int(unclass_count)
            _ss_manifest_thresh = {
                "Classifier Engine": _active_ss_engine_label,
                "Min Classification Diameter (px)": int(ss_min_px),
                "Rod Min Aspect Ratio (L/W)": float(ss_rod_ar),
                "Triangle Min Triangularity": float(ss_tri_min),
                "Quadrilateral Min Rectangularity": float(ss_quad_min),
                "Min Convexity / Solidity": float(ss_min_solidity),
                "Particle Size Range (µm)": f"{min_fat_size:.2f} - {max_fat_size:.2f}",
                "Excluded by Size Filter (Debris)": int(size_filtered_debris_count),
            }
            if _active_ss_ml_bundle is not None:
                _ml_cv_meta = _active_ss_ml_bundle.get("cv_metrics", {})
                _ss_manifest_thresh.update({
                    "Trained ML Model Name": str(_active_ss_ml_bundle.get("model_name", "")),
                    "ML CV Macro-F1": float(_ml_cv_meta.get("macro_f1", 0.0)),
                    "ML Training Samples (n)": int(_active_ss_ml_bundle.get("n_samples", 0)),
                    "ML Training Images (n)": int(_active_ss_ml_bundle.get("n_images", 0)),
                    "Min ML Confidence": float(ss_ml_min_conf),
                })
            session_meta.update({
                "Self-Shaping Geometry Thresholds": _ss_manifest_thresh,
                "Self-Shaping Class Summary": _ss_manifest_summary,
            })

        # Генерація гарно відформатованого тексту для експорту
        manifest_text = "PhasePix Analysis Session Manifest\n"
        manifest_text += "=" * 40 + "\n\n"
        for key, value in session_meta.items():
            # Якщо значення є списком або словником, робимо відступи для читабельності
            if isinstance(value, (list, dict)):
                manifest_text += f"{key}:\n"
                if isinstance(value, list):
                    for item in value:
                        manifest_text += f"  - {item}\n"
                else:  # dict
                    for k, v in value.items():
                        manifest_text += f"  - {k}: {v}\n"
            else:
                manifest_text += f"{key}: {value}\n"

        col_meta, col_dl = st.columns([2, 1])
        with col_meta:
            st.json(session_meta)

        with col_dl:
            st.markdown("#### Export Session Data")
            st.download_button(
                label="📥 Download Manifest (.txt)",
                data=manifest_text.encode("utf-8"),
                file_name=f"phasepix_session_manifest_{clean_stem}.txt",
                mime="text/plain",
                use_container_width=True,
                help="Download session parameters as a formatted text file.",
            )
            # v1.7.8 — machine-readable twin of the .txt manifest (SHA-256 pinned image,
            # build version and the ⚡ runtime profile), ready for a LIMS / notebook.
            st.download_button(
                label="📥 Download Manifest (.json)",
                data=json.dumps(session_meta, indent=2, ensure_ascii=False, default=str),
                file_name=f"phasepix_session_manifest_{clean_stem}.json",
                mime="application/json",
                use_container_width=True,
                help=(
                    "Download the same session manifest as structured JSON — includes the "
                    "source-image SHA-256, the PhasePix build version and the pipeline "
                    "runtime breakdown."
                ),
            )
            if not classified_df.empty:
                csv_bytes = classified_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Export Metrics (CSV)",
                    data=csv_bytes,
                    file_name=f"phasepix_morphology_metrics_{clean_stem}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            # Export segmented overlay
            buf_overlay_tab = io.BytesIO()
            Image.fromarray(overlay).save(buf_overlay_tab, format="PNG", compress_level=1)
            st.download_button(
                label="📥 Export Overlay (PNG)",
                data=buf_overlay_tab.getvalue(),
                file_name=f"segmented_overlay_{clean_stem}.png",
                mime="image/png",
                use_container_width=True,
            )

            # Publication-ready export with the SEM databar cropped away
            if effective_footer > 0:
                buf_overlay_tab_crop = io.BytesIO()
                Image.fromarray(overlay[:-effective_footer, :]).save(
                    buf_overlay_tab_crop, format="PNG", compress_level=1
                )
                st.download_button(
                    label="✂️ Export Cropped Overlay (No Footer, PNG)",
                    data=buf_overlay_tab_crop.getvalue(),
                    file_name=f"segmented_overlay_cropped_{clean_stem}.png",
                    mime="image/png",
                    use_container_width=True,
                    help=(
                        "Publication-ready micrograph with the bottom SEM databar "
                        "cropped out (preserves burned-in scale bar if enabled)."
                    ),
                )

            # Export for Cellpose retraining
            training_zip_export = prepare_cellpose_training_package(
                image=analysis_img,
                base_masks=filtered_masks,
                manual_polygons=[
                    it["polygon"]
                    for it in st.session_state.get(f"saved_manual_items_{image_name}", [])
                ],
                base_name=clean_stem,
                df=classified_df,
            )
            st.download_button(
                label="🎓 Export for Cellpose Training (.tif)",
                data=training_zip_export,
                file_name=f"{clean_stem}_cellpose_training.zip",
                mime="application/zip",
                use_container_width=True,
                help="Exports original micrograph and 3 specialized 16-bit TIFF mask variants (combined fat-on-top, air-only, fat-only) for Cellpose retraining.",
            )

    elif active_tab == SOP_HUB_TAB_LABEL:
        # 📚 SOP & Methodology — documentation only, independent of the analysis
        # state. ``imaging_mode`` pre-selects the modality so the Hub opens on the
        # procedure the operator is actually running.
        render_sop_methodology_tab(imaging_mode)
