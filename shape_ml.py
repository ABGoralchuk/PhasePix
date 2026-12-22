"""
Human-in-the-Loop Few-Shot Lab Shape Classifier for Self-Shaping Emulsions.

Provides multi-image CSV training-bank persistence, automatic backward-compatible
feature backfilling, a calibrated Soft-Voting Ensemble
(ExtraTrees + RBF-SVM + LogisticRegression) with Stratified k-Fold
cross-validation and out-of-fold conflict auditing, and vectorized inference on
the 31 dimensionless geometric, facet, border, and optical descriptors defined in
``analyzer.SHAPE_ML_FEATURES``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from analyzer import (
    SELF_SHAPING_CLASSES,
    SELF_SHAPING_DISPLAY_NAMES,
    SHAPE_ML_FEATURES,
)

try:
    import joblib
    from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import RobustScaler, StandardScaler
    from sklearn.svm import SVC

    SKLEARN_AVAILABLE = True
except ImportError:  # pragma: no cover - graceful fallback when optional deps are absent
    joblib = None  # type: ignore[assignment]
    ExtraTreesClassifier = None  # type: ignore[assignment]
    VotingClassifier = None  # type: ignore[assignment]
    SimpleImputer = None  # type: ignore[assignment]
    LogisticRegression = None  # type: ignore[assignment]
    balanced_accuracy_score = None  # type: ignore[assignment]
    confusion_matrix = None  # type: ignore[assignment]
    f1_score = None  # type: ignore[assignment]
    StratifiedKFold = None  # type: ignore[assignment]
    cross_val_predict = None  # type: ignore[assignment]
    make_pipeline = None  # type: ignore[assignment]
    RobustScaler = None  # type: ignore[assignment]
    StandardScaler = None  # type: ignore[assignment]
    SVC = None  # type: ignore[assignment]
    SKLEARN_AVAILABLE = False

DEFAULT_SELF_SHAPING_MODELS_DIR: Path = (
    Path(__file__).resolve().parent / "self_shaping_models"
)
CURRENT_FEATURE_SCHEMA: str = "v4_p95_p5_31feat"
VALID_TRAINING_LABELS: Tuple[str, ...] = (*SELF_SHAPING_CLASSES, "Unclassified")
TRAINING_DISPLAY_NAMES: Dict[str, str] = {
    **SELF_SHAPING_DISPLAY_NAMES,
    "Unclassified": "Unclassified",
}
BANK_META_COLUMNS: Tuple[str, ...] = (
    "image_name",
    "particle_id",
    "label",
    *SHAPE_ML_FEATURES,
    "updated_at",
    "feature_schema",
)


def _require_ml_backend() -> None:
    """Raise a clear error when scikit-learn or joblib is missing."""
    if not SKLEARN_AVAILABLE:
        raise RuntimeError(
            "scikit-learn and joblib are required for Few-Shot Lab Shape Models. "
            "Install them in the PhasePix environment with `pip install scikit-learn joblib`."
        )


def sanitize_model_name(name: str) -> str:
    """Normalize a user-provided model name into a safe filesystem stem."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "").strip()).strip("._-")
    return cleaned or "self_shaping_lab_model"


def normalize_training_label(raw_label: Any) -> Optional[str]:
    """Map raw class strings onto canonical training labels or ``None`` if invalid."""
    val = str(raw_label or "").strip()
    if not val:
        return None
    low = val.lower()
    if low == "unclassified":
        return "Unclassified"
    if low in SELF_SHAPING_CLASSES:
        return low
    return None


def get_bank_path(
    model_name: str, models_dir: Optional[Path] = None
) -> Path:
    """Return the CSV training-bank path for ``model_name``."""
    base = Path(models_dir) if models_dir is not None else DEFAULT_SELF_SHAPING_MODELS_DIR
    return base / f"{sanitize_model_name(model_name)}_bank.csv"


def get_model_path(
    model_name: str, models_dir: Optional[Path] = None
) -> Path:
    """Return the serialized ``.joblib`` model bundle path for ``model_name``."""
    base = Path(models_dir) if models_dir is not None else DEFAULT_SELF_SHAPING_MODELS_DIR
    return base / f"{sanitize_model_name(model_name)}.joblib"


def load_training_bank(bank_path: Path | str) -> pd.DataFrame:
    """Load an existing training-bank CSV or return an empty DataFrame with schema."""
    p = Path(bank_path)
    if not p.exists():
        return pd.DataFrame(columns=list(BANK_META_COLUMNS))
    df = pd.read_csv(p)
    for col in BANK_META_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan if col in SHAPE_ML_FEATURES else ""
    if not df.empty:
        df["image_name"] = df["image_name"].astype(str)
        df["particle_id"] = pd.to_numeric(df["particle_id"], errors="coerce").fillna(-1).astype(int)
        df["label"] = df["label"].map(normalize_training_label)
        df = df[df["label"].notna() & (df["particle_id"] > 0)].copy()
        for feat in SHAPE_ML_FEATURES:
            df[feat] = (
                pd.to_numeric(df[feat], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .astype(float)
            )
        df["feature_schema"] = df["feature_schema"].fillna("").astype(str).str.strip()
        df = df.drop_duplicates(subset=["image_name", "particle_id"], keep="last").reset_index(drop=True)
    return df[list(BANK_META_COLUMNS)]


def _extract_feature_matrix(
    df: pd.DataFrame,
    feature_names: Optional[Iterable[str]] = None,
    preserve_nan: bool = False,
) -> np.ndarray:
    """Extract a ``float32`` matrix ordered by ``feature_names`` (default ``SHAPE_ML_FEATURES``)."""
    feats = tuple(feature_names) if feature_names is not None else SHAPE_ML_FEATURES
    cols = []
    n_rows = len(df)
    for feat in feats:
        if feat in df.columns:
            ser = pd.to_numeric(df[feat], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if not preserve_nan:
                ser = ser.fillna(0.0)
            arr = ser.to_numpy(dtype=np.float32)
        else:
            fill_val = np.nan if preserve_nan else 0.0
            arr = np.full(n_rows, fill_val, dtype=np.float32)
        cols.append(arr)
    return np.column_stack(cols) if cols else np.zeros((n_rows, 0), dtype=np.float32)


def upsert_training_samples(
    bank_path: Path | str,
    image_name: str,
    df_subset: pd.DataFrame,
    label_col: str = "label",
) -> Tuple[pd.DataFrame, int]:
    """
    Insert or update labeled samples for ``image_name`` in ``bank_path``.

    Deduplicates strictly by ``(image_name, particle_id)``, keeping the latest
    annotation, and writes the updated CSV cleanly to disk.
    """
    p = Path(bank_path)
    existing = load_training_bank(p)
    if df_subset is None or not isinstance(df_subset, pd.DataFrame) or df_subset.empty:
        return existing, 0

    work = df_subset.copy()
    id_col = "particle_id" if "particle_id" in work.columns else "id"
    if id_col not in work.columns or label_col not in work.columns:
        return existing, 0

    work["particle_id"] = pd.to_numeric(work[id_col], errors="coerce").fillna(-1).astype(int)
    work["label"] = work[label_col].map(normalize_training_label)
    work = work[(work["particle_id"] > 0) & work["label"].notna()].copy()
    if work.empty:
        return existing, 0

    new_rows = pd.DataFrame()
    new_rows["image_name"] = [str(image_name)] * len(work)
    new_rows["particle_id"] = work["particle_id"].to_numpy(dtype=int)
    new_rows["label"] = work["label"].astype(str).to_numpy()
    feat_mat = _extract_feature_matrix(work, feature_names=SHAPE_ML_FEATURES, preserve_nan=True)
    for j, feat in enumerate(SHAPE_ML_FEATURES):
        new_rows[feat] = feat_mat[:, j].astype(float)
    new_rows["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    row_has_all_feats = ~np.isnan(feat_mat).any(axis=1)
    new_rows["feature_schema"] = np.where(
        row_has_all_feats, CURRENT_FEATURE_SCHEMA, ""
    )

    if existing.empty:
        combined = new_rows[list(BANK_META_COLUMNS)].copy()
    else:
        combined = pd.concat([existing, new_rows[list(BANK_META_COLUMNS)]], ignore_index=True)

    combined = combined.drop_duplicates(
        subset=["image_name", "particle_id"], keep="last"
    ).reset_index(drop=True)

    p.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(p, index=False)
    return combined, int(len(new_rows))


def remove_image_from_bank(
    bank_path: Path | str, image_name: str
) -> pd.DataFrame:
    """Remove all training-bank rows originating from ``image_name``."""
    p = Path(bank_path)
    existing = load_training_bank(p)
    if existing.empty:
        return existing
    filtered = existing[existing["image_name"] != str(image_name)].reset_index(drop=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(p, index=False)
    return filtered


def find_images_missing_features(bank_df: Optional[pd.DataFrame]) -> Dict[str, int]:
    """
    Return ``{image_name: n_outdated_rows}`` for bank rows with missing
    ``SHAPE_ML_FEATURES`` or an outdated ``feature_schema`` (pre-``P95-P5``).
    """
    if bank_df is None or not isinstance(bank_df, pd.DataFrame) or bank_df.empty:
        return {}
    feat_cols = [c for c in SHAPE_ML_FEATURES if c in bank_df.columns]
    if len(feat_cols) < len(SHAPE_ML_FEATURES):
        incomplete = np.ones(len(bank_df), dtype=bool)
    else:
        incomplete = bank_df[feat_cols].isna().any(axis=1).to_numpy(dtype=bool)
    if "feature_schema" in bank_df.columns:
        schema_ser = bank_df["feature_schema"].fillna("").astype(str).str.strip()
        outdated_schema = (schema_ser != CURRENT_FEATURE_SCHEMA).to_numpy(dtype=bool)
    else:
        outdated_schema = np.ones(len(bank_df), dtype=bool)
    needs_refresh = incomplete | outdated_schema
    if not np.any(needs_refresh):
        return {}
    vc = bank_df.loc[needs_refresh, "image_name"].astype(str).value_counts()
    return {
        str(k): int(v)
        for k, v in sorted(vc.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
    }


def backfill_image_features_in_bank(
    bank_path: Path | str,
    image_name: str,
    current_df: Optional[pd.DataFrame],
) -> Tuple[pd.DataFrame, int]:
    """
    Refresh ``SHAPE_ML_FEATURES`` for ``image_name`` rows in ``bank_path`` that
    have missing values or an outdated ``feature_schema`` (pre-``P95-P5``).

    Matches by ``(image_name, particle_id)`` against ``current_df["id"]`` and
    strictly preserves verified ``label`` values.
    """
    p = Path(bank_path)
    existing = load_training_bank(p)
    if (
        existing.empty
        or current_df is None
        or not isinstance(current_df, pd.DataFrame)
        or current_df.empty
        or "id" not in current_df.columns
    ):
        return existing, 0

    img_mask = existing["image_name"] == str(image_name)
    if not bool(img_mask.any()):
        return existing, 0

    schema_outdated = (
        existing["feature_schema"].fillna("").astype(str).str.strip()
        != CURRENT_FEATURE_SCHEMA
    )
    incomplete_mask = img_mask & (
        existing[list(SHAPE_ML_FEATURES)].isna().any(axis=1) | schema_outdated
    )
    if not bool(incomplete_mask.any()):
        return existing, 0

    cur_work = current_df.copy()
    cur_work["_pid_int"] = pd.to_numeric(cur_work["id"], errors="coerce").fillna(-1).astype(int)
    cur_work = cur_work[cur_work["_pid_int"] > 0].drop_duplicates(subset=["_pid_int"], keep="last")
    if cur_work.empty:
        return existing, 0
    cur_lookup = cur_work.set_index("_pid_int")

    n_updated = 0
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for idx in existing.index[incomplete_mask]:
        pid = int(existing.at[idx, "particle_id"])
        if pid not in cur_lookup.index:
            continue
        row_src = cur_lookup.loc[pid]
        all_finite = True
        for feat in SHAPE_ML_FEATURES:
            if feat in cur_lookup.columns:
                raw_val = pd.to_numeric(row_src.get(feat), errors="coerce")
                if pd.notna(raw_val) and np.isfinite(float(raw_val)):
                    existing.at[idx, feat] = float(raw_val)
                else:
                    all_finite = False
            else:
                all_finite = False
        existing.at[idx, "updated_at"] = now_iso
        existing.at[idx, "feature_schema"] = (
            CURRENT_FEATURE_SCHEMA if all_finite else ""
        )
        n_updated += 1

    if n_updated > 0:
        p.parent.mkdir(parents=True, exist_ok=True)
        existing.to_csv(p, index=False)
    return existing, int(n_updated)


def delete_bank_samples(
    bank_path: Path | str,
    keys: Iterable[Tuple[str, int]],
) -> pd.DataFrame:
    """Remove exact ``(image_name, particle_id)`` entries from ``bank_path``."""
    p = Path(bank_path)
    existing = load_training_bank(p)
    key_set = {(str(img), int(pid)) for img, pid in (keys or ())}
    if existing.empty or not key_set:
        return existing
    drop_mask = [
        (str(img), int(pid)) in key_set
        for img, pid in zip(existing["image_name"], existing["particle_id"])
    ]
    if not any(drop_mask):
        return existing
    filtered = existing.loc[~np.asarray(drop_mask, dtype=bool)].reset_index(drop=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(p, index=False)
    return filtered


def relabel_bank_samples(
    bank_path: Path | str,
    updates: Dict[Tuple[str, int], str],
) -> Tuple[pd.DataFrame, int]:
    """Update ``label`` for exact ``(image_name, particle_id)`` rows in ``bank_path``."""
    p = Path(bank_path)
    existing = load_training_bank(p)
    if existing.empty or not updates:
        return existing, 0
    norm_updates: Dict[Tuple[str, int], str] = {}
    for (img, pid), raw_lbl in updates.items():
        nl = normalize_training_label(raw_lbl)
        if nl is not None:
            norm_updates[(str(img), int(pid))] = nl
    if not norm_updates:
        return existing, 0
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    n_changed = 0
    for idx in existing.index:
        key = (str(existing.at[idx, "image_name"]), int(existing.at[idx, "particle_id"]))
        if key in norm_updates and str(existing.at[idx, "label"]) != norm_updates[key]:
            existing.at[idx, "label"] = norm_updates[key]
            existing.at[idx, "updated_at"] = now_iso
            n_changed += 1
    if n_changed > 0:
        p.parent.mkdir(parents=True, exist_ok=True)
        existing.to_csv(p, index=False)
    return existing, int(n_changed)


def clear_training_bank(bank_path: Path | str) -> pd.DataFrame:
    """Reset the training bank CSV at ``bank_path`` to an empty table."""
    p = Path(bank_path)
    empty_df = pd.DataFrame(columns=list(BANK_META_COLUMNS))
    p.parent.mkdir(parents=True, exist_ok=True)
    empty_df.to_csv(p, index=False)
    return empty_df


def remove_particles_from_bank(
    bank_path: Path | str,
    image_name: str,
    particle_ids: Iterable[int],
) -> pd.DataFrame:
    """Remove specific ``(image_name, particle_id)`` rows from ``bank_path``."""
    p = Path(bank_path)
    existing = load_training_bank(p)
    id_set = {int(pid) for pid in (particle_ids or ())}
    if existing.empty or not id_set:
        return existing
    drop_mask = (existing["image_name"] == str(image_name)) & (
        existing["particle_id"].isin(id_set)
    )
    if not bool(drop_mask.any()):
        return existing
    filtered = existing.loc[~drop_mask].reset_index(drop=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(p, index=False)
    return filtered


def get_verified_ids_for_image(
    bank_df: Optional[pd.DataFrame],
    image_name: str,
) -> Dict[int, str]:
    """Return ``{particle_id: label}`` for samples already stored for ``image_name``."""
    if bank_df is None or not isinstance(bank_df, pd.DataFrame) or bank_df.empty:
        return {}
    if "image_name" not in bank_df.columns or "particle_id" not in bank_df.columns:
        return {}
    sub = bank_df[bank_df["image_name"] == str(image_name)]
    if sub.empty:
        return {}
    return {
        int(row.particle_id): str(row.label)
        for row in sub[["particle_id", "label"]].itertuples(index=False)
    }


def summarize_bank_images(
    bank_df: Optional[pd.DataFrame],
    folder_image_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Summarize multi-image training bank coverage and per-image sample counts."""
    counts_map: Dict[str, int] = {}
    if (
        bank_df is not None
        and isinstance(bank_df, pd.DataFrame)
        and not bank_df.empty
        and "image_name" in bank_df.columns
    ):
        vc = bank_df["image_name"].astype(str).value_counts()
        counts_map = {str(k): int(v) for k, v in vc.items()}

    per_image_counts = sorted(
        ({"image_name": k, "samples": v} for k, v in counts_map.items()),
        key=lambda item: (-item["samples"], item["image_name"]),
    )
    n_bank_images_total = len(counts_map)
    folder_names = [str(n) for n in (folder_image_names or [])]
    if folder_names:
        folder_set = set(folder_names)
        n_folder_images_in_bank = sum(1 for name in folder_set if counts_map.get(name, 0) > 0)
        n_folder_images_total = len(folder_names)
    else:
        n_folder_images_in_bank = n_bank_images_total
        n_folder_images_total = 0

    return {
        "per_image_counts": per_image_counts,
        "counts_map": counts_map,
        "n_bank_images_total": int(n_bank_images_total),
        "n_folder_images_in_bank": int(n_folder_images_in_bank),
        "n_folder_images_total": int(n_folder_images_total),
    }


def sample_clean_spheres_for_bank(
    df: pd.DataFrame,
    n_samples: int = 25,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Sample diverse high-confidence round spheres across droplet sizes.

    Helps the researcher seed the ``sphere`` class in one click without manual
    clicking on clean round droplets.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty or "phase_class" not in df.columns:
        return pd.DataFrame()

    work = df.copy()
    if "size_filtered" in work.columns:
        work = work[~work["size_filtered"].fillna(False).astype(bool)]
    if "excluded" in work.columns:
        work = work[~work["excluded"].fillna(False).astype(bool)]

    phase_low = work["phase_class"].astype(str).str.strip().str.lower()
    sol = pd.to_numeric(work.get("solidity", 0.0), errors="coerce").fillna(0.0)
    hc = pd.to_numeric(work.get("hull_circularity", work.get("circularity", 0.0)), errors="coerce").fillna(0.0)
    ar = pd.to_numeric(work.get("rot_aspect_ratio", work.get("aspect_ratio", 1.0)), errors="coerce").fillna(1.0)
    diam = pd.to_numeric(work.get("diameter_um", 0.0), errors="coerce").fillna(0.0)

    candidates = work[
        (phase_low == "sphere")
        & (sol >= 0.90)
        & (hc >= 0.94)
        & (ar <= 1.25)
        & (diam > 0.0)
    ].copy()
    if candidates.empty:
        return pd.DataFrame()

    target_n = min(int(max(1, n_samples)), len(candidates))
    if len(candidates) <= target_n:
        chosen = candidates.copy()
    else:
        candidates = candidates.sort_values("diameter_um", ascending=True).reset_index(drop=True)
        # Stratified sample across diameter quantiles to cover small/medium/large spheres
        indices = np.linspace(0, len(candidates) - 1, num=target_n, dtype=int)
        chosen = candidates.iloc[indices].drop_duplicates(subset=["id"]).copy()
        if len(chosen) < target_n:
            rng = np.random.default_rng(int(random_state))
            rem = candidates[~candidates["id"].isin(chosen["id"])]
            extra_n = min(target_n - len(chosen), len(rem))
            if extra_n > 0:
                pick = rng.choice(rem.index.to_numpy(), size=extra_n, replace=False)
                chosen = pd.concat([chosen, rem.loc[pick]], ignore_index=True)

    chosen["label"] = "sphere"
    return chosen


def build_class_readiness_table(bank_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize per-class sample counts, distinct source images, and readiness icons."""
    rows: List[Dict[str, Any]] = []
    if bank_df is None or not isinstance(bank_df, pd.DataFrame) or bank_df.empty:
        for cls_key in VALID_TRAINING_LABELS:
            rows.append(
                {
                    "Shape Class": TRAINING_DISPLAY_NAMES.get(cls_key, cls_key),
                    "Class Key": cls_key,
                    "Samples (n)": 0,
                    "Images": 0,
                    "Status": "🔴 <10",
                }
            )
        return pd.DataFrame(rows)

    work = bank_df.copy()
    work["_norm_lbl"] = work["label"].map(normalize_training_label)
    for cls_key in VALID_TRAINING_LABELS:
        sub = work[work["_norm_lbl"] == cls_key]
        cnt = int(len(sub))
        n_imgs = int(sub["image_name"].nunique()) if (cnt > 0 and "image_name" in sub.columns) else 0
        if cnt >= 20:
            status = "🟢 ≥20"
        elif cnt >= 10:
            status = "🟡 10–19"
        else:
            status = "🔴 <10"
        rows.append(
            {
                "Shape Class": TRAINING_DISPLAY_NAMES.get(cls_key, cls_key),
                "Class Key": cls_key,
                "Samples (n)": cnt,
                "Images": n_imgs,
                "Status": status,
            }
        )
    return pd.DataFrame(rows)


def _compute_readiness_verdict(
    macro_f1: float, class_counts: Dict[str, int]
) -> str:
    """Compute a concise traffic-light scientific readiness verdict."""
    counts = [int(v) for v in class_counts.values() if int(v) > 0]
    min_active = min(counts) if counts else 0
    if macro_f1 >= 0.90 and min_active >= 15:
        return "🟢 Ready for batch analysis"
    if macro_f1 >= 0.80:
        return "🟡 Good start — add 10–20 hard examples from Lowest Confidence"
    return "🔴 Needs more labeled examples"


def _build_shape_ensemble(include_svm: bool = True) -> Any:
    """Build the calibrated Soft-Voting Ensemble for small multi-image shape banks."""
    estimators: List[Tuple[str, Any]] = [
        (
            "et",
            make_pipeline(
                SimpleImputer(strategy="median"),
                ExtraTreesClassifier(
                    n_estimators=350,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        )
    ]
    if include_svm:
        estimators.append(
            (
                "svm",
                make_pipeline(
                    SimpleImputer(strategy="median"),
                    RobustScaler(),
                    SVC(
                        C=6.0,
                        gamma="scale",
                        class_weight="balanced",
                        probability=True,
                        random_state=42,
                    ),
                ),
            )
        )
    estimators.append(
        (
            "lr",
            make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(
                    C=2.0,
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        )
    )
    return VotingClassifier(estimators=estimators, voting="soft")


def train_shape_classifier(
    bank_df: pd.DataFrame,
    model_name: str,
    save_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Train a Soft-Voting Ensemble (ExtraTrees + RBF-SVM + LogisticRegression)
    with Stratified k-Fold CV, build an out-of-fold conflict ``audit_df``, and
    save as ``.joblib``.
    """
    _require_ml_backend()
    if bank_df is None or not isinstance(bank_df, pd.DataFrame) or bank_df.empty:
        raise ValueError("Training bank is empty. Add labeled examples first.")

    work = bank_df.copy()
    work["label"] = work["label"].map(normalize_training_label)
    work = work[work["label"].notna()].copy()
    if work.empty:
        raise ValueError("Training bank contains no valid shape labels.")

    class_counts_raw = work["label"].value_counts().to_dict()
    class_counts: Dict[str, int] = {
        str(k): int(v) for k, v in class_counts_raw.items() if int(v) > 0
    }
    eligible_classes = sorted([c for c, cnt in class_counts.items() if cnt >= 2])
    if len(eligible_classes) < 2:
        raise ValueError(
            "Need at least 2 shape classes with >= 2 samples each to run Cross-Validation and train."
        )

    # Backward-compatible feature selection: train strictly on columns fully
    # populated across the bank so legacy 20-feature CSVs work seamlessly.
    active_features = [
        c for c in SHAPE_ML_FEATURES if c in work.columns and bool(work[c].notna().all())
    ]
    if not active_features:
        active_features = [
            c for c in SHAPE_ML_FEATURES if c in work.columns and bool(work[c].notna().any())
        ]
    if not active_features:
        raise ValueError("Training bank has no populated shape descriptor columns.")

    X_all = _extract_feature_matrix(work, feature_names=active_features, preserve_nan=True)
    y_all = work["label"].to_numpy(dtype=str)

    cv_mask = np.isin(y_all, eligible_classes)
    X_cv = X_all[cv_mask]
    y_cv = y_all[cv_mask]
    min_cv_count = min(class_counts[c] for c in eligible_classes)
    n_splits = int(min(5, min_cv_count))

    oof_proba = cross_val_predict(
        _build_shape_ensemble(include_svm=(min_cv_count >= 3)),
        X_cv,
        y_cv,
        cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42),
        method="predict_proba",
    )
    oof_classes = np.asarray(sorted(eligible_classes), dtype=object)
    cls_to_idx = {str(c): i for i, c in enumerate(oof_classes)}
    pred_idx = np.argmax(oof_proba, axis=1)
    oof_pred = oof_classes[pred_idx].astype(str)
    oof_pred_prob = oof_proba[np.arange(len(pred_idx)), pred_idx]
    true_label_prob = np.asarray(
        [float(oof_proba[i, cls_to_idx[str(y_cv[i])]]) for i in range(len(y_cv))],
        dtype=float,
    )

    macro_f1 = float(
        f1_score(y_cv, oof_pred, labels=eligible_classes, average="macro", zero_division=0)
    )
    bal_acc = float(balanced_accuracy_score(y_cv, oof_pred))
    per_cls_scores = f1_score(
        y_cv, oof_pred, labels=eligible_classes, average=None, zero_division=0
    )
    per_class_f1 = {
        cls_name: round(float(score_val), 4)
        for cls_name, score_val in zip(eligible_classes, per_cls_scores)
    }
    cm_arr = confusion_matrix(y_cv, oof_pred, labels=eligible_classes)
    cm_df = pd.DataFrame(cm_arr, index=eligible_classes, columns=eligible_classes)

    # Build out-of-fold conflict audit table sorted by strongest disagreement first
    cv_work = work.loc[cv_mask].reset_index(drop=True)
    mismatch_mask = oof_pred != y_cv
    audit_rows: List[Dict[str, Any]] = []
    for i in np.where(mismatch_mask)[0]:
        r = cv_work.iloc[int(i)]
        audit_rows.append(
            {
                "image_name": str(r.get("image_name", "")),
                "particle_id": int(r.get("particle_id", 0)),
                "label": str(y_cv[i]),
                "oof_pred": str(oof_pred[i]),
                "oof_pred_prob": round(float(oof_pred_prob[i]) * 100.0, 1),
                "true_label_prob": round(float(true_label_prob[i]) * 100.0, 1),
                "tri_fill_hull": round(float(pd.to_numeric(r.get("tri_fill_hull", np.nan), errors="coerce")), 3)
                if pd.notna(r.get("tri_fill_hull"))
                else float("nan"),
                "hull_circularity": round(float(pd.to_numeric(r.get("hull_circularity", np.nan), errors="coerce")), 3)
                if pd.notna(r.get("hull_circularity"))
                else float("nan"),
                "rot_aspect_ratio": round(float(pd.to_numeric(r.get("rot_aspect_ratio", np.nan), errors="coerce")), 2)
                if pd.notna(r.get("rot_aspect_ratio"))
                else float("nan"),
                "opt_rim_contrast": round(float(pd.to_numeric(r.get("opt_rim_contrast", np.nan), errors="coerce")), 3)
                if pd.notna(r.get("opt_rim_contrast"))
                else float("nan"),
            }
        )
    audit_cols = [
        "image_name",
        "particle_id",
        "label",
        "oof_pred",
        "oof_pred_prob",
        "true_label_prob",
        "tri_fill_hull",
        "hull_circularity",
        "rot_aspect_ratio",
        "opt_rim_contrast",
    ]
    audit_df = (
        pd.DataFrame(audit_rows, columns=audit_cols)
        .sort_values(by=["true_label_prob", "oof_pred_prob"], ascending=[True, False])
        .reset_index(drop=True)
        if audit_rows
        else pd.DataFrame(columns=audit_cols)
    )

    min_all_count = min(class_counts.values())
    model = _build_shape_ensemble(include_svm=(min_all_count >= 2))
    model.fit(X_all, y_all)

    safe_name = sanitize_model_name(model_name)
    out_dir = Path(save_dir) if save_dir is not None else DEFAULT_SELF_SHAPING_MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = get_model_path(safe_name, out_dir)
    n_images = int(work["image_name"].nunique()) if "image_name" in work.columns else 1
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    readiness = _compute_readiness_verdict(macro_f1, class_counts)

    bundle: Dict[str, Any] = {
        "model_name": safe_name,
        "model_path": str(model_path),
        "model": model,
        "model_type": "Soft-Voting Ensemble (ExtraTrees + RBF-SVM + LogisticRegression)"
        if min_all_count >= 2
        else "Soft-Voting Ensemble (ExtraTrees + LogisticRegression)",
        "feature_names": tuple(active_features),
        "classes": tuple(str(c) for c in model.classes_),
        "cv_metrics": {
            "n_splits": n_splits,
            "n_features": int(len(active_features)),
            "macro_f1": round(macro_f1, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "per_class_f1": per_class_f1,
            "confusion_matrix": cm_df,
            "audit_df": audit_df,
            "class_counts": class_counts,
            "readiness": readiness,
        },
        "created_at": created_at,
        "n_images": n_images,
        "n_samples": int(len(work)),
    }
    joblib.dump(bundle, model_path)
    return bundle


def load_shape_model_bundle(model_path: Path | str) -> Dict[str, Any]:
    """Load a serialized Few-Shot shape classifier ``.joblib`` bundle from disk."""
    _require_ml_backend()
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"Shape model bundle not found: {p}")
    bundle = joblib.load(p)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"Invalid shape model bundle format: {p}")
    return bundle


def list_saved_models(models_dir: Optional[Path | str] = None) -> List[Dict[str, Any]]:
    """Return metadata summaries for all saved ``.joblib`` models in ``models_dir``."""
    base = Path(models_dir) if models_dir is not None else DEFAULT_SELF_SHAPING_MODELS_DIR
    if not base.exists() or not SKLEARN_AVAILABLE:
        return []
    entries: List[Dict[str, Any]] = []
    for p in sorted(base.glob("*.joblib")):
        try:
            bundle = joblib.load(p)
            cv = bundle.get("cv_metrics", {}) if isinstance(bundle, dict) else {}
            entries.append(
                {
                    "model_name": str(bundle.get("model_name", p.stem)),
                    "model_path": str(p),
                    "n_samples": int(bundle.get("n_samples", 0)),
                    "n_images": int(bundle.get("n_images", 0)),
                    "macro_f1": float(cv.get("macro_f1", 0.0)),
                    "balanced_accuracy": float(cv.get("balanced_accuracy", 0.0)),
                    "readiness": str(cv.get("readiness", "")),
                    "created_at": str(bundle.get("created_at", "")),
                }
            )
        except Exception:
            continue
    return entries


def get_latest_series_name(
    models_dir: Optional[Path | str] = None,
    default: str = "Self_Shaping_Emulsion",
) -> str:
    """Return the most recently modified bank/model series name, or ``default``."""
    root = Path(models_dir) if models_dir is not None else DEFAULT_SELF_SHAPING_MODELS_DIR
    if not root.is_dir():
        return sanitize_model_name(default)
    candidates: List[Tuple[float, str]] = []
    try:
        for entry in root.iterdir():
            if not entry.is_file():
                continue
            name = entry.name
            if name.endswith("_bank.csv"):
                series = name[: -len("_bank.csv")]
            elif name.endswith(".joblib"):
                series = entry.stem
            else:
                continue
            if series:
                try:
                    mtime = float(entry.stat().st_mtime)
                except OSError:
                    mtime = 0.0
                candidates.append((mtime, sanitize_model_name(series)))
    except OSError:
        return sanitize_model_name(default)
    if not candidates:
        return sanitize_model_name(default)
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1] or sanitize_model_name(default)


def predict_with_shape_model(
    bundle: Dict[str, Any],
    df: pd.DataFrame,
    min_size_um: float = 0.50,
    max_size_um: float = 150.0,
    pixel_to_um_ratio: float = 1.0,
    min_classify_px: float = 8.0,
    rod_min_ar: float = 2.15,
    min_confidence: float = 0.45,
) -> pd.DataFrame:
    """
    Predict Self-Shaping droplet classes in bulk using a trained ``ExtraTreesClassifier``.

    Applies active size-debris filtering first (``size_filtered = True``,
    ``excluded = True``), keeps tiny below-resolution droplets behind the
    anti-pixelation gate, and routes low-confidence predictions
    (``max_proba < min_confidence``) to ``"Unclassified"``.
    """
    _require_ml_backend()
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        out = pd.DataFrame() if df is None else df.copy()
        if "phase_class" not in out.columns:
            out["phase_class"] = pd.Series(dtype=str)
        if "shape_confidence" not in out.columns:
            out["shape_confidence"] = pd.Series(dtype=float)
        if "size_filtered" not in out.columns:
            out["size_filtered"] = pd.Series(dtype=bool)
        if "excluded" not in out.columns:
            out["excluded"] = pd.Series(dtype=bool)
        return out

    out = df.copy()
    n_rows = len(out)
    ratio = float(pixel_to_um_ratio) if float(pixel_to_um_ratio) > 0 else 1.0
    diam_um = pd.to_numeric(out.get("diameter_um", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    diam_px = diam_um / ratio

    if "rot_aspect_ratio" in out.columns:
        rot_ar = pd.to_numeric(out["rot_aspect_ratio"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
    else:
        rot_ar = pd.to_numeric(out.get("aspect_ratio", 1.0), errors="coerce").fillna(1.0).to_numpy(dtype=float)
    rect = pd.to_numeric(out.get("rectangularity", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    sol = pd.to_numeric(out.get("solidity", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if "hull_circularity" in out.columns:
        hcirc = pd.to_numeric(out["hull_circularity"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        hcirc = pd.to_numeric(out.get("circularity", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    size_filtered_mask = (diam_um < float(min_size_um)) | (diam_um > float(max_size_um))
    tiny_mask = (~size_filtered_mask) & (diam_px < float(min_classify_px))
    ml_mask = (~size_filtered_mask) & (~tiny_mask)

    labels = np.full(n_rows, "Unclassified", dtype=object)
    confs = np.zeros(n_rows, dtype=float)

    # Size-filtered debris
    labels[size_filtered_mask] = "size_filtered"
    confs[size_filtered_mask] = 0.0

    # Anti-pixelation gate for tiny droplets (< min_classify_px)
    if np.any(tiny_mask):
        tiny_rod = tiny_mask & (rot_ar >= 2.0) & (sol >= 0.72)
        tiny_sphere = (
            tiny_mask
            & (~tiny_rod)
            & (rot_ar <= 1.38)
            & (hcirc >= 0.85)
            & (sol >= 0.82)
        )
        tiny_unclass = tiny_mask & (~tiny_rod) & (~tiny_sphere)
        labels[tiny_rod] = "rod"
        confs[tiny_rod] = 85.0
        labels[tiny_sphere] = "sphere"
        confs[tiny_sphere] = 85.0
        labels[tiny_unclass] = "Unclassified"
        confs[tiny_unclass] = 0.0

    # Vectorized ML inference for resolvable objects
    if np.any(ml_mask):
        model = bundle["model"]
        feat_names = tuple(bundle.get("feature_names", SHAPE_ML_FEATURES))
        sub_df = out.loc[ml_mask]
        supports_nan = bool(
            (VotingClassifier is not None and isinstance(model, VotingClassifier))
            or hasattr(model, "steps")
        )
        X_ml = _extract_feature_matrix(
            sub_df, feature_names=feat_names, preserve_nan=supports_nan
        )
        probs = model.predict_proba(X_ml)
        classes = np.asarray([str(c) for c in model.classes_], dtype=object)
        best_idx = np.argmax(probs, axis=1)
        best_prob = probs[np.arange(len(best_idx)), best_idx]
        pred_cls = classes[best_idx].copy()
        low_conf = best_prob < float(min_confidence)
        pred_cls[low_conf] = "Unclassified"
        labels[ml_mask] = pred_cls
        confs[ml_mask] = np.round(best_prob * 100.0, 1)

    out["phase_class"] = labels.tolist()
    out["size_filtered"] = size_filtered_mask
    out["excluded"] = size_filtered_mask
    out["shape_confidence"] = np.round(confs, 1)
    return out
