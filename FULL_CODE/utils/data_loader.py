"""Data loading and reference-table resolution utilities.

Supports loading from the project data directory or from an arbitrary
disguised directory passed via --feedback during official reruns.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from FULL_CODE.utils.config import DATA_DIR, DIGITAL_ORDER_ISSUE_TYPES


def resolve_data_dir(feedback_path: Optional[Path | str] = None) -> Path:
    """Return the directory containing reference CSVs alongside feedback_path."""
    if feedback_path is not None:
        candidate = Path(feedback_path).resolve().parent
        if (candidate / "store_master.csv").exists():
            return candidate
    return DATA_DIR


def load_reference_tables(data_dir: Optional[Path | str] = None) -> dict[str, pd.DataFrame]:
    """Load taxonomy, store_master, and week_calendar from data_dir (falling back to DATA_DIR)."""
    base = Path(data_dir) if data_dir is not None else DATA_DIR

    def _pick(name: str) -> Path:
        p = base / name
        return p if p.exists() else DATA_DIR / name

    taxonomy = pd.read_csv(_pick("issue_taxonomy.csv"), dtype=str, keep_default_na=False)
    taxonomy["is_actionable_category"] = taxonomy["is_actionable_category"].astype(int)

    stores = pd.read_csv(_pick("store_master.csv"), dtype=str, keep_default_na=False)
    stores["size_sqft"] = pd.to_numeric(stores["size_sqft"], errors="coerce").fillna(15000).astype(float)
    stores["avg_weekly_footfall"] = pd.to_numeric(stores["avg_weekly_footfall"], errors="coerce").fillna(12000).astype(float)

    weeks = pd.read_csv(_pick("week_calendar.csv"), dtype=str, keep_default_na=False)
    weeks["week_index"] = pd.to_numeric(weeks["week_index"], errors="coerce").astype(int)

    return {"taxonomy": taxonomy, "stores": stores, "weeks": weeks}


def load_feedback(feedback_path: Optional[Path | str] = None) -> pd.DataFrame:
    """Load feedback.csv with consistent types and week_start derived causally from created_at."""
    path = Path(feedback_path) if feedback_path is not None else (DATA_DIR / "feedback.csv")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["feedback_id"] = df["feedback_id"].astype(str).str.strip()
    df["channel"] = df["channel"].astype(str).str.strip()
    df["store_id"] = df["store_id"].astype(str).str.strip()
    df["text"] = df["text"].astype(str)
    df["rating_num"] = pd.to_numeric(df["rating"], errors="coerce")
    ts = pd.to_datetime(df["created_at"], errors="coerce")
    df["created_dt"] = ts
    # Monday week_start matching YYYY-MM-DD in week_calendar.csv
    df["week_start"] = (ts.dt.normalize() - pd.to_timedelta(ts.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
    return df


def load_train_labels(data_dir: Optional[Path | str] = None) -> pd.DataFrame:
    """Load feedback_labels_train.csv."""
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    path = base / "feedback_labels_train.csv"
    if not path.exists():
        path = DATA_DIR / "feedback_labels_train.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["feedback_id"] = df["feedback_id"].astype(str).str.strip()
    df["issue_type_id"] = df["issue_type_id"].astype(str).str.strip().str.upper()
    df["severity"] = df["severity"].astype(str).str.strip().str.lower()
    df["actionable"] = pd.to_numeric(df["actionable"], errors="coerce").fillna(0).astype(int)
    return df


def load_incidents(data_dir: Optional[Path | str] = None) -> Optional[pd.DataFrame]:
    """Load emerging_incidents_train.csv if present."""
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    path = base / "emerging_incidents_train.csv"
    if not path.exists():
        path = DATA_DIR / "emerging_incidents_train.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def build_locality_lookup(stores: pd.DataFrame) -> dict[str, str]:
    """Map lowercase locality substring -> store_id.

    Follows the official rule in evaluate.py:
    locality = store_name without 'Saffron <Format> ', e.g. 'Saffron Market Kothrud' -> 'kothrud'.
    """
    lookup: dict[str, str] = {}
    for r in stores.itertuples(index=False):
        parts = str(r.store_name).split(" ", 2)
        loc = parts[2].strip().lower() if len(parts) >= 3 else str(r.store_name).strip().lower()
        if loc:
            lookup[loc] = str(r.store_id).strip()
    # Sort longest locality first to avoid partial match collisions on unseen store names
    return dict(sorted(lookup.items(), key=lambda kv: len(kv[0]), reverse=True))


def infer_store_ids(fb: pd.DataFrame, stores: pd.DataFrame) -> pd.Series:
    """Resolve effective store_id: explicit store_id first, then locality mention in text."""
    locality_map = build_locality_lookup(stores)
    explicit = fb["store_id"].astype(str).str.strip().str.upper()
    texts = fb["text"].astype(str).str.lower()

    resolved = explicit.copy()
    missing_mask = resolved == ""
    if missing_mask.any():
        loc_items = list(locality_map.items())

        def _match_loc(t: str) -> str:
            for loc, sid in loc_items:
                if loc in t:
                    return sid.upper()
            return ""

        resolved.loc[missing_mask] = texts.loc[missing_mask].map(_match_loc)
    return resolved


def is_routable(issue_type_id: str, effective_store_id: str) -> bool:
    """Check whether a record can be routed to an owner per annotation rules."""
    if effective_store_id:
        return True
    return issue_type_id in DIGITAL_ORDER_ISSUE_TYPES
