"""Model wrapper and inference logic for R5 feedback classification."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from FULL_CODE.classifier.preprocessing import MetaFeatureExtractor
from FULL_CODE.utils.config import (
    DIGITAL_ORDER_ISSUE_TYPES,
    NON_ISSUE_TYPES,
    SEVERITY_RANK,
    resolve_model_path,
)
from FULL_CODE.utils.data_loader import build_locality_lookup, infer_store_ids


def _margin_confidence(dec: np.ndarray) -> np.ndarray:
    """Compute calibrated [0, 1] confidence from 1-vs-rest SVM margins and top-2 separation."""
    sorted_dec = np.sort(dec, axis=1)
    top1 = sorted_dec[:, -1]
    top2 = sorted_dec[:, -2] if sorted_dec.shape[1] >= 2 else np.zeros_like(top1)
    sep = top1 - top2
    p_abs = 1.0 / (1.0 + np.exp(-np.clip(2.0 * (top1 + 0.25), -20, 20)))
    p_sep = 1.0 / (1.0 + np.exp(-np.clip(1.8 * sep, -20, 20)))
    return np.clip(0.45 * p_abs + 0.55 * p_sep, 0.01, 0.999)


@dataclass
class ModelBundle:
    """Serializable container holding feature pipeline and trained estimators."""

    feature_union: Any
    issue_model: Any
    severity_model: Any
    actionable_model: Any
    issue_classes: list[str]
    localities: list[str]
    validation_summary: dict[str, Any]


def save_bundle(bundle: ModelBundle, path) -> None:
    joblib.dump(bundle, path, compress=3)


def load_bundle(path=None) -> ModelBundle:
    target = path if path is not None else resolve_model_path()
    return joblib.load(target)


def predict_dataframe(
    fb: pd.DataFrame,
    bundle: ModelBundle,
    taxonomy: pd.DataFrame,
    stores: pd.DataFrame,
) -> pd.DataFrame:
    """Predict issue_type_id, severity, actionable, and confidence metadata for every row."""
    if len(fb) == 0:
        return pd.DataFrame(
            columns=[
                "feedback_id",
                "issue_type_id",
                "severity",
                "actionable",
                "issue_confidence",
                "effective_store_id",
            ]
        )

    # Refresh localities dynamically from stores table (safe on disguised datasets)
    locs = list(build_locality_lookup(stores).keys()) or bundle.localities
    # Temporarily update MetaFeatureExtractor localities without mutating persisted state permanently
    for name, trans in getattr(bundle.feature_union, "transformer_list", []):
        if isinstance(trans, MetaFeatureExtractor):
            trans.localities = locs

    X_base = bundle.feature_union.transform(fb)
    dec_issue = bundle.issue_model.decision_function(X_base)
    if dec_issue.ndim == 1:
        dec_issue = dec_issue[:, None]
    pred_idx = np.argmax(dec_issue, axis=1)
    classes = np.asarray(bundle.issue_model.classes_)
    pred_issue = classes[pred_idx]
    issue_conf = _margin_confidence(dec_issue)

    X_stack = sparse.hstack([X_base, sparse.csr_matrix(dec_issue)]).tocsr()
    pred_sev_raw = bundle.severity_model.predict(X_stack)
    pred_act_raw = bundle.actionable_model.predict(X_stack)

    floor_map = taxonomy.set_index("issue_type_id")["policy_severity_floor"].to_dict()
    eff_stores = infer_store_ids(fb, stores).tolist()

    final_sev: list[str] = []
    final_act: list[int] = []
    for i in range(len(fb)):
        it = str(pred_issue[i])
        if it in NON_ISSUE_TYPES:
            final_sev.append("low")
            final_act.append(0)
            continue

        fl = str(floor_map.get(it, "low")).lower()
        sr = str(pred_sev_raw[i]).lower()
        sev = fl if SEVERITY_RANK.get(fl, 0) > SEVERITY_RANK.get(sr, 0) else sr
        # Only safety/hygiene/misconduct/allergen/contamination/cold-chain/expiry high-floor categories carry critical harm
        if sev == "critical" and fl != "high":
            sev = "high"
        final_sev.append(sev)

        routable = bool(eff_stores[i]) or (it in DIGITAL_ORDER_ISSUE_TYPES)
        act = int(pred_act_raw[i]) if routable else 0
        final_act.append(act)

    return pd.DataFrame(
        {
            "feedback_id": fb["feedback_id"].astype(str).tolist(),
            "issue_type_id": pred_issue.tolist(),
            "severity": final_sev,
            "actionable": final_act,
            "issue_confidence": np.round(issue_conf, 4),
            "effective_store_id": eff_stores,
        }
    )
