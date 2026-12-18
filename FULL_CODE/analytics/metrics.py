"""Executive KPIs, regional health tables, and model performance artifact loaders."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd

from FULL_CODE.utils.config import NON_ISSUE_TYPES, REGIONS, REPORTS_DIR


def compute_executive_kpis(
    routed_df: pd.DataFrame,
    emerging_flags: pd.DataFrame,
) -> dict:
    """Compute headline executive dashboard metrics directly from loaded data."""
    total = int(len(routed_df))
    actionable = int((routed_df["actionable"] == 1).sum())
    high_crit = int(routed_df["severity"].isin(["high", "critical"]).sum())
    critical = int((routed_df["severity"] == "critical").sum())
    n_emerging = int(len(emerging_flags)) if emerging_flags is not None else 0
    affected_stores = int(
        routed_df.loc[
            (routed_df["actionable"] == 1) & (routed_df["effective_store_id"] != ""),
            "effective_store_id",
        ].nunique()
    )
    return {
        "total_feedback": total,
        "actionable_feedback": actionable,
        "actionable_rate": round(actionable / total, 4) if total else 0.0,
        "high_critical_issues": high_crit,
        "critical_issues": critical,
        "emerging_alerts": n_emerging,
        "affected_stores": affected_stores,
    }


def compute_regional_health_table(
    routed_df: pd.DataFrame,
    emerging_flags: pd.DataFrame,
    stores: pd.DataFrame,
) -> pd.DataFrame:
    """Build per-region operational health matrix across the 5 official regions."""
    store_reg = dict(zip(stores["store_id"].str.upper(), stores["region"]))
    flags_per_reg: dict[str, int] = {r: 0 for r in REGIONS}
    if emerging_flags is not None and len(emerging_flags):
        for sid in emerging_flags["store_id"].astype(str).str.upper():
            reg = store_reg.get(sid)
            if reg in flags_per_reg:
                flags_per_reg[reg] += 1

    rows = []
    for reg in REGIONS:
        sub = routed_df[routed_df["region"] == reg]
        tot = int(len(sub))
        act = int((sub["actionable"] == 1).sum())
        hi = int(sub["severity"].isin(["high", "critical"]).sum())
        st_cnt = int(sub.loc[sub["effective_store_id"] != "", "effective_store_id"].nunique())
        top_it = (
            sub[~sub["issue_type_id"].isin(NON_ISSUE_TYPES)]["issue_type"]
            .value_counts()
            .head(1)
        )
        top_issue_name = str(top_it.index[0]) if len(top_it) else "None"
        rows.append(
            {
                "Region": reg,
                "Total Feedback": tot,
                "Actionable": act,
                "Actionable %": round(100.0 * act / tot, 1) if tot else 0.0,
                "High / Critical": hi,
                "Emerging Alerts": flags_per_reg.get(reg, 0),
                "Stores Active": st_cnt,
                "Top Issue": top_issue_name,
            }
        )
    return pd.DataFrame(rows)


def load_validation_artifacts(reports_dir: Optional[Path] = None) -> dict:
    """Load validation_report.json and eval_train_score.json if available."""
    base = reports_dir or REPORTS_DIR
    val_path = base / "validation_report.json"
    eval_path = base / "eval_train_score.json"
    out = {}
    if val_path.exists():
        out["validation"] = json.loads(val_path.read_text(encoding="utf-8"))
    if eval_path.exists():
        out["official_train_eval"] = json.loads(eval_path.read_text(encoding="utf-8"))
    return out
