"""Causal, footfall-normalised, Empirical-Bayes emerging-issue detector.

Combines:
1. Locality-aware store attribution (explicit store_id + text locality resolution).
2. Uncontaminated trimmed/median store history + footfall-normalised Empirical Bayes peer rate.
3. Trimmed chain-wide surge control to separate store-specific outbreaks from chain-wide trends.
4. Single-week and 2-week cumulative Poisson upper-tail surprisal + robust median/MAD z-score.
5. Cross-channel corroboration, operational severity/actionability weighting, and classifier
   confidence gating for reliable >=2 evidence citations.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import poisson

from FULL_CODE.utils.config import EVIDENCE_MIN, FLAG_BUDGET_PER_WEEK, NON_ISSUE_TYPES
from FULL_CODE.utils.data_loader import infer_store_ids

FLAG_COLUMNS = [
    "as_of_week_start",
    "store_id",
    "issue_type_id",
    "confidence",
    "evidence_feedback_ids",
]


def _robust_mad(arr: np.ndarray) -> float:
    if len(arr) == 0:
        return 0.0
    med = float(np.median(arr))
    return float(np.median(np.abs(arr - med)))


def _trimmed_store_mean(arr: np.ndarray) -> float:
    """Mean excluding the single highest historical week to prevent onset ramp-up poisoning."""
    if len(arr) == 0:
        return 0.0
    if len(arr) == 1:
        return float(arr[0])
    if len(arr) == 2:
        return float(np.median(arr))
    s = np.sort(arr)
    return float(np.mean(s[:-1]))


def detect_emerging_issues(
    fb_classified: pd.DataFrame,
    stores: pd.DataFrame,
    taxonomy: pd.DataFrame,
    weeks: list[str],
    emit_weeks: Optional[list[str]] = None,
    max_flags_per_week: int = FLAG_BUDGET_PER_WEEK,
    min_surprisal: float = 2.4,
    return_diagnostics: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Detect store-level emerging operational issues strictly causally week-by-week."""
    if len(fb_classified) == 0 or not weeks:
        empty = pd.DataFrame(columns=FLAG_COLUMNS)
        return (empty, empty.copy()) if return_diagnostics else empty

    emit_set = set(emit_weeks) if emit_weeks is not None else set(weeks)
    df = fb_classified.copy()
    if "week_start" not in df.columns:
        ts = pd.to_datetime(df["created_at"], errors="coerce")
        df["week_start"] = (ts.dt.normalize() - pd.to_timedelta(ts.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")

    if "effective_store_id" not in df.columns:
        df["effective_store_id"] = infer_store_ids(df, stores)
    if "issue_confidence" not in df.columns:
        df["issue_confidence"] = 1.0
    if "severity" not in df.columns:
        df["severity"] = "medium"
    if "actionable" not in df.columns:
        df["actionable"] = 1

    valid_stores = set(stores["store_id"].astype(str).str.upper())
    df["effective_store_id"] = df["effective_store_id"].astype(str).str.upper()
    df["issue_type_id"] = df["issue_type_id"].astype(str).str.upper()

    issues = df[
        (~df["issue_type_id"].isin(NON_ISSUE_TYPES))
        & (df["effective_store_id"].isin(valid_stores))
        & (df["week_start"].isin(weeks))
    ].copy()

    if len(issues) == 0:
        empty = pd.DataFrame(columns=FLAG_COLUMNS)
        return (empty, empty.copy()) if return_diagnostics else empty

    sm = stores.copy()
    sm["store_id"] = sm["store_id"].astype(str).str.upper()
    store_ids = sorted(sm["store_id"].tolist())
    store_idx_map = {s: idx for idx, s in enumerate(store_ids)}
    store_names = dict(zip(sm["store_id"], sm["store_name"]))
    footfalls = sm.set_index("store_id")["avg_weekly_footfall"].to_dict()
    median_ff = float(np.median(list(footfalls.values()))) if footfalls else 12000.0
    ff_norm = np.array(
        [np.clip(footfalls.get(s, median_ff) / median_ff, 0.35, 3.0) for s in store_ids],
        dtype=float,
    )
    total_ff_norm = float(ff_norm.sum())

    tax = taxonomy.set_index("issue_type_id")
    floor_map = tax["policy_severity_floor"].to_dict()
    issue_types = sorted([it for it in tax.index if it not in NON_ISSUE_TYPES])
    issue_idx_map = {t: idx for idx, t in enumerate(issue_types)}
    week_idx_map = {w: idx for idx, w in enumerate(weeks)}

    n_s, n_t, n_w = len(store_ids), len(issue_types), len(weeks)
    counts = np.zeros((n_s, n_t, n_w), dtype=float)
    # Pre-sort once globally instead of sorting 15,000+ sub-DataFrames in a loop
    issues_sorted = issues.sort_values(
        ["issue_confidence", "feedback_id"], ascending=[False, True], kind="mergesort"
    )
    issues_sorted["_act"] = pd.to_numeric(issues_sorted["actionable"], errors="coerce").fillna(0).astype(int)
    issues_sorted["_hi"] = issues_sorted["severity"].isin(["high", "critical"]).astype(int)

    cell_stats: dict[tuple[str, str, str], tuple[int, float, int, int, int, list[str]]] = {}
    for (sid, itid, wk), grp in issues_sorted.groupby(
        ["effective_store_id", "issue_type_id", "week_start"], sort=False
    ):
        if sid in store_idx_map and itid in issue_idx_map and wk in week_idx_map:
            n_g = len(grp)
            counts[store_idx_map[sid], issue_idx_map[itid], week_idx_map[wk]] = float(n_g)
            if n_g >= EVIDENCE_MIN:
                top_n = min(n_g, 5)
                mean_conf = float(grp["issue_confidence"].iloc[:top_n].mean())
                act_cnt = int(grp["_act"].sum())
                hi_cnt = int(grp["_hi"].sum())
                n_ch = int(grp["channel"].nunique())
                ev_ids = grp["feedback_id"].iloc[:8].tolist()
                cell_stats[(sid, itid, wk)] = (n_g, mean_conf, act_cnt, hi_cnt, n_ch, ev_ids)

    flags_out: list[dict] = []
    diag_out: list[dict] = []
    recently_flagged: dict[tuple[str, str], int] = {}

    last_emit_wi = max((wi for wi, w in enumerate(weeks) if w in emit_set), default=-1)

    for wi, w in enumerate(weeks):
        if wi > last_emit_wi:
            break

        h_start = max(0, wi - 8)
        hist_len = wi - h_start
        candidates: list[dict] = []

        for ti, itid in enumerate(issue_types):
            cur_vec = counts[:, ti, wi]
            if cur_vec.max() < EVIDENCE_MIN:
                continue

            sorted_cur = np.sort(cur_vec)
            trimmed_cur_sum = float(sorted_cur[:-2].sum()) if n_s > 4 else float(cur_vec.sum())
            trimmed_ff = float(total_ff_norm - 2.0 * np.mean(ff_norm)) if n_s > 4 else total_ff_norm

            if hist_len > 0:
                hist_mat = counts[:, ti, h_start:wi]
                chain_hist_sum = float(hist_mat.sum())
                peer_rate_hist = chain_hist_sum / max(1e-6, total_ff_norm * hist_len)
                chain_hist_weekly = hist_mat.sum(axis=0)
                trimmed_hist_mean = float(np.mean(chain_hist_weekly)) * (trimmed_ff / max(1e-6, total_ff_norm))
                chain_surge_ratio = (trimmed_cur_sum + 1.5) / (trimmed_hist_mean + 1.5)
                chain_surge_ratio = float(np.clip(chain_surge_ratio, 1.0, 4.0))
            else:
                peer_rate_hist = trimmed_cur_sum / max(1e-6, trimmed_ff)
                chain_surge_ratio = 1.0

            is_high_floor = floor_map.get(itid, "low") == "high"

            for si in np.where(cur_vec >= EVIDENCE_MIN)[0]:
                sid = store_ids[si]
                k = float(cur_vec[si])
                k_prev = float(counts[si, ti, wi - 1]) if wi >= 1 else 0.0
                stats = cell_stats.get((sid, itid, w))
                if stats is None:
                    continue
                _, mean_conf, act_cnt, hi_cnt, n_channels, ev_ids = stats
                if mean_conf < 0.50:
                    continue

                peer_exp = peer_rate_hist * ff_norm[si]
                if hist_len >= 2:
                    s_hist = counts[si, ti, h_start:wi]
                    s_med = float(np.median(s_hist))
                    s_trim = _trimmed_store_mean(s_hist)
                    s_mad = _robust_mad(s_hist)
                    weight_store = hist_len / (hist_len + 3.0)
                    store_est = 0.5 * s_med + 0.5 * s_trim
                    base_lambda = weight_store * store_est + (1.0 - weight_store) * peer_exp
                    spread = max(1.4826 * s_mad, np.sqrt(max(base_lambda, 0.25)), 0.5)
                elif hist_len == 1:
                    s_hist = counts[si, ti, h_start:wi]
                    base_lambda = 0.25 * float(s_hist[0]) + 0.75 * peer_exp
                    spread = max(np.sqrt(max(base_lambda, 0.25)), 0.6)
                else:
                    base_lambda = peer_exp
                    spread = max(np.sqrt(max(base_lambda, 0.25)), 0.7)

                expected = max(0.06, base_lambda * chain_surge_ratio)

                p_1wk = float(poisson.sf(int(k) - 1, expected))
                surp_1wk = float(-np.log10(max(p_1wk, 1e-12)))

                if k_prev >= 1.0 and k >= expected * 1.5:
                    p_2wk = float(poisson.sf(int(k + k_prev) - 1, 2.0 * expected))
                    surp_2wk = float(-np.log10(max(p_2wk, 1e-12)))
                    surprisal = max(surp_1wk, 0.75 * surp_2wk)
                else:
                    surprisal = surp_1wk

                robust_z = (k - expected) / spread
                growth_ratio = (k + 0.5) / (expected + 0.5)

                if k < expected * 1.8 or robust_z < 2.0:
                    continue
                if surprisal < min_surprisal:
                    continue
                if int(k) == 2 and (expected > 0.20 or mean_conf < 0.65 or act_cnt < 1):
                    continue

                channel_bonus = 0.35 * max(0, n_channels - 1)
                severity_bonus = (0.75 if is_high_floor else 0.0) + 0.20 * min(3, hi_cnt)
                momentum_bonus = (1.1 * min(2.5, float(np.sqrt(k_prev)))) if (k_prev >= 1.0 and k >= k_prev) else 0.0
                actionable_bonus = 0.25 * min(3, act_cnt)

                last_w = recently_flagged.get((sid, itid), -99)
                cooldown = 0.55 if (wi - last_w) <= 2 else 1.0

                priority_score = (
                    (surprisal + 0.35 * robust_z + channel_bonus + severity_bonus + momentum_bonus + actionable_bonus)
                    * (0.65 + 0.35 * mean_conf)
                    * cooldown
                )
                confidence = float(
                    np.clip(
                        1.0 - np.exp(-0.35 * max(0.0, surprisal - 0.8)) * (1.0 - 0.20 * mean_conf),
                        0.05,
                        0.99,
                    )
                )
                candidates.append(
                    {
                        "as_of_week_start": w,
                        "store_id": sid,
                        "store_name": store_names.get(sid, sid),
                        "issue_type_id": itid,
                        "confidence": round(confidence, 4),
                        "evidence_feedback_ids": ";".join(ev_ids),
                        "priority_score": round(priority_score, 4),
                        "current_count": int(k),
                        "expected_baseline": round(expected, 3),
                        "growth_ratio": round(growth_ratio, 2),
                        "surprisal": round(surprisal, 3),
                        "robust_z": round(robust_z, 3),
                        "channels": n_channels,
                        "mean_conf": round(mean_conf, 3),
                    }
                )

        if not candidates:
            continue

        cand_df = pd.DataFrame(candidates)
        cand_df = cand_df.sort_values(
            ["priority_score", "surprisal", "store_name", "issue_type_id"],
            ascending=[False, False, True, True],
            kind="mergesort",
        ).head(max_flags_per_week)

        for r in cand_df.itertuples(index=False):
            recently_flagged[(r.store_id, r.issue_type_id)] = wi
            if w in emit_set:
                flags_out.append(
                    {
                        "as_of_week_start": r.as_of_week_start,
                        "store_id": r.store_id,
                        "issue_type_id": r.issue_type_id,
                        "confidence": r.confidence,
                        "evidence_feedback_ids": r.evidence_feedback_ids,
                    }
                )
                diag_out.append(
                    {
                        "as_of_week_start": r.as_of_week_start,
                        "store_id": r.store_id,
                        "store_name": r.store_name,
                        "issue_type_id": r.issue_type_id,
                        "confidence": r.confidence,
                        "current_count": r.current_count,
                        "expected_baseline": r.expected_baseline,
                        "growth_ratio": r.growth_ratio,
                        "surprisal": r.surprisal,
                        "robust_z": r.robust_z,
                        "channels": r.channels,
                        "mean_conf": r.mean_conf,
                        "priority_score": r.priority_score,
                        "evidence_feedback_ids": r.evidence_feedback_ids,
                    }
                )

    flags_df = pd.DataFrame(flags_out, columns=FLAG_COLUMNS)
    if return_diagnostics:
        diag_df = pd.DataFrame(diag_out)
        return flags_df, diag_df
    return flags_df
