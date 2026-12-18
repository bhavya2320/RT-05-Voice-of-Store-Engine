"""Comprehensive automated test suite for the R5 Voice-of-Store Engine."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import evaluate as official_eval
from FULL_CODE.analytics.metrics import compute_executive_kpis, compute_regional_health_table
from FULL_CODE.classifier.classifier import load_bundle, predict_dataframe
from FULL_CODE.detector.detect import run_as_of
from FULL_CODE.detector.emerging_detector import FLAG_COLUMNS
from FULL_CODE.reporting.regional_reports import (
    build_all_regional_summaries,
    format_regional_brief_markdown,
)
from FULL_CODE.routing.routing_engine import build_routed_records, deduplicate_action_tickets
from FULL_CODE.utils.config import (
    DIGITAL_ORDER_ISSUE_TYPES,
    ISSUE_TYPES,
    NON_ISSUE_TYPES,
    REGIONS,
    SEVERITIES,
    SEVERITY_RANK,
    SUBMISSION_DIR,
)
from FULL_CODE.utils.data_loader import (
    infer_store_ids,
    load_feedback,
    load_reference_tables,
    load_train_labels,
)


@pytest.fixture(scope="module")
def ref_data():
    refs = load_reference_tables()
    fb = load_feedback()
    tr = load_train_labels()
    return {"fb": fb, "tr": tr, **refs}


def test_01_dataset_loading_and_counts(ref_data):
    assert len(ref_data["fb"]) == 39769
    assert len(ref_data["tr"]) == 3000
    assert len(ref_data["stores"]) == 60
    assert len(ref_data["taxonomy"]) == 33
    assert len(ref_data["weeks"]) == 26
    assert set(ref_data["stores"]["region"].unique()) == set(REGIONS)


def test_02_missing_values_and_required_fields(ref_data):
    fb = ref_data["fb"]
    assert (fb["feedback_id"] != "").all()
    assert (fb["text"].str.strip() != "").all()
    assert fb["channel"].isin(["online_review", "in_app", "staff_shift_note", "call_centre_ticket"]).all()
    assert fb["created_dt"].notna().all()


def test_03_no_duplicate_feedback_ids(ref_data):
    fb = ref_data["fb"]
    assert fb["feedback_id"].is_unique
    pred_path = SUBMISSION_DIR / "R5_predictions.csv"
    assert pred_path.exists()
    preds = pd.read_csv(pred_path, dtype=str, keep_default_na=False)
    assert preds["feedback_id"].is_unique
    assert set(preds["feedback_id"]) == set(fb["feedback_id"])


def test_04_classification_output_schema():
    preds = official_eval.load_predictions(SUBMISSION_DIR / "R5_predictions.csv")
    assert list(preds.columns) == ["feedback_id", "issue_type_id", "severity", "actionable"]
    assert len(preds) == 39769


def test_05_all_33_issue_categories_valid_and_present():
    preds = pd.read_csv(SUBMISSION_DIR / "R5_predictions.csv", dtype=str)
    assert set(preds["issue_type_id"]).issubset(set(ISSUE_TYPES))
    assert set(preds["issue_type_id"]) == set(ISSUE_TYPES)


def test_06_valid_severity_values():
    preds = pd.read_csv(SUBMISSION_DIR / "R5_predictions.csv", dtype=str)
    assert set(preds["severity"]).issubset(set(SEVERITIES))


def test_07_actionable_restricted_and_consistent(ref_data):
    preds = pd.read_csv(SUBMISSION_DIR / "R5_predictions.csv", dtype=str, keep_default_na=False)
    assert set(preds["actionable"]).issubset({"0", "1"})
    preds["actionable"] = preds["actionable"].astype(int)

    ni = preds[preds["issue_type_id"].isin(NON_ISSUE_TYPES)]
    assert (ni["actionable"] == 0).all()

    fb = ref_data["fb"].copy()
    fb["eff_store"] = infer_store_ids(fb, ref_data["stores"])
    merged = preds.merge(fb[["feedback_id", "eff_store"]], on="feedback_id", how="left")
    unroutable = (merged["eff_store"] == "") & (~merged["issue_type_id"].isin(DIGITAL_ORDER_ISSUE_TYPES))
    assert (merged.loc[unroutable, "actionable"] == 0).all()


def test_08_mandatory_severity_floors(ref_data):
    preds = pd.read_csv(SUBMISSION_DIR / "R5_predictions.csv", dtype=str, keep_default_na=False)
    floor_map = ref_data["taxonomy"].set_index("issue_type_id")["policy_severity_floor"].to_dict()

    for itid, grp in preds.groupby("issue_type_id"):
        if itid in NON_ISSUE_TYPES:
            assert (grp["severity"] == "low").all()
        else:
            fl_rank = SEVERITY_RANK[floor_map[itid]]
            assert (grp["severity"].map(SEVERITY_RANK) >= fl_rank).all()


def test_09_store_region_and_locality_mapping(ref_data):
    fb = ref_data["fb"]
    eff = infer_store_ids(fb, ref_data["stores"])
    missing_explicit = fb["store_id"] == ""
    recovered = (eff[missing_explicit] != "").sum()
    assert recovered > 1000  # Locality attribution recovers missing store_ids from text
    valid_sids = set(ref_data["stores"]["store_id"].str.upper()) | {""}
    assert set(eff.unique()).issubset(valid_sids)


def test_10_and_11_evidence_validation_and_min_two_ids():
    flags_path = SUBMISSION_DIR / "R5_emerging_flags.csv"
    assert flags_path.exists()
    flags = official_eval.load_flags(flags_path)
    assert list(flags.columns) == FLAG_COLUMNS
    assert len(flags) > 0

    preds = official_eval.load_predictions(SUBMISSION_DIR / "R5_predictions.csv")
    pred_type = dict(zip(preds["feedback_id"], preds["issue_type_id"]))
    ev = official_eval.Evidence(ROOT / "data" / "feedback.csv", ROOT / "data" / "store_master.csv")
    widx = {w: i + 1 for i, w in enumerate(official_eval.WEEK_STARTS)}
    valid, reasons = official_eval.check_evidence(flags, pred_type, ev, widx)
    assert valid.all(), f"Invalid flag evidence detected: {reasons}"
    for ids_str in flags["evidence_feedback_ids"]:
        ids = [x for x in str(ids_str).split(";") if x.strip()]
        assert len(set(ids)) >= 2


def test_12_no_future_data_leakage(tmp_path):
    """Truncating feedback.csv after Sunday must yield bit-for-bit identical flags to full feedback.csv."""
    asof = "2026-05-04"
    cutoff = pd.Timestamp("2026-05-04") + pd.Timedelta(days=7)

    fb = pd.read_csv(ROOT / "data" / "feedback.csv", dtype=str, keep_default_na=False)
    fb_trunc = fb[pd.to_datetime(fb["created_at"]) < cutoff].copy()
    trunc_dir = tmp_path / "trunc_data"
    trunc_dir.mkdir()
    for name in ["store_master.csv", "issue_taxonomy.csv", "week_calendar.csv", "feedback_labels_train.csv"]:
        shutil.copy2(ROOT / "data" / name, trunc_dir / name)
    fb_trunc.to_csv(trunc_dir / "feedback.csv", index=False)

    out_full = tmp_path / "flags_full.csv"
    out_trunc = tmp_path / "flags_trunc.csv"
    run_as_of(ROOT / "data" / "feedback.csv", asof, out_full)
    run_as_of(trunc_dir / "feedback.csv", asof, out_trunc)

    df_full = pd.read_csv(out_full, dtype=str)
    df_trunc = pd.read_csv(out_trunc, dtype=str)
    assert df_full.equals(df_trunc)


def test_13_as_of_date_and_disguised_rerun(tmp_path):
    """Verify official rerun CLI works on disguised copy with shifted dates and renamed IDs."""
    disguised = tmp_path / "disguised"
    disguised.mkdir()
    shift = pd.Timedelta(days=70)  # +10 weeks shift

    fb = pd.read_csv(ROOT / "data" / "feedback.csv", dtype=str, keep_default_na=False)
    sm = pd.read_csv(ROOT / "data" / "store_master.csv", dtype=str, keep_default_na=False)
    wc = pd.read_csv(ROOT / "data" / "week_calendar.csv", dtype=str, keep_default_na=False)
    tr = pd.read_csv(ROOT / "data" / "feedback_labels_train.csv", dtype=str, keep_default_na=False)
    shutil.copy2(ROOT / "data" / "issue_taxonomy.csv", disguised / "issue_taxonomy.csv")

    sid_map = {s: f"DS-{i:04d}" for i, s in enumerate(sm["store_id"])}
    sm["store_id"] = sm["store_id"].map(sid_map)
    sm.to_csv(disguised / "store_master.csv", index=False)

    fb["feedback_id"] = "DFB-" + fb["feedback_id"].str.slice(3)
    fb["store_id"] = fb["store_id"].map(lambda s: sid_map.get(s, "") if s else "")
    fb["created_at"] = (pd.to_datetime(fb["created_at"]) + shift).dt.strftime("%Y-%m-%dT%H:%M:%S")
    # Limit rows up to shifted 2026-05-04 + 10 weeks for fast test
    shifted_asof = (pd.Timestamp("2026-05-04") + shift).strftime("%Y-%m-%d")
    fb = fb[pd.to_datetime(fb["created_at"]) < (pd.Timestamp(shifted_asof) + pd.Timedelta(days=7))]
    fb.to_csv(disguised / "feedback.csv", index=False)

    wc["week_start"] = (pd.to_datetime(wc["week_start"]) + shift).dt.strftime("%Y-%m-%d")
    wc["week_end"] = (pd.to_datetime(wc["week_end"]) + shift).dt.strftime("%Y-%m-%d")
    wc.to_csv(disguised / "week_calendar.csv", index=False)

    tr["feedback_id"] = "DFB-" + tr["feedback_id"].str.slice(3)
    tr.to_csv(disguised / "feedback_labels_train.csv", index=False)

    out_csv = tmp_path / "disguised_flags.csv"
    cmd_tpl = (SUBMISSION_DIR / "detector_cmd.txt").read_text(encoding="utf-8").strip()
    cmd = cmd_tpl.format(feedback=str(disguised / "feedback.csv"), asof=shifted_asof, out=str(out_csv))
    import shlex
    args = shlex.split(cmd, posix=False)
    if args[0] == "python":
        args[0] = sys.executable
    res = subprocess.run(args, cwd=str(ROOT), stdin=subprocess.DEVNULL, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    df_out = pd.read_csv(out_csv, dtype=str)
    assert list(df_out.columns) == FLAG_COLUMNS
    assert len(df_out) >= 1
    assert (df_out["as_of_week_start"] == shifted_asof).all()
    assert df_out["store_id"].str.startswith("DS-").all()


def test_14_submission_files_present_and_valid():
    assert (SUBMISSION_DIR / "R5_predictions.csv").exists()
    assert (SUBMISSION_DIR / "R5_emerging_flags.csv").exists()
    cmd_file = SUBMISSION_DIR / "detector_cmd.txt"
    assert cmd_file.exists()
    txt = cmd_file.read_text(encoding="utf-8").strip()
    assert "{feedback}" in txt and "{asof}" in txt and "{out}" in txt
    assert "FULL_CODE/" in txt


def test_15_regional_aggregation_and_briefs(ref_data):
    bundle = load_bundle()
    fb_sub = ref_data["fb"].head(1000).copy()
    preds = predict_dataframe(fb_sub, bundle, ref_data["taxonomy"], ref_data["stores"])
    enriched = fb_sub.merge(
        preds[["feedback_id", "issue_type_id", "severity", "actionable", "issue_confidence", "effective_store_id"]],
        on="feedback_id",
        how="left",
    )
    flags = pd.read_csv(SUBMISSION_DIR / "R5_emerging_flags.csv", dtype=str)
    routed = build_routed_records(enriched, ref_data["taxonomy"], ref_data["stores"], emerging_flags=flags)
    summaries = build_all_regional_summaries(
        routed_df=routed,
        week_start=None,
        weeks_ordered=ref_data["weeks"]["week_start"].tolist(),
        emerging_flags=flags,
        stores=ref_data["stores"],
    )
    assert set(summaries.keys()) == set(REGIONS)
    for reg, summary in summaries.items():
        brief = format_regional_brief_markdown(summary)
        assert reg in brief
        assert len(summary["top_five_issues"]) <= 5


def test_16_dashboard_modules_and_pipeline_startup(ref_data):
    import app as vos_app
    from dashboard.pages import (
        action_centre,
        emerging_issues,
        executive_overview,
        feedback_intelligence,
        model_performance,
        regional_intelligence,
    )

    assert callable(vos_app.main)
    assert all(
        callable(m.render)
        for m in [
            executive_overview,
            feedback_intelligence,
            emerging_issues,
            regional_intelligence,
            action_centre,
            model_performance,
        ]
    )
    # Smoke test routing + deduplication + KPI computation
    fb_sample = ref_data["fb"].head(500).copy()
    bundle = load_bundle()
    preds = predict_dataframe(fb_sample, bundle, ref_data["taxonomy"], ref_data["stores"])
    enriched = fb_sample.merge(
        preds[["feedback_id", "issue_type_id", "severity", "actionable", "issue_confidence", "effective_store_id"]],
        on="feedback_id",
        how="left",
    )
    routed = build_routed_records(enriched, ref_data["taxonomy"], ref_data["stores"])
    tickets = deduplicate_action_tickets(routed)
    kpis = compute_executive_kpis(routed, pd.DataFrame(columns=FLAG_COLUMNS))
    health = compute_regional_health_table(routed, pd.DataFrame(columns=FLAG_COLUMNS), ref_data["stores"])
    assert kpis["total_feedback"] == 500
    assert len(tickets) > 0
    assert len(health) == 5
