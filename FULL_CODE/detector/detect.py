"""Official rerun CLI & batch emerging-issue detector entrypoint.

Required interface:
    python FULL_CODE/detector/detect.py --feedback {feedback} --as-of {asof} --out {out}

When run without --as-of, generates submission/R5_emerging_flags.csv across all weeks
causally week-by-week (identical logic to running --as-of for every week).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from FULL_CODE.classifier.classifier import load_bundle, predict_dataframe
from FULL_CODE.detector.emerging_detector import detect_emerging_issues
from FULL_CODE.utils.config import SUBMISSION_DIR
from FULL_CODE.utils.data_loader import (
    load_feedback,
    load_reference_tables,
    resolve_data_dir,
)


def run_as_of(feedback_path: Path | str, as_of: str, out_path: Path | str) -> pd.DataFrame:
    """Run causal detection for the week containing as_of using only data <= Sunday 23:59:59."""
    data_dir = resolve_data_dir(feedback_path)
    refs = load_reference_tables(data_dir)
    taxonomy = refs["taxonomy"]
    stores = refs["stores"]
    weeks_df = refs["weeks"]
    weeks = weeks_df["week_start"].tolist()

    fb = load_feedback(feedback_path)
    as_of_ts = pd.Timestamp(as_of)
    monday = (as_of_ts - pd.Timedelta(days=as_of_ts.weekday())).normalize()
    cutoff = monday + pd.Timedelta(days=7)
    monday_str = monday.strftime("%Y-%m-%d")

    # Strict causal filter: never read rows after that week's Sunday 23:59:59
    fb_causal = fb[fb["created_dt"] < cutoff].copy()
    if monday_str not in weeks:
        weeks = sorted(set(weeks) | {monday_str})

    bundle = load_bundle()
    preds = predict_dataframe(fb_causal, bundle, taxonomy, stores)
    fb_enriched = fb_causal.merge(
        preds[["feedback_id", "issue_type_id", "severity", "actionable", "issue_confidence", "effective_store_id"]],
        on="feedback_id",
        how="left",
    )

    flags = detect_emerging_issues(
        fb_enriched,
        stores=stores,
        taxonomy=taxonomy,
        weeks=weeks,
        emit_weeks=[monday_str],
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    flags.to_csv(out, index=False)
    return flags


def run_full_causal(feedback_path: Path | str | None = None, out_path: Path | str | None = None) -> pd.DataFrame:
    """Generate full emerging flags causally week-by-week across the entire stream."""
    fb_path = Path(feedback_path) if feedback_path is not None else (resolve_data_dir() / "feedback.csv")
    data_dir = resolve_data_dir(fb_path)
    refs = load_reference_tables(data_dir)
    taxonomy = refs["taxonomy"]
    stores = refs["stores"]
    weeks = refs["weeks"]["week_start"].tolist()

    fb = load_feedback(fb_path)
    bundle = load_bundle()
    preds = predict_dataframe(fb, bundle, taxonomy, stores)
    fb_enriched = fb.merge(
        preds[["feedback_id", "issue_type_id", "severity", "actionable", "issue_confidence", "effective_store_id"]],
        on="feedback_id",
        how="left",
    )
    flags, diag = detect_emerging_issues(
        fb_enriched,
        stores=stores,
        taxonomy=taxonomy,
        weeks=weeks,
        emit_weeks=weeks,
        return_diagnostics=True,
    )
    out = Path(out_path) if out_path is not None else (SUBMISSION_DIR / "R5_emerging_flags.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    flags.to_csv(out, index=False)
    return flags


def main() -> None:
    ap = argparse.ArgumentParser(description="R5 Emerging-Issue Detector")
    ap.add_argument("--feedback", default=str(resolve_data_dir() / "feedback.csv"), help="Path to feedback.csv")
    ap.add_argument("--as-of", dest="as_of", default=None, help="YYYY-MM-DD (normalised to Monday of that week)")
    ap.add_argument("--out", default=None, help="Output flags CSV path")
    args = ap.parse_args()

    if args.as_of:
        out_p = args.out or "R5_emerging_flags_asof.csv"
        flags = run_as_of(args.feedback, args.as_of, out_p)
        print(f"as-of {args.as_of}: wrote {out_p} ({len(flags)} flags)")
    else:
        out_p = args.out or str(SUBMISSION_DIR / "R5_emerging_flags.csv")
        flags = run_full_causal(args.feedback, out_p)
        (SUBMISSION_DIR / "detector_cmd.txt").write_text(
            "python FULL_CODE/detector/detect.py --feedback {feedback} --as-of {asof} --out {out}\n",
            encoding="utf-8",
        )
        print(f"wrote {out_p} ({len(flags)} flags)")


if __name__ == "__main__":
    main()
