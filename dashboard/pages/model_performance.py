"""Page 6: Model Performance — strict 3-color validation metrics, comparison, confusion matrix."""
from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from FULL_CODE.analytics.metrics import load_validation_artifacts
from FULL_CODE.utils.config import PROJECT_ROOT, REPORTS_DIR, SUBMISSION_DIR
from dashboard.components.ui import (
    render_empty_state,
    render_kpi_card,
    render_notice,
    render_page_header,
    render_section_title,
)
from dashboard.styles.theme import NAVY, NAVY_45, TEAL, WHITE, apply_chart_theme


def render() -> None:
    render_page_header(
        "Model Performance",
        "Validation metrics, baseline comparison, 33-class confusion matrix, and official local evaluation workflow.",
    )

    render_notice(
        "<strong>Evaluation Scope Notice:</strong> Classification metrics below are measured via leak-free 5-fold "
        "<code>StratifiedGroupKFold</code> on the 3,000 public training labels (Weeks 1&ndash;13), and lead score is evaluated via "
        "official <code>evaluate.py</code> against <code>feedback_labels_train.csv</code> + worked incident <code>EX-1</code>. "
        "Hidden test labels (Weeks 14&ndash;26) are held exclusively by the hackathon organisers."
    )

    artifacts = load_validation_artifacts()
    val = artifacts.get("validation")
    ev = artifacts.get("official_train_eval")
    baseline_path = REPORTS_DIR / "baseline_train_score.json"
    base_ev = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else None

    if not val:
        render_empty_state("Validation report not found. Run `python FULL_CODE/classifier/train_model.py` first.")
        return

    oof = val["oof_metrics"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Issue Type Macro-F1",
            f"{oof['issue_type_macro_f1']:.4f}",
            "33 categories (weight 0.50)",
            emphasis="navy",
        )
    with c2:
        render_kpi_card(
            "Severity Weighted-F1",
            f"{oof['severity_weighted_f1']:.4f}",
            "Policy floor enforced (weight 0.25)",
            emphasis="teal",
        )
    with c3:
        render_kpi_card(
            "Actionable F1",
            f"{oof['actionable_f1']:.4f}",
            f"Escalated precision: {oof['escalated_precision']:.1%}",
            emphasis="teal",
        )
    with c4:
        render_kpi_card(
            "Classification Score",
            f"{oof['classification_score']:.4f}",
            "5-fold StratifiedGroupKFold OOF",
            emphasis="navy",
        )

    # Model Information & Training / Validation Details
    render_section_title("Model Information & Training Details")
    info_c1, info_c2 = st.columns([1.2, 1.0])
    with info_c1:
        st.markdown(
            f"""
            <div class="vos-card vos-card-navy">
                <div style="font-size:0.88rem; line-height:1.7; color:#172B4D;">
                    <strong>Architecture:</strong> {val['model_family']}<br/>
                    <strong>Training Dataset Size:</strong> {val['n_train']:,} labelled records (Weeks 1&ndash;13)<br/>
                    <strong>Validation Strategy:</strong> {val['cv_scheme']}<br/>
                    <strong>Escalated High/Critical Precision (OOF):</strong> {oof['escalated_high_critical_precision']:.1%}<br/>
                    <strong>Public Lead Score (EX-1):</strong> {f"{ev['lead_score']:.4f} (flagged {ev['incidents'][0]['your_first_matching_flag']}, {ev['incidents'][0]['lead_weeks']:+d} wk lead)" if (ev and ev.get('incidents')) else "Run evaluate.py"}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with info_c2:
        cand_rows = [
            {"Candidate Model": k, "Issue Macro-F1": v["issue_macro_f1"], "Accuracy": v["accuracy"]}
            for k, v in val.get("candidate_comparison", {}).items()
        ]
        if cand_rows:
            st.dataframe(pd.DataFrame(cand_rows), width="stretch", hide_index=True)

    # Baseline vs Voice-of-Store Evaluation Comparison
    if base_ev and ev:
        render_section_title("Model Comparison & Official Evaluation Results")
        comp_rows = [
            {
                "Metric": "Issue Type Macro-F1",
                "Baseline (train eval)": base_ev["issue_type_macro_f1"],
                "Voice-of-Store (OOF CV / EX-1)": oof["issue_type_macro_f1"],
            },
            {
                "Metric": "Severity Weighted-F1",
                "Baseline (train eval)": base_ev["severity_weighted_f1"],
                "Voice-of-Store (OOF CV / EX-1)": oof["severity_weighted_f1"],
            },
            {
                "Metric": "Actionable F1",
                "Baseline (train eval)": base_ev["actionable_f1"],
                "Voice-of-Store (OOF CV / EX-1)": oof["actionable_f1"],
            },
            {
                "Metric": "Classification Score",
                "Baseline (train eval)": base_ev["classification_score"],
                "Voice-of-Store (OOF CV / EX-1)": oof["classification_score"],
            },
            {
                "Metric": "Lead Score (EX-1)",
                "Baseline (train eval)": base_ev["lead_score"],
                "Voice-of-Store (OOF CV / EX-1)": ev["lead_score"],
            },
            {
                "Metric": "Primary Score (0.6*Cls + 0.4*Lead)",
                "Baseline (train eval)": base_ev["primary_score"],
                "Voice-of-Store (OOF CV / EX-1)": round(0.6 * oof["classification_score"] + 0.4 * ev["lead_score"], 4),
            },
        ]
        comp_df = pd.DataFrame(comp_rows)
        cc1, cc2 = st.columns([1.05, 1.35])
        with cc1:
            st.dataframe(comp_df, width="stretch", hide_index=True)
        with cc2:
            fig_cmp = go.Figure()
            fig_cmp.add_trace(
                go.Bar(
                    x=comp_df["Metric"],
                    y=comp_df["Baseline (train eval)"],
                    name="Baseline",
                    marker_color=NAVY_45,
                )
            )
            fig_cmp.add_trace(
                go.Bar(
                    x=comp_df["Metric"],
                    y=comp_df["Voice-of-Store (OOF CV / EX-1)"],
                    name="Voice-of-Store Engine",
                    marker_color=TEAL,
                )
            )
            fig_cmp.update_layout(barmode="group")
            apply_chart_theme(fig_cmp, height=300, show_legend=True)
            fig_cmp.update_yaxes(title_text="Score (0 to 1)", range=[0, 1.05])
            st.plotly_chart(fig_cmp, width="stretch")

    # Per-Class F1 & Confusion Matrix (strict 3-color palette)
    col_pc, col_cm = st.columns([1.0, 1.25])
    with col_pc:
        render_section_title("Per-Class OOF F1-Score (33 Categories)")
        pc_rows = [
            {"Category": k, "F1": v["f1-score"], "Support": int(v["support"])}
            for k, v in val["per_class_report"].items()
        ]
        pc_df = pd.DataFrame(pc_rows).sort_values("F1", ascending=True)
        bar_colors = [NAVY if f < 0.90 else TEAL for f in pc_df["F1"]]
        fig_pc = go.Figure(
            go.Bar(
                x=pc_df["F1"],
                y=pc_df["Category"],
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:.2f}" for v in pc_df["F1"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        apply_chart_theme(fig_pc, height=640, show_legend=False)
        fig_pc.update_xaxes(title_text="OOF F1-Score (Navy = <0.90, Teal = >=0.90)", range=[0, 1.08])
        fig_pc.update_yaxes(title_text="")
        st.plotly_chart(fig_pc, width="stretch")

    with col_cm:
        render_section_title("OOF Confusion Matrix (33 Categories)")
        labels = val["confusion_matrix_labels"]
        cm = val["confusion_matrix"]
        three_color_scale = [
            [0.0, WHITE],
            [0.35, "rgba(21, 154, 145, 0.35)"],
            [0.70, TEAL],
            [1.0, NAVY],
        ]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=labels,
                y=labels,
                colorscale=three_color_scale,
                hovertemplate="True %{y} -> Pred %{x}: %{z}<extra></extra>",
            )
        )
        apply_chart_theme(fig_cm, height=640, show_legend=False)
        fig_cm.update_xaxes(title_text="Predicted Issue Type")
        fig_cm.update_yaxes(title_text="True Issue Type", autorange="reversed")
        st.plotly_chart(fig_cm, width="stretch")

    # Submission Downloads & Local Evaluation Controls
    render_section_title("Submission Artifacts & Local Evaluation")
    d1, d2, d3 = st.columns(3)
    pred_p = SUBMISSION_DIR / "R5_predictions.csv"
    flag_p = SUBMISSION_DIR / "R5_emerging_flags.csv"
    rep_p = REPORTS_DIR / "validation_report.json"

    with d1:
        if pred_p.exists():
            st.download_button("Download R5_predictions.csv", pred_p.read_bytes(), file_name="R5_predictions.csv", mime="text/csv", width="stretch")
    with d2:
        if flag_p.exists():
            st.download_button("Download R5_emerging_flags.csv", flag_p.read_bytes(), file_name="R5_emerging_flags.csv", mime="text/csv", width="stretch")
    with d3:
        if rep_p.exists():
            st.download_button("Download validation_report.json", rep_p.read_bytes(), file_name="validation_report.json", mime="application/json", width="stretch")

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Regenerate Submission Flags (Causal Detector)", width="stretch"):
            with st.spinner("Running causal emerging-issue detector..."):
                res = subprocess.run(
                    [sys.executable, str(PROJECT_ROOT / "FULL_CODE" / "detector" / "detect.py")],
                    cwd=str(PROJECT_ROOT),
                    capture_output=True,
                    text=True,
                )
            if res.returncode == 0:
                st.success(res.stdout.strip() or "Submission flags regenerated.")
            else:
                st.error(res.stderr or "Detector failed.")
    with b2:
        if st.button("Run Official evaluate.py (Public Train Split)", width="stretch"):
            with st.spinner("Running official evaluate.py..."):
                res = subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "evaluate.py"),
                        "--submission",
                        str(SUBMISSION_DIR / "R5_predictions.csv"),
                        "--truth",
                        str(PROJECT_ROOT / "data" / "feedback_labels_train.csv"),
                        "--out",
                        str(REPORTS_DIR / "eval_train_score.json"),
                    ],
                    cwd=str(PROJECT_ROOT),
                    capture_output=True,
                    text=True,
                )
            if res.returncode == 0:
                st.code(res.stdout, language="text")
            else:
                st.error(res.stderr or "Evaluation failed.")
