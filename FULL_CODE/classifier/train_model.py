"""Train, cross-validate, and persist the R5 Voice-of-Store supervised ML classifier.

Usage:
    python FULL_CODE/classifier/train_model.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from FULL_CODE.classifier.classifier import ModelBundle, predict_dataframe, save_bundle
from FULL_CODE.classifier.preprocessing import (
    MetaFeatureExtractor,
    TextNormalizer,
    canonical_text_key,
)
from FULL_CODE.utils.config import (
    DIGITAL_ORDER_ISSUE_TYPES,
    INTERNAL_MODELS_DIR,
    ISSUE_TYPES,
    MODEL_FILENAME,
    MODELS_DIR,
    NON_ISSUE_TYPES,
    REPORTS_DIR,
    SEVERITIES,
    SEVERITY_RANK,
    SUBMISSION_DIR,
    W_ACTIONABLE_F1,
    W_ISSUE_MACRO_F1,
    W_SEVERITY_WEIGHTED_F1,
)
from FULL_CODE.utils.data_loader import (
    build_locality_lookup,
    infer_store_ids,
    load_feedback,
    load_reference_tables,
    load_train_labels,
)


def build_feature_union(localities: list[str]) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                Pipeline(
                    [
                        ("norm", TextNormalizer(include_channel_token=True)),
                        (
                            "tfidf",
                            TfidfVectorizer(
                                ngram_range=(1, 2),
                                min_df=2,
                                max_features=45000,
                                sublinear_tf=True,
                                token_pattern=r"(?u)\b\w+\b|[!?]",
                            ),
                        ),
                    ]
                ),
            ),
            (
                "char",
                Pipeline(
                    [
                        ("norm", TextNormalizer(include_channel_token=False)),
                        (
                            "tfidf",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                min_df=3,
                                max_features=55000,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
            ("meta", MetaFeatureExtractor(localities=localities)),
        ]
    )


def _apply_policy_postprocessing(
    pred_issue: np.ndarray,
    pred_sev_raw: np.ndarray,
    pred_act_raw: np.ndarray,
    eff_stores: list[str],
    floor_map: dict[str, str],
) -> tuple[np.ndarray, np.ndarray]:
    sev_out = np.empty(len(pred_issue), dtype=object)
    act_out = np.zeros(len(pred_issue), dtype=int)
    for i in range(len(pred_issue)):
        it = str(pred_issue[i])
        if it in NON_ISSUE_TYPES:
            sev_out[i] = "low"
            act_out[i] = 0
            continue
        fl = str(floor_map.get(it, "low")).lower()
        sr = str(pred_sev_raw[i]).lower()
        sev = fl if SEVERITY_RANK.get(fl, 0) > SEVERITY_RANK.get(sr, 0) else sr
        if sev == "critical" and fl != "high":
            sev = "high"
        sev_out[i] = sev
        routable = bool(eff_stores[i]) or (it in DIGITAL_ORDER_ISSUE_TYPES)
        act_out[i] = int(pred_act_raw[i]) if routable else 0
    return sev_out, act_out


def train_and_evaluate() -> dict:
    fb = load_feedback()
    tr = load_train_labels()
    refs = load_reference_tables()
    taxonomy = refs["taxonomy"]
    stores = refs["stores"]
    floor_map = taxonomy.set_index("issue_type_id")["policy_severity_floor"].to_dict()
    localities = list(build_locality_lookup(stores).keys())

    df = tr.merge(fb, on="feedback_id", how="left")
    df["eff_store"] = infer_store_ids(df, stores)
    groups = df["text"].map(canonical_text_key).to_numpy()
    y_issue = df["issue_type_id"].to_numpy()
    y_sev = df["severity"].to_numpy()
    y_act = df["actionable"].to_numpy()

    cv = StratifiedGroupKFold(n_splits=5)

    # Compare candidate issue classifiers under identical group-safe CV
    candidates = {
        "LinearSVC_C1.0": lambda: LinearSVC(C=1.0, max_iter=5000, random_state=42),
        "LinearSVC_C0.7": lambda: LinearSVC(C=0.7, max_iter=5000, random_state=42),
        "SGDClassifier_log_loss": lambda: SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=1500, random_state=42),
    }

    # Build CV predictions cleanly per fold (fit TF-IDF inside each fold to eliminate even vocabulary leakage)
    model_scores: dict[str, dict[str, float]] = {}
    oof_dec_best = np.zeros((len(df), len(ISSUE_TYPES)), dtype=np.float32)
    oof_issue_best = np.empty(len(df), dtype=object)
    oof_sev_best = np.empty(len(df), dtype=object)
    oof_act_best = np.zeros(len(df), dtype=int)

    for cname, make_clf in candidates.items():
        oof_p = np.empty(len(df), dtype=object)
        for tr_idx, va_idx in cv.split(df, y_issue, groups):
            fu = build_feature_union(localities)
            X_tr = fu.fit_transform(df.iloc[tr_idx])
            X_va = fu.transform(df.iloc[va_idx])
            clf = make_clf()
            clf.fit(X_tr, y_issue[tr_idx])
            oof_p[va_idx] = clf.predict(X_va)
        mf1 = float(f1_score(y_issue, oof_p, labels=ISSUE_TYPES, average="macro"))
        acc = float((oof_p == y_issue).mean())
        model_scores[cname] = {"issue_macro_f1": round(mf1, 6), "accuracy": round(acc, 6)}

    # Full end-to-end leak-free OOF evaluation for chosen architecture (LinearSVC C=1.0 + stacked LinearSVC sev/act)
    for tr_idx, va_idx in cv.split(df, y_issue, groups):
        fu = build_feature_union(localities)
        X_tr = fu.fit_transform(df.iloc[tr_idx])
        X_va = fu.transform(df.iloc[va_idx])

        clf_issue = LinearSVC(C=1.0, max_iter=5000, random_state=42)
        clf_issue.fit(X_tr, y_issue[tr_idx])
        dec_tr = clf_issue.decision_function(X_tr)
        dec_va = clf_issue.decision_function(X_va)
        pred_va_issue = clf_issue.predict(X_va)

        oof_dec_best[va_idx] = dec_va
        oof_issue_best[va_idx] = pred_va_issue

        X_tr_stack = sparse.hstack([X_tr, sparse.csr_matrix(dec_tr)]).tocsr()
        X_va_stack = sparse.hstack([X_va, sparse.csr_matrix(dec_va)]).tocsr()

        clf_sev = LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, random_state=42)
        clf_sev.fit(X_tr_stack, y_sev[tr_idx])
        pred_va_sev_raw = clf_sev.predict(X_va_stack)

        clf_act = LinearSVC(C=0.5, max_iter=5000, random_state=42)
        clf_act.fit(X_tr_stack, y_act[tr_idx])
        pred_va_act_raw = clf_act.predict(X_va_stack)

        va_stores = df["eff_store"].iloc[va_idx].tolist()
        sev_post, act_post = _apply_policy_postprocessing(
            pred_va_issue, pred_va_sev_raw, pred_va_act_raw, va_stores, floor_map
        )
        oof_sev_best[va_idx] = sev_post
        oof_act_best[va_idx] = act_post

    issue_mf1 = float(f1_score(y_issue, oof_issue_best, labels=ISSUE_TYPES, average="macro"))
    sev_wf1 = float(f1_score(y_sev, oof_sev_best, labels=SEVERITIES, average="weighted"))
    act_f1 = float(f1_score(y_act, oof_act_best, pos_label=1))
    cls_score = float(W_ISSUE_MACRO_F1 * issue_mf1 + W_SEVERITY_WEIGHTED_F1 * sev_wf1 + W_ACTIONABLE_F1 * act_f1)

    esc_mask = oof_act_best == 1
    act_prec = float((y_act[esc_mask] == 1).mean()) if esc_mask.any() else 0.0
    esc_hi_mask = esc_mask & np.isin(oof_sev_best, ["high", "critical"])
    esc_hi_prec = float((y_act[esc_hi_mask] == 1).mean()) if esc_hi_mask.any() else 0.0

    per_class_rep = classification_report(
        y_issue, oof_issue_best, labels=ISSUE_TYPES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_issue, oof_issue_best, labels=ISSUE_TYPES).tolist()

    # Fit final production model on all 3,000 labelled records (using OOF decision features for stacker training
    # to avoid target overfitting on stacker inputs!)
    fu_final = build_feature_union(localities)
    X_full = fu_final.fit_transform(df)
    issue_final = LinearSVC(C=1.0, max_iter=5000, random_state=42)
    issue_final.fit(X_full, y_issue)

    X_full_stack = sparse.hstack([X_full, sparse.csr_matrix(oof_dec_best)]).tocsr()
    sev_final = LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, random_state=42)
    sev_final.fit(X_full_stack, y_sev)

    act_final = LinearSVC(C=0.5, max_iter=5000, random_state=42)
    act_final.fit(X_full_stack, y_act)

    validation_summary = {
        "cv_scheme": "5-fold StratifiedGroupKFold (grouped by canonical text, zero duplicate text leakage)",
        "n_train": int(len(df)),
        "model_family": "Word (1-2gram) + Char (3-5gram) TF-IDF + Channel/Rating/Cue Meta -> LinearSVC (stacked)",
        "candidate_comparison": model_scores,
        "oof_metrics": {
            "issue_type_macro_f1": round(issue_mf1, 6),
            "severity_weighted_f1": round(sev_wf1, 6),
            "actionable_f1": round(act_f1, 6),
            "classification_score": round(cls_score, 6),
            "escalated_precision": round(act_prec, 4),
            "escalated_high_critical_precision": round(esc_hi_prec, 4),
        },
        "per_class_report": {
            k: {m: round(float(v), 4) for m, v in vals.items()}
            for k, vals in per_class_rep.items()
            if k in ISSUE_TYPES
        },
        "confusion_matrix_labels": ISSUE_TYPES,
        "confusion_matrix": cm,
    }

    bundle = ModelBundle(
        feature_union=fu_final,
        issue_model=issue_final,
        severity_model=sev_final,
        actionable_model=act_final,
        issue_classes=list(issue_final.classes_),
        localities=localities,
        validation_summary=validation_summary,
    )

    INTERNAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    save_bundle(bundle, INTERNAL_MODELS_DIR / MODEL_FILENAME)
    save_bundle(bundle, MODELS_DIR / MODEL_FILENAME)
    (REPORTS_DIR / "validation_report.json").write_text(
        json.dumps(validation_summary, indent=2), encoding="utf-8"
    )

    # Predict ALL 39,769 feedback records
    preds = predict_dataframe(fb, bundle, taxonomy, stores)
    preds[["feedback_id", "issue_type_id", "severity", "actionable"]].to_csv(
        SUBMISSION_DIR / "R5_predictions.csv", index=False
    )
    preds.to_parquet(REPORTS_DIR / "enriched_predictions.parquet", index=False)

    print("=== Validation Summary (5-fold StratifiedGroupKFold, leak-free) ===")
    print("Candidate comparison:", json.dumps(model_scores, indent=2))
    print("Final OOF metrics:", json.dumps(validation_summary["oof_metrics"], indent=2))
    print(f"Saved model -> {INTERNAL_MODELS_DIR / MODEL_FILENAME}")
    print(f"Saved predictions -> {SUBMISSION_DIR / 'R5_predictions.csv'} ({len(preds)} rows)")
    return validation_summary


if __name__ == "__main__":
    train_and_evaluate()
