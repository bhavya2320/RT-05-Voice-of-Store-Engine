# BUILD_STATUS — R5 Voice-of-Store Engine

**Status:** COMPLETE & VERIFIED

## Completed Work
- **Phase 1 — Inspection:** Inspected `problemstatement.docx`, `prototype building guidelines.pdf`, `README.md`, `evaluate.py`, `baseline/baseline.py`, `sample_submission/`, and all 6 CSV datasets.
- **Phase 3 & 4 — Supervised ML Classifier:** Built multilingual/code-mixed text preprocessing (`FULL_CODE/classifier/preprocessing.py`), trained and benchmarked stacked `LinearSVC` + word/char TF-IDF + metadata pipeline (`FULL_CODE/classifier/train_model.py`), persisted `FULL_CODE/models/vos_classifier.joblib` (5.16 MB), and generated predictions for all 39,769 rows (`submission/R5_predictions.csv`).
- **Phase 5 — Causal Emerging-Issue Detector:** Implemented locality-aware store attribution, uncontaminated trimmed/median history, footfall-normalised Empirical Bayes peer shrinkage, trimmed chain-wide surge control, and Poisson surprisal (`FULL_CODE/detector/emerging_detector.py`, `detect.py`). Verified exact equivalence between batch and `--as-of` runs.
- **Phase 6 & 7 — Routing & Regional Briefs:** Built `FULL_CODE/routing/routing_engine.py` (5 departments, `P0`–`P3` escalation SLA, cross-channel ticket deduplication) and `FULL_CODE/reporting/regional_reports.py` (5-region summaries + one-page Markdown briefs).
- **Phase 8 & 9 — Enterprise Streamlit Dashboard:** Built `app.py`, salted PBKDF2-HMAC-SHA256 login gate (`login_page.py`), and 6 strict 3-color pages under `dashboard/pages/` with custom theme, Plotly charts, evidence drill-downs, simulated action workflow, and CSV/Markdown/JSON downloads.
- **Phase 11 & 12 — Testing & Official Evaluation:** Maintained 19 automated pytest tests (`tests/test_voice_of_store.py` + `tests/test_auth_and_ui.py`), ran `evaluate.py` on both baseline and improved submissions, and verified disguised-data rerun compatibility.

## Verification Results
- **5-fold StratifiedGroupKFold (leak-free OOF):** `issue_macro_f1 = 0.9251`, `severity_weighted_f1 = 0.9265`, `actionable_f1 = 0.9604`, `classification_score = 0.9343`.
- **Official `evaluate.py` (public train truth + `EX-1`):** `EX-1` detected `2026-05-04` (`+2 wk` lead vs `2026-05-18` naive), `lead_score = 0.6667`, `flood_factor = 1.000` (3.00 flags/week, 39/39 valid evidence), `classification_score = 0.9985` (train split), `primary_score = 0.8658` (baseline: `0.4808`).
- **Automated Tests:** `19/19 passed` (`python -X utf8 -m pytest -v`).
