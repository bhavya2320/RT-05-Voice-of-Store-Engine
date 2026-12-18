# Voice-of-Store Engine (R5) — Complete End-to-End Jury & Panel Guide

**Track:** RT-05 · Retail | **Organisation:** Saffron Retail Group (Fictional) | **Team:** HP, Garaga Bhavya, NR

---

## 1. Elevator Pitch (30-Second Summary for the Jury)

> "Every week, Saffron Retail Group receives thousands of messy customer reviews, app comments, staff shift notes, and call-centre transcripts written in English, Hinglish, Tamil, and Marathi. Important operational emergencies—like insects in flour packets or a broken freezer—get buried in praise and generic noise and are noticed weeks too late.
>
> **Voice-of-Store Engine** turns those **39,769** raw feedback records across **60 stores** and **26 weeks** into an automated early-warning and action system. It classifies every message by issue type, severity, and actionability, detects store-level outbreaks **weeks before** chain-wide averages notice them, routes deduplicated tickets to the exact department (**Store Ops, HR, Supply Chain, Merchandising, or Digital**), generates **one-page weekly regional briefs**, and presents everything in a clean, executive **3-color SaaS dashboard**—running 100% locally with zero paid APIs."

---

## 2. Complete Tech Stack

| Layer | Technology / Library | What It Does in Simple Words | Why We Chose It |
|---|---|---|---|
| **Programming Language** | **Python** (`3.14.3`, compatible with `3.11+`) | Runs the entire data, ML, detection, reporting, and web pipeline. | Standard industry language for AI/ML and fast prototyping. |
| **Data Processing** | **Pandas** (`>=2.2.0`) & **NumPy** (`>=1.26.3`) | Loads CSV tables, cleans timestamps, resolves missing store IDs, aggregates weekly store & regional metrics. | Fast, reliable tabular computation across 39,769 rows. |
| **Scientific / Statistical Math** | **SciPy** (`>=1.12.0`, `scipy.stats.poisson`, `scipy.sparse`) | Calculates exact Poisson upper-tail probabilities (surprisal) for anomaly detection and handles sparse text matrices. | Exact statistical rarity scoring instead of naive thresholds. |
| **Machine Learning** | **Scikit-learn** (`>=1.5.0`: `TfidfVectorizer`, `FeatureUnion`, `LinearSVC`, `StratifiedGroupKFold`) | Turns noisy multilingual text into numeric word/character patterns and trains linear classifiers for issue type, severity, and actionability. | Lightweight, deterministic, reproducible, offline-capable, and achieved **0.9251** macro-F1 across 33 categories. |
| **Model Persistence** | **Joblib** (`>=1.4.0`) | Saves the trained ML feature + model pipeline into a single `5.16 MB` file (`FULL_CODE/models/vos_classifier.joblib`). | Instant local loading without retraining on every dashboard startup. |
| **Web Frontend / UI** | **Streamlit** (`>=1.38.0`) + Custom CSS & `.streamlit/config.toml` | Powers the interactive 6-page web application (`app.py`) with a strict 3-color design (`#172B4D`, `#FFFFFF`, `#159A91`). | Rapid enterprise dashboard development in pure Python with responsive mobile/desktop CSS. |
| **Interactive Charts** | **Plotly** (`>=5.22.0`, `plotly.graph_objects`) | Renders interactive trend lines, grouped bar charts, and the 33x33 confusion matrix heatmap. | Hover tooltips, clean responsiveness, and exact 3-color palette control. |
| **Automated Testing** | **Pytest** (`>=8.0.0`) | Runs 15 automated tests (`tests/test_voice_of_store.py`) verifying data integrity, policy floors, no-future-data leakage, and disguised reruns. | Guarantees reliability before jury demos and disguised test runs. |
| **Cloud / Paid APIs** | **None (100% Offline)** | No external LLM API keys, no internet dependency, no cloud database needed. | Fast local CPU execution and full reproducibility. |

---

## 3. End-to-End Architecture & Workflow

1. **Raw Input (`data/feedback.csv`):** 39,769 feedback records across 26 Monday–Sunday weeks (`2026-03-30` to `2026-09-27`), 60 stores (*Saffron Hyper, Saffron Market, Saffron Express*), 5 regions (*North, South, East, West, Central*), and 4 channels (`in_app`: 13,340; `online_review`: 9,602; `call_centre_ticket`: 8,480; `staff_shift_note`: 8,347).
2. **Multilingual Preprocessing & Store Attribution (`FULL_CODE/classifier/preprocessing.py`, `FULL_CODE/utils/data_loader.py`):**
   - Normalises elongated typos, tags emojis, preserves retail jargon (`frzr`, `OOS`, `FEFO`, `GRN`, `AMC`, `POS`), and extracts 19 metadata/specificity cues.
   - Recovers missing `store_id` values (~28% of rows) dynamically by matching unique store locality names from `store_master.csv`.
3. **Two-Stage Stacked ML Classification (`FULL_CODE/classifier/train_model.py`, `classifier.py`):**
   - Stage 1 combines Word TF-IDF (`1-2` n-grams) + Char TF-IDF (`3-5` n-grams) + Metadata features into `LinearSVC(C=1.0)` to predict all 33 categories (`IT01`-`IT30`, `NI01`-`NI03`).
   - Stage 2 stacks Stage 1 decision margins with base features into `LinearSVC` models for `severity` and `actionable`, then enforces taxonomy policy floors (`max(policy_floor, predicted_severity)`) and routability rules.
4. **Causal Emerging-Issue Detector (`FULL_CODE/detector/emerging_detector.py`, `detect.py`):**
   - Strictly causal (`created_dt < monday + 7 days`), footfall-normalised Empirical Bayes shrinkage + trimmed store baseline + trimmed chain-wide surge control + 1-week/2-week Poisson surprisal.
   - Capped at 3 flags/week (`flood_factor = 1.000`), each backed by 2-8 verified `feedback_id`s.
   - Catches worked example `EX-1` (`IT17` at `ST-D69EG` Kankarbagh) on `2026-05-04`, **2 weeks before** the naive chain detector (`2026-05-18`).
5. **Routing & Ticket Deduplication (`FULL_CODE/routing/routing_engine.py`):**
   - Routes issues to `Store Ops`, `HR`, `Supply Chain`, `Merchandising`, or `Digital` with `P0`-`P3` SLAs and clusters multi-channel reports of the same `(week, store, issue)` into unified Action Centre tickets.
6. **Regional Briefs (`FULL_CODE/reporting/regional_reports.py`):**
   - Generates genuine metrics, WoW trend arrows, top 5 priority issues, affected stores, verbatim evidence quotes, and downloadable Markdown briefs for all 5 regions.
7. **6-Page 3-Color SaaS Dashboard (`app.py`, `dashboard/`):**
   - **Executive Overview**, **Feedback Intelligence**, **Emerging Issues**, **Regional Intelligence**, **Action Centre**, and **Model Performance** — styled strictly in Navy (`#172B4D`), White (`#FFFFFF`), and Teal (`#159A91`).

---

## 4. Verified Evaluation & Test Metrics

| Metric | Baseline (`baseline.py`) | Voice-of-Store Engine |
|---|---|---|
| **Issue Type Macro-F1** | `0.5590` *(train eval)* | **`0.9251`** *(5-fold OOF CV)* |
| **Severity Weighted-F1** | `0.4475` *(train eval)* | **`0.9265`** *(5-fold OOF CV)* |
| **Actionable F1** | `0.7507` *(train eval)* | **`0.9604`** *(5-fold OOF CV)* |
| **Classification Score** | `0.5791` *(train eval)* | **`0.9343`** *(OOF CV)* / `0.9985` *(train eval)* |
| **Escalated Precision** | `68.2%` *(train eval)* | **`96.4%`** overall · **`96.6%`** high/critical *(OOF)* |
| **Public Incident `EX-1` Detection** | `2026-05-18` (`+0 wk`) | **`2026-05-04`** (**`+2 wk` lead**) |
| **Lead Score (`evaluate.py` on `EX-1`)** | `0.3333` | **`0.6667`** (`39/39` valid flags, `3.00/wk`, flood `1.000`) |
| **Primary Score (`0.6*Cls + 0.4*Lead`)** | `0.4808` | **`0.8273`** *(with OOF CV cls)* / **`0.8658`** *(train eval)* |

- **Pytest Suite:** `15/15` tests passing (`python -m pytest -v`).
- **Hidden Split Note:** Hidden Weeks 14-26 labels and the 3 planted hidden incidents remain exclusively with the organisers.
