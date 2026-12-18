# R5 — Turning Store Chatter Into Action: The Voice-of-Store Engine

**Track:** RT-05 Retail · ZENITH ’26 (TalentAP Mega Hackathon 2026)  
**Organisation:** Saffron Retail Group *(fictional Indian grocery & general-merchandise chain)*  
**Team:** HP, Garaga Bhavya, NR

---

## 1. Project Overview & RT-05 Problem Statement

Saffron Retail Group operates **60 retail stores** across three store formats (*Saffron Hyper*, *Saffron Market*, and *Saffron Express*) spanning **5 geographic regions** (*North*, *South*, *East*, *West*, *Central*) alongside an e-commerce website and mobile app (`saffronretail.example`).

Head office receives **39,769 unstructured feedback records** across **26 Monday–Sunday weeks** (`2026-03-30` to `2026-09-27`) from four distinct channels (`online_review`, `in_app`, `staff_shift_note`, `call_centre_ticket`). Critical operational issues—such as product contamination (`IT17`), undeclared allergens (`IT18`), freezer/cold-chain failures (`IT10`), hygiene hazards (`IT06`), and staff misconduct (`IT04`)—risk being buried inside noisy praise, complaints, shorthand staff jargon, and code-mixed regional text until they escalate chain-wide.

The **RT-05 Voice-of-Store Engine** solves this end-to-end by:
1. Classifying all 39,769 records into all **33 taxonomy categories** (`IT01`–`IT30`, `NI01`–`NI03`), **4 severity tiers** (`low`, `medium`, `high`, `critical`) with mandatory policy floors, and **binary actionable routing flags** (`0`/`1`).
2. Detecting localized store-level emerging outbreaks **causally week-by-week** (zero future-data leakage) with store footfall normalization and verified `>= 2` evidence ID citations per flag.
3. De-duplicating multi-channel complaints per `(week, store, issue_type_id)` into prioritised **Action Centre** SLA tickets (`P0`–`P3`) mapped to the 5 owning departments.
4. Generating evidence-backed **one-page weekly regional management briefs** for all 5 regions.
5. Presenting operational intelligence inside an authenticated **6-page enterprise Streamlit dashboard**.

---

## 2. Business Problem & Proposed Solution

| Operational Challenge in Raw Store Chatter | Engineering Solution in Voice-of-Store Engine |
|---|---|
| **Noisy multilingual & jargon-heavy text** (English, Hinglish, transliterated Tamil/Marathi, `[inaudible]`, typos, emojis, `frzr`, `OOS`, `FEFO`, `GRN`, `AMC`, `POS`) | Jargon-preserving text normalization + stacked Word (1–2 n-gram) & Character `char_wb` (3–5 n-gram) TF-IDF + 19 channel/specificity metadata cues (`LinearSVC`) |
| **Missing `store_id` on 27.7% of records** (`10,999 / 39,769` online reviews, app comments, call tickets) | Dynamic longest-first locality matching against `store_master.csv` store names (`Saffron <Format> <Locality>`) matching the official `evaluate.py` rule |
| **Rare categories & severe safety risks buried in volume** | Leak-free 5-fold `StratifiedGroupKFold` training + mandatory `max(policy_floor, impact)` severity floor & actionable gate (`IT01`–`IT30` + specificity + routability) |
| **Large Hyper stores dwarf small Express stores in raw counts** | Weekly store-footfall normalization + Empirical Bayes shrinkage toward peer rates + trimmed chain-surge control + Poisson upper-tail surprisal (`-log10(p)`) |
| **Duplicate multi-channel complaints create ticket noise** | Cross-channel aggregation into unified `ACT-*` tickets with `P0`–`P3` SLA escalation and responsible department ownership |

---

## 3. Key Features & Capabilities

- **33-Class Multilingual ML Classifier (`FULL_CODE/classifier/`):** Predicts `issue_type_id`, `severity`, `actionable`, and calibrated confidence scores across all 39,769 feedback records offline on CPU.
- **Causal Emerging-Issue Detector (`FULL_CODE/detector/`):** Enforces a strict `created_dt < monday + 7 days` causal cutoff per week, supports `--feedback / --as-of / --out` live reruns on disguised datasets, stays within the 3.00 flags/week budget (`flood_factor = 1.000`), and cites `>= 2` verified evidence feedback IDs per flag.
- **Department Routing & Deduplication (`FULL_CODE/routing/`):** Maps every operational ticket to `Store Ops`, `HR`, `Supply Chain`, `Merchandising`, or `Digital` with `P0` (2h SLA) through `P3` (weekly digest) rules.
- **Regional Intelligence & Weekly Briefs (`FULL_CODE/reporting/`):** Computes KPIs, top-5 impact-weighted issues, week-over-week trend arrows (`↑`/`↓`/`→`), affected store tables, verbatim evidence quotes, and downloadable `.md` management briefs per region.
- **Enterprise 6-Page Dashboard (`app.py`, `dashboard/`):** Authenticated UI (salted PBKDF2-HMAC-SHA256) with strict 3-color design (`#172B4D`, `#FFFFFF`, `#159A91`), interactive Plotly visualizations, CSV/Markdown/JSON exports, and controlled local evaluation triggers.

---

## 4. System Architecture

```mermaid
flowchart TB
    subgraph Data["Supplied Reference & Stream Data (data/)"]
        FB["feedback.csv (39,769 rows)"]
        TR["feedback_labels_train.csv (3,000 rows, W1-W13)"]
        TAX["issue_taxonomy.csv (33 categories)"]
        SM["store_master.csv (60 stores, 5 regions)"]
        WC["week_calendar.csv (26 weeks)"]
    end

    subgraph ML["Supervised ML Pipeline (FULL_CODE/classifier/)"]
        PREP["preprocessing.py\nWord + Char Normalization + 19 Meta Cues"]
        TRAIN["train_model.py\n5-Fold StratifiedGroupKFold (Text-Grouped)"]
        BUNDLE["vos_classifier.joblib\nStacked LinearSVC Models"]
        INF["classifier.py\nPredictions + Policy Floor + Routability Gate"]
    end

    subgraph Det["Causal Detection & Routing (FULL_CODE/)"]
        EDET["detector/emerging_detector.py\nFootfall EB + Poisson Surprisal"]
        DCLI["detector/detect.py\n--feedback / --as-of / --out CLI"]
        ROUTE["routing/routing_engine.py\nDept Routing + P0-P3 SLA + Deduplication"]
        REP["reporting/regional_reports.py\n5-Region Summaries + Weekly Briefs"]
    end

    subgraph UI["Authenticated Dashboard (app.py + dashboard/)"]
        AUTH["auth/auth.py\nPBKDF2-HMAC-SHA256 Gate"]
        PAGES["6 Interactive Streamlit Pages\nExecutive | Feedback | Emerging | Regional | Action | Model"]
    end

    subgraph Out["Official Submission Outputs (submission/)"]
        PCSV["R5_predictions.csv (39,769 rows)"]
        FCSV["R5_emerging_flags.csv (78 causal flags)"]
        CMD["detector_cmd.txt"]
    end

    TR --> TRAIN
    FB --> TRAIN
    TAX --> TRAIN
    SM --> TRAIN
    TRAIN --> BUNDLE
    BUNDLE --> INF
    FB --> INF
    INF --> PCSV
    INF --> EDET
    SM --> EDET
    TAX --> EDET
    WC --> DCLI
    EDET --> DCLI
    DCLI --> FCSV
    INF --> ROUTE
    FCSV --> ROUTE
    ROUTE --> REP
    AUTH --> PAGES
    ROUTE --> PAGES
    REP --> PAGES
```

---

## 5. End-to-End Data-Flow Diagram

```mermaid
flowchart LR
    A["1. Raw Feedback Record\n(channel, created_at, store_id, rating, text)"] --> B["2. Locality Resolution\nExplicit store_id OR unique store locality substring"]
    A --> C["3. Feature Union\nWord TF-IDF (1-2g) + Char_wb TF-IDF (3-5g) + 19 Meta Cues"]
    C --> D["4. Stage 1: Issue Classifier\n1-vs-Rest LinearSVC -> IT01..IT30, NI01..NI03"]
    D --> E["5. Stage 2: Stacked Classifiers\nBase X + Decision Margins -> Severity & Actionable"]
    B --> F["6. Policy & Routability Post-Processing\nSeverity = max(floor, impact)\nActionable = issue & specific & (store or IT23-IT29)"]
    E --> F
    F --> G["7. Causal Week-w Filtering\ncreated_dt < monday_w + 7 days"]
    G --> H["8. Store Spike Detection\nMedian/Trimmed History + Peer EB + Chain Surge Control"]
    H --> I["9. Evidence & Budget Gate\n>=2 store-week-issue IDs, top 3/week -> R5_emerging_flags.csv"]
    F --> J["10. Deduplicated Tickets & Regional Briefs\nAction Centre Queue + 5 Regional Markdown Briefs"]
```

---

## 6. Actual Repository Structure

```text
voice-of-store-enginee/
├── app.py                              # Authenticated Streamlit dashboard entrypoint
├── evaluate.py                         # Official TalentAP R5 scorer (unmodified)
├── requirements.txt                    # Runtime & test Python dependencies
├── README.md                           # Project technical documentation
├── BUILD_STATUS.md                     # Build phase completion log
├── .gitignore                          # Excludes data/, /models/, .env, .vos_auth.json, secrets.toml, *.zip
│
├── .streamlit/
│   ├── config.toml                     # Light 3-color theme (#172B4D, #FFFFFF, #159A91)
│   └── secrets.toml.example            # Template for optional Streamlit [auth] configuration
│
├── data/                               # Supplied hackathon datasets (excluded from git)
│   ├── feedback.csv
│   ├── feedback_labels_train.csv
│   ├── emerging_incidents_train.csv
│   ├── issue_taxonomy.csv
│   ├── store_master.csv
│   └── week_calendar.csv
│
├── FULL_CODE/
│   ├── analytics/
│   │   └── metrics.py                  # Executive KPIs, regional health table, report loaders
│   ├── auth/
│   │   ├── auth.py                     # Salted PBKDF2-HMAC-SHA256 verification & config loader
│   │   └── setup_admin.py              # CLI utility to create hashed admin accounts
│   ├── classifier/
│   │   ├── preprocessing.py            # Multilingual normalization & MetaFeatureExtractor
│   │   ├── train_model.py              # 5-fold StratifiedGroupKFold training & prediction export
│   │   └── classifier.py               # ModelBundle I/O, margin confidence & policy post-processing
│   ├── detector/
│   │   ├── emerging_detector.py        # Causal footfall-normalised Empirical Bayes Poisson detector
│   │   └── detect.py                   # Official --feedback / --as-of / --out CLI runner
│   ├── models/
│   │   └── vos_classifier.joblib       # Trained ML pipeline bundle (5,155,006 bytes)
│   ├── reporting/
│   │   └── regional_reports.py         # 5-region weekly aggregation & Markdown brief generator
│   ├── routing/
│   │   └── routing_engine.py           # Owning department mapping, P0-P3 SLA & ticket deduplication
│   └── utils/
│       ├── config.py                   # Repository paths, taxonomy sets, official scoring weights
│       └── data_loader.py              # Dynamic folder resolution & locality store attribution
│
├── dashboard/
│   ├── components/ui.py                # Reusable header, KPI cards, badges, quote boxes, footer
│   ├── pages/
│   │   ├── login_page.py               # Bordered login card & first-run admin setup
│   │   ├── executive_overview.py       # Page 1: Executive Overview
│   │   ├── feedback_intelligence.py    # Page 2: Feedback Intelligence
│   │   ├── emerging_issues.py          # Page 3: Emerging Issues
│   │   ├── regional_intelligence.py    # Page 4: Regional Intelligence
│   │   ├── action_centre.py            # Page 5: Action Centre
│   │   └── model_performance.py        # Page 6: Model Performance
│   └── styles/theme.py                 # Strict 3-color CSS & Plotly chart theme
│
├── models/
│   └── vos_classifier.joblib           # Local model copy (gitignored; synced with FULL_CODE/models/)
│
├── reports/
│   ├── enriched_predictions.parquet    # Cached full-stream enriched predictions (39,769 rows)
│   ├── validation_report.json          # Leak-free 5-fold OOF CV metrics & 33x33 confusion matrix
│   ├── baseline_train_score.json       # Official evaluate.py output on baseline.py
│   └── eval_train_score.json           # Official evaluate.py output on Voice-of-Store submission
│
├── submission/
│   ├── R5_predictions.csv              # 39,769 predictions covering all feedback_ids
│   ├── R5_emerging_flags.csv           # 78 causal store-level emerging flags (26 weeks x 3/wk)
│   └── detector_cmd.txt                # Official single-line rerun template
│
└── tests/
    ├── test_auth_and_ui.py             # Auth hashing, 3-color audit, login layout, 6-page navigation & logout
    └── test_voice_of_store.py          # 15 core data, schema, floor, causal no-leakage & CLI rerun tests
```

---

## 7. Dataset Description & Dev / Test Split

| File | Rows | Details |
|---|---|---|
| `data/feedback.csv` | **39,769** | 26 Monday–Sunday weeks (`2026-03-30` to `2026-09-27`). Channels: `in_app` (13,340), `online_review` (9,602), `call_centre_ticket` (8,480), `staff_shift_note` (8,347). Explicit `store_id` missing on **10,999** rows (**27.7%**); `rating` missing on **17,212** rows. |
| `data/feedback_labels_train.csv` | **3,000** | Public labels strictly from **Weeks 1–13 (`train`)** (`2026-03-30` to `2026-06-28`). Rare classes were oversampled by organisers so all 33 classes have **37 to 214** training examples (`low`: 1,696, `medium`: 743, `high`: 520, `critical`: 41; `actionable=1`: 1,776, `0`: 1,224). |
| `data/emerging_incidents_train.csv` | **1** | Public worked example `EX-1`: store `ST-D69EG` (`Saffron Market Kankarbagh`), issue `IT17`, onset `2026-04-27`, naive detection `2026-05-18`, last week `2026-06-08`. |
| `data/issue_taxonomy.csv` | **33** | 30 operational issues (`IT01`–`IT30`) + 3 non-issues (`NI01`–`NI03`), owning function, `policy_severity_floor`, `is_actionable_category`. |
| `data/store_master.csv` | **60** | `South` (14), `North` (13), `West` (13), `Central` (11), `East` (9). Formats: `Saffron Market` (26), `Saffron Express` (20), `Saffron Hyper` (14). Weekly footfall ranges from **2,900** to **62,500** (median **12,875**). |
| `data/week_calendar.csv` | **26** | Weeks `1–13` labelled `train`; Weeks `14–26` (`2026-06-29` to `2026-09-27`) labelled `test`. |

**Dev/Test Compliance:**
- Model training (`train_model.py`) trains **exclusively** on the 3,000 records joined to `data/feedback_labels_train.csv` (all 3,000 belong to `train` weeks 1–13).
- Hidden test labels (`~4,000` records in Weeks 14–26) and the **3 planted hidden emerging incidents** are unavailable and never referenced.
- Cross-validation uses **5-fold `StratifiedGroupKFold` grouped by `canonical_text_key(text)`**, fitting TF-IDF vocabularies strictly inside each training fold so duplicate text strings never leak across train/validation splits.

---

## 8. Data Preprocessing & Feature Engineering

Implemented in `FULL_CODE/classifier/preprocessing.py`:
- **`normalize_text()`**:
  - Preserves critical operational acronyms (`frzr`, `oos`, `fefo`, `grn`, `amc`, `pos`, `f&v`, `sm`) and appends expanded tokens alongside original tokens (`frzr` → appends `freezer`, `oos` → appends `out of stock`, etc.).
  - Replaces redaction/URL tokens (`[redacted]`, `[phone]`, `[inaudible]`) with normalized marker tokens (`__redacted__`, `__phone__`, `__inaudible__`, `__url__`).
  - Collapses excessive letter elongations (3+ identical chars → 2 chars) without stripping Hinglish, Tamil, or Marathi vocabulary.
  - Emits sentiment/emphasis cue markers (`__pos_emoji__`, `__neg_emoji__`, `__exclaim__`, `__question__`, `__allcaps__`).
- **`MetaFeatureExtractor` (19 sparse numeric features)**:
  - 4 channel one-hot indicators (`online_review`, `in_app`, `staff_shift_note`, `call_centre_ticket`).
  - Star-rating presence and centered normalized rating (`(rating - 3) / 2`).
  - Character length (`log1p`), word count (`log1p`), and uppercase shout ratio.
  - Store routability signals: explicit `store_id` flag, locality-matched flag, combined routable-store indicator.
  - Positive/negative emoji intensities plus regex cue indicators for time mentions, physical store locations, order/bill/rupee specificity references, critical harm phrases (injury, illness, hospitalization, undeclared allergen, assault), high-impact modifiers (`repeatedly`, `baar baar`, `urgent`), and minor modifiers.

---

## 9. ML Methodology, Algorithms & Training Process

Implemented in `FULL_CODE/classifier/train_model.py` and `classifier.py`:

1. **Feature Representation (`build_feature_union`)**:
   - **Word TF-IDF (`TextNormalizer` with `__ch_<channel>__` prefix):** `ngram_range=(1, 2)`, `min_df=2`, `max_features=45000`, `sublinear_tf=True`.
   - **Character TF-IDF (`char_wb`):** `ngram_range=(3, 5)`, `min_df=3`, `max_features=55000`, `sublinear_tf=True` (robust to Hinglish/Tamil/Marathi transliteration variants and spelling typos).
   - **Metadata Union:** Concatenated with the 19 `MetaFeatureExtractor` cues.
2. **Candidate Benchmarking (5-Fold `StratifiedGroupKFold`, text-grouped):**
   - `LinearSVC(C=1.0)`: **0.9251** Issue Macro-F1, **0.9370** Accuracy *(selected for sharper margin calibration on downstream stackers)*.
   - `LinearSVC(C=0.7)`: **0.9269** Issue Macro-F1, **0.9373** Accuracy.
   - `SGDClassifier(loss="log_loss")`: **0.8500** Issue Macro-F1, **0.8737** Accuracy.
3. **Two-Stage Stacked Architecture:**
   - **Stage 1:** Multi-class one-vs-rest `LinearSVC(C=1.0, max_iter=5000, random_state=42)` predicts `issue_type_id` (33 classes) and outputs raw decision margins (`(n, 33)`).
   - **Stage 2:** Stacked matrix `[X_base | decision_margins]` trains `LinearSVC(C=0.5, class_weight="balanced")` for 4-class `severity` (handling rare `critical` class imbalance) and `LinearSVC(C=0.5)` for binary `actionable`. During final full-data training, Stage 2 stackers train on out-of-fold Stage 1 margins (`oof_dec_best`) rather than in-sample Stage 1 margins to prevent target overfitting.
4. **Confidence Calibration:** Top-1 margin and Top-1 vs Top-2 margin separation are mapped via clipped logistic blending into `[0.01, 0.999]`.

---

## 10. Emerging-Issue Detection Methodology & Evidence Logic

Implemented in `FULL_CODE/detector/emerging_detector.py` and `FULL_CODE/detector/detect.py`:

1. **Strict Causal Cutoff:** In `--as-of YYYY-MM-DD` mode, `detect.py` normalizes the date to Monday of that week and filters `fb[fb["created_dt"] < monday + 7 days]` before any inference or aggregation. Flags emitted at week `w` depend only on weeks `0..w`.
2. **Locality Store Attribution (`infer_store_ids`):** Records missing `store_id` are matched case-insensitively against unique locality substrings extracted from `store_master.csv` (`store_name.split(" ", 2)[2]`), matching longest names first.
3. **Footfall-Normalised Empirical Bayes Expectation:**
   - Each store’s `avg_weekly_footfall` is normalized relative to the chain median (clipped to `[0.35, 3.0]`).
   - Chain peer rate `peer_rate_hist` is pooled over the preceding `[max(0, wi-8) .. wi-1]` weeks.
   - Store-specific historical rate blends `0.5 * median(s_hist) + 0.5 * trimmed_mean(s_hist)` (dropping the single highest historical week so an early onset ramp-up does not inflate its own baseline), then shrinks toward `peer_exp = peer_rate_hist * ff_norm[si]` with shrinkage weight `hist_len / (hist_len + 3.0)`.
4. **Chain-Wide Surge Control:** Computes `trimmed_cur_sum` (excluding the top-2 stores) divided by trimmed historical weekly average (clipped `[1.0, 4.0]`) to scale expected counts upward during chain-wide/seasonal waves and avoid false alerts.
5. **Poisson Upper-Tail Surprisal & Robust Z-Score:**
   - Evaluates exact 1-week Poisson upper-tail surprisal `-log10(poisson.sf(k - 1, expected))`, plus a 2-week cumulative momentum signal (`0.75 * surp_2wk` when consecutive weeks sustain elevation).
   - Computes `robust_z = (k - expected) / max(1.4826 * MAD, sqrt(max(base_lambda, 0.25)), 0.5)`.
   - Gates candidates with `k >= expected * 1.8`, `robust_z >= 2.0`, `surprisal >= 2.4`, classifier `mean_conf >= 0.50`, and extra strict confirmation for 2-count spikes (`expected <= 0.20`, `mean_conf >= 0.65`, `act_cnt >= 1`).
6. **Budget & Evidence Enforcement:** Candidates are ranked by priority score (incorporating cross-channel corroboration, policy floor, momentum, and 2-week repeat cooldown) and capped at **3 flags/week** (`flood_factor = 1.000`). Up to 8 highest-confidence feedback IDs belonging to that exact `(week, store, issue_type_id)` cell are joined with `;` (minimum 2 required).
7. **Deterministic Reruns & Dynamic Reference Loading:** `resolve_data_dir(feedback_path)` loads all reference CSVs from the `--feedback` parent folder so disguised jury datasets with renamed store/feedback IDs and shifted dates run without code edits.

---

## 11. Severity, Actionability & Department Routing

### Mandatory Policy Floors & Severity Logic
Implemented identically in `train_model.py` and `classifier.py`:
- Non-issues (`NI01`–`NI03`) are locked to `severity = "low"` and `actionable = 0`.
- Operational categories (`IT01`–`IT30`) enforce `severity = max(policy_severity_floor, model_predicted_severity)`:
  - `IT04`, `IT06`, `IT08`, `IT10`, `IT16`, `IT17`, `IT18`: minimum `high`.
  - `IT27` (Payment failure / money debited): minimum `medium`.
  - `critical` is permitted only on high-floor safety/harm categories (`policy_severity_floor == "high"`).

### Actionability Rule
`actionable = 1` only if all hold:
1. Category is operational (`IT01`–`IT30`),
2. Record is routable (`effective_store_id != ""` via explicit ID or locality match, **or** digital/online issue `IT23`–`IT29`), and
3. Stage-2 `actionable_model` predicts specific actionable detail (`1`).

### Owning Departments & Escalation SLA (`FULL_CODE/routing/routing_engine.py`)
- **Departments (`data/issue_taxonomy.csv`):** `Store Ops` (11 types), `Merchandising` (6 types), `Supply Chain` (5 types), `HR` (4 types), `Digital` (4 types).
- **Escalation Tiers:**
  - `P0` (**Immediate, 2h SLA**): `severity == "critical"` OR emerging store flag on high/critical severity → Regional Director + Dept Head + Store Manager.
  - `P1` (**Urgent, 24h SLA**): `severity == "high"` OR standard emerging store flag → Dept Lead + Store Manager.
  - `P2` (**Standard, 48–72h SLA**): `severity == "medium"` & `actionable == 1` → Owning Department Queue.
  - `P3` (**Weekly Digest**): `severity == "low"` & `actionable == 1`.
  - `Monitor`: `actionable == 0` (tracked in analytics without creating tickets).
- **Stretch Goal (Cross-Channel Deduplication):** `deduplicate_action_tickets()` merges multiple feedback channels reporting the same `(week_start, group_store, issue_type_id)` into one `ACT-*` ticket retaining combined channel list, maximum severity, report count, and up to 6 evidence IDs.

---

## 12. Regional Intelligence & Reporting

Implemented in `FULL_CODE/reporting/regional_reports.py`:
- Covers all 5 official regions (`North`, `South`, `East`, `West`, `Central`).
- Per region and week (or 26-week aggregate), computes: total/actionable/non-actionable/high-critical counts, week-over-week trend arrows (`↑` for `>= +15%`, `↓` for `<= -15%`, `→` otherwise), issue & severity & department distributions, top 5 operational issues ranked by severity-weighted impact score with verbatim quotes, affected stores table, and emerging store alerts.
- `format_regional_brief_markdown()` renders an executive-ready one-page Markdown brief for download or display.

---

## 13. All Six Dashboard Pages

Protected behind `dashboard/pages/login_page.py` inside a clean strict 3-color UI (`#172B4D`, `#FFFFFF`, `#159A91`):

1. **Executive Overview:** Real KPIs across 39,769 records (`6,368` high/critical alerts, `78` emerging incidents, `56.2%` actionable rate), weekly trend lines, severity breakdown, channel distribution, top 5 issues, and 5-region health table.
2. **Feedback Intelligence:** Text/ID search + category, severity, actionability, region, store, and channel filters; paginated table (`50/page`), CSV export, and single-record inspection card showing original text, locality attribution, model confidence, and policy floor rationale.
3. **Emerging Issues:** Emerging alert KPIs, causal methodology accordion, weekly stacked timeline, sortable alert table, CSV download, and per-incident drill-down displaying evidence quotes and recommended department action.
4. **Regional Intelligence:** All-5-region bar comparison + health matrix, per-region KPI snapshot with WoW trend arrows, issue/department/trend charts, affected stores table, top-5 issue expanders, and downloadable `.md` Weekly Regional Report.
5. **Action Centre:** Department routing matrix (`Store Ops`, `HR`, `Supply Chain`, `Merchandising`, `Digital`), priority/department/severity/status filters, deduplicated `ACT-*` ticket queue, Escalation Policy reference, CSV export, and simulated in-session status update control.
6. **Model Performance:** Leak-free OOF validation metrics, candidate model benchmark table, Baseline vs Voice-of-Store comparison, 33-class OOF F1 & confusion matrix heatmap, artifact downloads, and local buttons to rerun `detect.py` or `evaluate.py`.

---

## 14. Complete Technology Stack

- **Language:** Python 3.14 (compatible with Python `>= 3.11`)
- **Data & Scientific Stack:** `numpy>=1.26.3`, `pandas>=2.2.0`, `pyarrow>=15.0.0`, `scipy>=1.12.0`
- **Machine Learning & Persistence:** `scikit-learn>=1.5.0`, `joblib>=1.4.0`
- **Web Dashboard & Visualization:** `streamlit>=1.38.0`, `plotly>=5.22.0`
- **Security & Testing:** Standard-library `hashlib.pbkdf2_hmac` / `hmac` (PBKDF2-HMAC-SHA256), `pytest>=8.0.0`
- **Execution Mode:** 100% local CPU, zero paid API keys, zero internet calls required.

---

## 15. Installation & Environment Setup

```bash
# 1. Create and activate virtual environment (recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

Verify all 6 supplied CSV files (`feedback.csv`, `feedback_labels_train.csv`, `emerging_incidents_train.csv`, `issue_taxonomy.csv`, `store_master.csv`, `week_calendar.csv`) exist inside `data/`.

---

## 16. Exact Execution Commands

```bash
# 1. Train the 33-class classifier, export validation report & generate R5_predictions.csv (39,769 rows)
python FULL_CODE/classifier/train_model.py

# 2. Run the causal emerging-issue detector across all 26 weeks -> R5_emerging_flags.csv & detector_cmd.txt
python FULL_CODE/detector/detect.py

# 3. Run the official single-week causal CLI on any dataset / disguised copy
python FULL_CODE/detector/detect.py --feedback data/feedback.csv --as-of 2026-05-04 --out week_flags.csv

# 4. Run the official evaluator on public training truth + EX-1 worked example
python evaluate.py --submission submission/R5_predictions.csv --truth data/feedback_labels_train.csv --out reports/eval_train_score.json

# 5. Run the automated test suite
python -m pytest -v

# 6. Launch the interactive dashboard
streamlit run app.py
```

---

## 17. Official Submission Files & Schemas

| File | Coverage | Exact Schema |
|---|---|---|
| `submission/R5_predictions.csv` | **39,769 rows** (100% of `feedback.csv`, zero duplicates, all 33 classes `IT01`–`IT30`, `NI01`–`NI03`) | `feedback_id,issue_type_id,severity,actionable` |
| `submission/R5_emerging_flags.csv` | **78 rows** (`39` in W1–W13 + `39` in W14–W26 = `3.00/week`; unique `(week, store, issue)`; `0.5344 <= confidence <= 0.9839`; `0` rejected) | `as_of_week_start,store_id,issue_type_id,confidence,evidence_feedback_ids` |
| `submission/detector_cmd.txt` | **1 line** using official placeholders executed from project root | `python FULL_CODE/detector/detect.py --feedback {feedback} --as-of {asof} --out {out}` |

---

## 18. Evaluator Instructions & Actual Observed Results

Run directly with official `evaluate.py`:

```bash
python evaluate.py --submission submission/R5_predictions.csv --truth data/feedback_labels_train.csv --out reports/eval_train_score.json
```

| Evaluation Metric | Baseline (`baseline.py`) | Voice-of-Store (5-Fold OOF CV) | Voice-of-Store (`evaluate.py` on Public Train) |
|---|---|---|---|
| **Issue Type Macro-F1 (×0.50)** | 0.5590 | **0.9251** | 1.0000 *(train split fit)* |
| **Severity Weighted-F1 (×0.25)** | 0.4475 | **0.9265** | 0.9960 *(train split fit)* |
| **Actionable F1 (×0.25)** | 0.7507 | **0.9604** | 0.9980 *(train split fit)* |
| **Classification Score** | 0.5791 | **0.9343** | 0.9985 *(train split fit)* |
| **Escalated Actionable Precision** | 68.2% (`2,175`) | **96.4%** | 99.7% (`1,781` escalated) |
| **Escalated High/Crit Precision** | 76.9% (`337`) | **96.6%** | 99.8% (`451` escalated) |
| **EX-1 (`ST-D69EG`, `IT17`) Detect Week** | `2026-05-18` (`+0 wk`) | — | **`2026-05-04` (`+2 wk lead` vs naive `2026-05-18`)** |
| **Lead Score (`EX-1`, flood factor `1.000`)** | 0.3333 | — | **0.6667** (`39/39` valid, `0` rejected, `3.00/wk`) |
| **Primary Score (`0.6*Cls + 0.4*Lead`)** | 0.4808 | **0.8273** *(OOF Cls + EX-1 Lead)* | **0.8658** *(train Cls + EX-1 Lead)* |

> **Honest Scope Disclosure:** Hidden test labels (Weeks 14–26) and the 3 planted hidden incidents remain confidential with the organisers; `0.9343` (leak-free `StratifiedGroupKFold` OOF CV) is the reliable local generalization estimate, and no hidden-test score is claimed.

---

## 19. Testing & Reproducibility

Automated pytest suite (`tests/test_voice_of_store.py` + `tests/test_auth_and_ui.py`) covers **19 tests**:
- Dataset integrity (`39,769` feedback rows, `3,000` train rows, `60` stores, `33` categories, `26` weeks, zero missing/duplicate IDs).
- Output schemas, all 33 classes covered, policy severity floors enforced, non-issues non-actionable, unroutable non-digital complaints non-actionable.
- Causal non-leakage (truncating `feedback.csv` after Sunday yields bit-for-bit identical flags) and bit-for-bit equivalence between batch `detect.py` and `--as-of` single-week calls.
- Disguised rerun verification (+10 week date shift, `DFB-*` and `DS-*` renamed IDs executed via `submission/detector_cmd.txt` template).
- Authentication PBKDF2 hashing, login bordered card UI, `Show Password` toggle below Password, strict 3-color audit, 6-page navigation, and logout cleanup.

---

## 20. Security & Authentication

Implemented in `FULL_CODE/auth/auth.py` and `setup_admin.py`:
- Passwords are **never hardcoded** in source code and never stored in plaintext; all passwords are salted with 16 random bytes and hashed with **PBKDF2-HMAC-SHA256 (`240,000` iterations)** and verified via `hmac.compare_digest`.
- Credential lookup checks: (1) `VOS_AUTH_USERS_JSON` or `VOS_ADMIN_USER` / `VOS_ADMIN_EMAIL` / `VOS_ADMIN_PASSWORD_HASH` env vars, (2) `.streamlit/secrets.toml` `[auth]`, (3) gitignored `.vos_auth.json` (created via CLI or First-Run Initial Administrator Setup screen).
- Configure credentials prior to launch:
  ```bash
  python FULL_CODE/auth/setup_admin.py --username admin --email admin@saffronretail.example
  ```

---

## 21. Limitations & Future Scope

- **Minimum 2 Evidence IDs:** Weeks with only 1 complaint for an emerging defect at a store cannot be flagged under the official `EVIDENCE_MIN = 2` validation rule.
- **Simulated Ticket Statuses:** `Open`, `Under Review`, and `Resolved` states in the Action Centre exist in session state for prototype demonstration only; no live ticketing/email hooks are connected.
- **Threshold Sensitivity on Short Reviews:** Very short or `[inaudible]` transcripts lack explicit impact cues, making `medium` vs `high` distinction hardest on non-policy-floor categories.
- **Demo Zip Packaging Layout:** Root contains convenience developer files (`app.py`, `dashboard/`, `tests/`, `reports/`) alongside `FULL_CODE/` and `submission/`. When exporting the final `teamID_R5.zip` for submission, ensure all required runtime code and `submission/` follow the organiser's `FULL_CODE/` + `submission/` + `README.md` top-level rule (excluding `data/`, `.vos_auth.json`, `secrets.toml`, `.venv/`).
- **Future Scope:** Semi-supervised pseudo-labelling with calibration on unlabelled streams, native Indic-script tokenization, and webhook connectors for store-manager escalation alerts.

---

## 22. Final Submission Checklist

- [x] `submission/R5_predictions.csv` present (`39,769` unique rows, exact 4 columns, all 33 classes, policy floors enforced).
- [x] `submission/R5_emerging_flags.csv` present (`78` causal flags, `3.00/week`, `0` rejected, exact 5 columns).
- [x] `submission/detector_cmd.txt` present (`python FULL_CODE/detector/detect.py --feedback {feedback} --as-of {asof} --out {out}`).
- [x] No future-data leakage verified (`created_dt < monday + 7 days`; disguised date-shift + renamed-ID rerun verified).
- [x] Official `evaluate.py` runs cleanly with zero format errors (`PRIMARY SCORE: 0.8658` train split / `0.8273` using leak-free OOF CV classification).
- [x] Complete `19/19` automated pytest suite passes.
- [x] `.gitignore` excludes `data/`, `/models/`, `.env`, `.venv/`, `.vos_auth.json`, `.streamlit/secrets.toml`, `*.zip`.
- [ ] Configure live demo administrator account via `python FULL_CODE/auth/setup_admin.py` if `.vos_auth.json` is not yet seeded on the presentation machine.
- [ ] Build clean final submission archive `teamID_R5.zip` from clean git/project export prior to upload (existing `team_R5.zip` in the workspace predates final updates and is gitignored).
