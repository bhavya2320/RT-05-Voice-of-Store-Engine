"""Central configuration, constants, and paths for the R5 Voice-of-Store Engine."""
from __future__ import annotations

from pathlib import Path

# Project roots
FULL_CODE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = FULL_CODE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
INTERNAL_MODELS_DIR = FULL_CODE_DIR / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
SUBMISSION_DIR = PROJECT_ROOT / "submission"

# Taxonomy & label spaces
ISSUE_TYPES = [f"IT{i:02d}" for i in range(1, 31)] + ["NI01", "NI02", "NI03"]
ACTIONABLE_ISSUE_TYPES = [f"IT{i:02d}" for i in range(1, 31)]
NON_ISSUE_TYPES = {"NI01", "NI02", "NI03"}
DIGITAL_ORDER_ISSUE_TYPES = {f"IT{i:02d}" for i in range(23, 30)}

SEVERITIES = ["low", "medium", "high", "critical"]
SEVERITY_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}

REGIONS = ["North", "South", "East", "West", "Central"]
CHANNELS = ["online_review", "in_app", "staff_shift_note", "call_centre_ticket"]
OWNER_FUNCTIONS = ["Store Ops", "HR", "Supply Chain", "Merchandising", "Digital", "None (not actionable)"]

# Scoring weights (matching official evaluate.py)
W_CLASSIFICATION = 0.6
W_LEAD = 0.4
W_ISSUE_MACRO_F1 = 0.5
W_SEVERITY_WEIGHTED_F1 = 0.25
W_ACTIONABLE_F1 = 0.25
FLAG_BUDGET_PER_WEEK = 3
EVIDENCE_MIN = 2

# Default model filename
MODEL_FILENAME = "vos_classifier.joblib"


def resolve_model_path() -> Path:
    """Return existing trained model path, preferring FULL_CODE/models then root models/."""
    internal = INTERNAL_MODELS_DIR / MODEL_FILENAME
    if internal.exists():
        return internal
    external = MODELS_DIR / MODEL_FILENAME
    if external.exists():
        return external
    return internal
