"""Automatic department routing, escalation policy, and cross-channel deduplication."""
from __future__ import annotations

from typing import Optional

import pandas as pd

from FULL_CODE.utils.config import DIGITAL_ORDER_ISSUE_TYPES, NON_ISSUE_TYPES, SEVERITY_RANK

RECOMMENDED_ACTIONS: dict[str, str] = {
    "IT01": "Open additional POS tills during peak hours; deploy queue-busting floater staff.",
    "IT02": "Reallocate floor shift roster and trigger HR temp-staffing cover for absent shifts.",
    "IT03": "Schedule store-floor customer-service coaching and product-knowledge refresher with HR.",
    "IT04": "Escalate immediately to HR & Store Manager for formal misconduct investigation and CCTV review.",
    "IT05": "Review staff payroll/shift-welfare grievance with HR Operations within 48 hours.",
    "IT06": "Trigger emergency deep-cleaning & pest-control audit; inspect hot-food/bakery zones.",
    "IT07": "Clear aisles/cartons and enforce mid-shift floor housekeeping & trolley bay checks.",
    "IT08": "Cordon hazard area immediately, resolve electrical/wet-floor/racking risk, log EHS check.",
    "IT09": "Log urgent facilities maintenance ticket for roof/ceiling waterproofing and seepage repair.",
    "IT10": "Dispatch AMC refrigeration technician immediately; check cold-chain logs & quarantine thawed stock.",
    "IT11": "Raise priority AMC equipment repair ticket (AC/lift/POS/weighing scale) and deploy backup unit.",
    "IT12": "Audit checkout bag stock and verify carry-bag billing policy compliance at counters.",
    "IT13": "Review parking marshalling, ramp access, and adherence to published store opening hours.",
    "IT14": "Trigger urgent DC replenishment indent and audit shelf-level OOS / safety-stock thresholds.",
    "IT15": "Inspect F&V receiving quality, tighten morning cull/FEFO checks, alert produce sourcing.",
    "IT16": "Execute immediate aisle FEFO sweep; pull expired/near-expiry SKUs and retrain shelf team.",
    "IT17": "Quarantine affected SKU batch immediately, preserve customer sample, notify QA & supplier.",
    "IT18": "Pull mislabelled batch from all shelves immediately; escalate to Merchandising QA & Regulatory.",
    "IT19": "Synchronise POS price master with shelf talkers and audit aisle price-tag compliance.",
    "IT20": "Verify promo/BOGO rule activation in POS billing engine and brief cashiers on active offers.",
    "IT21": "Log private-label quality defect batch with Merchandising QA & vendor quality team.",
    "IT22": "Forward customer assortment demand signal to Category Management for local range review.",
    "IT23": "Audit last-mile delivery slot capacity and partner SLA adherence for affected zone.",
    "IT24": "Audit dark-store/picker pack-accuracy checks and issue replacement/credit to customer.",
    "IT25": "Upgrade fragile/liquid transit packaging SOPs and review delivery-partner handling.",
    "IT26": "Escalate reproducible app/OTP/login defect to Digital Engineering with device/session trace.",
    "IT27": "Trigger automated payment-gateway reconciliation and confirm auto-reversal within 24h.",
    "IT28": "Expedite pending refund/return settlement with Finance & Digital Payments team.",
    "IT29": "Reconcile loyalty points/coupon ledger and credit missing customer rewards.",
    "IT30": "Audit POS barcode/weighing calibration and retrain cashiers on scan verification.",
}

ESCALATION_POLICY_TEXT = [
    ("P0 — Immediate Critical Escalation (2h SLA)", "Severity = critical OR active store emerging outbreak on a high-floor category (safety, hygiene, cold-chain, expiry, contamination, allergen, misconduct). Routed to Regional Director + Owning Function Head + Store Manager."),
    ("P1 — Urgent High-Priority (24h SLA)", "Severity = high AND actionable = 1 (all policy high-floor issues or high-impact operational disruptions). Routed to Owning Function Lead + Store Manager."),
    ("P2 — Standard Operational Action (48–72h SLA)", "Severity = medium AND actionable = 1 (including IT27 payment failures, delivery delays, refunds, repeated store issues). Routed to Owning Function Queue."),
    ("P3 — Routine Weekly Digest", "Severity = low AND actionable = 1. Batched into weekly store/department action digest."),
    ("Monitor Only (Not Routed)", "Actionable = 0 (praise, general chatter, spam, or unroutable generic rants). Tracked in analytics without generating ops tickets."),
]


def assign_priority_and_escalation(severity: str, actionable: int, is_emerging: bool = False) -> tuple[str, str]:
    """Return (priority_code, escalation_status) from severity, actionability, and emerging flag."""
    sev = str(severity).lower()
    act = int(actionable)
    if act == 0 and not is_emerging:
        return "Monitor", "Not Escalated (Non-Actionable)"
    if sev == "critical" or (is_emerging and sev in {"high", "critical"}):
        return "P0", "Immediate Escalation (Regional + Dept Head)"
    if sev == "high" or is_emerging:
        return "P1", "Urgent Escalation (Dept Lead + Store Mgr)"
    if sev == "medium":
        return "P2", "Routed to Owning Dept"
    return "P3", "Weekly Store Digest"


def build_routed_records(
    df_enriched: pd.DataFrame,
    taxonomy: pd.DataFrame,
    stores: pd.DataFrame,
    emerging_flags: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Attach department owner, store/region metadata, priority, escalation, and recommended action."""
    tax_map = taxonomy.set_index("issue_type_id").to_dict("index")
    store_map = stores.set_index("store_id").to_dict("index")

    emerging_keys: set[tuple[str, str, str]] = set()
    if emerging_flags is not None and len(emerging_flags):
        for r in emerging_flags.itertuples(index=False):
            emerging_keys.add((str(r.as_of_week_start), str(r.store_id).upper(), str(r.issue_type_id).upper()))

    df = df_enriched.copy()
    eff_stores = df.get("effective_store_id", df["store_id"]).astype(str).str.upper()

    owners = []
    issue_names = []
    store_names = []
    regions = []
    priorities = []
    escalations = []
    actions = []
    is_emerging_list = []

    for r in df.itertuples(index=False):
        itid = str(r.issue_type_id).upper()
        t_info = tax_map.get(itid, {})
        owners.append(t_info.get("owner_function", "None (not actionable)"))
        issue_names.append(t_info.get("issue_type", itid))

        sid = str(getattr(r, "effective_store_id", "") or getattr(r, "store_id", "")).upper()
        s_info = store_map.get(sid)
        if s_info:
            store_names.append(s_info["store_name"])
            regions.append(s_info["region"])
        else:
            store_names.append("Digital / Pan-Chain" if itid in DIGITAL_ORDER_ISSUE_TYPES else "Unattributed Store")
            regions.append("Pan-Chain / Digital" if itid in DIGITAL_ORDER_ISSUE_TYPES else "Unattributed")

        wk = str(getattr(r, "week_start", ""))
        em = (wk, sid, itid) in emerging_keys
        is_emerging_list.append(em)
        prio, esc = assign_priority_and_escalation(str(r.severity), int(r.actionable), is_emerging=em)
        priorities.append(prio)
        escalations.append(esc)
        actions.append(RECOMMENDED_ACTIONS.get(itid, "Monitor trend; no operational ticket required."))

    df["effective_store_id"] = eff_stores
    df["issue_type"] = issue_names
    df["responsible_department"] = owners
    df["store_name"] = store_names
    df["region"] = regions
    df["is_emerging"] = is_emerging_list
    df["priority"] = priorities
    df["escalation_status"] = escalations
    df["recommended_action"] = actions
    return df


def deduplicate_action_tickets(routed_df: pd.DataFrame) -> pd.DataFrame:
    """Stretch goal: merge multi-channel reports of the same (week, store, issue) into unified action tickets."""
    act = routed_df[
        (routed_df["actionable"] == 1) & (~routed_df["issue_type_id"].isin(NON_ISSUE_TYPES))
    ].copy()
    if len(act) == 0:
        return pd.DataFrame(
            columns=[
                "ticket_id",
                "priority",
                "week_start",
                "issue_type_id",
                "issue_type",
                "store_id",
                "store_name",
                "region",
                "severity",
                "responsible_department",
                "report_count",
                "channels",
                "is_emerging",
                "escalation_status",
                "evidence_feedback_ids",
                "evidence_sample",
                "recommended_action",
                "status",
            ]
        )

    act["sev_rank"] = act["severity"].str.lower().map(SEVERITY_RANK).fillna(0).astype(int)
    act["group_store"] = act["effective_store_id"].where(act["effective_store_id"] != "", "DIGITAL_PAN_CHAIN")

    rank_to_sev = {v: k for k, v in SEVERITY_RANK.items()}
    # Pre-sort once globally instead of sorting per group inside a Python loop
    act_sorted = act.sort_values(["sev_rank", "feedback_id"], ascending=[False, True], kind="mergesort")

    agg = act_sorted.groupby(["week_start", "group_store", "issue_type_id"], sort=True, as_index=False).agg(
        max_sev_rank=("sev_rank", "max"),
        is_emerging=("is_emerging", "any"),
        issue_type=("issue_type", "first"),
        store_id=("effective_store_id", "first"),
        store_name=("store_name", "first"),
        region=("region", "first"),
        responsible_department=("responsible_department", "first"),
        report_count=("feedback_id", "count"),
        channels=("channel", lambda s: ", ".join(sorted(set(s)))),
        evidence_feedback_ids=("feedback_id", lambda s: ";".join(s.iloc[:6])),
        evidence_sample=("text", lambda s: str(s.iloc[0])[:220].replace("\n", " ")),
        recommended_action=("recommended_action", "first"),
    )

    agg["severity"] = agg["max_sev_rank"].map(rank_to_sev)
    agg["store_id"] = agg["store_id"].where(agg["store_id"] != "", "Pan-Chain")
    agg["ticket_id"] = (
        "ACT-"
        + agg["week_start"].str.replace("-", "", regex=False).str[-4:]
        + "-"
        + agg["group_store"].str[-5:]
        + "-"
        + agg["issue_type_id"]
    )

    prios = []
    escs = []
    statuses = []
    for r in agg.itertuples(index=False):
        prio, esc = assign_priority_and_escalation(r.severity, 1, is_emerging=bool(r.is_emerging))
        prios.append(prio)
        escs.append(esc)
        statuses.append("Under Review" if prio == "P2" else "Open")

    agg["priority"] = prios
    agg["escalation_status"] = escs
    agg["status"] = statuses

    out = agg[
        [
            "ticket_id",
            "priority",
            "week_start",
            "issue_type_id",
            "issue_type",
            "store_id",
            "store_name",
            "region",
            "severity",
            "responsible_department",
            "report_count",
            "channels",
            "is_emerging",
            "escalation_status",
            "evidence_feedback_ids",
            "evidence_sample",
            "recommended_action",
            "status",
        ]
    ].copy()
    prio_order = {"P0": 0, "P1": 1, "P2": 2, "P3": 3, "Monitor": 4}
    out["_po"] = out["priority"].map(prio_order).fillna(5)
    out = out.sort_values(
        ["_po", "week_start", "report_count", "store_name"],
        ascending=[True, False, False, True],
        kind="mergesort",
    ).drop(columns=["_po"]).reset_index(drop=True)
    return out
