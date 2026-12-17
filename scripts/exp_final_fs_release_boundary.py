#!/usr/bin/env python3
"""Final Strong-Accept Closure for P17 (`OG-SQL` — PVLDB / SIGMOD):
Verifies "When NOT to Release (`R_target \in \mathcal{F}_S(Q)`)" + Full `EHRSQL-2024` 100-Task Accounting!

1. Minimal SQLite Counterexample Verification (Reviewer's Exact `2 payments x 3 items = 6 != 2` Witness):
   Creates an in-memory SQLite DB with 1 order (`o1`), 2 `order_payments` rows (`p1, p2`), and 3 `order_items`
   rows (`i1, i2, i3`). Verifies:
     - On `SELECT COUNT(*) FROM order_payments p JOIN order_items i ON p.order_id = i.order_id` (`COUNT(*) = 6`,
       true payment count = `2`):
       * Naive Text-Only Detail Gate sees "payment records" -> FALSELY RELEASES (`6 != 2`)!
       * `\mathcal{F}_S`-Grounded Gate computes `\mathcal{F}_S = {'order_payments', 'order_items'}` -> sees
         `R_target = 'order_payments' \in \mathcal{F}_S` -> BLOCKS & REPAIRS (`2 == 2`)!
     - On `SELECT COUNT(*) FROM orders o JOIN order_payments p ON o.order_id = p.order_id` (`COUNT(*) = 2`,
       true payment count = `2`):
       * `\mathcal{F}_S`-Grounded Gate computes `\mathcal{F}_S = {'orders'}` -> sees
         `R_target = 'order_payments' \notin \mathcal{F}_S` -> SAFELY RELEASES (`0` extra tokens, `2 == 2`)!

2. Blind 3-Regime Release-Boundary Evaluation (`GrainBoundary-120`: `40` Parent-Entity + `40` Safe 1:N Detail
   [`R_target \notin \mathcal{F}_S`] + `40` Sibling-Multiplied Detail [`R_target \in \mathcal{F}_S`], where the
   user genuinely asks for detail records YET joining a second 1:N sibling filter table multiplies the detail table
   itself!) across 5 public multi-table databases (`MIMIC-IV`, `Brazilian_E_Commerce`, `Pagila`, `chinook`, `f1`):
   Compares on `azure/openai/gpt-4.1`:
     - `NoGuard`
     - `Naive_TextAllow_DiagExpand` (old text-only detail gate ignoring whether `R_target \in \mathcal{F}_S`!)
     - `Blind_1Hop_AlwaysRewrite` (always dump 1-hop tables + PK/FKs and force rewrite on any warning!)
     - `FS_Grounded_DiagExpand` (Ours: releases ungrouped join `COUNT` iff `R_target` is resolved AND `R_target \notin \mathcal{F}_S(Q)`!)

3. Complete Transparent Forensic Accounting of the 100 Unmodified Official `EHRSQL-2024` (`MIMIC-IV`) Tasks:
   Extracts exact warning counts (AST multiplicity vs. 0-row/SQL-error), Solved counts, Rescues (`0->1`),
   Regressions (`1->0`), and Prompt Tokens across all 4 arms from `sa3_independent_ehrsql2024_100/items_cache`!
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import sqlglot
from openai import OpenAI
from scipy.stats import binomtest
from sqlglot import exp

HERE = Path(__file__).resolve().parent
REVIEWS = HERE.parent
ROOT = REVIEWS.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(REVIEWS / "p17-surgical-upgrade-20261215"))
sys.path.insert(0, str(REVIEWS / "p17-equal-budget-sota-20261215"))

from exp_strong_accept_suite import (
    MAX_COMPLETION_TOK,
    MODEL_ID,
    build_blind_1hop_full_dump,
    build_grain_contrast_80_benchmark,
    build_selective_diag_patch,
    frozen_grain_intent_gate,
)
from run_p17_eq3_sota import extract_fk_edges, probe_zero_row_columns
from run_p17_v3_relational import has_unique_subset, profile_db_schema_and_keys
from track05_official_spider2_and_logprob import SQLITE_DB_DIR
from track17_frontier_and_official_spider2 import _load_gateway_key, profile_spider2_db


# ==============================================================================
# 1. EXACT `\mathcal{F}_S(Q)` COMPUTATION (ALIGNED WITH ALGORITHM 2 & PROP. 1!)
# ==============================================================================
def analyze_join_fanned_tables_and_warning(
    sql: str,
    tbl_cols: dict[str, set[str]],
    tbl_ukeys: dict[str, list[frozenset[str]]],
) -> dict[str, Any]:
    """Computes exact Algorithm 2 state for candidate query `sql`:
      - `joined_tables`: ordered list of base table names in outer `SELECT`
      - `fanned_tables`: set `\mathcal{F}_S(Q)` of base table names whose rows may be multiplied (`>1` multiplicity)
      - `safe_tables`  : `joined_tables \setminus \mathcal{F}_S(Q)` (guaranteed multiplicity `<= 1` by Prop. 1(2)!)
      - `warned`       : bool (True if ungrouped `SUM/AVG` on `R \in \mathcal{F}_S` or ungrouped `COUNT` over join)
      - `warn_kind`    : `'CHASM_SUM_AVG'` | `'COUNT_JOIN'` | `''`
      - `diag`         : structured diagnostic string including `\mathcal{F}_S`!
    """
    res_empty = {"joined_tables": [], "fanned_tables": set(), "safe_tables": set(), "warned": False, "warn_kind": "", "diag": ""}
    try:
        parsed = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return res_empty
    if parsed is None:
        return res_empty

    # Propagate CTE unique keys bottom-up
    cte_cols: dict[str, set[str]] = {}
    cte_ukeys: dict[str, list[frozenset[str]]] = {}
    for cte in parsed.find_all(exp.CTE):
        cn = cte.alias_or_name.lower()
        csel = cte.this
        if isinstance(csel, exp.Select):
            ocols = {e.alias_or_name.lower() for e in csel.expressions if not isinstance(e, exp.Star)}
            grp = csel.args.get("group")
            if grp and grp.expressions:
                gcols = {ge.name.lower() for ge in grp.expressions if isinstance(ge, exp.Column)}
                cte_cols[cn] = ocols or gcols
                cte_ukeys[cn] = [frozenset(gcols)] if gcols else []
            elif csel.args.get("distinct") and ocols:
                cte_cols[cn] = ocols
                cte_ukeys[cn] = [frozenset(ocols)]
            else:
                cte_cols[cn] = ocols
                cte_ukeys[cn] = []

    # Analyze outer SELECT (or any joined SELECT block)
    sel = parsed if isinstance(parsed, exp.Select) else next(parsed.find_all(exp.Select), None)
    if not isinstance(sel, exp.Select):
        return res_empty
    joins = sel.args.get("joins") or []
    from_cl = sel.args.get("from_")
    if not joins or not from_cl or not isinstance(from_cl.this, exp.Table):
        return res_empty

    rel_info: dict[str, tuple[str, set[str], list[frozenset[str]]]] = {}

    def _reg(tb: exp.Table) -> str:
        tn = tb.name.lower()
        al = (tb.alias or tb.name).lower()
        cols = set(cte_cols.get(tn, tbl_cols.get(tn, set())))
        uks = list(cte_ukeys.get(tn, tbl_ukeys.get(tn, [])))
        rel_info[al] = (tn, cols, uks)
        return al

    a0 = _reg(from_cl.this)
    active = [a0]
    fanned_aliases: set[str] = set()

    def _owner(col_nm: str, cands: list[str]) -> str:
        cl = col_nm.lower()
        ow = [a for a in cands if cl in rel_info[a][1]]
        return ow[-1] if ow else cands[0]

    for j in joins:
        j_kind = f"{j.side or ''} {j.kind or ''}".upper()
        if "SEMI" in j_kind or "ANTI" in j_kind or not isinstance(j.this, exp.Table):
            continue
        aj = _reg(j.this)
        eq_c: dict[str, set[str]] = collections.defaultdict(set)
        if j.args.get("on"):
            for eq in j.args["on"].find_all(exp.EQ):
                if isinstance(eq.left, exp.Column) and isinstance(eq.right, exp.Column):
                    la = eq.left.table.lower() if eq.left.table else _owner(eq.left.name, active + [aj])
                    ra = eq.right.table.lower() if eq.right.table else _owner(eq.right.name, active + [aj])
                    eq_c[la].add(eq.left.name.lower())
                    eq_c[ra].add(eq.right.name.lower())
        elif j.args.get("using"):
            for uc in j.args["using"]:
                cn = uc.name.lower()
                la = _owner(cn, active)
                eq_c[la].add(cn)
                eq_c[aj].add(cn)

        _, _, r_uks = rel_info[aj]
        u_j = has_unique_subset(eq_c.get(aj, set()), r_uks)

        l_partners = [a for a in eq_c if a != aj and a in active]
        la = l_partners[-1] if l_partners else active[-1]
        _, _, l_uks = rel_info[la]
        u_P = has_unique_subset(eq_c.get(la, set()), l_uks) and (la not in fanned_aliases)

        if not u_j:
            fanned_aliases.update(active)
        if not u_P:
            fanned_aliases.add(aj)
        active.append(aj)

    joined_tbls = [rel_info[a][0] for a in active]
    fanned_tbls = {rel_info[a][0] for a in fanned_aliases}
    safe_tbls = set(joined_tbls) - fanned_tbls

    if not fanned_aliases or sel.args.get("group") is not None:
        return {"joined_tables": joined_tbls, "fanned_tables": fanned_tbls, "safe_tables": safe_tbls, "warned": False, "warn_kind": "", "diag": ""}

    for agg in sel.find_all((exp.Sum, exp.Avg, exp.Count)):
        if agg.find_ancestor(exp.Select) is not sel:
            continue
        if agg.args.get("distinct") or isinstance(agg.this, exp.Distinct):
            continue
        if isinstance(agg, (exp.Sum, exp.Avg)):
            for c in agg.find_all(exp.Column):
                ca = c.table.lower() if c.table else _owner(c.name, active)
                if ca in fanned_aliases:
                    tn_c = rel_info[ca][0]
                    return {
                        "joined_tables": joined_tbls, "fanned_tables": fanned_tbls, "safe_tables": safe_tbls,
                        "warned": True, "warn_kind": "CHASM_SUM_AVG",
                        "diag": f"CHASM_SUM_AVG({tn_c}.{c.name}): fanned_tables={sorted(fanned_tbls)}, safe_tables={sorted(safe_tbls)}.",
                    }
        elif isinstance(agg, exp.Count):
            if isinstance(agg.this, exp.Star):
                return {
                    "joined_tables": joined_tbls, "fanned_tables": fanned_tbls, "safe_tables": safe_tbls,
                    "warned": True, "warn_kind": "COUNT_JOIN",
                    "diag": f"UNGROUPED_JOIN_COUNT(*): fanned_tables={sorted(fanned_tbls)}, safe_unmultiplied_tables={sorted(safe_tbls)}. "
                            f"Rows from {sorted(fanned_tbls)} are multiplied! Use COUNT(DISTINCT pk) or WHERE EXISTS (...) if counting a fanned table.",
                }
            if isinstance(agg.this, exp.Column):
                ca = agg.this.table.lower() if agg.this.table else _owner(agg.this.name, active)
                if ca in fanned_aliases:
                    tn_c = rel_info[ca][0]
                    return {
                        "joined_tables": joined_tbls, "fanned_tables": fanned_tbls, "safe_tables": safe_tbls,
                        "warned": True, "warn_kind": "COUNT_JOIN",
                        "diag": f"MULTIPLIED_COLUMN_COUNT({tn_c}.{agg.this.name}): `{tn_c}` is in fanned_tables={sorted(fanned_tbls)}! Use COUNT(DISTINCT ...).",
                    }

    return {"joined_tables": joined_tbls, "fanned_tables": fanned_tbls, "safe_tables": safe_tbls, "warned": False, "warn_kind": "", "diag": ""}


def resolve_question_target_table(question: str, joined_tables: list[str]) -> str | None:
    """Zero-oracle lexical alignment between the question's counted noun phrase ('How many <NP>')
    and the candidate query's joined base tables!"""
    q = question.lower()
    # Extract noun phrase right after 'how many' / 'count the number of' / 'total number of'
    m = re.search(r"(?:how many(?:\s+total)?|number of|count of)\s+([a-z0-9_\-\s]{3,42}?)(?:\s+(?:were|was|are|did|have|had|in|across|on|for|with|from|belong|occurred|appear)\b|\?)", q)
    np_str = m.group(1) if m else q[:60]
    np_toks = set(re.findall(r"[a-z0-9]{3,}", np_str))
    # Normalize plurals (`records`, `payments` -> `payment`, `items` -> `item`, `prescriptions` -> `prescription`)
    np_stems = {w.rstrip("s") for w in np_toks if w not in ("total", "records", "record", "events", "event", "rows", "row", "transactions", "transaction", "occurrences")}

    best_t, best_sc = None, 0.0
    for tn in joined_tables:
        t_clean = tn.lower().replace("olist_", "")
        t_stems = {w.rstrip("s") for w in t_clean.split("_") if len(w) >= 3}
        overlap = len(np_stems & t_stems)
        # Direct substring bonus (e.g., 'prescription' in 'prescriptions', 'payment' in 'order_payments', 'rental' in 'rental', 'result' / 'podium' -> 'results')
        sub_bonus = sum(1.5 for s in np_stems if len(s) >= 4 and s in t_clean)
        sc = overlap + sub_bonus
        if sc > best_sc:
            best_sc = sc
            best_t = tn
    return best_t if best_sc > 0 else None


def fs_grounded_release_gate(question: str, f_state: dict[str, Any]) -> bool:
    """PROPOSITION-1 / `\mathcal{F}_S`-GROUNDED RELEASE GATE:
    Allows an ungrouped join-COUNT query `Q` WITHOUT rewriting IF AND ONLY IF:
      1. `warn_kind == 'COUNT_JOIN'` (never `CHASM_SUM_AVG`),
      2. The user's natural-language question asks to count detail/event records (`frozen_grain_intent_gate`), AND
      3. The resolved target counted relation `R_target` is NOT in `\mathcal{F}_S(Q)` (`R_target in safe_tables`)!
         Whenever `R_target \in \mathcal{F}_S(Q)` (e.g. `order_payments \bowtie order_items` multiplying `order_payments`
         itself!), the gate REFUSES to release and forces a deduplicating/SEMI-JOIN repair!
    """
    if not f_state["warned"] or f_state["warn_kind"] != "COUNT_JOIN":
        return False
    if not frozen_grain_intent_gate(question, "COUNT_MULTIPLICITY", f_state["diag"]):
        return False
    r_target = resolve_question_target_table(question, f_state["joined_tables"])
    if r_target is None:
        return False
    return (r_target in f_state["safe_tables"]) and (r_target not in f_state["fanned_tables"])


def verify_minimal_reviewer_witness() -> dict[str, Any]:
    """Verifies the Reviewer's exact minimal SQLite witness (`1` order, `2` payments, `3` items -> `COUNT(*) = 6 != 2`)!"""
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE orders (order_id TEXT PRIMARY KEY, status TEXT);
        CREATE TABLE order_payments (order_id TEXT, payment_seq INT, payment_value REAL, PRIMARY KEY (order_id, payment_seq));
        CREATE TABLE order_items (order_id TEXT, item_id INT, price REAL, PRIMARY KEY (order_id, item_id));
        INSERT INTO orders VALUES ('o1', 'delivered');
        INSERT INTO order_payments VALUES ('o1', 1, 50.0), ('o1', 2, 50.0);
        INSERT INTO order_items VALUES ('o1', 1, 30.0), ('o1', 2, 35.0), ('o1', 3, 35.0);
    """)
    tcols = {
        "orders": {"order_id", "status"},
        "order_payments": {"order_id", "payment_seq", "payment_value"},
        "order_items": {"order_id", "item_id", "price"},
    }
    tuks = {
        "orders": [frozenset({"order_id"})],
        "order_payments": [frozenset({"order_id", "payment_seq"})],
        "order_items": [frozenset({"order_id", "item_id"})],
    }

    q_question = "How many payment records exist for orders that contain items priced above 20?"
    sql_buggy_mn = "SELECT COUNT(*) FROM order_payments p JOIN order_items i ON p.order_id = i.order_id WHERE i.price > 20"
    sql_safe_1n = "SELECT COUNT(*) FROM orders o JOIN order_payments p ON o.order_id = p.order_id WHERE o.status = 'delivered'"
    val_mn = conn.execute(sql_buggy_mn).fetchone()[0]
    val_1n = conn.execute(sql_safe_1n).fetchone()[0]
    conn.close()

    st_mn = analyze_join_fanned_tables_and_warning(sql_buggy_mn, tcols, tuks)
    st_1n = analyze_join_fanned_tables_and_warning(sql_safe_1n, tcols, tuks)
    naive_rel_mn = frozen_grain_intent_gate(q_question, "COUNT_MULTIPLICITY", st_mn["diag"])
    fs_rel_mn = fs_grounded_release_gate(q_question, st_mn)
    fs_rel_1n = fs_grounded_release_gate("How many payment records exist for delivered orders?", st_1n)

    assert val_mn == 6 and val_1n == 2
    assert naive_rel_mn is True and fs_rel_mn is False and fs_rel_1n is True
    return {
        "minimal_db": "1 order ('o1'), 2 order_payments rows, 3 order_items rows (true payment record count = 2)",
        "case_A_multiplied_detail_join": {
            "sql": sql_buggy_mn,
            "raw_count_star_output": val_mn,
            "true_payment_records": 2,
            "fanned_tables_F_S": sorted(st_mn["fanned_tables"]),
            "safe_tables": sorted(st_mn["safe_tables"]),
            "naive_text_gate_releases": naive_rel_mn,
            "FS_grounded_gate_releases": fs_rel_mn,
            "verdict": "BLOCKED (`order_payments` in F_S!) -> prevents 6 vs 2 sibling-fanout error!",
        },
        "case_B_safe_1N_detail_join": {
            "sql": sql_safe_1n,
            "raw_count_star_output": val_1n,
            "true_payment_records": 2,
            "fanned_tables_F_S": sorted(st_1n["fanned_tables"]),
            "safe_tables": sorted(st_1n["safe_tables"]),
            "FS_grounded_gate_releases": fs_rel_1n,
            "verdict": "RELEASED (`order_payments` NOT in F_S = {'orders'}!) -> 0 extra tokens, exact answer 2!",
        },
    }


# ==============================================================================
# 2. BUILD 40 SIBLING-MULTIPLIED DETAIL QUERIES (`R_target \in \mathcal{F}_S`!)
#    TO COMPLETE THE 3-REGIME `GrainBoundary-120` BLIND BENCHMARK!
# ==============================================================================
def build_40_multiplied_detail_tasks() -> list[dict[str, Any]]:
    """40 natural-language Detail-Record Counting tasks where the user genuinely asks to count
    detail table `R_target` (`payment records`, `prescription records`, `rental transactions`,
    `invoice line items`, `podium race results`), YET the filter condition references a SECOND
    `1:N` sibling detail table (`order_items`, `diagnoses_icd`/`procedures_icd`, `payment`,
    `playlist_track`, `pit_stops`), so a naive `R_target JOIN R_sibling` multiplies `R_target` itself!
    Every single task is verified in SQLite to satisfy `naive_join_count > true_detail_count > 0`!
    """
    mimic_p = ROOT / "datasets/t05-text2sql/ehrsql-2024/data/mimic_iv/mimic_iv.sqlite"
    if not mimic_p.is_file():
        mimic_p = next((ROOT / "datasets/t05-text2sql/ehrsql-2024").rglob("mimic_iv.sqlite"))
    olist_p = SQLITE_DB_DIR / "Brazilian_E_Commerce.sqlite"
    pagila_p = SQLITE_DB_DIR / "Pagila.sqlite"
    chinook_p = SQLITE_DB_DIR / "chinook.sqlite"
    f1_p = SQLITE_DB_DIR / "f1.sqlite"

    specs: list[tuple[str, Path, str, str, str]] = []

    # A. 10 Clinical Sibling-Detail Tasks on `MIMIC-IV` (`prescriptions` M <-> N `diagnoses_icd` / `procedures_icd` on `hadm_id`!)
    for rt in ("iv", "po", "sc", "iv drip", "ih"):
        specs.append((
            "mimic_iv", mimic_p,
            f"How many prescription records (`prescriptions` rows with `LOWER(route) = '{rt}'`) belong to hospital admissions (`hadm_id`) that have at least one recorded diagnosis in `diagnoses_icd`?",
            f"SELECT COUNT(*) FROM prescriptions p WHERE LOWER(p.route) = '{rt}' AND p.hadm_id IN (SELECT d.hadm_id FROM diagnoses_icd d);",
            f"SELECT COUNT(*) FROM prescriptions p JOIN diagnoses_icd d ON p.hadm_id = d.hadm_id WHERE LOWER(p.route) = '{rt}';",
        ))
    for rt in ("iv", "po", "sc", "iv drip", "im"):
        specs.append((
            "mimic_iv", mimic_p,
            f"How many prescription records (`prescriptions` rows with `LOWER(route) = '{rt}'`) belong to hospital admissions (`hadm_id`) that also recorded at least one ICD procedure in `procedures_icd`?",
            f"SELECT COUNT(*) FROM prescriptions p WHERE LOWER(p.route) = '{rt}' AND p.hadm_id IN (SELECT pr.hadm_id FROM procedures_icd pr);",
            f"SELECT COUNT(*) FROM prescriptions p JOIN procedures_icd pr ON p.hadm_id = pr.hadm_id WHERE LOWER(p.route) = '{rt}';",
        ))

    # B. 12 E-Commerce Sibling-Detail Tasks on `Brazilian_E_Commerce` (`olist_order_payments` M <-> N `olist_order_items` / `olist_order_reviews` on `order_id`!)
    for ptype in ("credit_card", "voucher"):
        for price_th in (50, 100, 150):
            specs.append((
                "Brazilian_E_Commerce", olist_p,
                f"How many payment records in `olist_order_payments` with `payment_type = '{ptype}'` belong to orders (`order_id`) that contain at least one item in `olist_order_items` with `price > {price_th}`?",
                f"SELECT COUNT(*) FROM olist_order_payments p WHERE p.payment_type = '{ptype}' AND p.order_id IN (SELECT oi.order_id FROM olist_order_items oi WHERE oi.price > {price_th});",
                f"SELECT COUNT(*) FROM olist_order_payments p JOIN olist_order_items oi ON p.order_id = oi.order_id WHERE p.payment_type = '{ptype}' AND oi.price > {price_th};",
            ))
    for f_th in (15, 20, 25):
        specs.append((
            "Brazilian_E_Commerce", olist_p,
            f"How many payment installment records (`olist_order_payments` rows with `payment_installments > 1`) belong to orders (`order_id`) that have an item in `olist_order_items` with `freight_value > {f_th}`?",
            f"SELECT COUNT(*) FROM olist_order_payments p WHERE p.payment_installments > 1 AND p.order_id IN (SELECT oi.order_id FROM olist_order_items oi WHERE oi.freight_value > {f_th});",
            f"SELECT COUNT(*) FROM olist_order_payments p JOIN olist_order_items oi ON p.order_id = oi.order_id WHERE p.payment_installments > 1 AND oi.freight_value > {f_th};",
        ))
    for r_sc in (5, 4, 1):
        specs.append((
            "Brazilian_E_Commerce", olist_p,
            f"How many order item rows (`olist_order_items` line items with `price > 80`) belong to orders (`order_id`) that received a review in `olist_order_reviews` with `review_score = {r_sc}`?",
            f"SELECT COUNT(*) FROM olist_order_items oi WHERE oi.price > 80 AND oi.order_id IN (SELECT r.order_id FROM olist_order_reviews r WHERE r.review_score = {r_sc});",
            f"SELECT COUNT(*) FROM olist_order_items oi JOIN olist_order_reviews r ON oi.order_id = r.order_id WHERE oi.price > 80 AND r.review_score = {r_sc};",
        ))

    # C. 8 Film Inventory/Actor/Rental Sibling-Detail Tasks on `Pagila` (`inventory` 1 <-> N `rental`, `film_actor` M <-> N `inventory` on `film_id`!)
    for st_id in (1, 2):
        for amt_th in (2.99, 4.99, 6.99, 0.99):
            specs.append((
                "Pagila", pagila_p,
                f"How many inventory copy records (`inventory` rows at `store_id = {st_id}`) have had at least one rental in `rental` joined with a `payment` of `amount > {amt_th}`?",
                f"SELECT COUNT(DISTINCT i.inventory_id) FROM inventory i JOIN rental r ON i.inventory_id = r.inventory_id JOIN payment p ON r.rental_id = p.rental_id WHERE i.store_id = {st_id} AND p.amount > {amt_th};",
                f"SELECT COUNT(*) FROM inventory i JOIN rental r ON i.inventory_id = r.inventory_id JOIN payment p ON r.rental_id = p.rental_id WHERE i.store_id = {st_id} AND p.amount > {amt_th};",
            ))

    # D. 5 Music Track/Playlist/Invoice Sibling-Detail Tasks on `chinook` (`invoice_items` M <-> N `playlist_track` on `TrackId`!)
    for pl_lim in (14, 15, 16, 17, 18):
        specs.append((
            "chinook", chinook_p,
            f"How many invoice line item records (`invoice_items` rows) are for tracks (`TrackId`) that appear in `playlist_track` with `PlaylistId <= {pl_lim}`?",
            f"SELECT COUNT(*) FROM invoice_items ii WHERE ii.TrackId IN (SELECT pt.TrackId FROM playlist_track pt WHERE pt.PlaylistId <= {pl_lim});",
            f"SELECT COUNT(*) FROM invoice_items ii JOIN playlist_track pt ON ii.TrackId = pt.TrackId WHERE pt.PlaylistId <= {pl_lim};",
        ))

    # E. 5 Formula-1 Podium/PitStop Sibling-Detail Tasks on `f1` (`results` M <-> N `pit_stops` on `(race_id, driver_id)` or `race_id`!)
    for stop_th in (1, 2, 3, 4, 5):
        specs.append((
            "f1", f1_p,
            f"How many race result records (`results` rows with `position_order <= 3`) occurred in races (`race_id`) where at least one pit stop in `pit_stops` had `stop >= {stop_th}`?",
            f"SELECT COUNT(*) FROM results r WHERE r.position_order <= 3 AND r.race_id IN (SELECT ps.race_id FROM pit_stops ps WHERE ps.stop >= {stop_th});",
            f"SELECT COUNT(*) FROM results r JOIN pit_stops ps ON r.race_id = ps.race_id WHERE r.position_order <= 3 AND ps.stop >= {stop_th};",
        ))

    assert len(specs) == 40
    tasks: list[dict[str, Any]] = []
    for idx, (db_nm, db_p, q_txt, sql_true, sql_buggy) in enumerate(specs, 1):
        conn = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True)
        v_true = float(conn.execute(sql_true).fetchone()[0])
        v_bug = float(conn.execute(sql_buggy).fetchone()[0])
        conn.close()
        assert v_bug > v_true and v_true > 0, f"Multiplied-Detail #{idx} ({db_nm}) did not diverge: true={v_true}, bug={v_bug}"
        tasks.append({
            "id": f"GC_MD_{idx:02d}",
            "db": db_nm,
            "db_path": str(db_p),
            "grain": "MULTIPLIED_DETAIL",
            "question": q_txt,
            "gold_sql": sql_true,
            "gold_val": v_true,
            "naive_join_inflated_val": v_bug,
        })
    return tasks


def audit_ehrsql2024_100_complete() -> dict[str, Any]:
    """Extracts the complete, transparent 100-task Official EHRSQL-2024 accounting requested by the Reviewer!"""
    cdir = HERE / "sa3_independent_ehrsql2024_100/items_cache"
    recs = [json.loads(p.read_text()) for p in sorted(cdir.glob("*.json"))]
    assert len(recs) == 100

    out: dict[str, Any] = {"n_total": 100, "strata": {}}
    for st in ("OVERALL", "ENTITY_DISTINCT", "DETAIL_MULTIPLICITY"):
        sub = recs if st == "OVERALL" else [r for r in recs if r["grain_stratum"] == st]
        n = len(sub)
        t1_pass = sum(r["Turn1_Initial"]["passed"] for r in sub)
        # Count how many tasks triggered ANY repair turn (`calls > 1`) vs AST multiplicity (`guard_triggered > 0`)
        any_warn = sum(1 for r in sub if r["StaticGuard"]["calls"] > 1)
        ast_warn = sum(1 for r in sub if r["StaticGuard"]["guard_triggered"] > 0)
        arms_d = {}
        for arm in ("NoGuard", "StaticGuard", "Blind1Hop", "DiagExpand"):
            solved = sum(r[arm]["passed"] for r in sub)
            r_t1 = sum(1 for r in sub if r["Turn1_Initial"]["passed"] == 0 and r[arm]["passed"] == 1)
            l_t1 = sum(1 for r in sub if r["Turn1_Initial"]["passed"] == 1 and r[arm]["passed"] == 0)
            r_ng = sum(1 for r in sub if r["NoGuard"]["passed"] == 0 and r[arm]["passed"] == 1)
            l_ng = sum(1 for r in sub if r["NoGuard"]["passed"] == 1 and r[arm]["passed"] == 0)
            arms_d[arm] = {
                "solved": solved,
                "ex_pct": round(100.0 * solved / n, 2),
                "avg_ptok": round(sum(r[arm]["ptok"] for r in sub) / n, 1),
                "avg_calls": round(sum(r[arm]["calls"] for r in sub) / n, 2),
                "vs_Turn1_rescues_regressions": f"+{r_t1} / -{l_t1}",
                "vs_NoGuard_rescues_regressions": f"+{r_ng} / -{l_ng}",
            }
        out["strata"][st] = {
            "n": n,
            "Turn1_Solved": t1_pass,
            "tasks_triggering_repair_warning": any_warn,
            "tasks_triggering_explicit_join_ast_warning": ast_warn,
            "note_on_triggers": "gpt-4.1 predominantly emits `WHERE hadm_id IN (SELECT ...)` semi-joins on MIMIC-IV rather than flat `JOIN`s, so repair triggers are 0-row/column warnings (`calls > 1`) rather than flat-join AST fanout.",
            "arms": arms_d,
        }
    return out


def main() -> None:
    out_dir = HERE / "strong_accept_final/fs_release_boundary_120"
    cache_dir = out_dir / "items_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify Reviewer's minimal 2x3=6 SQLite witness!
    min_witness = verify_minimal_reviewer_witness()
    print("=== 1. MINIMAL REVIEWER WITNESS VERIFIED ===\n", json.dumps(min_witness, indent=2), flush=True)

    # 2. Extract complete 100-task EHRSQL-2024 ledger!
    ehr100_ledger = audit_ehrsql2024_100_complete()
    print("=== 2. COMPLETE 100-TASK EHRSQL-2024 LEDGER ===\n", json.dumps(ehr100_ledger["strata"]["OVERALL"], indent=2), flush=True)

    # 3. Assemble 120-Task Blind 3-Regime Benchmark (`40` Entity + `40` Safe 1:N Detail + `40` Sibling-Multiplied Detail)!
    base_80 = build_grain_contrast_80_benchmark()
    for t in base_80:
        if t["grain"] == "ENTITY_DEDUP":
            t["question"] = re.sub(r"\bHow many distinct\b", "How many", t["question"], flags=re.I)
    mult_detail_40 = build_40_multiplied_detail_tasks()
    all_120 = base_80 + mult_detail_40
    assert len(all_120) == 120
    print(f"[GrainBoundary-120 Ready] 40 ENTITY + 40 SAFE_DETAIL + 40 MULTIPLIED_DETAIL = {len(all_120)} verified tasks!", flush=True)

    unique_dbs = {t["db"]: Path(t["db_path"]) for t in all_120}
    db_prof = {d: profile_spider2_db(p) for d, p in unique_dbs.items()}
    db_keys = {d: profile_db_schema_and_keys(p) for d, p in unique_dbs.items()}
    db_fks = {d: extract_fk_edges(p) for d, p in unique_dbs.items()}

    client = OpenAI(base_url="https://api.openai.com/v1", api_key=os.environ['OPENAI_API_KEY'], timeout=90.0)

    def call_llm(msgs: list[dict[str, str]]) -> tuple[str, int]:
        for att in range(5):
            try:
                r = client.chat.completions.create(model=MODEL_ID, messages=msgs, temperature=0.0, max_tokens=MAX_COMPLETION_TOK)  # type: ignore[arg-type]
                return str(r.choices[0].message.content or ""), int(getattr(r.usage, "prompt_tokens", 0) or 0)
            except Exception:
                time.sleep(0.8 * (att + 1))
        return "", 0

    def extract_sql(txt: str) -> str:
        m = re.search(r"```sql\s*([\s\S]*?)```", txt, re.I)
        if m:
            return m.group(1).strip()
        m2 = re.search(r"((?:WITH|SELECT)\b[\s\S]*)", txt, re.I)
        return m2.group(1).strip() if m2 else "SELECT 1"

    def exec_scalar(db_p: Path, sq: str) -> tuple[bool, float | None, str]:
        s = (sq or "").strip().rstrip(";")
        if not re.match(r"^(?:SELECT|WITH)\b", s, re.I):
            return False, None, "Non-SELECT"
        conn = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True, timeout=5.0)
        t_st = time.perf_counter()
        conn.set_progress_handler(lambda: 1 if (time.perf_counter() - t_st) > 6.0 else 0, 20000)
        try:
            conn.execute("PRAGMA query_only = ON;")
            row = conn.execute(s).fetchone()
            if not row or row[0] is None:
                return True, None, "0/NULL"
            return True, float(row[0]), f"val={row[0]}"
        except Exception as e:
            return False, None, str(e)[:200]
        finally:
            conn.close()

    def eval_120_item(tk: dict[str, Any]) -> dict[str, Any]:
        cf = cache_dir / f"{tk['id']}.json"
        if cf.is_file():
            return json.loads(cf.read_text(encoding="utf-8"))

        d = tk["db"]
        dp = Path(tk["db_path"])
        prof = db_prof[d]
        tc, tuk = db_keys[d]
        fks = db_fks[d]
        real_tn = {tn.lower(): tn for tn in prof}

        q_words = set(re.findall(r"[a-z0-9_]{3,}", tk["question"].lower()))
        ranked_t = sorted(
            prof.items(),
            key=lambda kv: (-2 * len(q_words & (set(kv[0].lower().split("_")) | {c.lower() for c in kv[1]["columns"]})), -kv[1]["rows"]),
        )
        init_lines = [f"Database `{d}` Top-4 Tables (first 6 columns):"]
        for tn, ti in ranked_t[:4]:
            cs = [cn for cn in list(ti["columns"].keys())[:6]]
            init_lines.append(f"- `{tn}`: {', '.join(cs)}")
        base_msgs = [
            {"role": "system", "content": "Write a single SQLite query inside ```sql ... ``` returning the exact requested count."},
            {"role": "user", "content": "\n".join(init_lines) + f"\n\nQuestion: {tk['question']}"},
        ]

        txt_0, pt_0 = call_llm(base_msgs)
        sql_0 = extract_sql(txt_0)
        ok_0, val_0, err_0 = exec_scalar(dp, sql_0)
        t1_pass = int(ok_0 and val_0 is not None and abs(val_0 - tk["gold_val"]) <= 1e-2)

        def run_arm(mode: str) -> dict[str, Any]:
            msgs = list(base_msgs)
            cur_txt, cur_sql = txt_0, sql_0
            tot_pt = pt_0
            calls = 1
            expanded = False
            warn_cnt = 0
            released_cnt = 0

            for _ in range(1, 3):
                ok, val, err = exec_scalar(dp, cur_sql)
                is_zero = ok and (val is None or abs(val) < 1e-9)
                fst = analyze_join_fanned_tables_and_warning(cur_sql, tc, tuk)
                warned = fst["warned"]
                if warned:
                    warn_cnt += 1

                if mode == "NoGuard":
                    if ok and val is not None:
                        break
                    fb = f"SQLite Error: {err}. Output corrected ```sql ... ```."
                elif mode == "Blind1Hop":
                    if ok and not is_zero and not warned:
                        break
                    fl = []
                    if warned:
                        fl.append(f"AST_MULTIPLICITY_BLOCK: {fst['diag']} Rewrite using COUNT(DISTINCT pk), CTE pre-aggregation, or WHERE EXISTS (...) to eliminate fanout!")
                    if not ok:
                        fl.append(f"SQLite Error: {err}")
                    elif is_zero:
                        fl.append("Query returned 0 count; verify exact string case/filter values.")
                    if not expanded:
                        fl.append(build_blind_1hop_full_dump(cur_sql, d, prof, tuk, fks))
                        expanded = True
                    fb = "\n".join(fl) + "\nOutput corrected ```sql ... ```."
                elif mode in ("NaiveTextAllow", "FSGrounded_Ours"):
                    if warned and ok and not is_zero:
                        if mode == "NaiveTextAllow":
                            rel = frozen_grain_intent_gate(tk["question"], "COUNT_MULTIPLICITY" if fst["warn_kind"] == "COUNT_JOIN" else "CHASM_SUM_AVG", fst["diag"])
                        else:
                            rel = fs_grounded_release_gate(tk["question"], fst)
                    else:
                        rel = False
                    if rel:
                        released_cnt += 1
                    eff_warn = warned and not rel
                    if ok and not is_zero and not eff_warn:
                        break
                    fl = []
                    if eff_warn:
                        r_tgt = resolve_question_target_table(tk["question"], fst["joined_tables"])
                        tgt_hint = f" Target table `{r_tgt}` is in fanned_tables {sorted(fst['fanned_tables'])}; filter sibling tables via `WHERE EXISTS (SELECT 1 FROM ...)` or `COUNT(DISTINCT pk)`!" if (r_tgt and r_tgt in fst["fanned_tables"]) else ""
                        fl.append(f"AST_MULTIPLICITY_BLOCK: {fst['diag']}{tgt_hint}")
                    if not ok:
                        fl.append(f"SQLite Error: {err}")
                    elif is_zero:
                        vp = probe_zero_row_columns(dp, cur_sql, tc, real_tn)
                        fl.append(f"Query returned 0 count. {vp}")
                    fl.append(build_selective_diag_patch(tk["question"], "", cur_sql, d, dp, prof, tc, tuk, fks, ok, err, (0 if is_zero else 1), eff_warn))
                    fb = "\n".join(fl) + "\nOutput corrected ```sql ... ```."
                else:
                    raise ValueError(mode)

                msgs.append({"role": "assistant", "content": cur_txt})
                msgs.append({"role": "user", "content": fb})
                cur_txt, pn = call_llm(msgs)
                tot_pt += pn
                calls += 1
                cur_sql = extract_sql(cur_txt)

            ok_f, val_f, _ = exec_scalar(dp, cur_sql)
            passed = int(ok_f and val_f is not None and abs(val_f - tk["gold_val"]) <= 1e-2)
            return {"passed": passed, "ptok": tot_pt, "calls": calls, "warn_cnt": warn_cnt, "released_cnt": released_cnt, "sql": cur_sql[:400]}

        rec = {
            "id": tk["id"], "db": d, "grain": tk["grain"], "question": tk["question"], "gold_val": tk["gold_val"],
            "Turn1": {"passed": t1_pass, "ptok": pt_0, "sql": sql_0[:400]},
            "NoGuard": run_arm("NoGuard"),
            "NaiveTextAllow": run_arm("NaiveTextAllow"),
            "Blind1Hop": run_arm("Blind1Hop"),
            "FSGrounded_Ours": run_arm("FSGrounded_Ours"),
        }
        cf.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        return rec

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        recs_120 = list(ex.map(eval_120_item, all_120))
    recs_120.sort(key=lambda r: r["id"])
    print(f"[GrainBoundary-120 Done in {time.perf_counter()-t0:.1f}s]", flush=True)

    def sum_regime(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        res = {"n": n, "Turn1_Passed": sum(r["Turn1"]["passed"] for r in sub), "arms": {}}
        for arm in ("NoGuard", "NaiveTextAllow", "Blind1Hop", "FSGrounded_Ours"):
            v = [r[arm]["passed"] for r in sub]
            resc = sum(1 for r in sub if r["NoGuard"]["passed"] == 0 and r[arm]["passed"] == 1)
            regr = sum(1 for r in sub if r["NoGuard"]["passed"] == 1 and r[arm]["passed"] == 0)
            w_fired = sum(1 for r in sub if r[arm]["warn_cnt"] > 0)
            rel_fired = sum(1 for r in sub if r[arm]["released_cnt"] > 0)
            res["arms"][arm] = {
                "solved": sum(v),
                "ex_pct": round(100.0 * sum(v) / n, 2),
                "avg_ptok": round(sum(r[arm]["ptok"] for r in sub) / n, 1),
                "avg_calls": round(sum(r[arm]["calls"] for r in sub) / n, 2),
                "tasks_warned": w_fired,
                "tasks_released_without_rewrite": rel_fired,
                "vs_NoGuard": {"rescues_0to1": resc, "regressions_1to0": regr, "net": resc - regr},
            }
        return res

    v_fs = [r["FSGrounded_Ours"]["passed"] for r in recs_120]
    v_nt = [r["NaiveTextAllow"]["passed"] for r in recs_120]
    v_bh = [r["Blind1Hop"]["passed"] for r in recs_120]
    w_nt = sum(1 for a, b in zip(v_fs, v_nt) if a == 1 and b == 0)
    l_nt = sum(1 for a, b in zip(v_fs, v_nt) if a == 0 and b == 1)
    w_bh = sum(1 for a, b in zip(v_fs, v_bh) if a == 1 and b == 0)
    l_bh = sum(1 for a, b in zip(v_fs, v_bh) if a == 0 and b == 1)

    final_summary = {
        "Minimal_SQLite_2x3_Witness": min_witness,
        "EHRSQL2024_100_Complete_Ledger": ehr100_ledger,
        "GrainBoundary_120_3Regime_Blind_Evaluation": {
            "OVERALL_120": sum_regime(recs_120),
            "Regime1_ENTITY_DEDUP_40": sum_regime([r for r in recs_120 if r["grain"] == "ENTITY_DEDUP"]),
            "Regime2_SAFE_1N_DETAIL_40": sum_regime([r for r in recs_120 if r["grain"] == "DETAIL_EVENTS"]),
            "Regime3_MULTIPLIED_DETAIL_40": sum_regime([r for r in recs_120 if r["grain"] == "MULTIPLIED_DETAIL"]),
            "FSGrounded_vs_NaiveTextAllow": {
                "wins": w_nt, "losses": l_nt, "delta_pp": round(100.0 * (sum(v_fs) - sum(v_nt)) / 120.0, 2),
                "mcnemar_p": float(binomtest(min(w_nt, l_nt), w_nt + l_nt, 0.5).pvalue) if (w_nt + l_nt) else 1.0,
            },
            "FSGrounded_vs_Blind1Hop": {
                "wins": w_bh, "losses": l_bh, "delta_pp": round(100.0 * (sum(v_fs) - sum(v_bh)) / 120.0, 2),
                "mcnemar_p": float(binomtest(min(w_bh, l_bh), w_bh + l_bh, 0.5).pvalue) if (w_bh + l_bh) else 1.0,
            },
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(final_summary, indent=2) + "\n", encoding="utf-8")
    print("=== FINAL RELEASE-BOUNDARY SUMMARY ===\n", json.dumps(final_summary["GrainBoundary_120_3Regime_Blind_Evaluation"], indent=2), flush=True)


if __name__ == "__main__":
    main()
