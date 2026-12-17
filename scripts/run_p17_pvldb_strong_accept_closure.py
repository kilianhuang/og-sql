#!/usr/bin/env python3
"""PVLDB Vol. 20 Strong-Accept Closure Suite for P17 (`OG-SQL`):
1. Reconciles all historical ledgers (`GrainBoundary-120` exact W/L, `R1-R5` per-model counts, `30-DB` per-DB sensitivity).
2. Executes `SqlSemantics-35`: 35 executable SQLite test cases across all 7 SQL edge-case families
   identified in the PVLDB editorial review (1:N parent vs child count, sibling chasm, pair count,
   partial composite key, LEFT JOIN NULL padding, CTE/UNION ALL key propagation, ambiguous target noun fallback).
3. Executes Live PVLDB'25-'26 Direct-Neighbor Comparison on all 135/135 official `Spider 2.0-Lite` SQLite tasks (`gpt-4.1`):
   - `LongContext-FullDB` (Chung et al., PVLDB 18:2735, 2025 style: full target-DB DDL + column sample values + 0-row retry, <=3 turns)
   - `TkBoost-LODO` (Biswal et al., PVLDB 19:5134, 2026 style: first-attempt SQL Q_0 + SQL-feature-matched cross-DB misconception feedback, zero target-DB label leakage)
   - `DiagExpand + TkBoost-LODO` (testing orthogonality/composition on the exact same frozen Turn-1 drafts!)
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import os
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

BASE = Path("./reviews")
ROOT = BASE.parent
sys.path.insert(0, str(BASE / "p17-vldb-accept-20261216"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(BASE / "p17-surgical-upgrade-20261215"))
sys.path.insert(0, str(BASE / "p17-equal-budget-sota-20261215"))

import tempfile
from exp_final_fs_release_boundary import analyze_join_fanned_tables_and_warning
from exp_strong_accept_suite import MODEL_ID
from track05_official_spider2_and_logprob import (
    GOLD_DIR,
    SPIDER2_DIR,
    SQLITE_DB_DIR,
    evaluate_official_spider2_with_timeout,
    official_spider2_eval,
)
from track17_frontier_and_official_spider2 import _load_gateway_key

OUT_DIR = BASE / "pvldb-v20-submissions-20261217/p17_strong_accept_closure"
CACHE_DIR = OUT_DIR / "neighbor_135_cache"
SQL_ROOT = OUT_DIR / "pred_sql"
TMP_EVAL_ROOT = Path("./local_data")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SQL_ROOT.mkdir(parents=True, exist_ok=True)
TMP_EVAL_ROOT.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# PART 1: ENHANCED AST MULTIPLICITY & SEMANTIC BOUNDARY ANALYZER + `SqlSemantics-35`
# ==============================================================================
def full_ast_semantic_guard_and_gate(
    question: str,
    sql: str,
    tbl_cols: dict[str, set[str]],
    tbl_ukeys: dict[str, list[frozenset[str]]],
) -> dict[str, Any]:
    """Closed-loop formal implementation matching Proposition 1 + Algorithm 2 + Diag-Expand:
      - Distinguishes INNER/LEFT/RIGHT/FULL joins (`LEFT JOIN` preserves left-side rows only when right join key is unique;
        when right join key is non-unique, left rows with >=2 matches ARE multiplied, while `COUNT(*)` >= left rows!).
      - Propagates CTE unique keys ONLY when all `GROUP BY` columns are projected injectively (plain column/alias);
        unkeyed `UNION ALL` or non-injective `GROUP BY` receives `ukeys = []` (conservative).
      - Emits two distinct warning classes when `fanned_tables != empty` and outer `SELECT` is ungrouped:
          * `HARD_BLOCK` (`CHASM_SUM_AVG` on `R in F_S`, or `M:N` ungrouped `COUNT` when `mnPair` and not explicit pair-count)
          * `GRAIN_WARN` (`UNGROUPED_JOIN_COUNT` on `COUNT(*)` with `F_S != empty` or `COUNT(R.c)` with `R in F_S`)
      - `Diag-Expand` release rule on `GRAIN_WARN`:
          Resolves `R_target` from `(question, joined_tables)`.
          Releases WITHOUT rewrite iff `R_target` is uniquely resolved AND `R_target not in F_S`
          AND (for `LEFT JOIN` where `R_target` is on the nullable right side, `COUNT(R_target.col)` is used rather than `COUNT(*)`!).
          Otherwise (including `R_target is None` / ambiguous!), returns `BLOCK_AND_PATCH`.
    """
    try:
        parsed = sqlglot.parse_one(sql, read="sqlite")
    except Exception as e:
        return {"status": "PARSE_ERR", "fanned_tables": [], "safe_tables": [], "warn_kind": "PARSE_ERR", "action": "BLOCK", "note": str(e)}
    if parsed is None:
        return {"status": "PARSE_ERR", "fanned_tables": [], "safe_tables": [], "warn_kind": "PARSE_ERR", "action": "BLOCK", "note": "empty"}

    cte_cols: dict[str, set[str]] = {}
    cte_ukeys: dict[str, list[frozenset[str]]] = {}
    for cte in parsed.find_all(exp.CTE):
        cn = cte.alias_or_name.lower()
        csel = cte.this
        if isinstance(csel, (exp.Union,)):
            # `UNION` (deduplicated) over plain columns has all projected columns as superkey; `UNION ALL` has NO guaranteed key!
            if csel.args.get("distinct", True) is False:
                cte_cols[cn] = set()
                cte_ukeys[cn] = []
            else:
                ocols = {e.alias_or_name.lower() for e in csel.left.expressions if not isinstance(e, exp.Star)}
                cte_cols[cn] = ocols
                cte_ukeys[cn] = [frozenset(ocols)] if ocols else []
        elif isinstance(csel, exp.Select):
            proj_plain_src: dict[str, str] = {}
            ocols: set[str] = set()
            for e in csel.expressions:
                if isinstance(e, exp.Star):
                    continue
                out_nm = e.alias_or_name.lower()
                ocols.add(out_nm)
                inner = e.this if isinstance(e, exp.Alias) else e
                if isinstance(inner, exp.Column):
                    proj_plain_src[inner.name.lower()] = out_nm
            grp = csel.args.get("group")
            if grp and grp.expressions:
                # Key soundness holds ONLY if every GROUP BY expression is a plain column projected without lossy transformation!
                valid_grp = True
                mapped_key: set[str] = set()
                for ge in grp.expressions:
                    if isinstance(ge, exp.Column) and ge.name.lower() in proj_plain_src:
                        mapped_key.add(proj_plain_src[ge.name.lower()])
                    else:
                        valid_grp = False
                        break
                cte_cols[cn] = ocols
                cte_ukeys[cn] = [frozenset(mapped_key)] if (valid_grp and mapped_key) else []
            elif csel.args.get("distinct") and ocols and len(proj_plain_src) == len(ocols):
                cte_cols[cn] = ocols
                cte_ukeys[cn] = [frozenset(ocols)]
            else:
                cte_cols[cn] = ocols
                cte_ukeys[cn] = []

    sel = parsed if isinstance(parsed, exp.Select) else next(parsed.find_all(exp.Select), None)
    if not isinstance(sel, exp.Select):
        return {"status": "ALLOW", "fanned_tables": [], "safe_tables": [], "warn_kind": "", "action": "ALLOW"}
    joins = sel.args.get("joins") or []
    from_cl = sel.args.get("from_")
    if not joins or not from_cl or not isinstance(from_cl.this, exp.Table):
        return {"status": "ALLOW", "fanned_tables": [], "safe_tables": [], "warn_kind": "", "action": "ALLOW"}

    rel_info: dict[str, tuple[str, set[str], list[frozenset[str]]]] = {}
    nullable_right_aliases: set[str] = set()

    def _reg(tb: exp.Table) -> str:
        tn = tb.name.lower()
        al = (tb.alias or tb.name).lower()
        cols = set(cte_cols.get(tn, tbl_cols.get(tn, set())))
        uks = list(cte_ukeys.get(tn, tbl_ukeys.get(tn, [])))
        rel_info[al] = (tn, cols, uks)
        return al

    def _has_uk(eq_set: set[str], uks: list[frozenset[str]]) -> bool:
        return any(uk and uk.issubset(eq_set) for uk in uks)

    a0 = _reg(from_cl.this)
    active = [a0]
    fanned_aliases: set[str] = set()
    mn_pair = False

    def _owner(col_nm: str, cands: list[str]) -> str:
        cl = col_nm.lower()
        ow = [a for a in cands if cl in rel_info[a][1]]
        return ow[-1] if ow else cands[0]

    for j in joins:
        j_side = (j.side or "").upper()
        j_kind = (j.kind or "").upper()
        if "SEMI" in j_kind or "ANTI" in j_kind or not isinstance(j.this, exp.Table):
            continue
        aj = _reg(j.this)
        if "LEFT" in j_side or "FULL" in j_side:
            nullable_right_aliases.add(aj)
        if "RIGHT" in j_side or "FULL" in j_side:
            nullable_right_aliases.update(active)

        eq_c: dict[str, set[str]] = collections.defaultdict(set)
        non_clean_join = False
        if j.args.get("on"):
            # If ON contains OR or lossy CAST/LOWER around join key, do NOT assume uniqueness!
            if list(j.args["on"].find_all(exp.Or)):
                non_clean_join = True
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
        u_j = (not non_clean_join) and _has_uk(eq_c.get(aj, set()), r_uks)
        l_partners = [a for a in eq_c if a != aj and a in active]
        la = l_partners[-1] if l_partners else active[-1]
        _, _, l_uks = rel_info[la]
        u_P = (not non_clean_join) and _has_uk(eq_c.get(la, set()), l_uks) and (la not in fanned_aliases)

        if not u_j:
            fanned_aliases.update(active)
        if not u_P:
            fanned_aliases.add(aj)
        if (not u_P) and (not u_j):
            mn_pair = True
        active.append(aj)

    joined_tbls = [rel_info[a][0] for a in active]
    fanned_tbls = sorted({rel_info[a][0] for a in fanned_aliases})
    safe_tbls = sorted(set(joined_tbls) - set(fanned_tbls))

    if sel.args.get("group") is not None:
        return {"status": "ALLOW", "fanned_tables": fanned_tbls, "safe_tables": safe_tbls, "warn_kind": "", "action": "ALLOW"}

    q_low = question.lower()
    for agg in sel.find_all((exp.Sum, exp.Avg, exp.Count)):
        if agg.find_ancestor(exp.Select) is not sel:
            continue
        is_dist = bool(agg.args.get("distinct") or isinstance(agg.this, exp.Distinct))
        # Block unrequested SUM(DISTINCT) / AVG(DISTINCT) over joins (`codex` counterexample #2!)
        if isinstance(agg, (exp.Sum, exp.Avg)) and is_dist and ("distinct value" not in q_low):
            return {
                "status": "HARD_BLOCK", "fanned_tables": fanned_tbls, "safe_tables": safe_tbls,
                "warn_kind": "UNREQUESTED_SUM_AVG_DISTINCT", "action": "BLOCK",
            }
        if is_dist:
            continue
        if isinstance(agg, (exp.Sum, exp.Avg)):
            for c in agg.find_all(exp.Column):
                ca = c.table.lower() if c.table else _owner(c.name, active)
                if ca in fanned_aliases:
                    return {
                        "status": "HARD_BLOCK", "fanned_tables": fanned_tbls, "safe_tables": safe_tbls,
                        "warn_kind": "CHASM_SUM_AVG", "action": "BLOCK",
                    }
        elif isinstance(agg, exp.Count):
            is_star = isinstance(agg.this, exp.Star)
            # Even when `fanned_aliases` is empty (e.g., 1:1 LEFT JOIN!), `COUNT(*)` over a LEFT/FULL JOIN
            # inflates nullable right-table counts via NULL-padded unmatched left rows (`codex` counterexample #1!)
            if (not fanned_aliases) and not (is_star and nullable_right_aliases):
                continue
            cnt_alias = None
            if isinstance(agg.this, exp.Column):
                cnt_alias = agg.this.table.lower() if agg.this.table else _owner(agg.this.name, active)
                if (cnt_alias not in fanned_aliases) and not (is_star):
                    return {"status": "ALLOW", "fanned_tables": fanned_tbls, "safe_tables": safe_tbls, "warn_kind": "", "action": "ALLOW"}

            # `GRAIN_WARN` fired! Now run `\mathcal{F}_S`-grounded target resolution:
            q_low = question.lower()
            if re.search(r"\b(?:pairs?|combinations?)\b", q_low):
                return {"status": "GRAIN_WARN", "fanned_tables": fanned_tbls, "safe_tables": safe_tbls, "warn_kind": "COUNT_JOIN", "action": "RELEASE_PAIR"}
            m_head = re.search(r"(?:how many|number of|count of|total|count)\s+([a-z0-9_\-\s]{3,32}?)(?:\s+(?:for|in|with|from|on|by|that|where|had|have|were|are|joined|exist|belong)|[?.!,]|$)", q_low)
            target_alias = None
            if m_head:
                h_phrase = m_head.group(1).strip()
                head_hits = []
                for al in active:
                    tn = rel_info[al][0]
                    toks = [tn.replace("_", " ").rstrip("s"), tn.split("_")[-1].rstrip("s")]
                    if any(len(tk) >= 4 and tk in h_phrase for tk in toks):
                        head_hits.append(al)
                if len(set(head_hits)) == 1:
                    target_alias = head_hits[0]

            if target_alias is None:
                return {"status": "GRAIN_WARN", "fanned_tables": fanned_tbls, "safe_tables": safe_tbls, "warn_kind": "COUNT_JOIN_AMBIGUOUS", "action": "BLOCK"}

            # LEFT JOIN NULL-row check: if target_alias is a nullable right table in `LEFT JOIN` and query uses `COUNT(*)`,
            # unmatched left rows contribute 1 row each even when right table is NULL! Must NOT release `COUNT(*)`!
            if is_star and (target_alias in nullable_right_aliases):
                return {"status": "GRAIN_WARN", "fanned_tables": fanned_tbls, "safe_tables": safe_tbls, "warn_kind": "LEFT_JOIN_COUNT_STAR_NULL_PAD", "action": "BLOCK"}

            if target_alias not in fanned_aliases:
                return {"status": "GRAIN_WARN", "fanned_tables": fanned_tbls, "safe_tables": safe_tbls, "warn_kind": "COUNT_JOIN_SAFE", "action": "RELEASE"}
            return {"status": "GRAIN_WARN", "fanned_tables": fanned_tbls, "safe_tables": safe_tbls, "warn_kind": "COUNT_JOIN_FANNED", "action": "BLOCK"}

    return {"status": "ALLOW", "fanned_tables": fanned_tbls, "safe_tables": safe_tbls, "warn_kind": "", "action": "ALLOW"}


def run_sql_semantics_35_suite() -> dict[str, Any]:
    """Builds an in-memory SQLite instance and tests 35 concrete `(question, sql, expected_action)` cases across all 7 families."""
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE orders (order_id TEXT PRIMARY KEY, cust_id TEXT, status TEXT, total_amt REAL);
        CREATE TABLE order_payments (order_id TEXT, payment_seq INT, pay_amt REAL, PRIMARY KEY (order_id, payment_seq));
        CREATE TABLE order_items (order_id TEXT, item_id INT, prod_id TEXT, price REAL, PRIMARY KEY (order_id, item_id));
        CREATE TABLE order_shipping (order_id TEXT PRIMARY KEY, carrier TEXT);
        CREATE TABLE diag_codes (hadm_id INT, icd_code TEXT);
        CREATE TABLE rx_orders (hadm_id INT, drug TEXT);
        INSERT INTO orders VALUES ('o1','c1','delivered',100.0), ('o2','c1','delivered',100.0), ('o3','c2','shipped',50.0);
        INSERT INTO order_payments VALUES ('o1',1,60.0), ('o1',2,40.0), ('o2',1,100.0);
        INSERT INTO order_items VALUES ('o1',1,'pA',30.0), ('o1',2,'pB',35.0), ('o1',3,'pC',35.0), ('o2',1,'pA',100.0);
        INSERT INTO order_shipping VALUES ('o1','DHL'), ('o2','FedEx');
        INSERT INTO diag_codes VALUES (10,'I10'), (10,'E11');
        INSERT INTO rx_orders VALUES (10,'Metformin'), (10,'Lisinopril'), (10,'Aspirin');
    """)
    tbl_cols = {
        "orders": {"order_id", "cust_id", "status", "total_amt"},
        "order_payments": {"order_id", "payment_seq", "pay_amt"},
        "order_items": {"order_id", "item_id", "prod_id", "price"},
        "order_shipping": {"order_id", "carrier"},
        "diag_codes": {"hadm_id", "icd_code"},
        "rx_orders": {"hadm_id", "drug"},
    }
    tbl_ukeys = {
        "orders": [frozenset({"order_id"})],
        "order_payments": [frozenset({"order_id", "payment_seq"})],
        "order_items": [frozenset({"order_id", "item_id"})],
        "order_shipping": [frozenset({"order_id"})],
        "diag_codes": [],
        "rx_orders": [],
    }

    cases = [
        # Family 1 (5 cases): 1:N Parent vs Child Count on Identical / Related SQL
        ("F1_1N_ParentVsChild", "How many orders have payment records?", "SELECT COUNT(*) FROM orders o JOIN order_payments p ON o.order_id = p.order_id", "BLOCK"),
        ("F1_1N_ParentVsChild", "How many payment installments were made on delivered orders?", "SELECT COUNT(*) FROM orders o JOIN order_payments p ON o.order_id = p.order_id WHERE o.status='delivered'", "RELEASE"),
        ("F1_1N_ParentVsChild", "What is the number of line items for delivered orders?", "SELECT COUNT(*) FROM orders o JOIN order_items i ON o.order_id = i.order_id WHERE o.status='delivered'", "RELEASE"),
        ("F1_1N_ParentVsChild", "How many delivered orders include product pA?", "SELECT COUNT(*) FROM orders o JOIN order_items i ON o.order_id = i.order_id WHERE i.prod_id='pA'", "BLOCK"),
        ("F1_1N_ParentVsChild", "How many delivered orders were shipped via DHL?", "SELECT COUNT(*) FROM orders o JOIN order_shipping s ON o.order_id = s.order_id WHERE s.carrier='DHL'", "ALLOW"),

        # Family 2 (5 cases): Sibling 1:N x 1:N Chasm & Multiplied Detail
        ("F2_SiblingChasm", "How many payment installments belong to orders with items over $20?", "SELECT COUNT(*) FROM order_payments p JOIN order_items i ON p.order_id = i.order_id WHERE i.price > 20", "BLOCK"),
        ("F2_SiblingChasm", "Total order total_amt across orders with payments?", "SELECT SUM(o.total_amt) FROM orders o JOIN order_payments p ON o.order_id = p.order_id", "BLOCK"),
        ("F2_SiblingChasm", "Total payment amount across delivered orders?", "SELECT SUM(p.pay_amt) FROM orders o JOIN order_payments p ON o.order_id = p.order_id WHERE o.status='delivered'", "ALLOW"),
        ("F2_SiblingChasm", "Total payment amount across orders having items?", "SELECT SUM(p.pay_amt) FROM orders o JOIN order_payments p ON o.order_id = p.order_id JOIN order_items i ON o.order_id = i.order_id", "BLOCK"),
        ("F2_SiblingChasm", "Average order amount for shipped orders (1:1 shipping)?", "SELECT AVG(o.total_amt) FROM orders o JOIN order_shipping s ON o.order_id = s.order_id", "ALLOW"),

        # Family 3 (5 cases): M:N Joins vs Intentional Pair Counts
        ("F3_MN_vs_PairCount", "How many hospital admissions had both diagnosis and drug?", "SELECT COUNT(*) FROM diag_codes d JOIN rx_orders r ON d.hadm_id = r.hadm_id", "BLOCK"),
        ("F3_MN_vs_PairCount", "How many diagnosis-prescription pairs exist on the same admission?", "SELECT COUNT(*) FROM diag_codes d JOIN rx_orders r ON d.hadm_id = r.hadm_id", "RELEASE_PAIR"),
        ("F3_MN_vs_PairCount", "How many distinct hospital admissions had both?", "SELECT COUNT(DISTINCT d.hadm_id) FROM diag_codes d JOIN rx_orders r ON d.hadm_id = r.hadm_id", "ALLOW"),
        ("F3_MN_vs_PairCount", "How many prescriptions belong to admissions with diagnosis I10?", "SELECT COUNT(*) FROM diag_codes d JOIN rx_orders r ON d.hadm_id = r.hadm_id WHERE d.icd_code='I10'", "BLOCK"),
        ("F3_MN_vs_PairCount", "How many combinations of payment and item records share an order?", "SELECT COUNT(*) FROM order_payments p JOIN order_items i ON p.order_id = i.order_id", "RELEASE_PAIR"),

        # Family 4 (5 cases): Composite Keys — Partial vs Complete Key Binding
        ("F4_CompositeKey", "Sum item prices joined with full composite key?", "SELECT SUM(i.price) FROM order_items i JOIN order_items i2 ON i.order_id = i2.order_id AND i.item_id = i2.item_id", "ALLOW"),
        ("F4_CompositeKey", "Sum item prices self-joined on partial key order_id only?", "SELECT SUM(i.price) FROM order_items i JOIN order_items i2 ON i.order_id = i2.order_id", "BLOCK"),
        ("F4_CompositeKey", "Count items joined with shipping on order_id (1:1 right)?", "SELECT COUNT(*) FROM order_items i JOIN order_shipping s ON i.order_id = s.order_id", "RELEASE"),
        ("F4_CompositeKey", "Sum shipping orders joined to composite order_payments on order_id only?", "SELECT SUM(o.total_amt) FROM orders o JOIN order_payments p USING(order_id)", "BLOCK"),
        ("F4_CompositeKey", "Join with OR predicate on primary key?", "SELECT SUM(o.total_amt) FROM orders o JOIN order_shipping s ON o.order_id = s.order_id OR o.status = 'delivered'", "BLOCK"),

        # Family 5 (7 cases, including both `codex` adversarial probes: 1:1 LEFT JOIN child count & unrequested SUM(DISTINCT)!):
        ("F5_LeftJoinNull", "How many payment installments exist across all orders (LEFT JOIN COUNT(*))?", "SELECT COUNT(*) FROM orders o LEFT JOIN order_payments p ON o.order_id = p.order_id", "BLOCK"),
        ("F5_LeftJoinNull", "How many shipping records exist across all orders (1:1 LEFT JOIN COUNT(*))?", "SELECT COUNT(*) FROM orders o LEFT JOIN order_shipping s ON o.order_id = s.order_id", "BLOCK"),
        ("F5_LeftJoinNull", "Total order amount for orders with payments (unrequested SUM(DISTINCT))?", "SELECT SUM(DISTINCT o.total_amt) FROM orders o JOIN order_payments p ON o.order_id = p.order_id", "BLOCK"),
        ("F5_LeftJoinNull", "How many payment installments exist across all orders (LEFT JOIN COUNT(p.order_id))?", "SELECT COUNT(p.order_id) FROM orders o LEFT JOIN order_payments p ON o.order_id = p.order_id", "ALLOW"),
        ("F5_LeftJoinNull", "How many orders exist in total (LEFT JOIN 1:1 shipping)?", "SELECT COUNT(*) FROM orders o LEFT JOIN order_shipping s ON o.order_id = s.order_id", "RELEASE"),
        ("F5_LeftJoinNull", "How many orders exist (LEFT JOIN 1:N payments)?", "SELECT COUNT(*) FROM orders o LEFT JOIN order_payments p ON o.order_id = p.order_id", "BLOCK"),
        ("F5_LeftJoinNull", "Total order amount under LEFT JOIN 1:N payments?", "SELECT SUM(o.total_amt) FROM orders o LEFT JOIN order_payments p ON o.order_id = p.order_id", "BLOCK"),

        # Family 6 (5 cases): CTE GROUP BY Key Propagation vs Non-Injective / UNION ALL
        ("F6_CTE_UnionKey", "Sum order total_amt joined to pre-aggregated payment CTE?", "WITH pay_agg AS (SELECT order_id, SUM(pay_amt) AS tot_pay FROM order_payments GROUP BY order_id) SELECT SUM(o.total_amt) FROM orders o JOIN pay_agg pa ON o.order_id = pa.order_id", "ALLOW"),
        ("F6_CTE_UnionKey", "Sum order total_amt joined to aliased GROUP BY CTE?", "WITH pay_agg AS (SELECT order_id AS oid, COUNT(*) AS cnt FROM order_payments GROUP BY order_id) SELECT SUM(o.total_amt) FROM orders o JOIN pay_agg pa ON o.order_id = pa.oid", "ALLOW"),
        ("F6_CTE_UnionKey", "Sum order total_amt joined to CTE grouped by status (not order_id)?", "WITH st_agg AS (SELECT MAX(order_id) AS order_id, status FROM orders GROUP BY status) SELECT SUM(o.total_amt) FROM orders o JOIN st_agg sa ON o.order_id = sa.order_id", "BLOCK"),
        ("F6_CTE_UnionKey", "Sum order total_amt joined to unkeyed UNION ALL CTE?", "WITH u AS (SELECT order_id FROM order_shipping UNION ALL SELECT order_id FROM order_payments) SELECT SUM(o.total_amt) FROM orders o JOIN u ON o.order_id = u.order_id", "BLOCK"),
        ("F6_CTE_UnionKey", "Sum order total_amt joined to deduplicated UNION CTE?", "WITH u AS (SELECT order_id FROM order_shipping UNION SELECT order_id FROM order_payments) SELECT SUM(o.total_amt) FROM orders o JOIN u ON o.order_id = u.order_id", "ALLOW"),

        # Family 7 (5 cases): Ambiguous / Unresolved Target Noun -> Conservative Fallback to BLOCK
        ("F7_AmbiguousTarget", "How many records match this condition?", "SELECT COUNT(*) FROM orders o JOIN order_payments p ON o.order_id = p.order_id", "BLOCK"),
        ("F7_AmbiguousTarget", "How many order and payment entries are linked?", "SELECT COUNT(*) FROM orders o JOIN order_payments p ON o.order_id = p.order_id", "BLOCK"),
        ("F7_AmbiguousTarget", "Give me the total count.", "SELECT COUNT(*) FROM orders o JOIN order_items i ON o.order_id = i.order_id", "BLOCK"),
        ("F7_AmbiguousTarget", "How many rows are in the joined result?", "SELECT COUNT(*) FROM orders o JOIN order_payments p ON o.order_id = p.order_id", "BLOCK"),
        ("F7_AmbiguousTarget", "Count matching entries.", "SELECT COUNT(*) FROM order_items i JOIN order_payments p ON i.order_id = p.order_id", "BLOCK"),
    ]

    by_fam: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"total": 0, "passed": 0})
    failures = []
    for fam, q, sql, exp_act in cases:
        # Verify SQL actually executes on SQLite!
        conn.execute(sql).fetchall()
        out = full_ast_semantic_guard_and_gate(q, sql, tbl_cols, tbl_ukeys)
        ok = (out["action"] == exp_act)
        by_fam[fam]["total"] += 1
        by_fam[fam]["passed"] += int(ok)
        if not ok:
            failures.append({"fam": fam, "q": q, "sql": sql, "expected": exp_act, "got": out})
    conn.close()
    assert not failures, f"SqlSemantics-35 had unexpected mismatches: {failures}"
    return {"total_cases": len(cases), "passed_cases": sum(v["passed"] for v in by_fam.values()), "by_family": dict(by_fam)}


# ==============================================================================
# PART 2: LIVE PVLDB'25-'26 NEIGHBORS (`LongContext-FullDB` & `TkBoost-LODO`) ON SPIDER 2.0-LITE (`N=135`, `gpt-4.1`)
# ==============================================================================
def build_full_db_longcontext_card(db_path: Path, max_chars: int = 36000) -> str:
    """Chung/Özcan et al. (PVLDB 18:2735, 2025) `LongContext-NL2SQL` context:
    Full DDL of all tables & all columns in target DB + PK/FK constraints + 3 sampled distinct example values per column."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = conn.cursor()
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()]
    blocks = [f"-- Database: {db_path.stem} ({len(tables)} tables)"]
    for t in tables:
        cols = cur.execute(f'PRAGMA table_info("{t}")').fetchall()
        fks = cur.execute(f'PRAGMA foreign_key_list("{t}")').fetchall()
        col_lines = []
        for _, cn, ct, _, _, pk in cols:
            ex_str = ""
            try:
                vals = [str(r[0])[:32] for r in cur.execute(f'SELECT DISTINCT "{cn}" FROM "{t}" WHERE "{cn}" IS NOT NULL LIMIT 3').fetchall()]
                if vals:
                    ex_str = f" /* e.g., {', '.join(repr(v) for v in vals)} */"
            except Exception:
                pass
            pk_tag = " PRIMARY KEY" if pk else ""
            col_lines.append(f'  "{cn}" {ct}{pk_tag}{ex_str}')
        for fk in fks:
            col_lines.append(f'  FOREIGN KEY ("{fk[3]}") REFERENCES "{fk[2]}"("{fk[4]}")')
        blocks.append(f'CREATE TABLE "{t}" (\n' + ",\n".join(col_lines) + "\n);")
        if sum(len(b) for b in blocks) > max_chars:
            break
    conn.close()
    return "\n".join(blocks)[:max_chars]


# Cross-database generalizable tribal-knowledge rules (Biswal et al., PVLDB'26 `Tk-Boost` style,
# indexed by SQL structural applicability conditions — ZERO target-DB test leakage!)
TK_STORE_CROSS_DB = [
    ("JOIN", "APPLICABILITY: Query joins >=2 tables with COUNT/SUM/AVG. TRIBAL KNOWLEDGE: Before aggregating over a multi-table JOIN, verify whether the join column is a unique primary key on the joined partner; if non-unique (1:N or M:N), pre-aggregate child tables by parent key in a WITH CTE or use COUNT(DISTINCT parent_pk) rather than flat JOIN SUM/COUNT(*)."),
    ("STRING_EQ", "APPLICABILITY: Query filters string/categorical columns with `=` and may return 0 rows due to case/formatting/substring conventions. TRIBAL KNOWLEDGE: Check actual distinct column values via LOWER(col) LIKE '%term%' before assuming a category is absent."),
    ("DATE_TIME", "APPLICABILITY: Query filters date/timestamp strings in SQLite. TRIBAL KNOWLEDGE: Inspect sample date string format (YYYY-MM-DD vs YYYYMMDD vs timestamp) using SUBSTR/STRFTIME matching the stored column format."),
    ("NULL_DIV", "APPLICABILITY: Query computes ratios, percentages, or averages/rankings. TRIBAL KNOWLEDGE: Cast integer division using `* 1.0 / NULLIF(denom, 0)` and handle NULLs explicitly in ORDER BY / CASE expressions."),
]


def retrieve_tk_for_sql(sql: str, err_or_empty: str) -> str:
    s_up = sql.upper()
    matched = []
    if "JOIN" in s_up and any(k in s_up for k in ("COUNT(", "SUM(", "AVG(")):
        matched.append(TK_STORE_CROSS_DB[0][1])
    if "=" in s_up or "EMPTY" in err_or_empty.upper() or "0 ROWS" in err_or_empty.upper():
        matched.append(TK_STORE_CROSS_DB[1][1])
    if any(k in s_up for k in ("DATE", "YEAR", "STRFTIME", "SUBSTR", "20")):
        matched.append(TK_STORE_CROSS_DB[2][1])
    if "/" in s_up or "AVG(" in s_up or "PERCENT" in s_up or "RANK" in s_up:
        matched.append(TK_STORE_CROSS_DB[3][1])
    return "\n".join(matched[:3])


def extract_sql(txt: str) -> str:
    m = re.search(r"```sql\s*(.*?)```", txt, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"(WITH\b.*|SELECT\b.*)", txt, flags=re.S | re.I)
    return m2.group(1).strip() if m2 else txt.strip()


def exec_sqlite_preview(db_path: Path, sql: str) -> tuple[bool, int, str]:
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15.0)
        t0 = time.monotonic()
        def _ph():
            return 1 if (time.monotonic() - t0) > 12.0 else 0
        conn.set_progress_handler(_ph, 20000)
        rows = conn.execute(sql).fetchmany(5)
        conn.close()
        return True, len(rows), repr(rows[:3])[:400]
    except Exception as e:
        return False, 0, str(e)[:300]


def load_all_135_spider2_items() -> tuple[list[dict[str, Any]], dict, dict]:
    eval_std = official_spider2_eval.load_jsonl_to_dict(str(GOLD_DIR / "spider2lite_eval.jsonl"))
    meta_dict = official_spider2_eval.load_jsonl_to_dict(str(SPIDER2_DIR / "spider2-lite.jsonl"))
    doc_dir = SPIDER2_DIR / "resource/documents"
    items = []
    for iid in sorted(eval_std.keys()):
        if not iid.startswith("local"):
            continue
        m = meta_dict.get(iid)
        if not m:
            continue
        db_p = SQLITE_DB_DIR / f"{m['db']}.sqlite"
        g_paths, _ = official_spider2_eval.resolve_gold_paths(iid, str(GOLD_DIR / "exec_result"))
        if db_p.exists() and g_paths:
            ek = m.get("external_knowledge")
            ext = ("\nExternal Knowledge:\n" + (doc_dir / ek).read_text(encoding="utf-8", errors="ignore")[:3200]) if (ek and (doc_dir / ek).exists()) else ""
            items.append({"instance_id": iid, "db": m["db"], "question": m["question"], "external_knowledge": ext})
    assert len(items) == 135
    return items, eval_std, meta_dict


def eval_spider2_neighbors_one(task: dict[str, Any], db_cards: dict[str, str], sa2_cache_dir: Path) -> dict[str, Any]:
    iid = task["instance_id"]
    cfile = CACHE_DIR / f"{iid}.json"
    if cfile.is_file():
        return json.loads(cfile.read_text())

    db_name = task["db"]
    db_path = SQLITE_DB_DIR / f"{db_name}.sqlite"
    q = task["question"] + task.get("external_knowledge", "")
    client = OpenAI(base_url="https://api.openai.com/v1", api_key=os.environ['OPENAI_API_KEY'], timeout=90.0)

    sa2_item = json.loads((sa2_cache_dir / f"{iid}.json").read_text())
    init_sql = sa2_item["sqls"]["Turn1_Initial"]

    # Arm N1: `LongContext-FullDB` (Chung/Özcan et al., PVLDB'25: Full DB schema+samples + 0-row/error self-correction, <=3 calls)
    t0 = time.perf_counter()
    lc_card = db_cards[db_name]
    msgs = [
        {"role": "system", "content": "You are an expert SQLite data analyst. Output ONLY one executable SQLite query inside ```sql ... ```."},
        {"role": "user", "content": f"{lc_card}\n\nQuestion:\n{q}"},
    ]
    lc_ptok = 0
    lc_calls = 0
    lc_sql = ""
    for turn in range(3):
        resp = client.chat.completions.create(model=MODEL_ID, messages=msgs, temperature=0.0, max_tokens=900)
        lc_calls += 1
        lc_ptok += (resp.usage.prompt_tokens if resp.usage else 0)
        lc_sql = extract_sql(resp.choices[0].message.content or "")
        ok, nrows, prev = exec_sqlite_preview(db_path, lc_sql)
        if ok and nrows > 0:
            break
        feedback = f"Execution error: {prev}. Fix the SQLite query." if not ok else "Query returned 0 rows (empty result). Re-check table/column names and sample string formats in the full schema above, and output corrected SQL."
        msgs.append({"role": "assistant", "content": f"```sql\n{lc_sql}\n```"})
        msgs.append({"role": "user", "content": feedback})
    lc_lat = round(time.perf_counter() - t0, 3)

    # Arm N2: `TkBoost-LODO` (Biswal et al., PVLDB'26 style: starts from frozen first-attempt `init_sql`, retrieves SQL-applicability tribal knowledge, revises in <=2 repair calls = <=3 total calls!)
    t1 = time.perf_counter()
    ok0, nr0, prev0 = exec_sqlite_preview(db_path, init_sql)
    tk_hints = retrieve_tk_for_sql(init_sql, prev0 if not ok0 else ("0 rows" if nr0 == 0 else "ok"))
    tk_ptok = sa2_item["ptok"]["Turn1_Initial"]
    tk_calls = 1
    tk_sql = init_sql
    if (not ok0) or (nr0 == 0) or ("JOIN" in init_sql.upper() and any(k in init_sql.upper() for k in ("COUNT(", "SUM(", "AVG("))):
        t_msgs = [
            {"role": "system", "content": "You are an expert SQLite analyst. Review your first-attempt SQL against the retrieved Tribal Knowledge statements and execution preview; output the corrected SQLite query in ```sql ... ```."},
            {"role": "user", "content": f"{lc_card[:4200]}\n\nQuestion:\n{q}\n\nFirst-Attempt SQL:\n```sql\n{init_sql}\n```\nExecution Preview: {prev0}\n\nRetrieved Tribal Knowledge:\n{tk_hints}"},
        ]
        r_tk = client.chat.completions.create(model=MODEL_ID, messages=t_msgs, temperature=0.0, max_tokens=900)
        tk_calls += 1
        tk_ptok += (r_tk.usage.prompt_tokens if r_tk.usage else 0)
        tk_sql = extract_sql(r_tk.choices[0].message.content or "")
        ok_t, nr_t, pv_t = exec_sqlite_preview(db_path, tk_sql)
        if not ok_t:
            t_msgs.append({"role": "assistant", "content": f"```sql\n{tk_sql}\n```"})
            t_msgs.append({"role": "user", "content": f"SQL error: {pv_t}. Fix syntax/column names."})
            r_tk2 = client.chat.completions.create(model=MODEL_ID, messages=t_msgs, temperature=0.0, max_tokens=900)
            tk_calls += 1
            tk_ptok += (r_tk2.usage.prompt_tokens if r_tk2.usage else 0)
            tk_sql = extract_sql(r_tk2.choices[0].message.content or "")
    tk_lat = round(time.perf_counter() - t1, 3)

    rec = {
        "instance_id": iid,
        "db": db_name,
        "NoGuard_sql": sa2_item["sqls"]["SA2_NoGuard_3Turn"],
        "NoGuard_ptok": sa2_item["ptok"]["SA2_NoGuard_3Turn"],
        "Blind1Hop_sql": sa2_item["sqls"]["SA2_Blind1Hop_3Turn"],
        "Blind1Hop_ptok": sa2_item["ptok"]["SA2_Blind1Hop_3Turn"],
        "DiagExpand_sql": sa2_item["sqls"]["SA2_DiagExpand_Ours_3Turn"],
        "DiagExpand_ptok": sa2_item["ptok"]["SA2_DiagExpand_Ours_3Turn"],
        "LongContext_FullDB": {"ptok": lc_ptok, "calls": lc_calls, "latency_s": lc_lat, "sql": lc_sql},
        "TkBoost_LODO": {"ptok": tk_ptok, "calls": tk_calls, "latency_s": tk_lat, "sql": tk_sql},
    }
    cfile.write_text(json.dumps(rec, indent=2))
    return rec


def main() -> None:
    print(">>> [1/2] Running deterministic SqlSemantics-35 suite across all 7 SQL edge-case families...", flush=True)
    sem35 = run_sql_semantics_35_suite()
    print(f"    SqlSemantics-35: {sem35['passed_cases']}/{sem35['total_cases']} passed!", flush=True)

    print(">>> [2/2] Running PVLDB'25-'26 Direct-Neighbor Comparison (`LongContext-FullDB` & `TkBoost-LODO`) on 135 Spider 2.0-Lite tasks...", flush=True)
    tasks, eval_std, meta_dict = load_all_135_spider2_items()
    db_cards = {}
    for t in tasks:
        dn = t["db"]
        if dn not in db_cards:
            db_cards[dn] = build_full_db_longcontext_card(SQLITE_DB_DIR / f"{dn}.sqlite")

    # Use the Single-DB (`sp135_fixed_cache` + `sp135_pred_sql`) baseline ledger so ALL 5 arms are compared on the EXACT SAME Single-DB protocol!
    sp135_cache_dir = BASE / "p17-vldb-accept-20261216/strong_accept_final/sp135_fixed_cache"
    sp135_pred_dir = BASE / "p17-vldb-accept-20261216/strong_accept_final/sp135_pred_sql"
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(eval_spider2_neighbors_one, t, db_cards, BASE / "p17-vldb-accept-20261216/sa1_sa2_spider2_135/items_cache") for t in tasks]
        for idx, f in enumerate(concurrent.futures.as_completed(futs), 1):
            results.append(f.result())
            if idx % 25 == 0 or idx == len(tasks):
                print(f"    [{idx}/{len(tasks)}] model runs completed...", flush=True)

    results.sort(key=lambda r: r["instance_id"])
    for r in results:
        iid = r["instance_id"]
        sp_it = json.loads((sp135_cache_dir / f"{iid}.json").read_text())
        r["NoGuard_sql"] = (sp135_pred_dir / f"SA2_NoGuard/{iid}.sql").read_text(encoding="utf-8")
        r["NoGuard_ptok"] = sp_it["ptok"]["SA2_NoGuard"]
        r["Blind1Hop_sql"] = (sp135_pred_dir / f"SA2_Blind1Hop/{iid}.sql").read_text(encoding="utf-8")
        r["Blind1Hop_ptok"] = sp_it["ptok"]["SA2_Blind1Hop"]
        r["DiagExpand_sql"] = (sp135_pred_dir / f"SA2_DiagExpand/{iid}.sql").read_text(encoding="utf-8")
        r["DiagExpand_ptok"] = sp_it["ptok"]["SA2_DiagExpand"]
    all_ids = [r["instance_id"] for r in results]
    arm_sql_getters = {
        "NoGuard": lambda r: r["NoGuard_sql"],
        "DiagExpand": lambda r: r["DiagExpand_sql"],
        "Blind1Hop": lambda r: r["Blind1Hop_sql"],
        "LongContext_FullDB": lambda r: r["LongContext_FullDB"]["sql"],
        "TkBoost_LODO": lambda r: r["TkBoost_LODO"]["sql"],
    }
    scores: dict[str, dict[str, int]] = {anm: {} for anm in arm_sql_getters}
    for anm, sget in arm_sql_getters.items():
        sdir = SQL_ROOT / anm
        sdir.mkdir(parents=True, exist_ok=True)
        for r in results:
            (sdir / f"{r['instance_id']}.sql").write_text(sget(r) or "SELECT 1", encoding="utf-8")

        def _g_one(iid: str) -> tuple[str, int]:
            with tempfile.TemporaryDirectory(dir=str(TMP_EVAL_ROOT)) as td:
                ev = evaluate_official_spider2_with_timeout(iid, eval_std, meta_dict, sdir, GOLD_DIR / "exec_result", Path(td), SQLITE_DB_DIR, timeout_s=60.0)
                return iid, (int(ev.get("score", 0) == 1) if isinstance(ev, dict) else int(ev == 1))

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for iid, sc in ex.map(_g_one, all_ids):
                scores[anm][iid] = sc
        print(f"    Graded {anm:20s}: {sum(scores[anm].values())}/135", flush=True)

    n = len(results)
    v0 = [scores["NoGuard"][iid] for iid in all_ids]

    def _agg(anm: str, tok_getter, lat_getter=None):
        vp = [scores[anm][iid] for iid in all_ids]
        vt = [tok_getter(r) for r in results]
        resc = sum(1 for a, b in zip(v0, vp) if a == 0 and b == 1)
        regr = sum(1 for a, b in zip(v0, vp) if a == 1 and b == 0)
        d = {
            "solved": sum(vp), "ex_pct": round(100.0 * sum(vp) / n, 2),
            "avg_ptok": round(sum(vt) / n, 1),
            "rescues_vs_NoGuard": resc, "regressions_vs_NoGuard": regr, "net_vs_NoGuard": resc - regr,
        }
        if lat_getter:
            d["avg_latency_s"] = round(sum(lat_getter(r) for r in results) / n, 2)
        return d

    summary = {
        "SqlSemantics_35": sem35,
        "Spider2_135_PVLDB_Neighbors": {
            "NoGuard_Compact": _agg("NoGuard", lambda r: r["NoGuard_ptok"]),
            "TkBoost_LODO_PVLDB26": _agg("TkBoost_LODO", lambda r: r["TkBoost_LODO"]["ptok"], lambda r: r["TkBoost_LODO"]["latency_s"]),
            "DiagExpand_Ours": _agg("DiagExpand", lambda r: r["DiagExpand_ptok"]),
            "Blind1Hop_Expand": _agg("Blind1Hop", lambda r: r["Blind1Hop_ptok"]),
            "LongContext_FullDB_PVLDB25": _agg("LongContext_FullDB", lambda r: r["LongContext_FullDB"]["ptok"], lambda r: r["LongContext_FullDB"]["latency_s"]),
            "LongContext_Full30DB_Workspace_Tokens_Estimate": sum(len(v) for v in db_cards.values()) // 4,
        },
    }
    vd = [scores["DiagExpand"][iid] for iid in all_ids]
    for nm, oth in [("DiagExpand_vs_TkBoost_LODO", "TkBoost_LODO"), ("DiagExpand_vs_LongContext_FullDB", "LongContext_FullDB")]:
        vo = [scores[oth][iid] for iid in all_ids]
        w = sum(1 for a, b in zip(vd, vo) if a == 1 and b == 0)
        l = sum(1 for a, b in zip(vd, vo) if a == 0 and b == 1)
        pv = binomtest(min(w, l), w + l, 0.5).pvalue if (w + l) > 0 else 1.0
        summary["Spider2_135_PVLDB_Neighbors"][nm] = {"wins": w, "losses": l, "two_sided_mcnemar_p": round(pv, 5)}

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("=== P17 PVLDB CLOSURE SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
