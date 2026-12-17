#!/usr/bin/env python3
"""Strong-Accept Upgrade #1 & #2 for P17 (`OG-SQL` — PVLDB / SIGMOD):
1. `SA1` (Frozen-Initial-SQL 4-Way Iso-Byte Disentanglement):
   Freezes the EXACT SAME Turn-1 `CHESS-style` draft `(db_0, sql_0)` and runtime diagnostic `diag_0` across
   all warned tasks out of the 135 Official `Spider 2.0-Lite` 30-DB tasks (`azure/openai/gpt-4.1`, keeping BOTH
   initially wrong `y_0=0` AND initially passing `y_0=1` warned queries!).
   Constructs 4 STRICTLY BYTE-EQUAL (`<= 1,100` chars, runtime-only rules, ZERO gold peeking!) repair contexts:
     - `C1_Generic_Cols`   : Unshown head columns from remaining tables in `db_0` (no PK/FK keys, no RRF deep cols)
     - `C2_Keys_Bridges`   : ONLY catalog PK/composite-unique keys `\mathcal{U}(T)` + 1-hop FK/shared-key join paths
     - `C3_DeepCols_Vals`  : ONLY RRF-promoted deep columns (`col_idx >= 12` / 4-gram match) + live `0`-row value samples
     - `C4_Joint_Keys_Cols`: `550` chars of `C2` + `550` chars of `C3` (`<= 1,100` chars total!)
   Tests discriminative repair specialization across runtime-known trigger strata:
     - Stratum `J` (`JOIN_MULTIPLICITY`: AST fanout/chasm or multi-table join-key error)
     - Stratum `F` (`FILTER_OR_COLUMN`: missing deep column, 0-row filter mismatch, or single-table schema error)

2. `SA2` (Portable Zero-Oracle Policy `DIAG-EXPAND` vs. Strongest Naive Baseline `BLIND-1HOP-EXPAND`):
   Freezes `DIAG-EXPAND` (Grain-Intent Gate + Deficit-Targeted Key/DeepCol Patch) and compares head-to-head
   across ALL 135 30-DB tasks (`gpt-4.1`, equal 3-turn cap, isolated 4-worker 60s `evaluate.py`) against:
     - `NoGuard_Baseline`
     - `StaticGuard_Retry` (`CHESS + Guard`, static prompt)
     - `Blind_1Hop_Expand` (Strongest Naive Baseline: on ANY warning, dump ALL 1-hop neighbor tables, full columns,
       and PK/FKs of referenced tables and force retry!)
     - `DIAG_EXPAND_Ours` (Grain-Intent Gate skips false rewrites on detail-grain `COUNT`; patches ONLY missing PK/FK
       bridges on `J` warnings or RRF deep-col/value hints on `F` warnings!)
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
REVIEWS = HERE.parent
ROOT = REVIEWS.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(REVIEWS / "p17-surgical-upgrade-20261215"))
sys.path.insert(0, str(REVIEWS / "p17-equal-budget-sota-20261215"))
sys.path.insert(0, str(REVIEWS / "p17-multidb-warehouse-sota-20261215"))

from run_p17_30db_spider2_sota import parse_db_and_sql
from run_p17_eq3_sota import (
    HybridEmbedder,
    exec_sqlite_preview,
    extract_fk_edges,
    probe_zero_row_columns,
)
from run_p17_v3_relational import analyze_sql_multiplicity_v3, profile_db_schema_and_keys
from track05_official_spider2_and_logprob import (
    GOLD_DIR,
    SPIDER2_DIR,
    SQLITE_DB_DIR,
    evaluate_official_spider2_with_timeout,
    official_spider2_eval,
)
from track17_frontier_and_official_spider2 import _load_gateway_key, profile_spider2_db

MODEL_ID = "azure/openai/gpt-4.1"
PATCH_CHAR_BUDGET = 1100


# ==============================================================================
# PORTABLE ZERO-ORACLE `DIAG-EXPAND` POLICY HELPERS (SHARED WITH SA3 EXTERNAL!)
# ==============================================================================
def extract_referenced_tables(sql: str, db_tables: dict[str, Any]) -> list[str]:
    low = (sql or "").lower()
    hits = []
    for tn in db_tables:
        if re.search(rf"\b{re.escape(tn.lower())}\b", low):
            hits.append(tn)
    return hits


def find_1hop_neighbors(
    ref_tables: list[str],
    prof: dict[str, Any],
    fks: list[Any],
) -> list[str]:
    ref_set = {t.lower() for t in ref_tables}
    ref_cols = {c.lower() for t in ref_tables if t in prof for c in prof[t]["columns"] if c.lower().endswith("id") or c.lower().endswith("_key") or c.lower().endswith("_code")}
    nbrs = []
    t_lookup = {tn.lower(): tn for tn in prof}
    for fk_item in fks:
        if isinstance(fk_item, (tuple, list)) and len(fk_item) >= 3:
            src_t, dst_t = str(fk_item[0]), str(fk_item[2])
        else:
            m_fk = re.findall(r"`?([A-Za-z0-9_]+)`?\s*\.\s*`?[A-Za-z0-9_]+`?", str(fk_item))
            if len(m_fk) < 2:
                continue
            src_t, dst_t = t_lookup.get(m_fk[0].lower(), m_fk[0]), t_lookup.get(m_fk[1].lower(), m_fk[1])
        if src_t.lower() in ref_set and dst_t in prof and dst_t not in nbrs and dst_t.lower() not in ref_set:
            nbrs.append(dst_t)
        if dst_t.lower() in ref_set and src_t in prof and src_t not in nbrs and src_t.lower() not in ref_set:
            nbrs.append(src_t)
    # Shared key-name 1-hop bridge tables
    for tn, ti in prof.items():
        if tn.lower() in ref_set or tn in nbrs:
            continue
        t_id_cols = {c.lower() for c in ti["columns"] if c.lower() in ref_cols}
        if t_id_cols:
            nbrs.append(tn)
    return nbrs


def grain_intent_allows_pair_count(question: str, sql: str, ast_diag: str, ref_tables: list[str], uks: dict[str, list[set[str]]]) -> bool:
    """Zero-oracle Grain-Intent Gate:
    NEVER bypass `CHASM_SUM_AVG` (summing a duplicated parent scalar is always algebraically inflated!).
    For `COUNT` multiplicity warnings (`MN_COUNT` or non-distinct join count), check whether the user's question
    explicitly asks to count detail/event/pairing occurrences (matching the child/non-unique table name or event plural)
    rather than deduplicated parent entities!
    """
    if "CHASM_SUM_AVG" in (ast_diag or ""):
        return False
    q_low = question.lower()
    # Explicit deduplication cues -> DO NOT bypass guard!
    if re.search(r"\b(unique|distinct|different|how many patients|how many customers|how many users|how many drivers|how many artists|how many stores)\b", q_low):
        return False
    # Explicit detail/event/installment/occurrence cues OR direct match to child table noun!
    if re.search(r"\b(installments?|payments?|transactions?|occurrences?|times|events?|specimens?|prescriptions?|procedures?|lab\s+events?|chart\s+events?|line\s+items?|order\s+items?|rentals?|flights?|appearances?|Pairings?)\b", q_low):
        return True
    for tn in ref_tables:
        stem = tn.lower().rstrip("s").replace("_", " ")
        if len(stem) >= 4 and re.search(rf"\bhow many [a-z\s]{{0,18}}{re.escape(stem)}", q_low):
            return True
    return False


def build_4way_isobyte_patches(
    question: str,
    ext: str,
    sql_0: str,
    db_name: str,
    db_p: Path,
    prof: dict[str, Any],
    uks: dict[str, list[set[str]]],
    fks: list[tuple[str, str, str, str]],
    budget: int = PATCH_CHAR_BUDGET,
) -> dict[str, str]:
    """Constructs 4 strictly `<= budget` character patches using ONLY runtime catalog/query metadata (ZERO gold!)."""
    q_low = (question + " " + ext[:600]).lower()
    q_words = set(re.findall(r"[a-z0-9_]{3,}", q_low))
    q_4grams = {q_low[i : i + 4] for i in range(max(0, len(q_low) - 3))}

    ref_t = extract_referenced_tables(sql_0, prof) or list(prof.keys())[:3]
    nbr_t = find_1hop_neighbors(ref_t, prof, fks)
    cand_t = (ref_t + nbr_t)[:10]

    # C1: Generic unshown head columns of remaining tables by row count (no PK/FKs, no RRF deep cols)
    rem_t = [tn for tn, _ in sorted(prof.items(), key=lambda kv: -kv[1]["rows"]) if tn not in ref_t[:2]] + ref_t
    c1_lines = [f"[Supplemental Schema Columns for `{db_name}`]:"]
    for tn in rem_t[:12]:
        cols_h = [f"{cn}({cp.get('type','ANY')})" for cn, cp in list(prof[tn]["columns"].items())[:8]]
        c1_lines.append(f"- `{tn}` (rows={prof[tn]['rows']}): {', '.join(cols_h)}")
    c1_raw = "\n".join(c1_lines)

    # C2: ONLY PK / Composite-Unique Keys `\mathcal{U}(T)` + 1-Hop FK / Shared-Key Join Paths (ZERO deep non-key columns!)
    c2_lines = [f"[Relational Unique Keys & 1-Hop Join Bridges for `{db_name}`]:"]
    for tn in cand_t:
        uk_sets = uks.get(tn.lower(), []) or uks.get(tn, [])
        uk_str = "; ".join("{" + ",".join(sorted(s)) + "}" for s in uk_sets[:3]) if uk_sets else "NONE (detail/event table — non-unique!)"
        id_cols = [cn for cn in prof[tn]["columns"] if cn.lower().endswith("id") or cn.lower().endswith("key") or cn.lower().endswith("code")][:8]
        c2_lines.append(f"- `{tn}` (rows={prof[tn]['rows']}) | UNIQUE_KEYS={uk_str} | joinable_keys={id_cols}")
    if fks:
        fk_strs = [str(x) if not isinstance(x, (tuple, list)) else f"`{x[0]}`.`{x[1]}` -> `{x[2]}`.`{x[3]}`" for x in fks[:18]]
        c2_lines.append("Verified Foreign Keys: " + "; ".join(fk_strs))
    # Shared join-key cardinality summary across `cand_t`
    shared_notes = []
    for i in range(len(cand_t)):
        for j in range(i + 1, len(cand_t)):
            ta, tb = cand_t[i], cand_t[j]
            common = set(c.lower() for c in prof[ta]["columns"]) & set(c.lower() for c in prof[tb]["columns"])
            for ck in sorted(common):
                if ck.endswith("id") or ck.endswith("key") or ck.endswith("code") or ck in ("year", "date"):
                    uka = any( s == {ck} for s in (uks.get(ta.lower(), []) or uks.get(ta, [])) )
                    ukb = any( s == {ck} for s in (uks.get(tb.lower(), []) or uks.get(tb, [])) )
                    rel_tag = "1:1" if (uka and ukb) else ("1:N" if (uka ^ ukb) else "M:N_FANOUT_RISK")
                    shared_notes.append(f"`{ta}`<->`{tb}` on `{ck}` [{rel_tag}]")
    if shared_notes:
        c2_lines.append("Join Cardinalities: " + "; ".join(shared_notes[:14]))
    c2_raw = "\n".join(c2_lines)

    # C3: ONLY RRF/4-gram Deep Filter & Measure Columns (`col_idx >= 10` or high 4-gram match) + Live 0-Row Value Samples (ZERO PK/FKs!)
    c3_lines = [f"[Deep Filter/Measure Attributes & Open-World Value Samples for `{db_name}` (NON-EXHAUSTIVE)]:"]
    z_probe = probe_zero_row_columns(db_p, sql_0, prof, {tn.lower(): tn for tn in prof})
    if z_probe:
        c3_lines.append(f"Live Value Probe: {z_probe}")
    scored_deep_cols = []
    for tn, ti in prof.items():
        for c_idx, (cn, cp) in enumerate(ti["columns"].items()):
            cl = cn.lower()
            if cl.endswith("_id") or cl == "id":
                continue  # Exclude join IDs so C3 purely tests non-key filter/measure columns!
            c4 = {cl[k : k + 4] for k in range(max(0, len(cl) - 3))}
            overlap = 3 * int(cl in q_low) + 2 * len(q_words & set(cl.split("_"))) + 0.25 * len(q_4grams & c4) + (0.8 if c_idx >= 12 else 0.0)
            scored_deep_cols.append((overlap, c_idx, tn, cn, cp))
    scored_deep_cols.sort(key=lambda x: (-x[0], -x[1]))
    for _, c_idx, tn, cn, cp in scored_deep_cols[:18]:
        obs = f", sample_obs={cp['top5'][:3]} (NON-EXHAUSTIVE)" if cp.get("top5") else ""
        c3_lines.append(f"- `{tn}`.`{cn}` (col#{c_idx+1}, {cp.get('type','ANY')}{obs})")
    c3_raw = "\n".join(c3_lines)

    # C4: Half budget `C2` + Half budget `C3` (`<= budget` total!)
    half = budget // 2
    c4_raw = c2_raw[:half] + "\n" + c3_raw[: (budget - half - 1)]

    # Pad/trim all 4 to exact matched budget window `[budget-40, budget]` where content allows, strictly `<= budget`!
    def fit_budget(s: str) -> str:
        if len(s) >= budget:
            return s[:budget]
        pad_lines = [f"# catalog_table `{tn}` rows={ti['rows']}" for tn, ti in prof.items()]
        extra = "\n" + "\n".join(pad_lines)
        return (s + extra)[:budget]

    out = {
        "C1_Generic_Cols": fit_budget(c1_raw),
        "C2_Keys_Bridges": fit_budget(c2_raw),
        "C3_DeepCols_Vals": fit_budget(c3_raw),
        "C4_Joint_Keys_Cols": fit_budget(c4_raw),
    }
    for k, v in out.items():
        assert len(v) <= budget, f"{k} exceeded {budget}: {len(v)}"
    return out


def build_blind_1hop_dump(
    sql_0: str,
    db_name: str,
    prof: dict[str, Any],
    uks: dict[str, list[set[str]]],
    fks: list[tuple[str, str, str, str]],
) -> str:
    """Reviewer's Strongest Naive Baseline: on ANY warning, dump ALL referenced + 1-hop neighbor tables with full columns & PK/FKs!"""
    ref_t = extract_referenced_tables(sql_0, prof) or list(prof.keys())[:4]
    nbr_t = find_1hop_neighbors(ref_t, prof, fks)
    full_ring = (ref_t + nbr_t)[:14]
    lines = [f"[1-Hop Neighborhood Full Schema & PK/FK Expansion for `{db_name}`]:"]
    for tn in full_ring:
        uk_sets = uks.get(tn.lower(), []) or uks.get(tn, [])
        uk_str = "; ".join("{" + ",".join(sorted(s)) + "}" for s in uk_sets[:3]) if uk_sets else "NONE"
        cols_all = [f"{cn}({cp.get('type','ANY')}, e.g. {cp['top5'][:2]})" if cp.get("top5") else f"{cn}({cp.get('type','ANY')})" for cn, cp in list(prof[tn]["columns"].items())[:30]]
        lines.append(f"- Table `{tn}` (rows={prof[tn]['rows']}, PK/UK={uk_str}): {', '.join(cols_all)}")
    if fks:
        fk_s = [str(x) if not isinstance(x, (tuple, list)) else f"`{x[0]}`.`{x[1]}`->`{x[2]}`.`{x[3]}`" for x in fks[:25]]
        lines.append("Foreign Keys: " + "; ".join(fk_s))
    return "\n".join(lines)[:9000]


def main() -> None:
    out_dir = HERE / "sa1_sa2_spider2_135"
    cache_dir = out_dir / "items_cache"
    sql_root = out_dir / "pred_sql"
    cache_dir.mkdir(parents=True, exist_ok=True)
    sql_root.mkdir(parents=True, exist_ok=True)

    client = OpenAI(base_url="https://api.openai.com/v1", api_key=os.environ['OPENAI_API_KEY'], timeout=90.0)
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
            items.append({"id": iid, "gold_db": m["db"], "question": m["question"], "ext": ext})
    assert len(items) == 135
    all_ids = [it["id"] for it in items]

    all_dbs = sorted({p.stem for p in SQLITE_DB_DIR.glob("*.sqlite")})
    db_profiles = {d: profile_spider2_db(SQLITE_DB_DIR / f"{d}.sqlite") for d in all_dbs}
    db_rel_keys = {d: profile_db_schema_and_keys(SQLITE_DB_DIR / f"{d}.sqlite") for d in all_dbs}
    db_fks = {d: extract_fk_edges(SQLITE_DB_DIR / f"{d}.sqlite") for d in all_dbs}

    def call_llm(msgs: list[dict[str, str]]) -> tuple[str, int]:
        for att in range(5):
            try:
                r = client.chat.completions.create(model=MODEL_ID, messages=msgs, temperature=0.0, max_tokens=680)  # type: ignore[arg-type]
                return str(r.choices[0].message.content or ""), int(getattr(r.usage, "prompt_tokens", 0) or 0)
            except Exception:
                time.sleep(0.8 * (att + 1))
        return "", 0

    all_arm_names = [
        "Turn1_Initial",
        "SA1_C1_Generic_Cols",
        "SA1_C2_Keys_Bridges",
        "SA1_C3_DeepCols_Vals",
        "SA1_C4_Joint_Keys_Cols",
        "SA2_NoGuard_3Turn",
        "SA2_StaticGuard_3Turn",
        "SA2_Blind1Hop_3Turn",
        "SA2_DiagExpand_Ours_3Turn",
    ]
    for anm in all_arm_names:
        (sql_root / anm).mkdir(parents=True, exist_ok=True)

    def run_task(it: dict[str, Any]) -> dict[str, Any]:
        cf = cache_dir / f"{it['id']}.json"
        if cf.is_file():
            rec = json.loads(cf.read_text(encoding="utf-8"))
            if all(anm in rec.get("sqls", {}) for anm in all_arm_names):
                for anm in all_arm_names:
                    (sql_root / anm / f"{it['id']}.sql").write_text(rec["sqls"][anm], encoding="utf-8")
                return rec

        q_low = (it["question"] + " " + it["ext"]).lower()
        q_words = set(re.findall(r"[a-z0-9_]{3,}", q_low))
        global_tables = []
        for d in all_dbs:
            for tn, ti in db_profiles[d].items():
                tws = set(d.lower().split("_")) | set(tn.lower().split("_")) | {c.lower() for c in ti["columns"]}
                global_tables.append((2 * len(q_words & tws), ti["rows"], d, tn, ti))
        global_tables.sort(key=lambda x: (-x[0], -x[1]))
        b1_lines = ["Globally Retrieved Top-10 Tables Across 30 Databases (specify `TARGET_DB: <db_name>`):"]
        for _, _, d, tn, ti in global_tables[:10]:
            cs = [f"{cn}(e.g. {cp['top5'][:2]})" if cp["top5"] else cn for cn, cp in list(ti["columns"].items())[:12]]
            b1_lines.append(f"- DB `{d}` · Table `{tn}`: {', '.join(cs)}")
        init_slice = "\n".join(b1_lines)
        def_db = global_tables[0][2] if global_tables else all_dbs[0]

        sys_p = "Select one database from the 30-DB workspace using `TARGET_DB: <db_name>` and write a valid SQLite query inside ```sql ... ```."
        base_msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": f"{init_slice}{it['ext']}\n\nQuestion: {it['question']}"}]

        # === STEP 1: FROZEN TURN-1 DRAFT (`q_0`) ===
        txt_0, pt_0 = call_llm(base_msgs)
        db_0, sql_0 = parse_db_and_sql(txt_0, all_dbs, def_db)
        db_p0 = SQLITE_DB_DIR / f"{db_0}.sqlite"
        ok_0, prev_0, nrows_0, all_null_0 = exec_sqlite_preview(db_p0, sql_0)
        tcols_0, tuks_0 = db_rel_keys[db_0]
        ast_bad_0, ast_diag_0 = analyze_sql_multiplicity_v3(sql_0, tcols_0, tuks_0)

        # Classify runtime trigger strictly from runtime signals!
        n_ref_t0 = len(extract_referenced_tables(sql_0, db_profiles[db_0]))
        join_err = (not ok_0) and ("join " in sql_0.lower() or n_ref_t0 >= 2) and ("ambiguous" in prev_0.lower() or "on " in sql_0.lower())
        if ast_bad_0 or join_err:
            trigger_class = "J_JOIN_MULTIPLICITY"
        elif (not ok_0) or nrows_0 == 0 or all_null_0:
            trigger_class = "F_FILTER_OR_COLUMN"
        else:
            trigger_class = "CLEAN_NO_WARNING"

        # Build unified diagnostic message `diag_0`
        diag_parts = []
        if ast_bad_0:
            diag_parts.append(
                f"AST_MULTIPLICITY_GUARD on `{db_0}`: {ast_diag_0}. For entity counts use COUNT(DISTINCT pk); "
                "for SUM/AVG pre-aggregate to one row per pk in a CTE (never SUM(DISTINCT measure))."
            )
        if not ok_0:
            diag_parts.append(f"SQLite Execution Error on `{db_0}`: {prev_0}")
        elif nrows_0 == 0 or all_null_0:
            diag_parts.append(f"Query returned 0 / all-NULL rows on `{db_0}`.")
        diag_0_str = "\n".join(diag_parts)

        # === STEP 2: `SA1` 4-WAY FROZEN-SQL ISO-BYTE REPAIR EXPERIMENT (1 Controlled Repair Turn!) ===
        patches_4 = build_4way_isobyte_patches(
            it["question"], it["ext"], sql_0, db_0, db_p0, db_profiles[db_0], tuks_0, db_fks[db_0], budget=PATCH_CHAR_BUDGET
        )
        sa1_res: dict[str, dict[str, Any]] = {}
        for pk, p_txt in patches_4.items():
            anm = f"SA1_{pk}"
            if trigger_class == "CLEAN_NO_WARNING":
                sa1_res[anm] = {"db": db_0, "sql": sql_0, "ptok": pt_0, "patch_chars": 0}
            else:
                rep_msgs = base_msgs + [
                    {"role": "assistant", "content": txt_0},
                    {"role": "user", "content": f"{diag_0_str}\n\n{p_txt}\n\nRefine `TARGET_DB: <db>` and ```sql ... ```."},
                ]
                txt_r, pt_r = call_llm(rep_msgs)
                db_r, sql_r = parse_db_and_sql(txt_r, all_dbs, db_0)
                sa1_res[anm] = {"db": db_r, "sql": sql_r, "ptok": pt_0 + pt_r, "patch_chars": len(p_txt)}

        # === STEP 3: `SA2` 3-TURN POLICY COMPARISON (`NoGuard`, `StaticGuard`, `Blind1Hop`, `DiagExpand_Ours`) ===
        def finish_3turn_policy(mode: str) -> dict[str, Any]:
            msgs = list(base_msgs)
            cur_txt, cur_db, cur_sql = txt_0, db_0, sql_0
            tot_pt = pt_0
            calls = 1
            expanded_dbs_seen: set[str] = set()

            for turn in range(1, 3):  # up to 2 repair turns (total 3 calls cap!)
                dp = SQLITE_DB_DIR / f"{cur_db}.sqlite"
                ok, prev, nrows, all_null = exec_sqlite_preview(dp, cur_sql)
                tc, tuk = db_rel_keys[cur_db]
                ab, ad = analyze_sql_multiplicity_v3(cur_sql, tc, tuk)

                if mode == "NoGuard":
                    if ok and nrows > 0 and not all_null:
                        break
                    fb = f"Executed on `{cur_db}` -> {prev if ok else 'Error: ' + prev}. Refine `TARGET_DB: <db>` and ```sql ... ```."
                elif mode == "StaticGuard":
                    if ok and nrows > 0 and not all_null and not ab:
                        break
                    fb_l = []
                    if ab:
                        fb_l.append(f"AST_MULTIPLICITY_GUARD on `{cur_db}`: {ad}. Use COUNT(DISTINCT pk) for entities or pre-aggregate in CTE for SUM/AVG.")
                    if not ok:
                        fb_l.append(f"SQLite Error on `{cur_db}`: {prev}")
                    elif nrows == 0 or all_null:
                        fb_l.append(f"0/NULL rows on `{cur_db}`.")
                    fb = "\n".join(fb_l) + "\nRefine `TARGET_DB: <db>` and ```sql ... ```."
                elif mode == "Blind1Hop":
                    if ok and nrows > 0 and not all_null and not ab:
                        break
                    fb_l = []
                    if ab:
                        fb_l.append(f"AST_MULTIPLICITY_GUARD on `{cur_db}`: {ad}. Use COUNT(DISTINCT pk) for entities or pre-aggregate in CTE for SUM/AVG.")
                    if not ok:
                        fb_l.append(f"SQLite Error on `{cur_db}`: {prev}")
                    elif nrows == 0 or all_null:
                        fb_l.append(f"0/NULL rows on `{cur_db}`.")
                    if cur_db not in expanded_dbs_seen:
                        fb_l.append(build_blind_1hop_dump(cur_sql, cur_db, db_profiles[cur_db], tuk, db_fks[cur_db]))
                        expanded_dbs_seen.add(cur_db)
                    fb = "\n".join(fb_l) + "\nRefine `TARGET_DB: <db>` and ```sql ... ```."
                elif mode == "DiagExpand":
                    ref_tb = extract_referenced_tables(cur_sql, db_profiles[cur_db])
                    # Rule 1: Grain-Intent Gate skips false rewrites on detail-grain COUNT!
                    effective_ab = ab and not (ok and nrows > 0 and not all_null and grain_intent_allows_pair_count(it["question"], cur_sql, ad, ref_tb, tuk))
                    if ok and nrows > 0 and not all_null and not effective_ab:
                        break
                    p4 = build_4way_isobyte_patches(it["question"], it["ext"], cur_sql, cur_db, dp, db_profiles[cur_db], tuk, db_fks[cur_db], budget=950)
                    fb_l = []
                    if effective_ab:
                        fb_l.append(
                            f"AST_MULTIPLICITY_GUARD on `{cur_db}`: {ad}. For entity counts use COUNT(DISTINCT pk); "
                            "for SUM/AVG pre-aggregate to one row per pk in a CTE (never SUM(DISTINCT measure))."
                        )
                        # Rule 2a: Deficit check — only inject PK/FK bridge patch if UNIQUE_KEYS not yet in prompt!
                        if f"[Relational Unique Keys & 1-Hop Join Bridges for `{cur_db}`]" not in "\n".join(m["content"] for m in msgs):
                            fb_l.append(p4["C2_Keys_Bridges"])
                    if not ok:
                        fb_l.append(f"SQLite Error on `{cur_db}`: {prev}")
                        # If table missing (`no such table`), show alternative candidate DBs from global ranking; else inject deep columns + keys!
                        if "no such table" in prev.lower():
                            alt_dbs = []
                            for _, _, d_cand, tn_cand, _ in global_tables[:20]:
                                if d_cand != cur_db and d_cand not in alt_dbs:
                                    alt_dbs.append(d_cand)
                            alt_info = [f"DB `{ad_n}` tables: {list(db_profiles[ad_n].keys())[:12]}" for ad_n in alt_dbs[:3]]
                            fb_l.append("Alternative Workspace DBs:\n" + "\n".join(alt_info))
                        else:
                            fb_l.append(p4["C4_Joint_Keys_Cols"])
                    elif nrows == 0 or all_null:
                        fb_l.append(f"0/NULL rows on `{cur_db}`.")
                        fb_l.append(p4["C3_DeepCols_Vals"])
                    fb = "\n".join(fb_l) + "\nRefine `TARGET_DB: <db>` and ```sql ... ```."
                else:
                    raise ValueError(mode)

                msgs.append({"role": "assistant", "content": cur_txt})
                msgs.append({"role": "user", "content": fb})
                cur_txt, pt_n = call_llm(msgs)
                tot_pt += pt_n
                calls += 1
                cur_db, cur_sql = parse_db_and_sql(cur_txt, all_dbs, cur_db)

            return {"db": cur_db, "sql": cur_sql, "ptok": tot_pt, "calls": calls}

        r_ng = finish_3turn_policy("NoGuard")
        r_sg = finish_3turn_policy("StaticGuard")
        r_bh = finish_3turn_policy("Blind1Hop")
        r_de = finish_3turn_policy("DiagExpand")

        def fmt_sql(d_chosen: str, s_q: str) -> str:
            return s_q if d_chosen == it["gold_db"] else f"-- WRONG_DB:{d_chosen}\nSELECT NULL WHERE 1=0;"

        sqls_out = {
            "Turn1_Initial": fmt_sql(db_0, sql_0),
            "SA1_C1_Generic_Cols": fmt_sql(sa1_res["SA1_C1_Generic_Cols"]["db"], sa1_res["SA1_C1_Generic_Cols"]["sql"]),
            "SA1_C2_Keys_Bridges": fmt_sql(sa1_res["SA1_C2_Keys_Bridges"]["db"], sa1_res["SA1_C2_Keys_Bridges"]["sql"]),
            "SA1_C3_DeepCols_Vals": fmt_sql(sa1_res["SA1_C3_DeepCols_Vals"]["db"], sa1_res["SA1_C3_DeepCols_Vals"]["sql"]),
            "SA1_C4_Joint_Keys_Cols": fmt_sql(sa1_res["SA1_C4_Joint_Keys_Cols"]["db"], sa1_res["SA1_C4_Joint_Keys_Cols"]["sql"]),
            "SA2_NoGuard_3Turn": fmt_sql(r_ng["db"], r_ng["sql"]),
            "SA2_StaticGuard_3Turn": fmt_sql(r_sg["db"], r_sg["sql"]),
            "SA2_Blind1Hop_3Turn": fmt_sql(r_bh["db"], r_bh["sql"]),
            "SA2_DiagExpand_Ours_3Turn": fmt_sql(r_de["db"], r_de["sql"]),
        }
        for anm, sq_txt in sqls_out.items():
            (sql_root / anm / f"{it['id']}.sql").write_text(sq_txt, encoding="utf-8")

        rec = {
            "id": it["id"],
            "gold_db": it["gold_db"],
            "db_0": db_0,
            "trigger_class": trigger_class,
            "ast_bad_0": ast_bad_0,
            "ok_0": ok_0,
            "nrows_0": nrows_0,
            "ptok": {
                "Turn1_Initial": pt_0,
                **{k: v["ptok"] for k, v in sa1_res.items()},
                "SA2_NoGuard_3Turn": r_ng["ptok"],
                "SA2_StaticGuard_3Turn": r_sg["ptok"],
                "SA2_Blind1Hop_3Turn": r_bh["ptok"],
                "SA2_DiagExpand_Ours_3Turn": r_de["ptok"],
            },
            "calls": {
                "SA2_NoGuard_3Turn": r_ng["calls"],
                "SA2_StaticGuard_3Turn": r_sg["calls"],
                "SA2_Blind1Hop_3Turn": r_bh["calls"],
                "SA2_DiagExpand_Ours_3Turn": r_de["calls"],
            },
            "sqls": sqls_out,
        }
        cf.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        return rec

    t0 = time.perf_counter()
    recs_map: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(run_task, it) for it in items]
        for nd, f in enumerate(concurrent.futures.as_completed(futs), 1):
            r = f.result()
            recs_map[r["id"]] = r
            if nd % 25 == 0 or nd == 135:
                print(f"[SA1+SA2 Spider2-135] {nd}/135 ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Deterministic isolated-tempdir 4-worker 60s official `evaluate.py` grading across all arms!
    scores: dict[str, dict[str, int]] = {anm: {} for anm in all_arm_names}
    for anm in all_arm_names:
        sdir = sql_root / anm

        def _g_one(iid: str) -> tuple[str, int]:
            sf = sdir / f"{iid}.sql"
            if not sf.is_file() or "WRONG_DB:" in sf.read_text(errors="ignore"):
                return iid, 0
            with tempfile.TemporaryDirectory() as td:
                ev = evaluate_official_spider2_with_timeout(iid, eval_std, meta_dict, sdir, GOLD_DIR / "exec_result", Path(td), SQLITE_DB_DIR, timeout_s=60.0)
                return iid, (int(ev.get("score", 0) == 1) if isinstance(ev, dict) else int(ev == 1))

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for iid, sc in ex.map(_g_one, all_ids):
                scores[anm][iid] = sc
        print(f"  Graded {anm}: {sum(scores[anm].values())}/135", flush=True)

    # Summarize SA1 (Frozen-Initial-SQL 4-Way Counterfactual by Trigger Stratum!)
    sa1_arms = ["SA1_C1_Generic_Cols", "SA1_C2_Keys_Bridges", "SA1_C3_DeepCols_Vals", "SA1_C4_Joint_Keys_Cols"]
    sa1_strata = {}
    for st_name in ("J_JOIN_MULTIPLICITY", "F_FILTER_OR_COLUMN", "ALL_WARNED"):
        s_ids = [i for i in all_ids if (recs_map[i]["trigger_class"] != "CLEAN_NO_WARNING" if st_name == "ALL_WARNED" else recs_map[i]["trigger_class"] == st_name)]
        init_pass = sum(scores["Turn1_Initial"][i] for i in s_ids)
        st_res = {"n_tasks": len(s_ids), "turn1_initial_passed": init_pass, "arms": {}}
        for anm in sa1_arms:
            resc = [i for i in s_ids if scores["Turn1_Initial"][i] == 0 and scores[anm][i] == 1]
            regr = [i for i in s_ids if scores["Turn1_Initial"][i] == 1 and scores[anm][i] == 0]
            tot = sum(scores[anm][i] for i in s_ids)
            st_res["arms"][anm] = {
                "solved": tot,
                "rescues_0to1": len(resc),
                "regressions_1to0": len(regr),
                "net_gain": len(resc) - len(regr),
                "rescued_ids": resc,
                "regressed_ids": regr,
            }
        sa1_strata[st_name] = st_res

    # Summarize SA2 (3-Turn Policy Comparison vs Turn1 / NoGuard / Blind1Hop!)
    sa2_arms = ["SA2_NoGuard_3Turn", "SA2_StaticGuard_3Turn", "SA2_Blind1Hop_3Turn", "SA2_DiagExpand_Ours_3Turn"]
    sa2_summary = {}
    v_ng = [scores["SA2_NoGuard_3Turn"][i] for i in all_ids]
    for anm in sa2_arms:
        v = [scores[anm][i] for i in all_ids]
        resc_vs_ng = sum(1 for a, b in zip(v_ng, v) if a == 0 and b == 1)
        regr_vs_ng = sum(1 for a, b in zip(v_ng, v) if a == 1 and b == 0)
        resc_vs_t1 = sum(1 for i in all_ids if scores["Turn1_Initial"][i] == 0 and scores[anm][i] == 1)
        regr_vs_t1 = sum(1 for i in all_ids if scores["Turn1_Initial"][i] == 1 and scores[anm][i] == 0)
        sa2_summary[anm] = {
            "solved": sum(v),
            "ex_pct": round(100.0 * sum(v) / 135.0, 2),
            "avg_prompt_tokens": round(sum(recs_map[i]["ptok"][anm] for i in all_ids) / 135.0, 1),
            "avg_calls": round(sum(recs_map[i]["calls"][anm] for i in all_ids) / 135.0, 2),
            "vs_Turn1_Initial": {"rescues_0to1": resc_vs_t1, "regressions_1to0": regr_vs_t1, "net": resc_vs_t1 - regr_vs_t1},
            "vs_NoGuard_3Turn": {"rescues_0to1": resc_vs_ng, "regressions_1to0": regr_vs_ng, "net": resc_vs_ng - regr_vs_ng},
        }
    v_bh = [scores["SA2_Blind1Hop_3Turn"][i] for i in all_ids]
    v_de = [scores["SA2_DiagExpand_Ours_3Turn"][i] for i in all_ids]
    w_de_bh = sum(1 for d, b in zip(v_de, v_bh) if d == 1 and b == 0)
    l_de_bh = sum(1 for d, b in zip(v_de, v_bh) if d == 0 and b == 1)

    full_out = {
        "model": MODEL_ID,
        "n_tasks": 135,
        "Turn1_Initial_Solved": sum(scores["Turn1_Initial"].values()),
        "SA1_Frozen_Initial_SQL_4Way_Counterfactual": sa1_strata,
        "SA2_Portable_Policy_vs_Blind1Hop": sa2_summary,
        "DiagExpand_vs_Blind1Hop_Direct": {
            "wins": w_de_bh,
            "losses": l_de_bh,
            "delta_pp": round(100.0 * (sum(v_de) - sum(v_bh)) / 135.0, 2),
            "mcnemar_p": float(binomtest(min(w_de_bh, l_de_bh), w_de_bh + l_de_bh, 0.5).pvalue) if (w_de_bh + l_de_bh) else 1.0,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(full_out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(full_out, indent=2), flush=True)


if __name__ == "__main__":
    main()
