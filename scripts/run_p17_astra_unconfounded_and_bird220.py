#!/usr/bin/env python3
"""Astra Priority-1 & Priority-2 Clean Unconfounded Experiments for P17 (`OG-SQL`):

1. Unconfounded 30-DB `Iso-Byte Swap` & Frozen-Routing/Frozen-Q0 Repair Isolation on `Spider 2.0-Lite` (`N=135`, `gpt-4.1`):
   - `CHESS_IsoByte_StrictSameDB_OGGuards`: Fixes lines 227 & 309 of `exp1_bidirectional_budget_and_isoswap.py`
     so BOTH `bridge_db` AND `default_db` are strictly `def_chess_db` (`ZERO` input from `OG` router!),
     strictly capped at `<= len(chess_35k_str)` bytes on every single task.
   - `CHESS_FrozenQ0` 3-Arm Post-Warning Isolation (`N=135`): Freezes `CHESS_35k` candidate list, `def_chess_db`,
     `chosen_db_0`, AND Turn-1 SQL `Q_0`; on warned tasks compares `WarnOnly (+0 chars)` vs.
     `+GenericCols (<=950 chars)` vs. `+DiagExpand Keys/Probes (<=950 chars)` on `chosen_db_0` without re-routing!

2. Clean Held-Out Natural-Wording Mechanism Experiment on Official `BIRD-Dev` (`N=220`: `20` tasks x `11` unseen DBs,
   zero overlap with `OntoTrap-60` and `Spider 2.0-Lite` rule design, `gpt-4.1`, `temp=0`):
   - Freezes `db_id`, initial compact schema (`K=4` RRF tables x `8` head cols, no PK/FKs), AND Turn-1 SQL `Q_0`.
   - Applies closed-loop `full_ast_semantic_guard_and_gate + SQLite preview` to partition all `220` tasks into:
       * `UNWARNED` (`0` warnings -> `Q_0` untouched across all arms)
       * `SAFE_RELEASED` (`GRAIN_WARN` with `R_target not in F_S(Q_0)` -> `Q_0` released at `0` extra tokens)
       * `STRATUM_J` (`AST_MULTIPLICITY` / join-key error)
       * `STRATUM_F` (`0`-row empty output / missing filter column error)
   - On blocked tasks (`STRATUM_J + STRATUM_F`), holds `(db_id, Q_0, gpt-4.1, 1 repair call, <=1,100-char patch)`
     strictly fixed and varies ONLY post-warning repair metadata:
       * `R0_WarnOnly` (`+0` schema chars)
       * `R1_GenericCols` (`<=1,100` chars unshown head/non-key columns)
       * `R2_KeysBridgesOnly` (`<=1,100` chars PK/unique keys + 1-hop FK bridges)
       * `R3_DeepColsProbesOnly` (`<=1,100` chars RRF deep columns + live `0`-row `SELECT DISTINCT` value probes)
       * `R4_DiagExpand_Ours` (`<=1,100` chars: `R2` on `STRATUM_J`, `R3` on `STRATUM_F`, plus `F_S` safe release)
       * `R5_FullDB_Ceiling` (full target-DB DDL + PK/FKs + column value samples, unbounded tokens)
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import math
import random
import re
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from openai import OpenAI
from scipy.stats import binomtest

BASE = Path("./reviews")
ROOT = BASE.parent
sys.path.insert(0, str(BASE / "pvldb-v20-submissions-20261217"))
sys.path.insert(0, str(BASE / "p17-vldb-accept-20261216"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(BASE / "p17-surgical-upgrade-20261215"))
sys.path.insert(0, str(BASE / "p17-equal-budget-sota-20261215"))
sys.path.insert(0, str(BASE / "p17-multidb-warehouse-sota-20261215"))

from exp_sa1_sa2_spider2_135 import build_4way_isobyte_patches
from run_p17_30db_spider2_sota import parse_db_and_sql
from run_p17_eq3_sota import (
    HybridEmbedder,
    exec_sqlite_preview,
    extract_fk_edges,
    probe_zero_row_columns,
    render_og_sql_v3_slice,
)
from run_p17_pvldb_strong_accept_closure import build_full_db_longcontext_card, extract_sql, full_ast_semantic_guard_and_gate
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
BIRD_ROOT = Path("./local_data")
OUT_DIR = BASE / "pvldb-v20-submissions-20261217/p17_unconfounded_and_bird220"
ISOSWAP_CACHE = OUT_DIR / "isoswap_samedb_cache"
ISOSWAP_SQL = OUT_DIR / "isoswap_pred_sql"
BIRD_CACHE = OUT_DIR / "bird220_cache"
TMP_EVAL_ROOT = Path("./local_data")
for _d in (OUT_DIR, ISOSWAP_CACHE, ISOSWAP_SQL, BIRD_CACHE, TMP_EVAL_ROOT):
    _d.mkdir(parents=True, exist_ok=True)


def call_gpt41(client: OpenAI, msgs: list[dict[str, str]], max_tok: int = 750) -> tuple[str, int]:
    for att in range(5):
        try:
            r = client.chat.completions.create(model=MODEL_ID, messages=msgs, temperature=0.0, max_tokens=max_tok)
            pt = int(getattr(r.usage, "prompt_tokens", 0) or 0)
            return str(r.choices[0].message.content or ""), pt
        except Exception:
            time.sleep(0.8 * (att + 1))
    return "", 0


# ==============================================================================
# PART 1: UNCONFOUNDED 30-DB ISO-BYTE SWAP & FROZEN-ROUTE/FROZEN-Q0 ON SPIDER2 (`N=135`)
# ==============================================================================
def run_unconfounded_spider2_isoswap(client: OpenAI) -> dict[str, Any]:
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
    embedder = HybridEmbedder(client)

    prep: dict[str, dict[str, Any]] = {}
    for it in items:
        q_words = set(re.findall(r"[a-z0-9_]+", (it["question"] + " " + it["ext"][:500]).lower()))
        global_tables = []
        for d in all_dbs:
            for tn, ti in db_profiles[d].items():
                tws = set(d.lower().split("_")) | set(tn.lower().split("_")) | {c.lower() for c in ti["columns"]}
                global_tables.append((2 * len(q_words & tws), ti["rows"], d, tn, ti))
        global_tables.sort(key=lambda x: (-x[0], -x[1]))
        def_chess_db = global_tables[0][2] if global_tables else all_dbs[0]

        b1_orig_lines = ["Globally Retrieved Top-10 Tables Across 30 Databases (specify `TARGET_DB: <db_name>`):"]
        for _, _, d, tn, ti in global_tables[:10]:
            cs = [f"{cn}(e.g. {cp['top5'][:2]})" if cp["top5"] else cn for cn, cp in list(ti["columns"].items())[:12]]
            b1_orig_lines.append(f"- DB `{d}` · Table `{tn}`: {', '.join(cs)}")
        chess_35k_str = "\n".join(b1_orig_lines)

        # STRICT UNCONFOUNDED ISO-BYTE SWAP: uses ONLY `def_chess_db` (and candidate DBs already in `global_tables[:5]`),
        # ZERO knowledge of OG's `top_dbs[0]`, and `default_db = def_chess_db`!
        target_b_len = len(chess_35k_str)
        swap_head = b1_orig_lines[:6]
        bridge_addon = render_og_sql_v3_slice(
            def_chess_db, db_profiles[def_chess_db], db_fks[def_chess_db], db_rel_keys[def_chess_db][1],
            it["question"], it["ext"], embedder, max_tables=6, max_cols=14,
        )
        iso_samedb_str = ("\n".join(swap_head) + "\n[Bridge & Key Metadata for `" + def_chess_db + "`]:\n" + bridge_addon)[:target_b_len]
        assert len(iso_samedb_str) <= len(chess_35k_str)
        prep[it["id"]] = {"def_chess_db": def_chess_db, "chess_35k_str": chess_35k_str, "iso_samedb_str": iso_samedb_str}

    arm_names = ["IsoSwap_StrictSameDB_Guards", "FrozenCHESS_Q0_NoGuard", "FrozenCHESS_Q0_WarnOnly", "FrozenCHESS_Q0_GenericCols", "FrozenCHESS_Q0_DiagExpand"]
    for anm in arm_names:
        (ISOSWAP_SQL / anm).mkdir(parents=True, exist_ok=True)

    def run_one(it: dict[str, Any]) -> dict[str, Any]:
        iid = it["id"]
        cf = ISOSWAP_CACHE / f"{iid}.json"
        if cf.is_file():
            rec = json.loads(cf.read_text())
            for anm in arm_names:
                (ISOSWAP_SQL / anm / f"{iid}.sql").write_text(rec["arms"][anm]["sql"], encoding="utf-8")
            return rec

        pp = prep[iid]
        def_db = pp["def_chess_db"]
        sys_msg = "Select one database from the 30-DB workspace using `TARGET_DB: <db_name>` and write a valid SQLite query inside ```sql ... ```."

        # 1) `IsoSwap_StrictSameDB_Guards` (`<=3` turns, `default_db = def_chess_db`!)
        msgs_iso = [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"{pp['iso_samedb_str']}{it['ext']}\n\nQuestion: {it['question']}"}]
        pt_iso, c_db, sq_iso = 0, def_db, "SELECT 1"
        for trn in range(3):
            txt, pt = call_gpt41(client, msgs_iso, 680)
            pt_iso += pt
            c_db, sq_iso = parse_db_and_sql(txt, all_dbs, c_db)
            db_p = SQLITE_DB_DIR / f"{c_db}.sqlite"
            ok, prev, nrows, all_null = exec_sqlite_preview(db_p, sq_iso)
            tcols, tuks = db_rel_keys[c_db]
            ast_bad, ast_diag = analyze_sql_multiplicity_v3(sq_iso, tcols, tuks)
            if ok and nrows > 0 and not all_null and not ast_bad:
                break
            if trn < 2:
                diags = []
                if ast_bad:
                    diags.append(f"AST_MULTIPLICITY_GUARD on `{c_db}`: {ast_diag}. Pre-aggregate by entity PK in a CTE or use DISTINCT.")
                if not ok:
                    diags.append(f"SQLite Error on `{c_db}`: {prev}")
                elif nrows == 0 or all_null:
                    z_h = probe_zero_row_columns(db_p, sq_iso, db_profiles[c_db], {tn.lower(): tn for tn in db_profiles[c_db]})
                    diags.append(f"Query returned 0/NULL rows on `{c_db}`. {z_h}")
                msgs_iso.append({"role": "assistant", "content": txt})
                msgs_iso.append({"role": "user", "content": "\n".join(diags) + "\nRefine `TARGET_DB: <db>` and ```sql ... ```."})
        fin_iso = sq_iso if c_db == it["gold_db"] else f"-- WRONG_DB:{c_db}\nSELECT NULL WHERE 1=0;"

        # 2) `FrozenCHESS_Q0_*`: Generate ONE shared Turn-1 `(db_0, sq_0)` from `chess_35k_str` (`default_db = def_chess_db`),
        #    FREEZE `db_0` and `sq_0` across all 4 arms, and vary ONLY Turn-2 repair metadata (`<=950` chars)!
        msgs_t1 = [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"{pp['chess_35k_str']}{it['ext']}\n\nQuestion: {it['question']}"}]
        txt_0, pt_0 = call_gpt41(client, msgs_t1, 680)
        db_0, sq_0 = parse_db_and_sql(txt_0, all_dbs, def_db)
        db_p0 = SQLITE_DB_DIR / f"{db_0}.sqlite"
        ok0, prev0, nr0, an0 = exec_sqlite_preview(db_p0, sq_0)
        tcols0, tuks0 = db_rel_keys[db_0]
        g_out = full_ast_semantic_guard_and_gate(it["question"], sq_0, tcols0, tuks0)
        ast_block0 = (g_out["action"] == "BLOCK")
        warned0 = (not ok0) or (nr0 == 0) or an0 or ast_block0

        def _fmt_fin(s: str) -> str:
            return s if db_0 == it["gold_db"] else f"-- WRONG_DB:{db_0}\nSELECT NULL WHERE 1=0;"

        arms_d: dict[str, Any] = {
            "IsoSwap_StrictSameDB_Guards": {"chosen_db": c_db, "route_ok": int(c_db == it["gold_db"]), "ptok": pt_iso, "sql": fin_iso},
            "FrozenCHESS_Q0_NoGuard": {"chosen_db": db_0, "route_ok": int(db_0 == it["gold_db"]), "ptok": pt_0, "warned": False, "sql": _fmt_fin(sq_0)},
        }
        if not warned0:
            for anm in ("FrozenCHESS_Q0_WarnOnly", "FrozenCHESS_Q0_GenericCols", "FrozenCHESS_Q0_DiagExpand"):
                arms_d[anm] = {"chosen_db": db_0, "route_ok": int(db_0 == it["gold_db"]), "ptok": pt_0, "warned": False, "sql": _fmt_fin(sq_0)}
        else:
            patches = build_4way_isobyte_patches(
                it["question"], it["ext"], sq_0, db_0, db_p0,
                db_profiles[db_0], tuks0, db_fks[db_0], budget=950,
            )
            is_join_w = ast_block0 or ("no such column" in prev0.lower() and "join" in sq_0.lower())
            diag_msg = (
                f"AST_MULTIPLICITY_GUARD ({g_out['warn_kind']}): fanned_tables={g_out['fanned_tables']}."
                if ast_block0 else (f"SQLite Error: {prev0}" if not ok0 else "Query returned 0/NULL rows.")
            )
            patch_map = {
                "FrozenCHESS_Q0_WarnOnly": "",
                "FrozenCHESS_Q0_GenericCols": f"\n[Additional Columns on `{db_0}`]:\n{patches['C1_Generic_Cols'][:950]}",
                "FrozenCHESS_Q0_DiagExpand": f"\n[Diagnostic Repair Metadata on `{db_0}`]:\n{(patches['C2_Keys_Bridges'] if is_join_w else patches['C3_DeepCols_Vals'])[:950]}",
            }
            for anm, p_txt in patch_map.items():
                r_msgs = [
                    {"role": "system", "content": f"Fix the SQLite query on database `{db_0}` ONLY (do NOT switch databases). Output ```sql ... ```."},
                    {"role": "user", "content": f"{pp['chess_35k_str']}{it['ext']}\n\nQuestion: {it['question']}"},
                    {"role": "assistant", "content": f"```sql\n{sq_0}\n```"},
                    {"role": "user", "content": f"{diag_msg}{p_txt}\nOutput repaired SQLite query on `{db_0}` inside ```sql ... ```."},
                ]
                r_txt, pt_r = call_gpt41(client, r_msgs, 680)
                sq_r = extract_sql(r_txt)
                arms_d[anm] = {"chosen_db": db_0, "route_ok": int(db_0 == it["gold_db"]), "ptok": pt_0 + pt_r, "warned": True, "sql": _fmt_fin(sq_r)}

        rec = {"id": iid, "gold_db": it["gold_db"], "def_chess_db": def_db, "db_0": db_0, "warned_0": warned0, "arms": arms_d}
        for anm in arm_names:
            (ISOSWAP_SQL / anm / f"{iid}.sql").write_text(arms_d[anm]["sql"], encoding="utf-8")
        cf.write_text(json.dumps(rec, indent=2))
        return rec

    print(">>> [Exp A] Running Unconfounded 30-DB Iso-Byte Swap & Frozen-Q0 Isolation on 135 Spider 2.0-Lite tasks...", flush=True)
    recs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(run_one, it) for it in items]
        for idx, f in enumerate(concurrent.futures.as_completed(futs), 1):
            recs.append(f.result())
            if idx % 25 == 0 or idx == 135:
                print(f"    [Exp A] {idx}/135 completed...", flush=True)
    recs.sort(key=lambda r: r["id"])
    rmap = {r["id"]: r for r in recs}

    scores: dict[str, dict[str, int]] = {anm: {} for anm in arm_names}
    for anm in arm_names:
        sdir = ISOSWAP_SQL / anm
        def _g(iid: str) -> tuple[str, int]:
            if not rmap[iid]["arms"][anm]["route_ok"]:
                return iid, 0
            with tempfile.TemporaryDirectory(dir=str(TMP_EVAL_ROOT)) as td:
                ev = evaluate_official_spider2_with_timeout(iid, eval_std, meta_dict, sdir, GOLD_DIR / "exec_result", Path(td), SQLITE_DB_DIR, timeout_s=60.0)
                return iid, (int(ev.get("score", 0) == 1) if isinstance(ev, dict) else int(ev == 1))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for iid, sc in ex.map(_g, all_ids):
                scores[anm][iid] = sc
        print(f"    [Exp A Graded] {anm:32s}: {sum(scores[anm].values())}/135", flush=True)

    # Save per-task scores back into cache for unified ledger!
    for iid in all_ids:
        for anm in arm_names:
            rmap[iid]["arms"][anm]["score"] = scores[anm][iid]
        (ISOSWAP_CACHE / f"{iid}.json").write_text(json.dumps(rmap[iid], indent=2))

    v_q0 = [scores["FrozenCHESS_Q0_NoGuard"][i] for i in all_ids]
    out_a: dict[str, Any] = {"n_tasks": 135, "n_warned_on_Q0": sum(1 for r in recs if r["warned_0"]), "arms": {}}
    for anm in arm_names:
        va = [scores[anm][i] for i in all_ids]
        resc = sum(1 for a, b in zip(v_q0, va) if a == 0 and b == 1)
        regr = sum(1 for a, b in zip(v_q0, va) if a == 1 and b == 0)
        out_a["arms"][anm] = {
            "solved": sum(va), "ex_pct": round(100.0 * sum(va) / 135, 2),
            "route_hits": sum(rmap[i]["arms"][anm]["route_ok"] for i in all_ids),
            "avg_ptok": round(sum(rmap[i]["arms"][anm]["ptok"] for i in all_ids) / 135, 1),
            "vs_FrozenQ0_rescues": resc, "vs_FrozenQ0_regressions": regr, "vs_FrozenQ0_net": resc - regr,
        }
    return out_a


# ==============================================================================
# PART 2: CLEAN HELD-OUT NATURAL-WORDING `BIRD-DEV-220` FROZEN-DRAFT REPAIR ISOLATION (`11` UNSEEN DBs!)
# ==============================================================================
def eval_bird_sql_match(db_path: Path, pred_sql: str, gold_sql: str) -> int:
    """Standard BIRD execution accuracy (`set/bag` normalized float-rounded tuple comparison with 25s timeout)."""
    def _norm_val(v: Any) -> Any:
        if v is None:
            return ("N", "")
        if isinstance(v, (int, float)):
            if math.isnan(v) or math.isinf(v):
                return ("F", str(v))
            return ("F", round(float(v), 5))
        s = str(v).strip()
        try:
            return ("F", round(float(s), 5))
        except Exception:
            return ("S", s)

    def _exec_rows(sq: str) -> tuple[bool, list[tuple[Any, ...]]]:
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=25.0)
            t0 = time.monotonic()
            conn.set_progress_handler(lambda: 1 if (time.monotonic() - t0) > 22.0 else 0, 25000)
            rows = conn.execute(sq).fetchall()
            conn.close()
            return True, [tuple(_norm_val(x) for x in r) for r in rows]
        except Exception:
            return False, []

    ok_g, rg = _exec_rows(gold_sql)
    if not ok_g:
        return 0
    ok_p, rp = _exec_rows(pred_sql)
    if not ok_p:
        return 0
    return int(collections.Counter(rp) == collections.Counter(rg))


def build_compact_seed_slice(db_profile: dict[str, Any], question: str, max_tables: int = 4, max_cols: int = 8) -> str:
    """Compact initial Turn-1 schema slice (`4` tables x `8` head columns, NO PK/FK bridges, NO deep RRF columns)."""
    q_words = set(re.findall(r"[a-z0-9_]+", question.lower()))
    scored = []
    for tn, ti in db_profile.items():
        tws = set(tn.lower().split("_")) | {c.lower() for c in list(ti["columns"].keys())[:max_cols]}
        scored.append((2 * len(q_words & tws), ti["rows"], tn, ti))
    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    lines = ["Compact Database Schema Slice (initial view):"]
    for _, _, tn, ti in scored[:max_tables]:
        cols = list(ti["columns"].keys())[:max_cols]
        lines.append(f"- Table `{tn}` (rows={ti['rows']}): {', '.join(cols)}")
    return "\n".join(lines)


def run_heldout_bird220_mechanism(client: OpenAI) -> dict[str, Any]:
    bird_all = json.loads((BIRD_ROOT / "dev.json").read_text())
    by_db: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in bird_all:
        by_db[r["db_id"]].append(r)

    rng = random.Random(20261220)
    selected: list[dict[str, Any]] = []
    for db_id in sorted(by_db.keys()):
        pool = by_db[db_id]
        # Prefer multi-table natural questions (`JOIN` in gold SQL) so both join-key and filter/column hazards occur naturally!
        multi = [x for x in pool if "JOIN" in x["SQL"].upper()]
        single = [x for x in pool if "JOIN" not in x["SQL"].upper()]
        rng.shuffle(multi)
        rng.shuffle(single)
        pick = (multi + single)[:20]
        pick.sort(key=lambda x: x["question_id"])
        selected.extend(pick)
    assert len(selected) == 220, f"Expected 220 BIRD tasks across 11 DBs, got {len(selected)}"

    db_ids = sorted(by_db.keys())
    db_paths = {d: BIRD_ROOT / "dev_databases" / d / f"{d}.sqlite" for d in db_ids}
    db_profiles = {d: profile_spider2_db(db_paths[d]) for d in db_ids}
    db_rel_keys = {d: profile_db_schema_and_keys(db_paths[d]) for d in db_ids}
    db_fks = {d: extract_fk_edges(db_paths[d]) for d in db_ids}
    full_cards = {d: build_full_db_longcontext_card(db_paths[d], max_chars=28000) for d in db_ids}
    embedder = HybridEmbedder(client)

    arm_keys = ["Q0_NoGuard", "R0_WarnOnly", "R1_GenericCols", "R2_KeysBridgesOnly", "R3_DeepColsProbesOnly", "R4_DiagExpand_Ours", "R5_FullDB_Ceiling"]

    def run_bird_one(tk: dict[str, Any]) -> dict[str, Any]:
        qid = f"bird_{tk['question_id']:04d}"
        cf = BIRD_CACHE / f"{qid}.json"
        if cf.is_file():
            return json.loads(cf.read_text())

        db_id = tk["db_id"]
        db_p = db_paths[db_id]
        q_full = tk["question"] + (f"\nEvidence: {tk['evidence']}" if tk.get("evidence") else "")
        seed_slice = build_compact_seed_slice(db_profiles[db_id], q_full, max_tables=4, max_cols=8)

        # Turn 1: Frozen `Q_0` across ALL arms!
        t1_msgs = [
            {"role": "system", "content": "You are an expert SQLite data analyst. Output ONLY one valid SQLite query inside ```sql ... ```."},
            {"role": "user", "content": f"Database: `{db_id}`\n{seed_slice}\n\nQuestion:\n{q_full}"},
        ]
        txt0, pt0 = call_gpt41(client, t1_msgs, 700)
        q0 = extract_sql(txt0)
        ok0, prev0, nr0, an0 = exec_sqlite_preview(db_p, q0)
        tcols, tuks = db_rel_keys[db_id]
        g_res = full_ast_semantic_guard_and_gate(tk["question"], q0, tcols, tuks)

        # Classify trigger state of frozen `Q_0`:
        if ok0 and nr0 > 0 and (not an0) and g_res["action"] == "ALLOW":
            stratum = "UNWARNED"
        elif ok0 and nr0 > 0 and (not an0) and g_res["action"] in ("RELEASE", "RELEASE_PAIR"):
            stratum = "SAFE_RELEASED"
        elif g_res["action"] == "BLOCK" or ((not ok0) and ("join" in q0.lower() and ("no such table" in prev0.lower() or "ambiguous" in prev0.lower()))):
            stratum = "STRATUM_J"
        else:
            stratum = "STRATUM_F"

        q0_score = eval_bird_sql_match(db_p, q0, tk["SQL"])
        arms_res: dict[str, Any] = {
            "Q0_NoGuard": {"sql": q0, "ptok": pt0, "calls": 1, "score": q0_score},
        }

        if stratum == "UNWARNED":
            for ak in arm_keys[1:]:
                arms_res[ak] = {"sql": q0, "ptok": pt0, "calls": 1, "score": q0_score}
        elif stratum == "SAFE_RELEASED":
            # `R4_DiagExpand_Ours` safely releases `Q_0` at `0` extra tokens (`R_target not in F_S(Q_0)`);
            # non-gated arms (`R0, R1, R2, R3, R5`) force a rewrite on the ungrouped join COUNT warning!
            arms_res["R4_DiagExpand_Ours"] = {"sql": q0, "ptok": pt0, "calls": 1, "score": q0_score}
            patches = build_4way_isobyte_patches(tk["question"], tk.get("evidence", ""), q0, db_id, db_p, db_profiles[db_id], tuks, db_fks[db_id], budget=1100)
            w_msg = f"GRAIN_WARN ({g_res['warn_kind']}): fanned_tables={g_res['fanned_tables']}, safe_tables={g_res['safe_tables']}."
            forced_map = {
                "R0_WarnOnly": "",
                "R1_GenericCols": f"\n[Unshown Table Columns (<=1.1KB)]:\n{patches['C1_Generic_Cols'][:1100]}",
                "R2_KeysBridgesOnly": f"\n[PK/Unique Keys & 1-Hop Bridges (<=1.1KB)]:\n{patches['C2_Keys_Bridges'][:1100]}",
                "R3_DeepColsProbesOnly": f"\n[Deep Columns & Value Probes (<=1.1KB)]:\n{patches['C3_DeepCols_Vals'][:1100]}",
                "R5_FullDB_Ceiling": f"\n[Full Database Schema]:\n{full_cards[db_id]}",
            }
            for ak, p_str in forced_map.items():
                rm = list(t1_msgs) + [{"role": "assistant", "content": f"```sql\n{q0}\n```"}, {"role": "user", "content": f"{w_msg}{p_str}\nRewrite SQLite query if needed inside ```sql ... ```."}]
                rt, ptr = call_gpt41(client, rm, 700)
                sqr = extract_sql(rt)
                arms_res[ak] = {"sql": sqr, "ptok": pt0 + ptr, "calls": 2, "score": eval_bird_sql_match(db_p, sqr, tk["SQL"])}
        else:
            # Blocked task (`STRATUM_J` or `STRATUM_F`): run `R0, R1, R2, R3, R5` under identical frozen `Q_0`,
            # and `R4_DiagExpand_Ours` deterministically selects `R2` on `STRATUM_J` vs `R3` on `STRATUM_F`!
            patches = build_4way_isobyte_patches(tk["question"], tk.get("evidence", ""), q0, db_id, db_p, db_profiles[db_id], tuks, db_fks[db_id], budget=1100)
            if g_res["action"] == "BLOCK":
                w_msg = f"AST_MULTIPLICITY_GUARD ({g_res['warn_kind']}): fanned_tables={g_res['fanned_tables']}. Pre-aggregate child tables by PK in a CTE or use COUNT(DISTINCT pk)."
            elif not ok0:
                w_msg = f"SQLite Execution Error: {prev0}."
            else:
                w_msg = "Query returned 0/NULL rows (empty output)."

            run_map = {
                "R0_WarnOnly": "",
                "R1_GenericCols": f"\n[Unshown Table Columns (<=1.1KB)]:\n{patches['C1_Generic_Cols'][:1100]}",
                "R2_KeysBridgesOnly": f"\n[PK/Unique Keys & 1-Hop Bridges (<=1.1KB)]:\n{patches['C2_Keys_Bridges'][:1100]}",
                "R3_DeepColsProbesOnly": f"\n[Deep Columns & Value Probes (<=1.1KB)]:\n{patches['C3_DeepCols_Vals'][:1100]}",
                "R5_FullDB_Ceiling": f"\n[Full Database Schema]:\n{full_cards[db_id]}",
            }
            for ak, p_str in run_map.items():
                rm = list(t1_msgs) + [{"role": "assistant", "content": f"```sql\n{q0}\n```"}, {"role": "user", "content": f"{w_msg}{p_str}\nOutput repaired SQLite query inside ```sql ... ```."}]
                rt, ptr = call_gpt41(client, rm, 700)
                sqr = extract_sql(rt)
                arms_res[ak] = {"sql": sqr, "ptok": pt0 + ptr, "calls": 2, "score": eval_bird_sql_match(db_p, sqr, tk["SQL"])}

            chosen_src = "R2_KeysBridgesOnly" if stratum == "STRATUM_J" else "R3_DeepColsProbesOnly"
            arms_res["R4_DiagExpand_Ours"] = dict(arms_res[chosen_src])

        rec = {
            "id": qid, "question_id": tk["question_id"], "db_id": db_id, "difficulty": tk.get("difficulty", ""),
            "stratum": stratum, "guard_action": g_res["action"], "guard_kind": g_res["warn_kind"],
            "ok0": ok0, "nrows0": nr0, "arms": arms_res,
        }
        cf.write_text(json.dumps(rec, indent=2))
        return rec

    print(">>> [Exp B] Running Held-Out Natural-Wording BIRD-Dev-220 Frozen-Draft Repair Experiment (11 unseen DBs)...", flush=True)
    b_recs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        futs = [ex.submit(run_bird_one, tk) for tk in selected]
        for idx, f in enumerate(concurrent.futures.as_completed(futs), 1):
            b_recs.append(f.result())
            if idx % 40 == 0 or idx == 220:
                print(f"    [Exp B] {idx}/220 completed...", flush=True)
    b_recs.sort(key=lambda r: r["id"])

    def summarize_subset(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        v0 = [r["arms"]["Q0_NoGuard"]["score"] for r in sub]
        d_arms = {}
        for ak in arm_keys:
            va = [r["arms"][ak]["score"] for r in sub]
            resc = sum(1 for a, b in zip(v0, va) if a == 0 and b == 1)
            regr = sum(1 for a, b in zip(v0, va) if a == 1 and b == 0)
            pv = binomtest(min(resc, regr), resc + regr, 0.5).pvalue if (resc + regr) > 0 else 1.0
            d_arms[ak] = {
                "solved": sum(va), "ex_pct": round(100.0 * sum(va) / n, 2),
                "avg_ptok": round(sum(r["arms"][ak]["ptok"] for r in sub) / n, 1),
                "rescues_0to1": resc, "regressions_1to0": regr, "net": resc - regr,
                "mcnemar_p_vs_Q0": round(pv, 6),
            }
        # Also pairwise `R4_DiagExpand_Ours` vs `R0_WarnOnly`, `R1_GenericCols`, `R2_KeysBridgesOnly`, `R3_DeepColsProbesOnly`, `R5_FullDB_Ceiling`
        vr4 = [r["arms"]["R4_DiagExpand_Ours"]["score"] for r in sub]
        pw = {}
        for oth in ("R0_WarnOnly", "R1_GenericCols", "R2_KeysBridgesOnly", "R3_DeepColsProbesOnly", "R5_FullDB_Ceiling"):
            vo = [r["arms"][oth]["score"] for r in sub]
            w = sum(1 for a, b in zip(vr4, vo) if a == 1 and b == 0)
            l = sum(1 for a, b in zip(vr4, vo) if a == 0 and b == 1)
            pv = binomtest(min(w, l), w + l, 0.5).pvalue if (w + l) > 0 else 1.0
            pw[f"R4_vs_{oth}"] = {"wins": w, "losses": l, "p": round(pv, 6)}
        return {"n": n, "arms": d_arms, "pairwise_R4": pw}

    strata_counts = collections.Counter(r["stratum"] for r in b_recs)
    return {
        "n_total": 220,
        "n_databases": 11,
        "strata_counts": dict(strata_counts),
        "OVERALL_220": summarize_subset(b_recs),
        "WARNED_BLOCKED_ONLY": summarize_subset([r for r in b_recs if r["stratum"] in ("STRATUM_J", "STRATUM_F")]),
        "STRATUM_J_JOIN_MULTIPLICITY": summarize_subset([r for r in b_recs if r["stratum"] == "STRATUM_J"]),
        "STRATUM_F_FILTER_EMPTY": summarize_subset([r for r in b_recs if r["stratum"] == "STRATUM_F"]),
        "SAFE_RELEASED_SUBSET": summarize_subset([r for r in b_recs if r["stratum"] == "SAFE_RELEASED"]),
        "UNWARNED_SUBSET": {"n": strata_counts["UNWARNED"], "Q0_solved": sum(r["arms"]["Q0_NoGuard"]["score"] for r in b_recs if r["stratum"] == "UNWARNED")},
    }


def main() -> None:
    client = OpenAI(base_url="https://api.openai.com/v1", api_key=os.environ['OPENAI_API_KEY'], timeout=90.0)
    exp_a = run_unconfounded_spider2_isoswap(client)
    exp_b = run_heldout_bird220_mechanism(client)
    summary = {"ExpA_Spider2_Unconfounded_IsoSwap_And_FrozenQ0": exp_a, "ExpB_HeldOut_BIRD220_FrozenDraft_Mechanism": exp_b}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("=== UNCONFOUNDED + HELD-OUT BIRD-220 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
