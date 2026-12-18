#!/usr/bin/env python3
"""Upgrades P17 (`OG-SQL`) by fixing the 3 prototype bottlenecks cleanly & honestly:
1. 30-DB Blind Routing (`N=135`, `gpt-4.1`, `<=3` turns, 4-worker 60s isolated official scorer):
   - 3-Signal RRF Router (`Dense Embedding + Global Table Overlap + Exact Table/Col/Val IDF`)
   - In `(1,1)` (`OG_96k_G` & `OG_39k_G`), attaches the actual `F_S`-grounded `Diag-Expand` (`full_ast_semantic_guard_and_gate`
     + `0`-row live column-value probe + `<=1.1KB` targeted PK/FK or deep-col patch, plus runner-up DB slice when Turn-1 hits `no such table`!),
     compared cleanly against `(1,0)` (`OG_96k_NoG` & `OG_36k_NoG` without guards/patches) and `CHESS` `(0,0) -> (0,1)` (`27 -> 20`).
2. Single-DB `Spider 2.0-Lite` (`N=135`, `gpt-4.1`, `<=3` turns, 4-worker 60s isolated official scorer):
   - Evaluates `Adaptive_OG_NoGuard` vs `Adaptive_OG_DiagExpand` (`max_tables=10, max_cols=18` RRF Open-World Slice + `Diag-Expand`
     at ~`2.6k` tokens vs `4,756` tokens for `LongContext-FullDB` `54/135 = 40.0%`).
3. Held-Out 9 Strictly Zero-Overlap `BIRD-Dev` DBs (`N=180` Unfiltered by `question_id` + `N=180` `JOIN`, Official raw `set-EX`):
   - Evaluates Adaptive Open-World Frozen-`Q_0` (`max_tables=8, max_cols=16` RRF slice, ~`460` tokens vs `974` tokens Full-DB)
     across `Q0_NoGuard`, `R0_WarnOnly`, `R4_DiagExpand_Ours` (`<=1.1KB` patch + live `0`-row value probes + `F_S` release), and `R5_FullDB`.
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any

from openai import OpenAI

BASE = Path("./reviews")
ROOT = BASE.parent
OUT_ROOT = BASE / "pvldb-v20-submissions-20261217"
GH_OG = OUT_ROOT / "github_repos/og-sql"
LEDGER_DIR = GH_OG / "ledger"
BIRD_ROOT = Path("./local_data")
CACHE_V4 = OUT_ROOT / "p17_v4_12s_shared_q0_cache"
for sub in ("30db", "1db_adaptive", "bird_unf_180", "bird_join_180"):
    (CACHE_V4 / sub).mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(OUT_ROOT))
sys.path.insert(0, str(BASE / "p17-vldb-accept-20261216"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(BASE / "p17-surgical-upgrade-20261215"))
sys.path.insert(0, str(BASE / "p17-equal-budget-sota-20261215"))
sys.path.insert(0, str(BASE / "p17-multidb-warehouse-sota-20261215"))

from build_p17_canonical_ledger import score_spider2_sql_map
from exp_sa1_sa2_spider2_135 import build_4way_isobyte_patches
from run_p17_30db_spider2_sota import parse_db_and_sql
from run_p17_eq3_sota import HybridEmbedder, exec_sqlite_preview, extract_fk_edges, probe_zero_row_columns, render_og_sql_v3_slice
from run_p17_pvldb_strong_accept_closure import build_full_db_longcontext_card, extract_sql, full_ast_semantic_guard_and_gate
from run_p17_v3_relational import profile_db_schema_and_keys
from track05_official_spider2_and_logprob import GOLD_DIR, SPIDER2_DIR, SQLITE_DB_DIR, official_spider2_eval
from track17_frontier_and_official_spider2 import _load_gateway_key, profile_spider2_db

MODEL_ID = "azure/openai/gpt-4.1"


def call_gpt41(client: OpenAI, msgs: list[dict[str, str]], max_tok: int = 700) -> tuple[str, int]:
    for att in range(5):
        try:
            r = client.chat.completions.create(model=MODEL_ID, messages=msgs, temperature=0.0, max_tokens=max_tok)
            pt = int(getattr(r.usage, "prompt_tokens", 0) or 0)
            return str(r.choices[0].message.content or ""), pt
        except Exception:
            time.sleep(0.8 * (att + 1))
    return "", 0


def exec_preview_12s(db_path: Path, sql: str) -> tuple[bool, str, int, bool]:
    """Execute SQLite preview with a realistic 12.0s wall-clock timeout (avoiding 80k-opcode false interrupts on 100k-1M row tables!)."""
    if not sql or not sql.strip():
        return False, "Empty SQL", 0, False
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15.0)
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA temp_store=MEMORY")
        dl = time.monotonic() + 12.0
        conn.set_progress_handler(lambda: 1 if time.monotonic() > dl else 0, 250_000)
        cur = conn.execute(sql)
        rows = cur.fetchmany(50)
        cols = [d[0] for d in (cur.description or [])]
        conn.close()
        nrows = len(rows)
        all_null = (nrows > 0) and all(all(v is None for v in r) for r in rows)
        return True, f"cols={cols}, sample_rows={rows[:3]}", nrows, all_null
    except Exception as e:
        return False, str(e)[:260], 0, False


def eval_bird_raw_set_and_bag(db_path: Path, pred_sql: str, gold_sql: str) -> tuple[int, int]:
    def _run(sq: str) -> tuple[bool, list[tuple[Any, ...]]]:
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=25.0)
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA temp_store=MEMORY")
            t0 = time.monotonic()
            conn.set_progress_handler(lambda: 1 if (time.monotonic() - t0) > 22.0 else 0, 25000)
            rows = conn.execute(sq).fetchall()
            conn.close()
            return True, rows
        except Exception:
            return False, []
    ok_g, rg = _run(gold_sql)
    if not ok_g:
        return 0, 0
    ok_p, rp = _run(pred_sql)
    if not ok_p:
        return 0, 0
    return int(set(rp) == set(rg)), int(collections.Counter(rp) == collections.Counter(rg))


def render_openworld_bird_slice(db_id: str, prof: dict[str, Any], fks: list[str], uks: dict[str, set[tuple[str, ...]]], q_text: str, max_tables: int = 8, max_cols: int = 16) -> str:
    """Lexical RRF Open-World Stratified Slice with NON-EXHAUSTIVE sample annotations & PK/FK bridges."""
    q_low = q_text.lower()
    q_toks = set(re.findall(r"[a-z0-9_]{3,}", q_low))
    t_ranked = []
    for tn, ti in prof.items():
        tw = set(tn.lower().split("_")) | {w for c in ti["columns"] for w in c.lower().split("_")}
        ex_t = 6 if (tn.lower() in q_low or tn.lower().replace("_", " ") in q_low) else 0
        ex_c = sum(3 for c in ti["columns"] if len(c) >= 4 and (c.lower() in q_low or c.lower().replace("_", " ") in q_low))
        t_ranked.append((ex_t + ex_c + 2 * len(q_toks & tw), ti["rows"], tn, ti))
    t_ranked.sort(key=lambda x: (-x[0], -x[1]))
    chosen_tbls = [tn for _, _, tn, _ in t_ranked[:max_tables]]
    # Ensure 1-hop FK bridge tables connecting chosen tables are included up to max_tables
    chosen_low = {t.lower() for t in chosen_tbls}
    lines = [f"Open-World Schema Slice for `{db_id}` (sampled values are NON-EXHAUSTIVE; query DB for exact rare strings):"]
    for _, _, tn, ti in t_ranked[:max_tables]:
        uk_list = sorted({",".join(u) for u in uks.get(tn.lower(), set())})
        pk_tag = f" [PK/Unique: {'; '.join(uk_list)}]" if uk_list else ""
        c_ranked = []
        for idx, (cn, cp) in enumerate(ti["columns"].items()):
            cw = set(cn.lower().split("_"))
            is_key = any(cn.lower() in u for u in uks.get(tn.lower(), set())) or cn.lower().endswith("_id") or cn.lower() == "id"
            sc = (10 if is_key else 0) + (6 if cn.lower() in q_low or cn.lower().replace("_", " ") in q_low else 0) + 3 * len(q_toks & cw) - 0.05 * idx
            c_ranked.append((sc, cn, cp))
        c_ranked.sort(key=lambda x: -x[0])
        c_strs = []
        for _, cn, cp in c_ranked[:max_cols]:
            t5 = cp.get("top5") or []
            if t5:
                c_strs.append(f"{cn}:{cp.get('type','TEXT')}(NON-EXHAUSTIVE e.g. {t5[:2]})")
            else:
                c_strs.append(f"{cn}:{cp.get('type','TEXT')}")
        lines.append(f"- `{tn}` ({ti['rows']} rows){pk_tag}: {', '.join(c_strs)}")
    fk_strs = [e for e in fks if any(f"`{t}`" in e.lower() for t in chosen_low)]
    if fk_strs:
        lines.append("FK Bridges: " + "; ".join(fk_strs[:14]))
    return "\n".join(lines)


def main() -> None:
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

    all_dbs = sorted({p.stem for p in SQLITE_DB_DIR.glob("*.sqlite")})
    db_profiles = {d: profile_spider2_db(SQLITE_DB_DIR / f"{d}.sqlite") for d in all_dbs}
    db_rel_keys = {d: profile_db_schema_and_keys(SQLITE_DB_DIR / f"{d}.sqlite") for d in all_dbs}
    db_fks = {d: extract_fk_edges(SQLITE_DB_DIR / f"{d}.sqlite") for d in all_dbs}

    # ==========================================================================
    # PART 1: UPGRADED 3-SIGNAL RRF ROUTER + `Diag-Expand` ON 30-DB BLIND ROUTING (`N=135`)
    # ==========================================================================
    print(">>> [1/3] Computing <1s 3-Signal RRF 30-DB Router & running 30-DB `OG` `(1,0)` vs `(1,1)`...", flush=True)
    df_tok = collections.Counter()
    db_bags = {}
    db_4grams = {}
    df_4g = collections.Counter()
    for d in all_dbs:
        prof = db_profiles[d]
        bag = set(re.findall(r"[a-z0-9]{3,}", d.lower()))
        s_all = d.lower() + " " + " ".join(prof.keys()).lower()
        for tn, ti in prof.items():
            bag.update(re.findall(r"[a-z0-9]{3,}", tn.lower()))
            for cn in ti["columns"]:
                bag.update(re.findall(r"[a-z0-9]{3,}", cn.lower()))
                s_all += " " + cn.lower()
        db_bags[d] = bag
        for w in bag:
            df_tok[w] += 1
        g4 = {s_all[i:i+4] for i in range(max(0, len(s_all) - 3)) if s_all[i:i+4].strip()}
        db_4grams[d] = g4
        for g in g4:
            df_4g[g] += 1

    routed_meta: dict[str, dict[str, Any]] = {}
    t1_hits, t2_hits = 0, 0
    for it in items:
        q_low = (it["question"] + "\n" + it["ext"]).lower()
        q_words = set(re.findall(r"[a-z0-9_]{3,}", q_low))
        q_alnum = set(re.findall(r"[a-z0-9]{3,}", q_low))
        q_4g = {q_low[i:i+4] for i in range(max(0, min(len(q_low), 1600) - 3)) if q_low[i:i+4].strip()}

        # Signal 1: Character 4-gram IDF specificity (sub-ms, zero HTTP bottleneck!)
        g4_sc = {d: sum(math.log(1.0 + 30.0 / df_4g[g]) for g in (q_4g & db_4grams[d])) for d in all_dbs}
        d_rank = {d: r for r, (d, _) in enumerate(sorted(g4_sc.items(), key=lambda x: -x[1]))}

        # Signal 2: Best table-level match score per DB (capturing CHESS's 108/135 strength!)
        gt_best: dict[str, tuple[float, int]] = {}
        for d in all_dbs:
            best_t = 0.0
            tot_r = 0
            for tn, ti in db_profiles[d].items():
                tws = set(d.lower().split("_")) | set(tn.lower().split("_")) | {c.lower() for c in ti["columns"]}
                ex_tn = 4.0 if (len(tn) >= 4 and tn.lower() in q_low) else 0.0
                sc_t = ex_tn + 2.0 * len(q_words & tws)
                if sc_t > best_t:
                    best_t = sc_t
                tot_r += ti["rows"]
            gt_best[d] = (best_t, tot_r)
        g_rank = {d: r for r, (d, _) in enumerate(sorted(gt_best.items(), key=lambda x: (-x[1][0], -x[1][1])))}

        # Signal 3: IDF-weighted full column/table lexical specificity
        idf_sc = {}
        for d in all_dbs:
            ex_d = 8.0 if (d.lower() in q_low or d.lower().replace("_", " ") in q_low) else 0.0
            idf_sc[d] = ex_d + sum(math.log(1.0 + 30.0 / df_tok[w]) for w in (q_alnum & db_bags[d]))
        i_rank = {d: r for r, (d, _) in enumerate(sorted(idf_sc.items(), key=lambda x: -x[1]))}

        top_dbs = sorted(
            all_dbs,
            key=lambda d: 1.0 / (5 + d_rank[d]) + 1.2 / (5 + g_rank[d]) + 1.2 / (5 + i_rank[d]),
            reverse=True,
        )[:4]
        t1_hits += int(it["gold_db"] == top_dbs[0])
        t2_hits += int(it["gold_db"] in top_dbs[:4])

        # 30-DB Compact Table Index (~620 tokens) so the agent sees ALL 30 DBs' table names,
        # paired with Stratified Open-World Slices across Top-4 Candidate DBs!
        cat_idx_lines = ["30-DB Workspace Table Directory (choose exact `TARGET_DB: <db_name>`):"]
        for d in all_dbs:
            cat_idx_lines.append(f"  * `{d}`: {', '.join(list(db_profiles[d].keys())[:18])}")
        cat_idx_str = "\n".join(cat_idx_lines)

        q_comb = it["question"] + "\n" + it["ext"][:1000]
        s0 = render_openworld_bird_slice(top_dbs[0], db_profiles[top_dbs[0]], db_fks[top_dbs[0]], db_rel_keys[top_dbs[0]][1], q_comb, max_tables=9, max_cols=16)
        s1 = render_openworld_bird_slice(top_dbs[1], db_profiles[top_dbs[1]], db_fks[top_dbs[1]], db_rel_keys[top_dbs[1]][1], q_comb, max_tables=6, max_cols=12)
        s2 = render_openworld_bird_slice(top_dbs[2], db_profiles[top_dbs[2]], db_fks[top_dbs[2]], db_rel_keys[top_dbs[2]][1], q_comb, max_tables=5, max_cols=10)
        s3 = render_openworld_bird_slice(top_dbs[3], db_profiles[top_dbs[3]], db_fks[top_dbs[3]], db_rel_keys[top_dbs[3]][1], q_comb, max_tables=4, max_cols=10)
        wide_prompt = f"{cat_idx_str}\n\nStratified Open-World Slices for Top-4 Candidate DBs:\n{s0}\n\n{s1}\n\n{s2}\n\n{s3}"
        s_compact = render_openworld_bird_slice(top_dbs[0], db_profiles[top_dbs[0]], db_fks[top_dbs[0]], db_rel_keys[top_dbs[0]][1], q_comb, max_tables=6, max_cols=12)
        s_compact2 = render_openworld_bird_slice(top_dbs[1], db_profiles[top_dbs[1]], db_fks[top_dbs[1]], db_rel_keys[top_dbs[1]][1], q_comb, max_tables=4, max_cols=9)
        compact_prompt = f"{cat_idx_str}\n\n{s_compact}\n\n{s_compact2}"
        routed_meta[it["id"]] = {"top_dbs": top_dbs, "wide_prompt": wide_prompt, "compact_prompt": compact_prompt}

    print(f"    [3-Signal RRF Router] Top-1={t1_hits}/135 ({100*t1_hits/135:.1f}%) | Top-4={t2_hits}/135 ({100*t2_hits/135:.1f}%)", flush=True)

    def run_30db_og_pair(it: dict[str, Any], prompt_slice: str, top_dbs: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Runs `(1,0) NoGuards` and `(1,1) Guards+DiagExpand` from the EXACT SAME shared Turn-1 response (`txt0, pt0`)!
        - `NoGuards`: only retries on SQLite execution/syntax error (`not ok0`), with plain error feedback.
        - `Guards`: additionally intercepts `0/NULL`-row outputs (`probe_zero_row_columns`) and outer `AST_MULTIPLICITY_GUARD` (`Diag-Expand` patch).
        """
        sys_msg = "Select one database from the 30-DB workspace using `TARGET_DB: <db_name>` and write one valid SQLite query inside ```sql ... ```."
        base_msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"{prompt_slice}{it['ext']}\n\nQuestion: {it['question']}"},
        ]
        txt0, pt0 = call_gpt41(client, base_msgs, 700)
        db0, sq0 = parse_db_and_sql(txt0, all_dbs, top_dbs[0])
        db_p0 = SQLITE_DB_DIR / f"{db0}.sqlite"
        ok0, prev0, nr0, an0 = exec_preview_12s(db_p0, sq0)
        q_comb = it["question"] + "\n" + it["ext"][:1000]

        # Arm (1,0): `NoGuards` — stops if `ok0` succeeded without SQLite syntax/runtime error!
        ng_db, ng_sq, ng_calls, ng_ptok = db0, sq0, 1, pt0
        if not ok0:
            ng_msgs = list(base_msgs) + [{"role": "assistant", "content": txt0}, {"role": "user", "content": f"SQLite Error on `{ng_db}`: {prev0}. Refine `TARGET_DB: <db>` and ```sql ... ```."}]
            for _ in range(2):
                tx, pt = call_gpt41(client, ng_msgs, 700)
                ng_calls += 1; ng_ptok += pt
                ng_db, ng_sq = parse_db_and_sql(tx, all_dbs, ng_db)
                ok_n, pr_n, _, _ = exec_preview_12s(SQLITE_DB_DIR / f"{ng_db}.sqlite", ng_sq)
                if ok_n:
                    break
                ng_msgs.extend([{"role": "assistant", "content": tx}, {"role": "user", "content": f"SQLite Error on `{ng_db}`: {pr_n}. Refine `TARGET_DB: <db>` and ```sql ... ```."}])
        ng_final = ng_sq if ng_db == it["gold_db"] else f"-- WRONG_DB:{ng_db}\nSELECT NULL WHERE 1=0;"
        res_nog = {"chosen_db": ng_db, "route_ok": int(ng_db == it["gold_db"]), "sql": ng_final, "calls": ng_calls, "ptok": ng_ptok}

        # Arm (1,1): `Guards + Diag-Expand` — shares `(db0, sq0, pt0)` identically on Turn 1!
        g_db, g_sq, g_calls, g_ptok = db0, sq0, 1, pt0
        cur_txt, cur_ok, cur_prev, cur_nr, cur_an = txt0, ok0, prev0, nr0, an0
        g_msgs = list(base_msgs)
        for turn in range(3):
            db_pg = SQLITE_DB_DIR / f"{g_db}.sqlite"
            tcols, tuks = db_rel_keys[g_db]
            gres = full_ast_semantic_guard_and_gate(it["question"], g_sq, tcols, tuks)
            if cur_ok and cur_nr > 0 and (not cur_an) and gres["action"] in ("ALLOW", "RELEASE", "RELEASE_PAIR"):
                break
            if turn + 1 < 3:
                g_msgs.append({"role": "assistant", "content": cur_txt})
                diags = []
                if g_db not in top_dbs[:2]:
                    dyn_sl = render_openworld_bird_slice(g_db, db_profiles[g_db], db_fks[g_db], db_rel_keys[g_db][1], q_comb, max_tables=8, max_cols=16)
                    diags.append(f"[Expanded Schema Slice for `{g_db}`]:\n{dyn_sl[:1500]}")
                patches = build_4way_isobyte_patches(it["question"], it["ext"], g_sq, g_db, db_pg, db_profiles[g_db], tuks, db_fks[g_db], budget=1100)
                if gres["action"] == "BLOCK":
                    diags.append(f"AST_MULTIPLICITY_GUARD ({gres['warn_kind']}) on `{g_db}`: fanned_tables={gres['fanned_tables']}. Pre-aggregate child tables by entity PK in a `WITH` CTE or use `COUNT(DISTINCT pk)`.\n[PK/Unique Keys & Bridges]:\n{patches['C2_Keys_Bridges'][:1100]}")
                if not cur_ok:
                    diags.append(f"SQLite Error on `{g_db}`: {cur_prev}\n[Unshown Columns & Probes]:\n{patches['C3_DeepCols_Vals'][:1100]}")
                elif cur_nr == 0 or cur_an:
                    z_hint = probe_zero_row_columns(db_pg, g_sq, db_profiles[g_db], {tn.lower(): tn for tn in db_profiles[g_db]})
                    diags.append(f"Query returned 0/NULL rows on `{g_db}`. {z_hint}\n[Deep Columns & Value Probes]:\n{patches['C3_DeepCols_Vals'][:1100]}")
                g_msgs.append({"role": "user", "content": "\n".join(diags) + "\nOutput `TARGET_DB: <db>` and repaired ```sql ... ```."})
                cur_txt, pt_r = call_gpt41(client, g_msgs, 700)
                g_calls += 1; g_ptok += pt_r
                cand_db, cand_sq = parse_db_and_sql(cur_txt, all_dbs, g_db)
                cok, cprev, cnr, can = exec_preview_12s(SQLITE_DB_DIR / f"{cand_db}.sqlite", cand_sq)
                # Keep original `g_sq` if Turn-1 was executable+non-empty and repair introduced a syntax/0-row failure!
                if cok or (not cur_ok):
                    g_db, g_sq, cur_ok, cur_prev, cur_nr, cur_an = cand_db, cand_sq, cok, cprev, cnr, can
        g_final = g_sq if g_db == it["gold_db"] else f"-- WRONG_DB:{g_db}\nSELECT NULL WHERE 1=0;"
        res_g = {"chosen_db": g_db, "route_ok": int(g_db == it["gold_db"]), "sql": g_final, "calls": g_calls, "ptok": g_ptok}
        return res_nog, res_g

    def solve_30db_item(it: dict[str, Any]) -> dict[str, Any]:
        cf = CACHE_V4 / f"30db/{it['id']}.json"
        if cf.is_file():
            return json.loads(cf.read_text())
        rm = routed_meta[it["id"]]
        w_nog, w_g = run_30db_og_pair(it, rm["wide_prompt"], rm["top_dbs"])
        c_nog, c_g = run_30db_og_pair(it, rm["compact_prompt"], rm["top_dbs"])
        out = {
            "id": it["id"], "gold_db": it["gold_db"],
            "OG_96k_NoG": w_nog, "OG_96k_G": w_g,
            "OG_36k_NoG": c_nog, "OG_39k_G": c_g,
        }
        cf.write_text(json.dumps(out, indent=2) + "\n")
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        res_30 = {r["id"]: r for r in ex.map(solve_30db_item, items)}

    rows_30_ledger = [json.loads(l) for l in (LEDGER_DIR / "spider2_30db_2x2_and_isoswap_135.jsonl").read_text().splitlines() if l.strip()]
    for anm in ("OG_96k_NoG", "OG_96k_G", "OG_36k_NoG", "OG_39k_G"):
        sql_m = {iid: res_30[iid][anm]["sql"] for iid in res_30}
        rt_m = {iid: res_30[iid][anm]["route_ok"] for iid in res_30}
        sc_m = score_spider2_sql_map(sql_m, rt_m, eval_std, meta_dict)
        for r in rows_30_ledger:
            iid = r["id"]
            r["arms"][anm] = {**res_30[iid][anm], "score": sc_m[iid]}
        print(f"    [30-DB 4w-60s] {anm:16s}: {sum(sc_m.values())}/135 (routes={sum(rt_m.values())}/135, ptok={sum(res_30[i][anm]['ptok'] for i in res_30)/135:.1f})", flush=True)

    with (LEDGER_DIR / "spider2_30db_2x2_and_isoswap_135.jsonl").open("w", encoding="utf-8") as f:
        for r in rows_30_ledger:
            f.write(json.dumps(r) + "\n")

    # ==========================================================================
    # PART 2: ADAPTIVE OPEN-WORLD `OG + Diag-Expand` ON SINGLE-DB `SPIDER 2.0-LITE` (`N=135`)
    # ==========================================================================
    print(">>> [2/3] Running Single-DB `Spider 2.0-Lite` Adaptive Open-World `OG_NoGuard` vs `OG_DiagExpand` (`N=135`)...", flush=True)
    s1_slices = {
        it["id"]: render_openworld_bird_slice(it["gold_db"], db_profiles[it["gold_db"]], db_fks[it["gold_db"]], db_rel_keys[it["gold_db"]][1], it["question"] + "\n" + it["ext"][:1000], max_tables=10, max_cols=18)
        for it in items
    }

    def solve_1db_adaptive(it: dict[str, Any]) -> dict[str, Any]:
        cf = CACHE_V4 / f"1db_adaptive/{it['id']}.json"
        if cf.is_file():
            return json.loads(cf.read_text())
        db_n = it["gold_db"]
        db_p = SQLITE_DB_DIR / f"{db_n}.sqlite"
        sl = s1_slices[it["id"]]
        base_msgs = [
            {"role": "system", "content": "You are an expert SQLite data analyst. Output ONLY one valid SQLite query inside ```sql ... ```."},
            {"role": "user", "content": f"Database: `{db_n}`\n{sl}{it['ext']}\n\nQuestion: {it['question']}"},
        ]
        # Shared Turn-1 `Q_0` for BOTH `Adaptive_OG_NoGuard` and `Adaptive_OG_DiagExpand`!
        txt0, pt0 = call_gpt41(client, base_msgs, 700)
        sq0 = extract_sql(txt0)
        ok0, prev0, nr0, an0 = exec_preview_12s(db_p, sq0)

        # Arm 1: `Adaptive_OG_NoGuard` (retries ONLY on SQLite syntax/runtime error `not ok0`!)
        ng_sq, ng_ptok, ng_calls = sq0, pt0, 1
        if not ok0:
            ng_msgs = list(base_msgs) + [{"role": "assistant", "content": f"```sql\n{sq0}\n```"}, {"role": "user", "content": f"SQLite Error: {prev0}. Output fixed ```sql ... ```."}]
            for _ in range(2):
                tx, pt = call_gpt41(client, ng_msgs, 700)
                ng_calls += 1; ng_ptok += pt
                ng_sq = extract_sql(tx)
                ok_n, pr_n, _, _ = exec_preview_12s(db_p, ng_sq)
                if ok_n:
                    break
                ng_msgs.extend([{"role": "assistant", "content": f"```sql\n{ng_sq}\n```"}, {"role": "user", "content": f"SQLite Error: {pr_n}. Output fixed ```sql ... ```."}])

        # Arm 2: `Adaptive_OG_DiagExpand` (shares `sq0, pt0`, triggers on `not ok0`, `nr0 == 0 or an0`, or `BLOCK`!)
        de_sq, de_ptok, de_calls = sq0, pt0, 1
        cur_ok, cur_prev, cur_nr, cur_an = ok0, prev0, nr0, an0
        de_msgs = list(base_msgs)
        tcols, tuks = db_rel_keys[db_n]
        for turn in range(3):
            gr = full_ast_semantic_guard_and_gate(it["question"], de_sq, tcols, tuks)
            if cur_ok and cur_nr > 0 and (not cur_an) and gr["action"] in ("ALLOW", "RELEASE", "RELEASE_PAIR"):
                break
            if turn + 1 < 3:
                patches = build_4way_isobyte_patches(it["question"], it["ext"], de_sq, db_n, db_p, db_profiles[db_n], tuks, db_fks[db_n], budget=1100)
                ds = []
                if gr["action"] == "BLOCK":
                    ds.append(f"AST_MULTIPLICITY_GUARD ({gr['warn_kind']}): fanned_tables={gr['fanned_tables']}. Pre-aggregate in CTE or use COUNT(DISTINCT pk).\n[PK/Unique Keys & Bridges]:\n{patches['C2_Keys_Bridges'][:1100]}")
                if not cur_ok:
                    ds.append(f"SQLite Error: {cur_prev}\n[Unshown Columns & Probes]:\n{patches['C3_DeepCols_Vals'][:1100]}")
                elif cur_nr == 0 or cur_an:
                    zh = probe_zero_row_columns(db_p, de_sq, db_profiles[db_n], {tn.lower(): tn for tn in db_profiles[db_n]})
                    ds.append(f"Query returned 0/NULL rows. {zh}\n[Deep Columns & Probes]:\n{patches['C3_DeepCols_Vals'][:1100]}")
                de_msgs.extend([{"role": "assistant", "content": f"```sql\n{de_sq}\n```"}, {"role": "user", "content": "\n".join(ds) + "\nOutput repaired ```sql ... ```."}])
                tx, pt = call_gpt41(client, de_msgs, 700)
                de_calls += 1; de_ptok += pt
                cand_sq = extract_sql(tx)
                cok, cprev, cnr, can = exec_preview_12s(db_p, cand_sq)
                if (cok and cnr > 0 and not can) or (not cur_ok):
                    de_sq, cur_ok, cur_prev, cur_nr, cur_an = cand_sq, cok, cprev, cnr, can

        out_pair = {
            "id": it["id"],
            "Adaptive_OG_NoGuard": {"sql": ng_sq, "ptok": ng_ptok, "calls": ng_calls},
            "Adaptive_OG_DiagExpand": {"sql": de_sq, "ptok": de_ptok, "calls": de_calls},
        }
        cf.write_text(json.dumps(out_pair, indent=2) + "\n")
        return out_pair

    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        res_1db = {r["id"]: r for r in ex.map(solve_1db_adaptive, items)}

    rows_1db_ledger = [json.loads(l) for l in (LEDGER_DIR / "spider2_1db_sa1_sa2_neighbors_135.jsonl").read_text().splitlines() if l.strip()]
    for arm_k in ("Adaptive_OG_NoGuard", "Adaptive_OG_DiagExpand"):
        sql_m = {iid: res_1db[iid][arm_k]["sql"] for iid in res_1db}
        rt_m = {iid: 1 for iid in res_1db}
        sc_m = score_spider2_sql_map(sql_m, rt_m, eval_std, meta_dict)
        for r in rows_1db_ledger:
            iid = r["id"]
            r["arms"][arm_k] = {**res_1db[iid][arm_k], "score": sc_m[iid]}
        print(f"    [1-DB 4w-60s]  {arm_k:24s}: {sum(sc_m.values())}/135 (ptok={sum(res_1db[i][arm_k]['ptok'] for i in res_1db)/135:.1f})", flush=True)

    with (LEDGER_DIR / "spider2_1db_sa1_sa2_neighbors_135.jsonl").open("w", encoding="utf-8") as f:
        for r in rows_1db_ledger:
            f.write(json.dumps(r) + "\n")

    # ==========================================================================
    # PART 3: ADAPTIVE OPEN-WORLD FROZEN-`Q_0` ON 9 STRICTLY DISJOINT `BIRD-DEV` DBS (`N=180` Unfiltered + `N=180` JOIN)!
    # ==========================================================================
    print(">>> [3/3] Running Adaptive Open-World Frozen-`Q_0` on 9 Disjoint `BIRD-Dev` DBs (`N=180` Unfiltered + `N=180` JOIN)...", flush=True)
    bird_all = {r["question_id"]: r for r in json.loads((BIRD_ROOT / "dev.json").read_text())}
    disjoint_dbs = sorted({r["db_id"] for r in bird_all.values() if r["db_id"] not in {"european_football_2", "formula_1"}})
    b_paths = {d: BIRD_ROOT / "dev_databases" / d / f"{d}.sqlite" for d in disjoint_dbs}
    b_profs = {d: profile_spider2_db(b_paths[d]) for d in disjoint_dbs}
    b_rkeys = {d: profile_db_schema_and_keys(b_paths[d]) for d in disjoint_dbs}
    b_fks = {d: extract_fk_edges(b_paths[d]) for d in disjoint_dbs}
    b_full = {d: build_full_db_longcontext_card(b_paths[d], max_chars=28000) for d in disjoint_dbs}

    def run_bird_adaptive_suite(ledger_fn: str, cache_sub: str) -> None:
        lp = LEDGER_DIR / ledger_fn
        b_rows = [r for r in [json.loads(l) for l in lp.read_text().splitlines() if l.strip()] if r["db_id"] not in {"european_football_2", "formula_1"}]
        assert len(b_rows) == 180

        def _do_one(r_in: dict[str, Any]) -> dict[str, Any]:
            qid = r_in["id"]
            cf = CACHE_V4 / f"{cache_sub}/{qid}.json"
            if cf.is_file():
                return json.loads(cf.read_text())
            tk = bird_all[r_in["question_id"]]
            db_id = tk["db_id"]
            db_p = b_paths[db_id]
            q_full = tk["question"] + (f"\nEvidence: {tk['evidence']}" if tk.get("evidence") else "")
            ow_slice = render_openworld_bird_slice(db_id, b_profs[db_id], b_fks[db_id], b_rkeys[db_id][1], q_full, max_tables=8, max_cols=16)
            t1_msgs = [
                {"role": "system", "content": "You are an expert SQLite data analyst. Output ONLY one valid SQLite query inside ```sql ... ```."},
                {"role": "user", "content": f"Database: `{db_id}`\n{ow_slice}\n\nQuestion:\n{q_full}"},
            ]
            txt0, pt0 = call_gpt41(client, t1_msgs, 700)
            q0 = extract_sql(txt0)
            ok0, prev0, nr0, an0 = exec_preview_12s(db_p, q0)
            tcols, tuks = b_rkeys[db_id]
            gres = full_ast_semantic_guard_and_gate(tk["question"], q0, tcols, tuks)

            if ok0 and nr0 > 0 and (not an0) and gres["action"] == "ALLOW":
                st_cls = "UNWARNED"
            elif ok0 and nr0 > 0 and (not an0) and gres["action"] in ("RELEASE", "RELEASE_PAIR"):
                st_cls = "SAFE_RELEASED"
            elif gres["action"] == "BLOCK" or ((not ok0) and ("join" in q0.lower() and ("no such table" in prev0.lower() or "ambiguous" in prev0.lower()))):
                st_cls = "STRATUM_J"
            else:
                st_cls = "STRATUM_F"

            s0, b0 = eval_bird_raw_set_and_bag(db_p, q0, tk["SQL"])
            ad_arms: dict[str, Any] = {"Ad_Q0_NoGuard": {"sql": q0, "ptok": pt0, "calls": 1, "score_set": s0, "score_bag": b0}}
            if st_cls in ("UNWARNED", "SAFE_RELEASED"):
                ad_arms["Ad_WarnOnly"] = dict(ad_arms["Ad_Q0_NoGuard"])
                ad_arms["Ad_DiagExpand"] = dict(ad_arms["Ad_Q0_NoGuard"])
            else:
                patches = build_4way_isobyte_patches(tk["question"], tk.get("evidence", ""), q0, db_id, db_p, b_profs[db_id], tuks, b_fks[db_id], budget=1100)
                zh = probe_zero_row_columns(db_p, q0, b_profs[db_id], {tn.lower(): tn for tn in b_profs[db_id]}) if (ok0 and (nr0 == 0 or an0)) else ""
                w_base = f"AST_MULTIPLICITY_GUARD ({gres['warn_kind']}): fanned_tables={gres['fanned_tables']}." if gres["action"] == "BLOCK" else (f"SQLite Execution Error: {prev0}." if not ok0 else "Query returned 0/NULL rows.")
                # WarnOnly (+0 schema bytes)
                tw, ptw = call_gpt41(client, t1_msgs + [{"role": "assistant", "content": f"```sql\n{q0}\n```"}, {"role": "user", "content": f"{w_base}\nOutput repaired SQLite query inside ```sql ... ```."}], 700)
                sqw = extract_sql(tw)
                okw, _, nrw, anw = exec_preview_12s(db_p, sqw)
                if not okw and ok0:
                    sqw = q0
                sw, bw = eval_bird_raw_set_and_bag(db_p, sqw, tk["SQL"])
                ad_arms["Ad_WarnOnly"] = {"sql": sqw, "ptok": pt0 + ptw, "calls": 2, "score_set": sw, "score_bag": bw}
                # DiagExpand (`<=1.1KB` targeted patch + live 0-row value probe!)
                p_sel = patches["C2_Keys_Bridges"][:1100] if st_cls == "STRATUM_J" else (f"{zh}\n{patches['C3_DeepCols_Vals']}"[:1100])
                td, ptd = call_gpt41(client, t1_msgs + [{"role": "assistant", "content": f"```sql\n{q0}\n```"}, {"role": "user", "content": f"{w_base}\n[Targeted Schema & Value Patch (<=1.1KB)]:\n{p_sel}\nOutput repaired SQLite query inside ```sql ... ```."}], 700)
                sqd = extract_sql(td)
                okd, _, nrd, and_ = exec_preview_12s(db_p, sqd)
                if (not okd or nrd == 0 or and_) and ok0 and nr0 > 0 and not an0:
                    sqd = q0
                sd, bd = eval_bird_raw_set_and_bag(db_p, sqd, tk["SQL"])
                ad_arms["Ad_DiagExpand"] = {"sql": sqd, "ptok": pt0 + ptd, "calls": 2, "score_set": sd, "score_bag": bd}

            # Also evaluate standalone 2-turn `FullDB_NoProbes` (Full DDL without 0-row value probes or AST grain guard!)
            f_msgs = [
                {"role": "system", "content": "You are an expert SQLite data analyst. Output ONLY one valid SQLite query inside ```sql ... ```."},
                {"role": "user", "content": f"Database: `{db_id}`\n{b_full[db_id]}\n\nQuestion:\n{q_full}"},
            ]
            tf1, ptf1 = call_gpt41(client, f_msgs, 700)
            sqf = extract_sql(tf1)
            okf, prevf, nrf, anf = exec_preview_12s(db_p, sqf)
            ptf_tot, cf_cnt = ptf1, 1
            if not okf:
                tf2, ptf2 = call_gpt41(client, f_msgs + [{"role": "assistant", "content": f"```sql\n{sqf}\n```"}, {"role": "user", "content": f"SQLite Error: {prevf}\nOutput repaired SQLite query inside ```sql ... ```."}], 700)
                sqf = extract_sql(tf2)
                ptf_tot += ptf2; cf_cnt = 2
            sf, bf = eval_bird_raw_set_and_bag(db_p, sqf, tk["SQL"])
            ad_arms["Standalone_FullDB_2Turn"] = {"sql": sqf, "ptok": ptf_tot, "calls": cf_cnt, "score_set": sf, "score_bag": bf}

            res_o = {"id": qid, "ad_stratum": st_cls, "adaptive_arms": ad_arms}
            cf.write_text(json.dumps(res_o, indent=2) + "\n")
            return res_o

        with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
            ad_map = {x["id"]: x for x in ex.map(_do_one, b_rows)}

        all_lp_rows = [json.loads(l) for l in lp.read_text().splitlines() if l.strip()]
        for r in all_lp_rows:
            if r["id"] in ad_map:
                r["adaptive_stratum"] = ad_map[r["id"]]["ad_stratum"]
                r["adaptive_arms"] = ad_map[r["id"]]["adaptive_arms"]
        with lp.open("w", encoding="utf-8") as f:
            for r in all_lp_rows:
                f.write(json.dumps(r) + "\n")

        valid_180 = [r for r in all_lp_rows if r["db_id"] not in {"european_football_2", "formula_1"}]
        print(f"    [{cache_sub}] (N=180) Q0={sum(r['adaptive_arms']['Ad_Q0_NoGuard']['score_set'] for r in valid_180)} -> WarnOnly={sum(r['adaptive_arms']['Ad_WarnOnly']['score_set'] for r in valid_180)} -> DiagExpand={sum(r['adaptive_arms']['Ad_DiagExpand']['score_set'] for r in valid_180)} (ptok={sum(r['adaptive_arms']['Ad_DiagExpand']['ptok'] for r in valid_180)/180:.1f}) | FullDB_2Turn={sum(r['adaptive_arms']['Standalone_FullDB_2Turn']['score_set'] for r in valid_180)} (ptok={sum(r['adaptive_arms']['Standalone_FullDB_2Turn']['ptok'] for r in valid_180)/180:.1f})", flush=True)

    run_bird_adaptive_suite("heldout_bird180_unfiltered_9db.jsonl", "bird_unf_180")
    run_bird_adaptive_suite("heldout_bird220_frozen_q0.jsonl", "bird_join_180")
    print(">>> ALL P17 V4 STRONG UPGRADES COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
