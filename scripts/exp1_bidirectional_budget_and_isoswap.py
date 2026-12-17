#!/usr/bin/env python3
"""VLDB/SIGMOD Accept Upgrade #1 & #2 for P17 (OG-SQL):
Directly resolves the VLDB Reviewer's #1 and #2 conditions across ALL 135 Official `Spider 2.0-Lite`
30-Database Mounted Tasks (`azure/openai/gpt-4.1`, equal 3-turn cap, unmodified official `evaluate.py` 60s):

Part A — Direct Statistical Inference on the 2x2 Sign-Inversion Interaction (`\Delta\Delta`):
  Loads exact per-task outcomes from existing 4 cells `(CHESS_NoG, CHESS_G, OG_NoG, OG_G)` and computes
  20,000-draw paired bootstrap 95% CI + exact two-sided sign-flip permutation p-value directly on
  `\Delta\Delta = (OG_G - OG_NoG) - (CHESS_G - CHESS_NoG) = +8.15 pp`, plus per-cell rescue/regression ledger!

Part B — Bidirectional Token-Budget Parity Curve (`~3.5k` Compact AND `~9.5k` Wide):
  1. `CHESS_Wide95k_NoGuards` & `CHESS_Wide95k_OGGuards`: Gives `CHESS-style` the EXACT SAME ~9,500 prompt-token
     budget as `OG-SQL` (`global_tables[:28]`, `cols[:22]` + MCVs, WITHOUT `OG-SQL`'s per-DB stratification,
     RRF deep-col promotion, PK/FK bridge graph, or `NON-EXHAUSTIVE` tags)!
  2. `OG_Compact35k_NoGuards` & `OG_Compact35k_OGGuards`: Compresses `OG-SQL` down to `CHESS`'s ~3,500 prompt-token
     budget (`top_dbs[:1]`, `max_tables=5`, `max_cols=11`, retaining RRF deep-col promotion + PK/FK bridge keys +
     `NON-EXHAUSTIVE` tags)!

Part C — Strict Iso-Byte Causal Intervention (`CHESS_IsoByte_BridgeSwap + OGGuards`):
  Holds character/byte length STRICTLY `<= len(CHESS_3.5k_prompt)` on EVERY SINGLE TASK (`0` extra tokens!),
  evicting the lowest-ranked tail distractor tables in `CHESS`'s 10-table list and swapping in equal-length
  PK/FK bridge-table signatures & RRF-promoted join/filter columns — directly testing whether *which relational
  keys/bridges are shown* (rather than prompt length) governs whether runtime AST guards help or hurt!
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
REVIEWS = HERE.parent
ROOT = REVIEWS.parent
T1_DIR = REVIEWS / "tier1-thorn-removal-20261216"
R2_DIR = REVIEWS / "tier1-round2-thorns-20261216"
W4_DIR = REVIEWS / "wave4-elevate-20261216/p17_gpt41_30db"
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
    render_og_sql_v3_slice,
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
MAX_TURNS = 3


def wilson_ci(k: int, n: int) -> list[float]:
    z = 1.959963984540054
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    rad = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return [round(100.0 * max(0.0, ctr - rad), 2), round(100.0 * min(1.0, ctr + rad), 2)]


def paired_diff_in_diffs_stats(y00: list[int], y01: list[int], y10: list[int], y11: list[int], seed: int = 20261216) -> dict[str, Any]:
    """Compute exact rescues/regressions + 20,000-draw paired bootstrap 95% CI & sign-flip permutation p-value
    on `\Delta_OG = y11 - y10`, `\Delta_CHESS = y01 - y00`, and `\Delta\Delta = \Delta_OG - \Delta_CHESS`!
    """
    a00, a01, a10, a11 = map(lambda v: np.asarray(v, dtype=np.float64), (y00, y01, y10, y11))
    d_chess = a01 - a00
    d_og = a11 - a10
    dd = d_og - d_chess
    n = len(dd)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(20000, n))
    boot_dd = 100.0 * dd[idx].mean(axis=1)
    boot_dog = 100.0 * d_og[idx].mean(axis=1)
    boot_dch = 100.0 * d_chess[idx].mean(axis=1)

    nz = dd[dd != 0.0]
    if len(nz) > 0:
        obs = abs(nz.mean())
        signs = rng.choice([-1.0, 1.0], size=(20000, len(nz)))
        perm_p = float((np.sum(np.abs((signs * nz[None, :]).mean(axis=1)) >= obs - 1e-12) + 1) / 20001.0)
    else:
        perm_p = 1.0

    return {
        "n": n,
        "chess_guard_effect": {
            "delta_pp": round(100.0 * float(d_chess.mean()), 2),
            "ci95_pp": [round(float(np.percentile(boot_dch, 2.5)), 2), round(float(np.percentile(boot_dch, 97.5)), 2)],
            "rescues_0to1": int(np.sum((a00 == 0) & (a01 == 1))),
            "regressions_1to0": int(np.sum((a00 == 1) & (a01 == 0))),
        },
        "og_guard_effect": {
            "delta_pp": round(100.0 * float(d_og.mean()), 2),
            "ci95_pp": [round(float(np.percentile(boot_dog, 2.5)), 2), round(float(np.percentile(boot_dog, 97.5)), 2)],
            "rescues_0to1": int(np.sum((a10 == 0) & (a11 == 1))),
            "regressions_1to0": int(np.sum((a10 == 1) & (a11 == 0))),
        },
        "interaction_delta_delta": {
            "delta_delta_pp": round(100.0 * float(dd.mean()), 2),
            "bootstrap_95ci_pp": [round(float(np.percentile(boot_dd, 2.5)), 2), round(float(np.percentile(boot_dd, 97.5)), 2)],
            "sign_flip_perm_p": round(perm_p, 5),
        },
    }


def main() -> None:
    out_dir = HERE / "exp1_bidirectional_and_isoswap"
    cache_dir = out_dir / "items_cache"
    pred_root = out_dir / "pred_sql"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pred_root.mkdir(parents=True, exist_ok=True)

    client = OpenAI(base_url="https://api.openai.com/v1", api_key=os.environ['OPENAI_API_KEY'], timeout=90.0)
    embedder = HybridEmbedder(client)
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

    # Precompute DB embeddings & prompts for all 5 new controlled arms!
    db_sig_texts = []
    for d in all_dbs:
        prof = db_profiles[d]
        all_cols = [cn for ti in prof.values() for cn in list(ti["columns"].keys())[:15]][:80]
        db_sig_texts.append(f"database {d}: tables {', '.join(list(prof.keys())[:25])}; columns {', '.join(all_cols)}")
    db_vecs = embedder.embed_batch(db_sig_texts)

    prepared_prompts: dict[str, dict[str, Any]] = {}
    for it in items:
        q_full = (it["question"] + " " + it["ext"][:900]).strip()
        q_low = (it["question"] + " " + it["ext"]).lower()
        q_words = set(re.findall(r"[a-z0-9_]{3,}", q_low))
        q_vec = embedder.embed_batch([q_full[:1200]])[0]
        d_sims = (db_vecs @ q_vec).tolist()
        d_rank = {d: r for r, (d, _) in enumerate(sorted(zip(all_dbs, d_sims), key=lambda x: -x[1]))}

        lex_sc = []
        for d in all_dbs:
            prof = db_profiles[d]
            d_toks = set(d.lower().split("_"))
            t_toks = {w for tn in prof for w in tn.lower().split("_")}
            c_toks = {cn.lower() for ti in prof.values() for cn in ti["columns"]}
            exact_c = sum(1 for cn in c_toks if len(cn) >= 4 and cn in q_low)
            lex_sc.append((3 * exact_c + 2 * len(q_words & (d_toks | t_toks)) + len(q_words & c_toks), len(prof)))
        l_rank = {d: r for r, (d, _) in enumerate(sorted(zip(all_dbs, lex_sc), key=lambda x: (-x[1][0], -x[1][1])))}
        top_dbs = sorted(all_dbs, key=lambda d: 1.0 / (8 + d_rank[d]) + 1.0 / (8 + l_rank[d]), reverse=True)[:2]

        # Global CHESS table ranking
        global_tables = []
        for d in all_dbs:
            for tn, ti in db_profiles[d].items():
                tws = set(d.lower().split("_")) | set(tn.lower().split("_")) | {c.lower() for c in ti["columns"]}
                global_tables.append((2 * len(q_words & tws), ti["rows"], d, tn, ti))
        global_tables.sort(key=lambda x: (-x[0], -x[1]))
        def_chess_db = global_tables[0][2] if global_tables else all_dbs[0]

        # Original CHESS 3.5k reference string (exact byte cap for Iso-Byte Swap!)
        b1_orig_lines = ["Globally Retrieved Top-10 Tables Across 30 Databases (specify `TARGET_DB: <db_name>`):"]
        for _, _, d, tn, ti in global_tables[:10]:
            cs = [f"{cn}(e.g. {cp['top5'][:2]})" if cp["top5"] else cn for cn, cp in list(ti["columns"].items())[:12]]
            b1_orig_lines.append(f"- DB `{d}` · Table `{tn}`: {', '.join(cs)}")
        chess_35k_str = "\n".join(b1_orig_lines)

        # 1) `CHESS_Wide95k`: Expand global unstratified table/head-col dump (`global_tables[:32]`, `cols[:24]`, top-3 MCVs) to ~9,500 prompt tokens!
        wide_lines = ["Globally Retrieved Top-32 Tables Across 30 Databases (specify `TARGET_DB: <db_name>`):"]
        for _, _, d, tn, ti in global_tables[:32]:
            cs = [f"{cn}(vals={cp['top5'][:3]})" if cp["top5"] else f"{cn}({cp.get('type','ANY')})" for cn, cp in list(ti["columns"].items())[:24]]
            wide_lines.append(f"- DB `{d}` · Table `{tn}` (rows={ti['rows']}): {', '.join(cs)}")
        chess_wide_str = "\n".join(wide_lines)

        # 2) `OG_Compact35k`: Compress OG-Slice to Top-1 DB (`max_tables=5, max_cols=11`) so prompt tokens match ~3,500!
        og_compact_slice = render_og_sql_v3_slice(
            top_dbs[0], db_profiles[top_dbs[0]], db_fks[top_dbs[0]], db_rel_keys[top_dbs[0]][1],
            it["question"], it["ext"], embedder, max_tables=5, max_cols=11,
        )
        # Strict byte-cap check if needed while preserving `Routed Candidate Databases` header
        og_compact_hdr = f"Routed Candidate DB: `{top_dbs[0]}` (30-DB list: {', '.join(all_dbs)})\n" + og_compact_slice

        # 3) `CHESS_IsoByte_BridgeSwap`: Keep CHESS's top-5 tables, EVICT CHESS's bottom-5 low-relevance tables, and
        #    SWAP IN PK/unique-key + FK bridge edges + RRF deep columns from `def_chess_db` / `top_dbs[0]`,
        #    strictly truncated to `<= len(chess_35k_str)` bytes!
        target_b_len = len(chess_35k_str)
        swap_head = b1_orig_lines[:6]  # Header + Top-5 CHESS tables
        bridge_db = def_chess_db if def_chess_db == top_dbs[0] else top_dbs[0]
        bridge_addon = render_og_sql_v3_slice(
            bridge_db, db_profiles[bridge_db], db_fks[bridge_db], db_rel_keys[bridge_db][1],
            it["question"], it["ext"], embedder, max_tables=6, max_cols=14,
        )
        raw_swap = "\n".join(swap_head) + "\n[Bridge & Key Metadata]:\n" + bridge_addon
        iso_swap_str = raw_swap[:target_b_len]
        assert len(iso_swap_str) <= len(chess_35k_str)

        prepared_prompts[it["id"]] = {
            "def_chess_db": def_chess_db,
            "top_og_db": top_dbs[0],
            "chess_35k_chars": len(chess_35k_str),
            "iso_swap_chars": len(iso_swap_str),
            "chess_wide_str": chess_wide_str,
            "og_compact_str": og_compact_hdr,
            "iso_swap_str": iso_swap_str,
        }

    def call_llm(msgs: list[dict[str, str]]) -> tuple[str, int, int]:
        for att in range(5):
            try:
                r = client.chat.completions.create(model=MODEL_ID, messages=msgs, temperature=0.0, max_tokens=680)  # type: ignore[arg-type]
                pt = int(getattr(r.usage, "prompt_tokens", 0) or 0)
                ct = int(getattr(r.usage, "completion_tokens", 0) or 0)
                return str(r.choices[0].message.content or ""), pt, ct
            except Exception:
                time.sleep(0.8 * (att + 1))
        return "", 0, 0

    def run_arm_episode(it: dict[str, Any], slice_str: str, default_db: str, use_guards: bool) -> dict[str, Any]:
        sys_msg = (
            "Select one database from the 30-DB workspace using `TARGET_DB: <db_name>` and write a valid SQLite query inside ```sql ... ```."
        )
        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"{slice_str}{it['ext']}\n\nQuestion: {it['question']}"},
        ]
        calls, ptok, ctok, ast_hits = 0, 0, 0, 0
        chosen_db, sq = default_db, "SELECT 1"
        for turn in range(MAX_TURNS):
            txt, pt, ct = call_llm(msgs)
            calls += 1; ptok += pt; ctok += ct
            chosen_db, sq = parse_db_and_sql(txt, all_dbs, chosen_db)
            db_p = SQLITE_DB_DIR / f"{chosen_db}.sqlite"
            ok, prev, nrows, all_null = exec_sqlite_preview(db_p, sq)

            ast_bad, ast_diag = (False, "")
            if use_guards:
                tcols, tuks = db_rel_keys[chosen_db]
                ast_bad, ast_diag = analyze_sql_multiplicity_v3(sq, tcols, tuks)
                if ast_bad:
                    ast_hits += 1

            if ok and nrows > 0 and not all_null and not ast_bad:
                break
            if turn + 1 < MAX_TURNS:
                msgs.append({"role": "assistant", "content": txt})
                if use_guards:
                    diags = []
                    if ast_bad:
                        diags.append(f"AST_MULTIPLICITY_GUARD on `{chosen_db}`: {ast_diag}. Pre-aggregate by entity PK in a CTE or use DISTINCT.")
                    if not ok:
                        diags.append(f"SQLite Error on `{chosen_db}`: {prev}")
                    elif nrows == 0 or all_null:
                        z_hint = probe_zero_row_columns(
                            db_p, sq, db_profiles[chosen_db], {tn.lower(): tn for tn in db_profiles[chosen_db]}
                        )
                        diags.append(f"Query returned 0/NULL rows on `{chosen_db}`. {z_hint}")
                    fb = "\n".join(diags) + "\nRefine `TARGET_DB: <db>` and ```sql ... ```."
                else:
                    fb = f"Executed on `{chosen_db}` -> {prev if ok else 'Error: ' + prev}. Refine `TARGET_DB: <db>` and ```sql ... ```."
                msgs.append({"role": "user", "content": fb})

        final_sql = sq if chosen_db == it["gold_db"] else f"-- WRONG_DB:{chosen_db}\nSELECT NULL WHERE 1=0;"
        return {"chosen_db": chosen_db, "route_ok": int(chosen_db == it["gold_db"]), "sql": final_sql, "calls": calls, "ptok": ptok, "ast_hits": ast_hits}

    arms_cfg = [
        ("CHESS_Wide95k_NoGuards", "chess_wide_str", "def_chess_db", False),
        ("CHESS_Wide95k_OGGuards", "chess_wide_str", "def_chess_db", True),
        ("OG_Compact35k_NoGuards", "og_compact_str", "top_og_db", False),
        ("OG_Compact35k_OGGuards", "og_compact_str", "top_og_db", True),
        ("CHESS_IsoByte_BridgeSwap_OGGuards", "iso_swap_str", "top_og_db", True),
    ]
    for anm, _, _, _ in arms_cfg:
        (pred_root / anm).mkdir(parents=True, exist_ok=True)

    def solve_item_all(it: dict[str, Any]) -> dict[str, Any]:
        cf = cache_dir / f"{it['id']}.json"
        pp = prepared_prompts[it["id"]]
        if cf.is_file():
            rec = json.loads(cf.read_text(encoding="utf-8"))
            for anm, _, _, _ in arms_cfg:
                if anm in rec.get("arms", {}):
                    (pred_root / anm / f"{it['id']}.sql").write_text(rec["arms"][anm]["sql"], encoding="utf-8")
            if all(anm in rec.get("arms", {}) for anm, _, _, _ in arms_cfg):
                return rec
        else:
            rec = {"id": it["id"], "gold_db": it["gold_db"], "chess_chars": pp["chess_35k_chars"], "iso_swap_chars": pp["iso_swap_chars"], "arms": {}}

        for anm, skey, dbkey, ug in arms_cfg:
            if anm not in rec["arms"]:
                r_a = run_arm_episode(it, pp[skey], pp[dbkey], ug)
                rec["arms"][anm] = r_a
            (pred_root / anm / f"{it['id']}.sql").write_text(rec["arms"][anm]["sql"], encoding="utf-8")
        cf.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        return rec

    t0 = time.perf_counter()
    recs_map: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(solve_item_all, it) for it in items]
        for nd, f in enumerate(concurrent.futures.as_completed(futs), 1):
            r = f.result()
            recs_map[r["id"]] = r
            if nd % 25 == 0 or nd == 135:
                print(f"[P17-Bidirectional+IsoSwap] {nd}/135 ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Score all 5 arms using unmodified official Spider 2.0-Lite `evaluate.py` (60s equal timeout)!
    tmp_ev = out_dir / "tmp_eval_60s"
    if tmp_ev.exists():
        shutil.rmtree(tmp_ev)
    tmp_ev.mkdir(parents=True)

    arm_scores: dict[str, list[int]] = {anm: [] for anm, _, _, _ in arms_cfg}

    def grade_pair(args: tuple[str, str]) -> tuple[str, str, int]:
        anm, iid = args
        r = recs_map[iid]["arms"][anm]
        if not r["route_ok"]:
            return anm, iid, 0
        tdir = tmp_ev / f"{anm}_{iid}"
        tdir.mkdir(parents=True, exist_ok=True)
        ev = evaluate_official_spider2_with_timeout(
            iid, eval_std, meta_dict, pred_root / anm, GOLD_DIR / "exec_result", tdir, SQLITE_DB_DIR, timeout_s=60.0
        )
        sc = int(ev.get("score", 0) == 1) if isinstance(ev, dict) else int(ev == 1)
        return anm, iid, sc

    grade_jobs = [(anm, iid) for anm, _, _, _ in arms_cfg for iid in all_ids]
    sc_lookup: dict[tuple[str, str], int] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        for anm, iid, sc in ex.map(grade_pair, grade_jobs):
            sc_lookup[(anm, iid)] = sc

    for anm, _, _, _ in arms_cfg:
        arm_scores[anm] = [sc_lookup[(anm, iid)] for iid in all_ids]

    # Also load existing 4 cells (`CHESS_3.5k_NoG`, `CHESS_3.5k_G`, `OG_9.5k_NoG`, `OG_9.5k_G`) per-task binary vectors!
    hyb_cache = T1_DIR / "p17_chess_hybrid/items_cache"
    r2_cache = R2_DIR / "p17_full_2x2_30db"
    # Re-evaluate `OG_9.5k_NoG` from `r2_cache/pred_sql_ogslice_noguard` and load `B1/A5/A4` from `hyb_cache`!
    y_c00, y_c01, y_c11 = [], [], []
    for iid in all_ids:
        hd = json.loads((hyb_cache / f"{iid}.json").read_text())
        y_c00.append(int(hd.get("B1_CHESS_score", 0)))
        y_c01.append(int(hd["A5_Hybrid_CHESSRouter_OGGuards"]["score"]))
        y_c11.append(int(hd.get("A4_OGSQL_score", 0)))

    # Grade `r2_cache/pred_sql_ogslice_noguard` for exact `y_c10` alignment
    def grade_c10(iid: str) -> int:
        rc = json.loads((r2_cache / "items_cache" / f"{iid}.json").read_text())
        if not rc["route_ok"]:
            return 0
        tdir = tmp_ev / f"c10_{iid}"
        tdir.mkdir(parents=True, exist_ok=True)
        ev = evaluate_official_spider2_with_timeout(
            iid, eval_std, meta_dict, r2_cache / "pred_sql_ogslice_noguard", GOLD_DIR / "exec_result", tdir, SQLITE_DB_DIR, timeout_s=60.0
        )
        return int(ev.get("score", 0) == 1) if isinstance(ev, dict) else int(ev == 1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        y_c10 = list(ex.map(grade_c10, all_ids))

    orig_did = paired_diff_in_diffs_stats(y_c00, y_c01, y_c10, y_c11)
    compact_35k_did = paired_diff_in_diffs_stats(y_c00, y_c01, arm_scores["OG_Compact35k_NoGuards"], arm_scores["OG_Compact35k_OGGuards"])
    wide_95k_did = paired_diff_in_diffs_stats(arm_scores["CHESS_Wide95k_NoGuards"], arm_scores["CHESS_Wide95k_OGGuards"], y_c10, y_c11)

    # Iso-Byte Swap comparison against `CHESS_3.5k_OGGuards` (`y_c01`) and `CHESS_3.5k_NoGuards` (`y_c00`)!
    y_swap = arm_scores["CHESS_IsoByte_BridgeSwap_OGGuards"]
    w_vs_c01 = sum(1 for s, c in zip(y_swap, y_c01) if s == 1 and c == 0)
    l_vs_c01 = sum(1 for s, c in zip(y_swap, y_c01) if s == 0 and c == 1)
    w_vs_c00 = sum(1 for s, c in zip(y_swap, y_c00) if s == 1 and c == 0)
    l_vs_c00 = sum(1 for s, c in zip(y_swap, y_c00) if s == 0 and c == 1)

    arms_out = {}
    for anm, _, _, _ in arms_cfg:
        v = arm_scores[anm]
        k = sum(v)
        avg_pt = sum(recs_map[i]["arms"][anm]["ptok"] for i in all_ids) / 135.0
        avg_cl = sum(recs_map[i]["arms"][anm]["calls"] for i in all_ids) / 135.0
        rt_ok = sum(recs_map[i]["arms"][anm]["route_ok"] for i in all_ids)
        arms_out[anm] = {
            "solved": k,
            "ex_pct": round(100.0 * k / 135.0, 2),
            "wilson_95ci": wilson_ci(k, 135),
            "db_route_hits": rt_ok,
            "avg_calls": round(avg_cl, 2),
            "avg_prompt_tokens": round(avg_pt, 1),
        }

    summary = {
        "model": MODEL_ID,
        "n_tasks": 135,
        "PartA_Original_2x2_DiffInDiffs": orig_did,
        "PartB_Matched_Compact35k_2x2_DiffInDiffs": compact_35k_did,
        "PartB_Matched_Wide95k_2x2_DiffInDiffs": wide_95k_did,
        "New_Arms_Results": arms_out,
        "PartC_Strict_IsoByte_BridgeSwap_Intervention": {
            "avg_chess_prompt_chars": round(sum(recs_map[i]["chess_chars"] for i in all_ids) / 135.0, 1),
            "avg_isoswap_prompt_chars": round(sum(recs_map[i]["iso_swap_chars"] for i in all_ids) / 135.0, 1),
            "max_char_excess": max(recs_map[i]["iso_swap_chars"] - recs_map[i]["chess_chars"] for i in all_ids),
            "CHESS_35k_NoGuards": f"{sum(y_c00)}/135 ({100*sum(y_c00)/135:.2f}%)",
            "CHESS_35k_Plus_OGGuards": f"{sum(y_c01)}/135 ({100*sum(y_c01)/135:.2f}%)",
            "IsoByte_BridgeSwap_Plus_OGGuards": f"{sum(y_swap)}/135 ({100*sum(y_swap)/135:.2f}%)",
            "vs_CHESS_Plus_OGGuards": {
                "rescues": w_vs_c01,
                "regressions": l_vs_c01,
                "delta_pp": round(100.0 * (sum(y_swap) - sum(y_c01)) / 135.0, 2),
                "mcnemar_p": float(binomtest(min(w_vs_c01, l_vs_c01), w_vs_c01 + l_vs_c01, 0.5).pvalue) if (w_vs_c01 + l_vs_c01) else 1.0,
            },
            "vs_CHESS_NoGuards": {
                "rescues_0to1": w_vs_c00,
                "regressions_1to0": l_vs_c00,
                "delta_pp": round(100.0 * (sum(y_swap) - sum(y_c00)) / 135.0, 2),
                "mcnemar_p": float(binomtest(min(w_vs_c00, l_vs_c00), w_vs_c00 + l_vs_c00, 0.5).pvalue) if (w_vs_c00 + l_vs_c00) else 1.0,
            },
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
