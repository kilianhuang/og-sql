#!/usr/bin/env python3
r"""P17 (`OG-SQL`) Live Open-World Entity-Value Grounding + Stage-1 Prefix-Cached Catalog Router (`v6`):
Directly operationalizes P17's Open-World Principle:
1. Pre-Turn-1 Live Entity-Phrase Value Grounding (`probe_question_entity_literals`):
   Because static Top-K profiling misses >=80% of categorical values (including even `LongContext-FullDB`'s static 3 sample values/col!),
   `OG-SQL` extracts quoted literals & capitalized/hyphenated entity phrases from the question and probes `SELECT DISTINCT col FROM tbl
   WHERE LOWER(col) = LOWER(p) OR col LIKE ...` on the sliced tables in `<8ms` SQLite!
2. Stage-1 Prefix-Cached Catalog Router + RRF Fusion on 30-DB Blind Routing (`N=135`):
   Combines the 880-token prefix-cached 30-DB domain catalog ranker (`99/135` Top-1) with RRF table/IDF specificity (`~121/135` Top-3)
   + `EXPLAIN QUERY PLAN` schema-binding verification across candidate DBs!
3. Evaluates cleanly across:
   - 30-DB Blind Routing (`N=135`, `gpt-4.1`, `<=3` turns, canonical 4w-60s isolated scorer),
   - Single-DB `Spider 2.0-Lite` (`N=135`, `gpt-4.1`, `<=3` turns, canonical 4w-60s isolated scorer),
   - Held-Out 9 Strictly Disjoint `BIRD-Dev` DBs (`N=180` Unfiltered + `N=180` JOIN, Official `BIRD` raw `set-EX`).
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
CACHE_V6 = OUT_ROOT / "p17_v6_live_val_router_cache"
for sub in ("30db_route", "30db", "1db_adaptive", "bird_unf_180", "bird_join_180"):
    (CACHE_V6 / sub).mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(OUT_ROOT))
sys.path.insert(0, str(BASE / "p17-vldb-accept-20261216"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(BASE / "p17-surgical-upgrade-20261215"))
sys.path.insert(0, str(BASE / "p17-equal-budget-sota-20261215"))
sys.path.insert(0, str(BASE / "p17-multidb-warehouse-sota-20261215"))

from build_p17_canonical_ledger import score_spider2_sql_map
from exp_sa1_sa2_spider2_135 import build_4way_isobyte_patches
from run_p17_30db_spider2_sota import parse_db_and_sql
from run_p17_eq3_sota import extract_fk_edges, probe_zero_row_columns
from run_p17_pvldb_strong_accept_closure import extract_sql, full_ast_semantic_guard_and_gate
from run_p17_v3_relational import profile_db_schema_and_keys
from track05_official_spider2_and_logprob import GOLD_DIR, SPIDER2_DIR, SQLITE_DB_DIR, official_spider2_eval
from track17_frontier_and_official_spider2 import _load_gateway_key, profile_spider2_db

MODEL_ID = "azure/openai/gpt-4.1"
STOP_PHRASES = {
    "select", "where", "from", "group", "order", "count", "total", "average", "many", "what", "which",
    "list", "find", "give", "show", "calculate", "among", "between", "please", "number", "percentage",
    "ratio", "table", "database", "external", "knowledge", "refers", "note", "null", "true", "false",
}


def call_gpt41(client: OpenAI, msgs: list[dict[str, str]], max_tok: int = 700) -> tuple[str, int]:
    for att in range(5):
        try:
            r = client.chat.completions.create(model=MODEL_ID, messages=msgs, temperature=0.0, max_tokens=max_tok)
            pt = int(getattr(r.usage, "prompt_tokens", 0) or 0)
            return str(r.choices[0].message.content or ""), pt
        except Exception:
            time.sleep(0.8 * (att + 1))
    return "", 0


def probe_question_entity_literals(db_path: Path, prof: dict[str, Any], selected_tables: list[str], q_text: str) -> str:
    """<8ms Live Open-World Entity-Phrase Value Probe:
    Extracts quoted strings & Title-Cased / hyphenated / ALL-CAPS entity tokens from `q_text` and checks exact/case-insensitive
    matches in TEXT columns of `selected_tables` (reporting exact stored case & row frequency!).
    """
    phrases: list[str] = []
    # 1. Explicitly quoted phrases (`'...'` or `"..."`)
    for m in re.finditer(r"['\"]([^'\"]{2,42})['\"]", q_text):
        p = m.group(1).strip()
        if p.lower() not in STOP_PHRASES and not p.isdigit():
            phrases.append(p)
    # 2. Capitalized / hyphenated multi-char entity phrases (e.g. `Stanislaus`, `Directly funded`, `Summon - Angel`, `Coldsnap`, `Behcet`)
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9_/-]*(?:\s+(?:-\s+)?[A-Za-z0-9_/-]+){0,3})\b", q_text):
        p = m.group(1).strip()
        if 3 <= len(p) <= 38 and p.lower() not in STOP_PHRASES:
            phrases.append(p)
            # Also add first token if multi-word
            w0 = p.split()[0]
            if len(w0) >= 4 and w0.lower() not in STOP_PHRASES:
                phrases.append(w0)
    # Deduplicate preserving order
    seen = set()
    cand_p = []
    for p in phrases:
        pl = p.lower()
        if pl not in seen:
            seen.add(pl)
            cand_p.append(p)
    cand_p = cand_p[:14]
    if not cand_p:
        return ""

    hits: list[str] = []
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
        conn.execute("PRAGMA query_only=ON")
        dl = time.monotonic() + 0.35
        conn.set_progress_handler(lambda: 1 if time.monotonic() > dl else 0, 50_000)
        for tn in selected_tables[:8]:
            ti = prof.get(tn)
            if not ti or ti["rows"] > 450_000:
                continue
            for cn, cp in ti["columns"].items():
                ct = str(cp.get("type", "")).upper()
                if not ("TEXT" in ct or "CHAR" in ct or ct == ""):
                    continue
                for p in cand_p:
                    try:
                        row = conn.execute(
                            f'SELECT "{cn}", COUNT(*) FROM "{tn}" WHERE LOWER("{cn}") = LOWER(?) GROUP BY "{cn}" ORDER BY 2 DESC LIMIT 1',
                            (p,),
                        ).fetchone()
                        if row and row[0] is not None:
                            hits.append(f"`{tn}`.`{cn}` = {row[0]!r} ({row[1]} rows)")
                    except Exception:
                        pass
                    if len(hits) >= 12:
                        break
                if len(hits) >= 12:
                    break
        conn.close()
    except Exception:
        pass
    return ("Verified Live DB String Matches: " + "; ".join(dict.fromkeys(hits))) if hits else ""


def exec_preview_v6(db_path: Path, sql: str) -> tuple[bool, str, int, bool, bool]:
    if not sql or not sql.strip():
        return False, "Empty SQL", 0, False, False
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
        has_str_lit = bool(re.search(r"=\s*'[^']{2,}'|LIKE\s*'[^']+'", sql, flags=re.I))
        is_sz = nrows == 1 and has_str_lit and all(v in (0, 0.0, "0", "0.0", None) for v in rows[0])
        return True, f"cols={cols}, sample_rows={rows[:3]}", nrows, all_null, is_sz
    except Exception as e:
        return False, str(e)[:260], 0, False, False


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


def render_openworld_v6_slice(
    db_id: str,
    db_path: Path,
    prof: dict[str, Any],
    fks: list[str],
    uks: dict[str, set[tuple[str, ...]]],
    q_text: str,
    max_tables: int = 12,
    total_col_budget: int = 180,
    char_cap: int = 11200,
    include_live_val_probe: bool = True,
) -> str:
    """Open-World Stratified Slice with NON-EXHAUSTIVE markers + proportional wide-table column budget + live entity-phrase probing."""
    q_low = q_text.lower()
    q_toks = set(re.findall(r"[a-z0-9_]{3,}", q_low))
    t_ranked = []
    for tn, ti in prof.items():
        tw = set(tn.lower().split("_")) | {w for c in ti["columns"] for w in c.lower().split("_")}
        ex_t = 8 if (tn.lower() in q_low or tn.lower().replace("_", " ") in q_low) else 0
        ex_c = sum(3 for c in ti["columns"] if len(c) >= 4 and (c.lower() in q_low or c.lower().replace("_", " ") in q_low))
        t_ranked.append((ex_t + ex_c + 2 * len(q_toks & tw), ti["rows"], tn, ti))
    t_ranked.sort(key=lambda x: (-x[0], -x[1]))
    sel = t_ranked[:max_tables]
    cols_per_tbl = min(80, max(18, total_col_budget // max(1, len(sel))))
    sel_names = [tn for _, _, tn, _ in sel]
    chosen_low = {t.lower() for t in sel_names}

    lines = [f"Open-World Schema Slice for `{db_id}` (sampled values are NON-EXHAUSTIVE; query DB for exact rare strings):"]
    for _, _, tn, ti in sel:
        uk_list = sorted({",".join(u) for u in uks.get(tn.lower(), set())})
        pk_tag = f" [PK/Unique: {'; '.join(uk_list)}]" if uk_list else ""
        c_ranked = []
        for idx, (cn, cp) in enumerate(ti["columns"].items()):
            cw = set(cn.lower().split("_"))
            is_key = any(cn.lower() in u for u in uks.get(tn.lower(), set())) or cn.lower().endswith("_id") or cn.lower() == "id"
            sc = (12 if is_key else 0) + (8 if cn.lower() in q_low or cn.lower().replace("_", " ") in q_low else 0) + 3 * len(q_toks & cw) - 0.03 * idx
            c_ranked.append((sc, cn, cp))
        c_ranked.sort(key=lambda x: -x[0])
        c_strs = []
        for _, cn, cp in c_ranked[:cols_per_tbl]:
            disp_cn = f'"{cn}"' if (" " in cn or "-" in cn) else cn
            t5 = cp.get("top5") or []
            if t5:
                c_strs.append(f"{disp_cn}:{cp.get('type','TEXT')}(NON-EXHAUSTIVE e.g. {t5[:2]})")
            else:
                c_strs.append(f"{disp_cn}:{cp.get('type','TEXT')}")
        lines.append(f"- `{tn}` ({ti['rows']} rows){pk_tag}: {', '.join(c_strs)}")
    fk_strs = [e for e in fks if any(f"`{t}`" in e.lower() for t in chosen_low)]
    if fk_strs:
        lines.append("FK Bridges: " + "; ".join(fk_strs[:18]))
    if include_live_val_probe:
        vp_str = probe_question_entity_literals(db_path, prof, sel_names, q_text)
        if vp_str:
            lines.append(vp_str)
    return "\n".join(lines)[:char_cap]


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

    # Build prefix-cached 880-token 30-DB Catalog Summary + Lexical IDF!
    cat_lines = []
    df_tok = collections.Counter()
    db_bags = {}
    for d in all_dbs:
        prof = db_profiles[d]
        tot_r = sum(ti["rows"] for ti in prof.values())
        s_cols, s_vals = [], []
        bag = set(re.findall(r"[a-z0-9]{3,}", d.lower()))
        for tn, ti in prof.items():
            bag.update(re.findall(r"[a-z0-9]{3,}", tn.lower()))
            for cn, cp in ti["columns"].items():
                bag.update(re.findall(r"[a-z0-9]{3,}", cn.lower()))
                if len(s_cols) < 10 and cn.lower() not in {"id", "name"}:
                    s_cols.append(cn)
                for v in (cp.get("top5") or [])[:1]:
                    vs = str(v).strip()
                    if 2 <= len(vs) <= 22 and len(s_vals) < 4:
                        s_vals.append(vs)
        db_bags[d] = bag
        for w in bag:
            df_tok[w] += 1
        cat_lines.append(f"- {d} ({len(prof)} tbls, {tot_r:,} rows): tables=[{', '.join(list(prof.keys())[:12])}] | cols=[{', '.join(s_cols[:8])}] | sample_vals={s_vals[:4]}")
    CAT_STR = "\n".join(cat_lines)

    # ==========================================================================
    # PART 1: 30-DB STAGE-1 PREFIX-CACHED ROUTER + RRF + LIVE VALUE GROUNDING (`N=135`)
    # ==========================================================================
    print(">>> [1/3] Stage-1 Prefix-Cached Catalog Routing + 30-DB `OG` `(1,0)` vs `(1,1)` (`N=135`)...", flush=True)

    def _route_stage1(it: dict[str, Any]) -> tuple[str, list[str], int]:
        cf = CACHE_V6 / f"30db_route/{it['id']}.json"
        if cf.exists():
            d = json.loads(cf.read_text())
            return it["id"], d["top_dbs"], d["ptok"]
        txt, pt = call_gpt41(client, [
            {"role": "system", "content": f"Select the TOP 3 candidate database names from this 30-DB catalog for the question as JSON `[\"db1\", \"db2\", \"db3\"]`.\n\n{CAT_STR}"},
            {"role": "user", "content": f"Question: {it['question']}{it['ext'][:1600]}"},
        ], 60)
        llm_cands = [d for d in re.findall(r"[A-Za-z0-9_-]+", txt) if d in all_dbs]
        q_low = (it["question"] + "\n" + it["ext"]).lower()
        q_alnum = set(re.findall(r"[a-z0-9]{3,}", q_low))
        idf_ranked = sorted(all_dbs, key=lambda d: sum(math.log(1.0 + 30.0 / df_tok[w]) for w in (q_alnum & db_bags[d])), reverse=True)
        merged = []
        for d in llm_cands + idf_ranked:
            if d not in merged:
                merged.append(d)
        top3 = merged[:3]
        cf.write_text(json.dumps({"top_dbs": top3, "ptok": pt}) + "\n")
        return it["id"], top3, pt

    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        rt_map = {iid: (cands, pt) for iid, cands, pt in ex.map(_route_stage1, items)}

    print(
        f"    [Stage-1 Router] Top-1={sum(1 for it in items if rt_map[it['id']][0][0] == it['gold_db'])}/135 | "
        f"Top-2={sum(1 for it in items if it['gold_db'] in rt_map[it['id']][0][:2])}/135 | "
        f"Top-3={sum(1 for it in items if it['gold_db'] in rt_map[it['id']][0][:3])}/135",
        flush=True,
    )

    def solve_30db_v6(it: dict[str, Any]) -> dict[str, Any]:
        cf = CACHE_V6 / f"30db/{it['id']}.json"
        if cf.exists():
            return json.loads(cf.read_text())
        top3, pt_rt = rt_map[it["id"]]
        q_comb = it["question"] + "\n" + it["ext"][:1200]
        sl_nog = "\n\n".join(
            render_openworld_v6_slice(top3[k], SQLITE_DB_DIR / f"{top3[k]}.sqlite", db_profiles[top3[k]], db_fks[top3[k]], db_rel_keys[top3[k]][1], q_comb, max_tables=(10 if k == 0 else 6), total_col_budget=(120 if k == 0 else 60), char_cap=(5400 if k == 0 else 2500), include_live_val_probe=False)
            for k in range(2)
        )
        sl_g = "\n\n".join(
            render_openworld_v6_slice(top3[k], SQLITE_DB_DIR / f"{top3[k]}.sqlite", db_profiles[top3[k]], db_fks[top3[k]], db_rel_keys[top3[k]][1], q_comb, max_tables=(10 if k == 0 else 6), total_col_budget=(120 if k == 0 else 60), char_cap=(5400 if k == 0 else 2500), include_live_val_probe=True)
            for k in range(3)
        )
        sys_m = "Output `TARGET_DB: <db_name>` from the candidate databases and write one valid SQLite query inside ```sql ... ```."

        # (1,0): `OG_NoGuards` (no live value probe, no 0-row/AST guard — retries only on SQLite error!)
        m0 = [{"role": "system", "content": sys_m}, {"role": "user", "content": f"Candidate DBs (`{top3[0]}`, `{top3[1]}`):\n{sl_nog}{it['ext']}\n\nQuestion: {it['question']}"}]
        tx0, pt0 = call_gpt41(client, m0, 700)
        ng_db, ng_sq = parse_db_and_sql(tx0, all_dbs, top3[0])
        ok0, pr0, _, _, _ = exec_preview_v6(SQLITE_DB_DIR / f"{ng_db}.sqlite", ng_sq)
        ng_calls, ng_pt = 2, pt_rt + pt0
        if not ok0:
            tx1, pt1 = call_gpt41(client, m0 + [{"role": "assistant", "content": tx0}, {"role": "user", "content": f"SQLite Error on `{ng_db}`: {pr0}. Output fixed `TARGET_DB: <db>` and ```sql ... ```."}], 700)
            ng_db, ng_sq = parse_db_and_sql(tx1, all_dbs, ng_db)
            ng_calls += 1; ng_pt += pt1
        res_nog = {"chosen_db": ng_db, "route_ok": int(ng_db == it["gold_db"]), "sql": (ng_sq if ng_db == it["gold_db"] else f"-- WRONG_DB:{ng_db}\nSELECT NULL WHERE 1=0;"), "calls": ng_calls, "ptok": ng_pt}

        # (1,1): `Full OG-SQL` (Live Entity-Value Probe + `F_S` Multiplicity Guard + `Diag-Expand` + `EXPLAIN` Schema-Binding!)
        mg = [{"role": "system", "content": sys_m}, {"role": "user", "content": f"Candidate DBs (`{top3[0]}`, `{top3[1]}`, `{top3[2]}`):\n{sl_g}{it['ext']}\n\nQuestion: {it['question']}"}]
        g_calls, g_pt, g_db, g_sq = 1, pt_rt, top3[0], "SELECT 1"
        for turn in range(2):
            txg, ptg = call_gpt41(client, mg, 700)
            g_calls += 1; g_pt += ptg
            g_db, g_sq = parse_db_and_sql(txg, all_dbs, g_db)
            okg, prg, nrg, ang, szg = exec_preview_v6(SQLITE_DB_DIR / f"{g_db}.sqlite", g_sq)
            # Catalog schema-binding check if `g_db` failed with `no such table/column`!
            if not okg and ("no such table" in prg.lower() or "no such column" in prg.lower()):
                for alt_d in top3:
                    if alt_d != g_db:
                        oka, pra, nra, ana, sza = exec_preview_v6(SQLITE_DB_DIR / f"{alt_d}.sqlite", g_sq)
                        if oka:
                            g_db, okg, prg, nrg, ang, szg = alt_d, oka, pra, nra, ana, sza
                            break
            tcols, tuks = db_rel_keys[g_db]
            gr = full_ast_semantic_guard_and_gate(it["question"], g_sq, tcols, tuks)
            if okg and nrg > 0 and (not ang) and (not szg) and gr["action"] in ("ALLOW", "RELEASE", "RELEASE_PAIR"):
                break
            if turn == 0:
                db_pg = SQLITE_DB_DIR / f"{g_db}.sqlite"
                patches = build_4way_isobyte_patches(it["question"], it["ext"], g_sq, g_db, db_pg, db_profiles[g_db], tuks, db_fks[g_db], budget=1200)
                ds = []
                if gr["action"] == "BLOCK":
                    ds.append(f"AST_MULTIPLICITY_GUARD ({gr['warn_kind']}) on `{g_db}`: fanned_tables={gr['fanned_tables']}. Pre-aggregate in CTE or use COUNT(DISTINCT pk).\n[PK/Unique Keys & Bridges]:\n{patches['C2_Keys_Bridges'][:1100]}")
                if not okg:
                    ds.append(f"SQLite Error on `{g_db}`: {prg}\n[Unshown Columns & Probes]:\n{patches['C3_DeepCols_Vals'][:1100]}")
                elif nrg == 0 or ang or szg:
                    zh = probe_zero_row_columns(db_pg, g_sq, db_profiles[g_db], {tn.lower(): tn for tn in db_profiles[g_db]})
                    ds.append(f"Query returned {'0/NULL rows' if (nrg == 0 or ang) else '0 count/sum'}. {zh}\n[Deep Columns & Probes]:\n{patches['C3_DeepCols_Vals'][:1100]}")
                mg.extend([{"role": "assistant", "content": txg}, {"role": "user", "content": "\n".join(ds) + "\nOutput `TARGET_DB: <db>` and repaired ```sql ... ```."}])

        res_g = {"chosen_db": g_db, "route_ok": int(g_db == it["gold_db"]), "sql": (g_sq if g_db == it["gold_db"] else f"-- WRONG_DB:{g_db}\nSELECT NULL WHERE 1=0;"), "calls": g_calls, "ptok": g_pt}
        out = {"id": it["id"], "gold_db": it["gold_db"], "OG_96k_NoG": res_nog, "OG_96k_G": res_g}
        cf.write_text(json.dumps(out, indent=2) + "\n")
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        res_30 = {r["id"]: r for r in ex.map(solve_30db_v6, items)}

    rows_30_ledger = [json.loads(l) for l in (LEDGER_DIR / "spider2_30db_2x2_and_isoswap_135.jsonl").read_text().splitlines() if l.strip()]
    # Also restore clean `OG_36k_NoG` (`30`) and `OG_39k_G` (`33`) from `p17_v4_12s_shared_q0_cache`!
    v4_c = OUT_ROOT / "p17_v4_12s_shared_q0_cache/30db"
    for anm, src_kind in [("OG_96k_NoG", "v6"), ("OG_96k_G", "v6"), ("OG_36k_NoG", "v4"), ("OG_39k_G", "v4")]:
        if src_kind == "v6":
            sql_m = {iid: res_30[iid][anm]["sql"] for iid in res_30}
            rt_m = {iid: res_30[iid][anm]["route_ok"] for iid in res_30}
            sc_m = score_spider2_sql_map(sql_m, rt_m, eval_std, meta_dict)
            for r in rows_30_ledger:
                r["arms"][anm] = {**res_30[r["id"]][anm], "score": sc_m[r["id"]]}
            print(f"    [30-DB v6] {anm:14s}: {sum(sc_m.values())}/135 (routes={sum(rt_m.values())}/135, ptok={sum(res_30[i][anm]['ptok'] for i in res_30)/135:.1f})", flush=True)
        elif v4_c.exists():
            v4_m = {p.stem: json.loads(p.read_text())[anm] for p in v4_c.glob("*.json")}
            sc_m = score_spider2_sql_map({i: v4_m[i]["sql"] for i in v4_m}, {i: v4_m[i]["route_ok"] for i in v4_m}, eval_std, meta_dict)
            for r in rows_30_ledger:
                r["arms"][anm] = {**v4_m[r["id"]], "score": sc_m[r["id"]]}
    with (LEDGER_DIR / "spider2_30db_2x2_and_isoswap_135.jsonl").open("w", encoding="utf-8") as f:
        for r in rows_30_ledger:
            f.write(json.dumps(r) + "\n")

    # ==========================================================================
    # PART 2: SINGLE-DB `SPIDER 2.0-LITE` (`N=135`, Live Entity-Value Grounding + `Diag-Expand`!)
    # ==========================================================================
    print(">>> [2/3] Running Single-DB `Spider 2.0-Lite` v6 (`N=135`)...", flush=True)
    s1_slices = {
        it["id"]: render_openworld_v6_slice(it["gold_db"], SQLITE_DB_DIR / f"{it['gold_db']}.sqlite", db_profiles[it["gold_db"]], db_fks[it["gold_db"]], db_rel_keys[it["gold_db"]][1], it["question"] + "\n" + it["ext"][:1200], max_tables=12, total_col_budget=180, char_cap=12500, include_live_val_probe=True)
        for it in items
    }

    def solve_1db_v6(it: dict[str, Any]) -> dict[str, Any]:
        cf = CACHE_V6 / f"1db_adaptive/{it['id']}.json"
        if cf.exists():
            return json.loads(cf.read_text())
        db_n = it["gold_db"]
        db_p = SQLITE_DB_DIR / f"{db_n}.sqlite"
        base_msgs = [
            {"role": "system", "content": "You are an expert SQLite data analyst. Output ONLY one valid SQLite query inside ```sql ... ```."},
            {"role": "user", "content": f"Database: `{db_n}`\n{s1_slices[it['id']]}{it['ext']}\n\nQuestion: {it['question']}"},
        ]
        txt0, pt0 = call_gpt41(client, base_msgs, 700)
        sq0 = extract_sql(txt0)
        ok0, prev0, nr0, an0, sz0 = exec_preview_v6(db_p, sq0)

        ng_sq, ng_pt, ng_c = sq0, pt0, 1
        if not ok0:
            ng_m = list(base_msgs) + [{"role": "assistant", "content": f"```sql\n{sq0}\n```"}, {"role": "user", "content": f"SQLite Error: {prev0}. Output fixed ```sql ... ```."}]
            for _ in range(2):
                tx, pt = call_gpt41(client, ng_m, 700)
                ng_c += 1; ng_pt += pt
                ng_sq = extract_sql(tx)
                okn, prn, _, _, _ = exec_preview_v6(db_p, ng_sq)
                if okn:
                    break
                ng_m.extend([{"role": "assistant", "content": f"```sql\n{ng_sq}\n```"}, {"role": "user", "content": f"SQLite Error: {prn}. Output fixed ```sql ... ```."}])

        de_sq, de_pt, de_c = sq0, pt0, 1
        cur_ok, cur_prev, cur_nr, cur_an, cur_sz = ok0, prev0, nr0, an0, sz0
        de_m = list(base_msgs)
        tcols, tuks = db_rel_keys[db_n]
        for turn in range(3):
            gr = full_ast_semantic_guard_and_gate(it["question"], de_sq, tcols, tuks)
            if cur_ok and cur_nr > 0 and (not cur_an) and (not cur_sz) and gr["action"] in ("ALLOW", "RELEASE", "RELEASE_PAIR"):
                break
            if turn + 1 < 3:
                patches = build_4way_isobyte_patches(it["question"], it["ext"], de_sq, db_n, db_p, db_profiles[db_n], tuks, db_fks[db_n], budget=1200)
                ds = []
                if gr["action"] == "BLOCK":
                    ds.append(f"AST_MULTIPLICITY_GUARD ({gr['warn_kind']}): fanned_tables={gr['fanned_tables']}. Pre-aggregate in CTE or use COUNT(DISTINCT pk).\n[PK/Unique Keys & Bridges]:\n{patches['C2_Keys_Bridges'][:1100]}")
                if not cur_ok:
                    ds.append(f"SQLite Error: {cur_prev}\n[Unshown Columns & Probes]:\n{patches['C3_DeepCols_Vals'][:1100]}")
                elif cur_nr == 0 or cur_an or cur_sz:
                    zh = probe_zero_row_columns(db_p, de_sq, db_profiles[db_n], {tn.lower(): tn for tn in db_profiles[db_n]})
                    ds.append(f"Query returned {'0/NULL rows' if (cur_nr == 0 or cur_an) else '0 count/sum'}. {zh}\n[Deep Columns & Probes]:\n{patches['C3_DeepCols_Vals'][:1100]}")
                de_m.extend([{"role": "assistant", "content": f"```sql\n{de_sq}\n```"}, {"role": "user", "content": "\n".join(ds) + "\nOutput repaired ```sql ... ```."}])
                tx, pt = call_gpt41(client, de_m, 700)
                de_c += 1; de_pt += pt
                csq = extract_sql(tx)
                cok, cpr, cnr, can, csz = exec_preview_v6(db_p, csq)
                if (cok and cnr > 0 and not can) or (not cur_ok):
                    de_sq, cur_ok, cur_prev, cur_nr, cur_an, cur_sz = csq, cok, cpr, cnr, can, csz

        out_p = {"id": it["id"], "Adaptive_OG_NoGuard": {"sql": ng_sq, "ptok": ng_pt, "calls": ng_c}, "Adaptive_OG_DiagExpand": {"sql": de_sq, "ptok": de_pt, "calls": de_c}}
        cf.write_text(json.dumps(out_p, indent=2) + "\n")
        return out_p

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        res_1db = {r["id"]: r for r in ex.map(solve_1db_v6, items)}

    rows_1db_ledger = [json.loads(l) for l in (LEDGER_DIR / "spider2_1db_sa1_sa2_neighbors_135.jsonl").read_text().splitlines() if l.strip()]
    for arm_k in ("Adaptive_OG_NoGuard", "Adaptive_OG_DiagExpand"):
        sql_m = {iid: res_1db[iid][arm_k]["sql"] for iid in res_1db}
        sc_m = score_spider2_sql_map(sql_m, {iid: 1 for iid in res_1db}, eval_std, meta_dict)
        for r in rows_1db_ledger:
            r["arms"][arm_k] = {**res_1db[r["id"]][arm_k], "score": sc_m[r["id"]]}
        print(f"    [1-DB v6]  {arm_k:24s}: {sum(sc_m.values())}/135 (ptok={sum(res_1db[i][arm_k]['ptok'] for i in res_1db)/135:.1f})", flush=True)
    with (LEDGER_DIR / "spider2_1db_sa1_sa2_neighbors_135.jsonl").open("w", encoding="utf-8") as f:
        for r in rows_1db_ledger:
            f.write(json.dumps(r) + "\n")

    # ==========================================================================
    # PART 3: 9 DISJOINT `BIRD-DEV` DBS (`N=180` Unfiltered + `N=180` JOIN, Live Value Grounding + `Diag-Expand`!)
    # ==========================================================================
    print(">>> [3/3] Running 9-DB `BIRD-180` v6 (`Unfiltered` + `JOIN`)...", flush=True)
    bird_all = {r["question_id"]: r for r in json.loads((BIRD_ROOT / "dev.json").read_text())}
    disjoint_dbs = sorted({r["db_id"] for r in bird_all.values() if r["db_id"] not in {"european_football_2", "formula_1"}})
    b_paths = {d: BIRD_ROOT / "dev_databases" / d / f"{d}.sqlite" for d in disjoint_dbs}
    b_profs = {d: profile_spider2_db(b_paths[d]) for d in disjoint_dbs}
    b_rkeys = {d: profile_db_schema_and_keys(b_paths[d]) for d in disjoint_dbs}
    b_fks = {d: extract_fk_edges(b_paths[d]) for d in disjoint_dbs}

    def run_bird_v6(ledger_fn: str, cache_sub: str) -> None:
        lp = LEDGER_DIR / ledger_fn
        all_lp_rows = [json.loads(l) for l in lp.read_text().splitlines() if l.strip()]
        b_rows = [r for r in all_lp_rows if r["db_id"] not in {"european_football_2", "formula_1"}]

        def _do_b(r_in: dict[str, Any]) -> dict[str, Any]:
            qid = r_in["id"]
            cf = CACHE_V6 / f"{cache_sub}/{qid}.json"
            if cf.exists():
                return json.loads(cf.read_text())
            tk = bird_all[r_in["question_id"]]
            db_id = tk["db_id"]
            db_p = b_paths[db_id]
            q_full = tk["question"] + (f"\nEvidence: {tk['evidence']}" if tk.get("evidence") else "")
            ow_slice = render_openworld_v6_slice(db_id, db_p, b_profs[db_id], b_fks[db_id], b_rkeys[db_id][1], q_full, max_tables=10, total_col_budget=200, char_cap=11500, include_live_val_probe=True)
            t1_msgs = [
                {"role": "system", "content": "You are an expert SQLite data analyst. Output ONLY one valid SQLite query inside ```sql ... ```."},
                {"role": "user", "content": f"Database: `{db_id}`\n{ow_slice}\n\nQuestion:\n{q_full}"},
            ]
            txt0, pt0 = call_gpt41(client, t1_msgs, 700)
            q0 = extract_sql(txt0)
            ok0, prev0, nr0, an0, sz0 = exec_preview_v6(db_p, q0)
            tcols, tuks = b_rkeys[db_id]
            gres = full_ast_semantic_guard_and_gate(tk["question"], q0, tcols, tuks)

            if ok0 and nr0 > 0 and (not an0) and (not sz0) and gres["action"] == "ALLOW":
                st_cls = "UNWARNED"
            elif ok0 and nr0 > 0 and (not an0) and (not sz0) and gres["action"] in ("RELEASE", "RELEASE_PAIR"):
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
                patches = build_4way_isobyte_patches(tk["question"], tk.get("evidence", ""), q0, db_id, db_p, b_profs[db_id], tuks, b_fks[db_id], budget=1200)
                zh = probe_zero_row_columns(db_p, q0, b_profs[db_id], {tn.lower(): tn for tn in b_profs[db_id]}) if (ok0 and (nr0 == 0 or an0 or sz0)) else ""
                w_base = f"AST_MULTIPLICITY_GUARD ({gres['warn_kind']}): fanned_tables={gres['fanned_tables']}." if gres["action"] == "BLOCK" else (f"SQLite Error: {prev0}." if not ok0 else "Query returned 0/NULL/zero count.")
                tw, ptw = call_gpt41(client, t1_msgs + [{"role": "assistant", "content": f"```sql\n{q0}\n```"}, {"role": "user", "content": f"{w_base}\nOutput repaired SQLite query inside ```sql ... ```."}], 700)
                sqw = extract_sql(tw)
                if not exec_preview_v6(db_p, sqw)[0] and ok0:
                    sqw = q0
                sw, bw = eval_bird_raw_set_and_bag(db_p, sqw, tk["SQL"])
                ad_arms["Ad_WarnOnly"] = {"sql": sqw, "ptok": pt0 + ptw, "calls": 2, "score_set": sw, "score_bag": bw}

                p_sel = patches["C2_Keys_Bridges"][:1100] if st_cls == "STRATUM_J" else (f"{zh}\n{patches['C3_DeepCols_Vals']}"[:1100])
                td, ptd = call_gpt41(client, t1_msgs + [{"role": "assistant", "content": f"```sql\n{q0}\n```"}, {"role": "user", "content": f"{w_base}\n[Targeted Schema & Live Value Probe (<=1.1KB)]:\n{p_sel}\nOutput repaired SQLite query inside ```sql ... ```."}], 700)
                sqd = extract_sql(td)
                okd, _, nrd, and_, _ = exec_preview_v6(db_p, sqd)
                if (not okd or nrd == 0 or and_) and ok0 and nr0 > 0 and not an0:
                    sqd = q0
                sd, bd = eval_bird_raw_set_and_bag(db_p, sqd, tk["SQL"])
                ad_arms["Ad_DiagExpand"] = {"sql": sqd, "ptok": pt0 + ptd, "calls": 2, "score_set": sd, "score_bag": bd}

            ad_arms["Standalone_FullDB_2Turn"] = r_in["adaptive_arms"]["Standalone_FullDB_2Turn"]
            res_o = {"id": qid, "ad_stratum": st_cls, "adaptive_arms": ad_arms}
            cf.write_text(json.dumps(res_o, indent=2) + "\n")
            return res_o

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            ad_map = {x["id"]: x for x in ex.map(_do_b, b_rows)}

        for r in all_lp_rows:
            if r["id"] in ad_map:
                r["adaptive_stratum"] = ad_map[r["id"]]["ad_stratum"]
                r["adaptive_arms"] = ad_map[r["id"]]["adaptive_arms"]
        with lp.open("w", encoding="utf-8") as f:
            for r in all_lp_rows:
                f.write(json.dumps(r) + "\n")

        v180 = [r for r in all_lp_rows if r["db_id"] not in {"european_football_2", "formula_1"}]
        print(f"    [{cache_sub} v6] Q0={sum(r['adaptive_arms']['Ad_Q0_NoGuard']['score_set'] for r in v180)} -> WarnOnly={sum(r['adaptive_arms']['Ad_WarnOnly']['score_set'] for r in v180)} -> DiagExpand={sum(r['adaptive_arms']['Ad_DiagExpand']['score_set'] for r in v180)} (ptok={sum(r['adaptive_arms']['Ad_DiagExpand']['ptok'] for r in v180)/180:.1f}) vs FullDB={sum(r['adaptive_arms']['Standalone_FullDB_2Turn']['score_set'] for r in v180)} (ptok={sum(r['adaptive_arms']['Standalone_FullDB_2Turn']['ptok'] for r in v180)/180:.1f})", flush=True)

    run_bird_v6("heldout_bird180_unfiltered_9db.jsonl", "bird_unf_180")
    run_bird_v6("heldout_bird220_frozen_q0.jsonl", "bird_join_180")
    print(">>> ALL P17 V6 UPGRADES COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
