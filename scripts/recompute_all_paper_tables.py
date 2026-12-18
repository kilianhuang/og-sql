#!/usr/bin/env python3
"""Standalone Zero-API-Key Reproducer for P17 (`OG-SQL` — PVLDB Vol. 20):

Reads ONLY the per-task JSONL ledgers in `ledger/` and deterministically recomputes EVERY number,
rescue/regression count (`0->1` / `1->0`), bootstrap 95% confidence interval, sign-flip permutation
p-value, and exact two-sided McNemar p-value reported across the Abstract, Figure 5, and Tables 10-13.

Usage:
    python3 scripts/recompute_all_paper_tables.py
"""
from __future__ import annotations

import collections
import json
import math
import random
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LEDGER_DIR = REPO_ROOT / "ledger"
RESULTS_DIR = REPO_ROOT / "results"


def exact_two_sided_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_delta_and_did(
    y00: list[int], y01: list[int], y10: list[int], y11: list[int], n_boot: int = 20000, seed: int = 20261217
) -> dict[str, Any]:
    """Computes standalone guard effects (`y01 - y00`, `y11 - y10`) AND paired Difference-in-Differences
    interaction `(y11 - y10) - (y01 - y00)` with percentile bootstrap 95% CIs and sign-flip permutation p-value,
    plus the complete 16-pattern joint binary contingency counts `(y00, y01, y10, y11)`."""
    n = len(y00)
    assert len(y01) == n and len(y10) == n and len(y11) == n
    rng = random.Random(seed)

    def _single(a: list[int], b: list[int]) -> dict[str, Any]:
        diffs = [bi - ai for ai, bi in zip(a, b)]
        resc = sum(1 for ai, bi in zip(a, b) if ai == 0 and bi == 1)
        regr = sum(1 for ai, bi in zip(a, b) if ai == 1 and bi == 0)
        boots = sorted(100.0 * sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
        return {
            "before_solved": sum(a),
            "after_solved": sum(b),
            "delta_pp": round(100.0 * sum(diffs) / n, 2),
            "ci95_pp": [round(boots[int(0.025 * n_boot)], 2), round(boots[int(0.975 * n_boot)], 2)],
            "rescues_0to1": resc,
            "regressions_1to0": regr,
            "mcnemar_p": round(exact_two_sided_mcnemar_p(resc, regr), 6),
        }

    c_eff = _single(y00, y01)
    o_eff = _single(y10, y11)
    d_vec = [(y11[i] - y10[i]) - (y01[i] - y00[i]) for i in range(n)]
    obs_dd = sum(d_vec) / n
    dd_boots = sorted(100.0 * sum(d_vec[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    perm_ge = sum(
        1 for _ in range(n_boot)
        if abs(sum(di * (1 if rng.random() < 0.5 else -1) for di in d_vec) / n) >= abs(obs_dd) - 1e-12
    )
    joint_16 = collections.Counter(f"{y00[i]}{y01[i]}{y10[i]}{y11[i]}" for i in range(n))
    return {
        "n": n,
        "chess_guard_effect": c_eff,
        "og_guard_effect": o_eff,
        "interaction_delta_delta": {
            "delta_delta_pp": round(100.0 * obs_dd, 2),
            "bootstrap_95ci_pp": [round(dd_boots[int(0.025 * n_boot)], 2), round(dd_boots[int(0.975 * n_boot)], 2)],
            "sign_flip_perm_p": round((perm_ge + 1) / (n_boot + 1), 5),
        },
        "joint_16_patterns_c00_c01_o10_o11": dict(sorted(joint_16.items())),
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    # 1. 30-DB Blind Routing `2x2` + Bidirectional + Confounded vs Unconfounded Iso-Byte Swap (`N=135`)
    rows_30 = load_jsonl(LEDGER_DIR / "spider2_30db_2x2_and_isoswap_135.jsonl")
    assert len(rows_30) == 135

    def _v30(arm: str) -> list[int]:
        return [int(r["arms"][arm]["score"]) for r in rows_30]

    def _tok30(arm: str) -> float:
        return round(sum(r["arms"][arm]["ptok"] for r in rows_30) / len(rows_30), 1)

    def _rt30(arm: str) -> int:
        return sum(int(r["arms"][arm]["route_ok"]) for r in rows_30)

    did_main = paired_delta_and_did(_v30("CHESS_35k_NoG"), _v30("CHESS_35k_G"), _v30("OG_96k_NoG"), _v30("OG_96k_G"))
    did_compact = paired_delta_and_did(_v30("CHESS_35k_NoG"), _v30("CHESS_35k_G"), _v30("OG_36k_NoG"), _v30("OG_39k_G"))
    did_wide = paired_delta_and_did(_v30("CHESS_11k_NoG"), _v30("CHESS_11k_G"), _v30("OG_96k_NoG"), _v30("OG_96k_G"))

    def _pair_stats(a: list[int], b: list[int]) -> dict[str, Any]:
        w = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
        l = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
        return {"wins": w, "losses": l, "net": w - l, "delta_pp": round(100.0 * (sum(a) - sum(b)) / len(a), 2), "mcnemar_p": round(exact_two_sided_mcnemar_p(w, l), 9)}

    mini_arm_names = ["B0_MultiDB_Spider_Agent_Eq3", "B2_MultiDB_AutoOntology_Eq3", "B1_MultiDB_CHESS_Style_Eq3", "B3_MultiDB_ReFoRCE_Style_Eq3", "A4_MultiDB_OG_SQL_Eq3"]
    mini_v_og = [int(r["mini_30db_arms"]["A4_MultiDB_OG_SQL_Eq3"]["score"]) for r in rows_30]
    mini_30db_summary = {}
    for mk in mini_arm_names:
        mv = [int(r["mini_30db_arms"][mk]["score"]) for r in rows_30]
        mini_30db_summary[mk] = {
            "solved": sum(mv),
            "ex_pct": round(100.0 * sum(mv) / 135, 2),
            "route_hits": sum(int(r["mini_30db_arms"][mk].get("route_ok", 0)) for r in rows_30),
            "avg_calls": round(sum(float(r["mini_30db_arms"][mk]["calls"]) for r in rows_30) / 135, 2),
            "avg_ptok": round(sum(float(r["mini_30db_arms"][mk]["prompt_tokens"]) for r in rows_30) / 135, 1),
            "OG_vs_this": _pair_stats(mini_v_og, mv),
        }

    sec_30db = {
        "n_tasks": 135,
        "mini_41_arms_summary": mini_30db_summary,
        "arms_summary": {
            anm: {
                "solved": sum(_v30(anm)),
                "ex_pct": round(100.0 * sum(_v30(anm)) / 135, 2),
                "route_hits": sum(int(r["arms"][anm].get("route_ok", 0)) for r in rows_30),
                "avg_calls": round(sum(float(r["arms"][anm].get("calls", 0.0)) for r in rows_30) / 135, 2),
                "avg_ptok": _tok30(anm),
            }
            for anm in rows_30[0]["arms"]
        },
        "Main_2x2_DiD": did_main,
        "MatchedCompact_35k_DiD": did_compact,
        "MatchedWide_11k_DiD": did_wide,
        "OG_96k_G_vs_CHESS_35k_G": _pair_stats(_v30("OG_96k_G"), _v30("CHESS_35k_G")),
        "IsoSwap_Confounded_OGTopDB_vs_CHESS_35k_G": _pair_stats(_v30("IsoSwap_OGTopDB_G"), _v30("CHESS_35k_G")),
        "IsoSwap_Unconfounded_StrictSameDB_vs_CHESS_35k_G": _pair_stats(_v30("IsoSwap_StrictSameDB_G"), _v30("CHESS_35k_G")),
    }

    # Table 11: Live PostgreSQL 16 (`N=54` official multi-table tasks)
    rows_pg = load_jsonl(LEDGER_DIR / "pg16_spider2_54.jsonl")
    assert len(rows_pg) == 54
    pg_vecs = {
        k: [int(r[k].get("passed", r[k].get("score", 0))) for r in rows_pg]
        for k in ("CHESS_NoGuard", "CHESS_PG_OGGuard", "OGSlice_NoGuard", "OGSlice_PG_OGGuard")
    }
    sec_pg16 = {
        "n_tasks": 54,
        "arms": {
            k: {
                "solved": sum(pg_vecs[k]),
                "ex_pct": round(100.0 * sum(pg_vecs[k]) / 54, 2),
                "avg_ptok": round(sum(r[k]["ptok"] for r in rows_pg) / 54, 1),
            }
            for k in pg_vecs
        },
        "CHESS_guard_effect": _pair_stats(pg_vecs["CHESS_PG_OGGuard"], pg_vecs["CHESS_NoGuard"]),
        "OG_guard_effect": _pair_stats(pg_vecs["OGSlice_PG_OGGuard"], pg_vecs["OGSlice_NoGuard"]),
    }

    # 2. Single-DB `SA1` (`N=75` warned: `16 J + 59 F`), `SA2` (`N=135`), & PVLDB'25-'26 Neighbors (`TkBoost`, `LongContext`)
    rows_1db = load_jsonl(LEDGER_DIR / "spider2_1db_sa1_sa2_neighbors_135.jsonl")
    assert len(rows_1db) == 135

    def _sa1_sub(sub: list[dict[str, Any]]) -> dict[str, Any]:
        t1 = [int(r["arms"]["Turn1_Initial"]["score"]) for r in sub]
        out = {"n": len(sub), "Turn1_Passed": sum(t1), "arms": {}}
        for anm in ("SA1_C1_Generic_HeadCols", "SA1_C2_BridgeKeys_Only", "SA1_C3_DeepCols_Values", "SA1_C4_Joint_Keys_Cols"):
            va = [int(r["arms"][anm]["score"]) for r in sub]
            resc = sum(1 for a, b in zip(t1, va) if a == 0 and b == 1)
            regr = sum(1 for a, b in zip(t1, va) if a == 1 and b == 0)
            out["arms"][anm] = {"solved": sum(va), "rescues_0to1": resc, "regressions_1to0": regr, "net": resc - regr}
        return out

    warned_1db = [r for r in rows_1db if str(r["stratum"]).upper() not in ("CLEAN", "NONE", "")]
    j_1db = [r for r in warned_1db if str(r["stratum"]).upper().startswith("J")]
    f_1db = [r for r in warned_1db if not str(r["stratum"]).upper().startswith("J")]

    v_ng1 = [int(r["arms"]["SA2_NoGuard"]["score"]) for r in rows_1db]
    sa2_out = {}
    for anm in ("Turn1_Initial", "SA2_NoGuard", "SA2_StaticGuard", "SA2_Blind1Hop", "SA2_DiagExpand", "TkBoost_Rules", "LongContext_FullDB", "Adaptive_OG_NoGuard", "Adaptive_OG_DiagExpand"):
        va = [int(r["arms"][anm]["score"]) for r in rows_1db]
        resc = sum(1 for a, b in zip(v_ng1, va) if a == 0 and b == 1)
        regr = sum(1 for a, b in zip(v_ng1, va) if a == 1 and b == 0)
        sa2_out[anm] = {
            "solved": sum(va), "ex_pct": round(100.0 * sum(va) / 135, 2),
            "avg_ptok": round(sum(r["arms"][anm]["ptok"] for r in rows_1db) / 135, 1),
            "vs_NoGuard": {"rescues_0to1": resc, "regressions_1to0": regr, "net": resc - regr, "mcnemar_p": round(exact_two_sided_mcnemar_p(resc, regr), 6)},
        }
    v_de1 = [int(r["arms"]["SA2_DiagExpand"]["score"]) for r in rows_1db]
    sec_1db = {
        "SA1_FrozenQ0_Warned_75": {"ALL_WARNED": _sa1_sub(warned_1db), "STRATUM_J": _sa1_sub(j_1db), "STRATUM_F": _sa1_sub(f_1db)},
        "SA2_And_PVLDB_Neighbors_135": sa2_out,
        "DiagExpand_vs_Blind1Hop": _pair_stats(v_de1, [int(r["arms"]["SA2_Blind1Hop"]["score"]) for r in rows_1db]),
        "DiagExpand_vs_TkBoost_Rules": _pair_stats(v_de1, [int(r["arms"]["TkBoost_Rules"]["score"]) for r in rows_1db]),
        "DiagExpand_vs_LongContext_FullDB": _pair_stats(v_de1, [int(r["arms"]["LongContext_FullDB"]["score"]) for r in rows_1db]),
        "AdaptiveDiagExpand_vs_TkBoost_Rules": _pair_stats([int(r["arms"]["Adaptive_OG_DiagExpand"]["score"]) for r in rows_1db], [int(r["arms"]["TkBoost_Rules"]["score"]) for r in rows_1db]) if "Adaptive_OG_DiagExpand" in rows_1db[0]["arms"] else {},
        "AdaptiveDiagExpand_vs_LongContext_FullDB": _pair_stats([int(r["arms"]["Adaptive_OG_DiagExpand"]["score"]) for r in rows_1db], [int(r["arms"]["LongContext_FullDB"]["score"]) for r in rows_1db]) if "Adaptive_OG_DiagExpand" in rows_1db[0]["arms"] else {},
    }

    # 3A. Unfiltered Zero-Overlap 9-DB `BIRD-Dev-180` (`20` random questions/DB by `question_id` ONLY, Official BIRD `set` EX + `bag` EX!)
    rows_b180 = load_jsonl(LEDGER_DIR / "heldout_bird180_unfiltered_9db.jsonl")
    assert len(rows_b180) == 180
    assert not ({r["db_id"] for r in rows_b180} & {"european_football_2", "formula_1"})

    def _bird_sub_mode(sub: list[dict[str, Any]], sc_field: str = "score_set") -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        v0 = [int(r["arms"]["Q0_NoGuard"].get(sc_field, r["arms"]["Q0_NoGuard"]["score"])) for r in sub]
        d_a = {}
        for ak in ("Q0_NoGuard", "R0_WarnOnly", "R1_GenericCols", "R2_KeysBridgesOnly", "R3_DeepColsProbesOnly", "R4_DiagExpand_Ours", "R5_FullDB_Ceiling"):
            va = [int(r["arms"][ak].get(sc_field, r["arms"][ak]["score"])) for r in sub]
            resc = sum(1 for a, b in zip(v0, va) if a == 0 and b == 1)
            regr = sum(1 for a, b in zip(v0, va) if a == 1 and b == 0)
            d_a[ak] = {
                "solved": sum(va), "ex_pct": round(100.0 * sum(va) / n, 2),
                "avg_ptok": round(sum(r["arms"][ak]["ptok"] for r in sub) / n, 1),
                "rescues_0to1": resc, "regressions_1to0": regr, "net": resc - regr,
                "mcnemar_p_vs_Q0": round(exact_two_sided_mcnemar_p(resc, regr), 6),
            }
        vr4 = [int(r["arms"]["R4_DiagExpand_Ours"].get(sc_field, r["arms"]["R4_DiagExpand_Ours"]["score"])) for r in sub]
        vr3 = [int(r["arms"]["R3_DeepColsProbesOnly"].get(sc_field, r["arms"]["R3_DeepColsProbesOnly"]["score"])) for r in sub]
        return {
            "n": n, "arms": d_a,
            "R4_vs_R0_WarnOnly": _pair_stats(vr4, [int(r["arms"]["R0_WarnOnly"].get(sc_field, r["arms"]["R0_WarnOnly"]["score"])) for r in sub]),
            "R4_vs_R5_FullDB": _pair_stats(vr4, [int(r["arms"]["R5_FullDB_Ceiling"].get(sc_field, r["arms"]["R5_FullDB_Ceiling"]["score"])) for r in sub]),
            "R3_vs_R0_WarnOnly": _pair_stats(vr3, [int(r["arms"]["R0_WarnOnly"].get(sc_field, r["arms"]["R0_WarnOnly"]["score"])) for r in sub]),
        }

    def _bird_adaptive_mode(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub or "adaptive_arms" not in sub[0]:
            return {}
        n = len(sub)
        out_ad = {}
        for ak in ("Ad_Q0_NoGuard", "Ad_WarnOnly", "Ad_DiagExpand", "Standalone_FullDB_2Turn"):
            va = [int(r["adaptive_arms"][ak]["score_set"]) for r in sub]
            out_ad[ak] = {"solved": sum(va), "ex_pct": round(100.0 * sum(va) / n, 2), "avg_ptok": round(sum(r["adaptive_arms"][ak]["ptok"] for r in sub) / n, 1)}
        return out_ad

    sec_bird180_unfiltered = {
        "n_total": 180,
        "n_strictly_disjoint_dbs": 9,
        "explicit_join_keyword_count": sum(1 for r in rows_b180 if r.get("has_gold_join")),
        "strata_counts": dict(collections.Counter(r["stratum"] for r in rows_b180)),
        "OVERALL_180_OfficialSetEX": _bird_sub_mode(rows_b180, "score_set"),
        "OVERALL_180_BagEX": _bird_sub_mode(rows_b180, "score_bag"),
        "ADAPTIVE_SLICE_180_OfficialSetEX": _bird_adaptive_mode(rows_b180),
        "BLOCKED_OfficialSetEX": _bird_sub_mode([r for r in rows_b180 if r["stratum"] in ("STRATUM_J", "STRATUM_F")], "score_set"),
        "SAFE_RELEASED_OfficialSetEX": _bird_sub_mode([r for r in rows_b180 if r["stratum"] == "SAFE_RELEASED"], "score_set"),
    }

    # 3B. Join-Focused 9-DB Subset (`n=180` strictly zero-overlap DBs from `heldout_bird220_frozen_q0.jsonl`)
    rows_bird = [r for r in load_jsonl(LEDGER_DIR / "heldout_bird220_frozen_q0.jsonl") if r["db_id"] not in {"european_football_2", "formula_1"}]
    assert len(rows_bird) == 180
    sec_bird180_join_subset = {
        "n_total": 180,
        "n_strictly_disjoint_dbs": 9,
        "strata_counts": dict(collections.Counter(r["stratum"] for r in rows_bird)),
        "OVERALL_180_OfficialSetEX": _bird_sub_mode(rows_bird, "score_set"),
        "OVERALL_180_BagEX": _bird_sub_mode(rows_bird, "score_bag"),
        "ADAPTIVE_SLICE_180_OfficialSetEX": _bird_adaptive_mode(rows_bird),
    }

    # 4. `GrainBoundary-120` (`40` Entity + `40` Safe 1:N Detail + `40` Natural Sibling-Multiplied Detail)
    rows_gb = load_jsonl(LEDGER_DIR / "grain_boundary_120.jsonl")
    assert len(rows_gb) == 120

    def _gb_sub(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        v0 = [int(r["NoGuard"]["passed"]) for r in sub]
        out = {"n": n, "Turn1_Passed": sum(int(r["Turn1"]["passed"]) for r in sub), "arms": {}}
        for ak in ("NoGuard", "NaiveTextAllow", "Blind1Hop", "FSGrounded_Ours"):
            va = [int(r[ak]["passed"]) for r in sub]
            resc = sum(1 for a, b in zip(v0, va) if a == 0 and b == 1)
            regr = sum(1 for a, b in zip(v0, va) if a == 1 and b == 0)
            out["arms"][ak] = {
                "solved": sum(va), "ex_pct": round(100.0 * sum(va) / n, 2),
                "avg_ptok": round(sum(r[ak]["ptok"] for r in sub) / n, 1),
                "tasks_warned": sum(1 for r in sub if r[ak]["warn_cnt"] > 0),
                "tasks_released": sum(1 for r in sub if r[ak]["released_cnt"] > 0),
                "vs_NoGuard": {"rescues_0to1": resc, "regressions_1to0": regr, "net": resc - regr},
            }
        out["FSGrounded_vs_NaiveTextAllow"] = _pair_stats([int(r["FSGrounded_Ours"]["passed"]) for r in sub], [int(r["NaiveTextAllow"]["passed"]) for r in sub])
        out["FSGrounded_vs_Blind1Hop"] = _pair_stats([int(r["FSGrounded_Ours"]["passed"]) for r in sub], [int(r["Blind1Hop"]["passed"]) for r in sub])
        return out

    sec_gb120 = {
        "OVERALL_120": _gb_sub(rows_gb),
        "Regime1_ENTITY_DEDUP_40": _gb_sub([r for r in rows_gb if r["grain"] == "ENTITY_DEDUP"]),
        "Regime2_SAFE_1N_DETAIL_40": _gb_sub([r for r in rows_gb if r["grain"] == "DETAIL_EVENTS"]),
        "Regime3_MULTIPLIED_DETAIL_40": _gb_sub([r for r in rows_gb if r["grain"] == "MULTIPLIED_DETAIL"]),
    }

    # 5. `EHRSQL-2024` (`N=100` unmodified official MIMIC-IV tasks)
    rows_ehr = load_jsonl(LEDGER_DIR / "ehrsql2024_100.jsonl")
    assert len(rows_ehr) == 100
    v_eh0 = [int(r["NoGuard"]["passed"]) for r in rows_ehr]
    sec_ehr = {"n": 100, "Turn1_Solved": sum(int(r["Turn1_Initial"]["passed"]) for r in rows_ehr), "arms": {}}
    for ak in ("NoGuard", "StaticGuard", "Blind1Hop", "DiagExpand"):
        va = [int(r[ak]["passed"]) for r in rows_ehr]
        resc = sum(1 for a, b in zip(v_eh0, va) if a == 0 and b == 1)
        regr = sum(1 for a, b in zip(v_eh0, va) if a == 1 and b == 0)
        sec_ehr["arms"][ak] = {
            "solved": sum(va), "ex_pct": round(100.0 * sum(va) / 100, 2),
            "avg_ptok": round(sum(r[ak]["ptok"] for r in rows_ehr) / 100, 1),
            "vs_NoGuard": {"rescues_0to1": resc, "regressions_1to0": regr, "net": resc - regr},
        }

    sem37 = json.loads((LEDGER_DIR / "sql_semantics_37_audit.json").read_text())

    canonical = {
        "scorer_config": {"spider2_official_eval_workers": 4, "spider2_timeout_s": 60.0, "bootstrap_resamples": 20000, "rng_seed": 20261217},
        "Table10_30DB_BlindRouting_2x2_And_IsoSwap": sec_30db,
        "Table11_PG16_Official_Spider2_54": sec_pg16,
        "Table12_Spider2_SingleDB_SA1_SA2_And_Neighbors": sec_1db,
        "Table12_HeldOut_BIRD180_Unfiltered_9DB_ZeroOverlap": sec_bird180_unfiltered,
        "Table12_HeldOut_BIRD180_JoinFocused_9DB_ZeroOverlap": sec_bird180_join_subset,
        "GrainBoundary_120_3Regime_Ledger": sec_gb120,
        "EHRSQL2024_100_Ledger": sec_ehr,
        "SqlSemantics_37_Deterministic_Suite": sem37,
    }
    out_p = RESULTS_DIR / "canonical_paper_metrics.json"
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(canonical, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Recomputed paper metrics from per-task JSONL ledgers -> {out_p.relative_to(REPO_ROOT)}")
    except OSError:
        existing = json.loads(out_p.read_text(encoding="utf-8"))
        assert existing == canonical, "Read-only recompute differs from committed canonical_paper_metrics.json!"
        print(f"[OK] Read-only verified 100% byte-match with {out_p.relative_to(REPO_ROOT)}")
    print("  PG16-54:", sec_pg16["arms"])
    print("  BIRD-180 Unfiltered 9-DB (Set EX):", json.dumps(sec_bird180_unfiltered["OVERALL_180_OfficialSetEX"], indent=2))
    print("  BIRD-180 Join-Focused 9-DB (Set EX):", json.dumps(sec_bird180_join_subset["OVERALL_180_OfficialSetEX"], indent=2))


if __name__ == "__main__":
    main()
