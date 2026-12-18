# OG-SQL — Open-World Stratified Schema Slicing & Deterministic Relational Guards (PVLDB Vol. 20 Artifact)

This repository contains the per-task auditable artifact for **OG-SQL**:
*Beyond Static Auto-Ontologies: Open-World Stratified Schema Slicing and Deterministic Relational Guards for Multi-Database LLM Agents*.

## Zero-API-Key Instant Reproducibility (`< 0.5s`)

Figure 5 and Tables 10–12 (including 30-DB `2x2` & unconfounded IsoSwap, PostgreSQL 16 `N=54`, single-DB `SA1`/`SA2`/PVLDB neighbors, 9 strictly disjoint `BIRD-Dev` databases [`N=180` unfiltered + `N=180` multi-table `JOIN`], `GrainBoundary-120`, and `EHRSQL-2024`) are deterministically recomputed from the per-task JSONL ledgers in `ledger/` by running:

```bash
python3 scripts/recompute_all_paper_tables.py
```

This regenerates `results/canonical_paper_metrics.json` directly from:

- `ledger/spider2_30db_2x2_and_isoswap_135.jsonl`: All `135` official local SQLite `Spider 2.0-Lite` tasks across all `30-DB` blind-routing arms (including `calls`, `ptok`, `route_ok`, predicted `.sql`, and uniform 4-worker, 60s isolated `evaluate_single_sql_instance` `score`, plus `mini_30db_arms` for `gpt-4.1-mini`).
- `ledger/pg16_spider2_54.jsonl`: All `54` migrated official multi-table PostgreSQL 16 tasks (`CHESS_NoGuard`, `CHESS_PG_OGGuard`, `OGSlice_NoGuard`, `OGSlice_PG_OGGuard`; archives per-task binary outcomes, prompt token counts, and `<=600`-character SQL prefixes for Table 11).
- `ledger/spider2_1db_sa1_sa2_neighbors_135.jsonl`: All `135` single-DB `Spider 2.0-Lite` tasks across frozen-draft `SA1` (`75` warned = `16 Stratum J` + `59 Stratum F`), `SA2`, and PVLDB neighbor baselines (`TkBoost_Rules`, `LongContext_FullDB`), scored under the identical 4-worker, 60s isolated configuration (Table 12).
- `ledger/heldout_bird180_unfiltered_9db.jsonl` & `ledger/heldout_bird220_frozen_q0.jsonl`: Held-out natural-wording evaluations on the `9` strictly zero-overlap `BIRD-Dev` databases (excluding `european_football_2` [`== EU_soccer`] and `formula_1` [`== f1`]), scored under both official `BIRD` set-equivalence EX (`score_set`) and bag EX (`score_bag`), covering both an unfiltered uniform sample by `question_id` (`N=180`, zero gold-SQL inspection) and a multi-table `JOIN`-focused sample (`N=180`).
- `ledger/grain_boundary_120.jsonl`: All `120` 3-regime release-boundary tasks (`40` parent-entity counts, `40` safe `1:N` detail counts, and `40` natural-phrasing sibling-multiplied detail counts).
- `ledger/ehrsql2024_100.jsonl`: All `100` unmodified official `EHRSQL-2024` (`MIMIC-IV`) clinical SQL tasks (`0/100` flat-join AST triggers).
- `ledger/spider2_1db_mini_ablation_135.jsonl`: All `135` per-task records for the `gpt-4.1-mini` 3-turn ablation (Table 8).
- `ledger/sql_semantics_37_audit.json`: Deterministic 37-case SQLite semantic boundary suite (`37/37` passed).
- `results/archived_table9_single_db_6arm_summary.json`: Archived summary for the earlier single-DB 6-arm comparison (Table 9, `52/135`).
