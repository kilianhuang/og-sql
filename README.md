# OG-SQL — Open-World Stratified Schema Slicing & Deterministic Relational Guards (PVLDB Vol. 20 Artifact)

This repository contains the complete, per-task auditable artifact for **OG-SQL**:
*Beyond Static Auto-Ontologies: Open-World Stratified Schema Slicing and Deterministic Relational Guards for Multi-Database LLM Agents*.

## Zero-API-Key Instant Reproducibility (`< 0.5s`)

Every empirical number, rescue/regression count (`0->1` / `1->0`), bootstrap 95% confidence interval, sign-flip permutation p-value, and exact two-sided McNemar p-value reported in the Abstract, Figure 5, and Tables 10–12 is deterministically recomputed from the per-task JSONL ledgers in `ledger/` by running a single script:

```bash
python3 scripts/recompute_all_paper_tables.py
```

This regenerates `results/canonical_paper_metrics.json` directly from:

- `ledger/spider2_30db_2x2_and_isoswap_135.jsonl`: All `135` official local SQLite `Spider 2.0-Lite` tasks across all `10` 30-DB blind-routing arms (`CHESS_35k_NoG`, `CHESS_35k_G`, `OG_96k_NoG`, `OG_96k_G`, `CHESS_11k_NoG`, `CHESS_11k_G`, `OG_36k_NoG`, `OG_39k_G`, `IsoSwap_OGTopDB_G`, and unconfounded `IsoSwap_StrictSameDB_G` with `def_chess_db` held fixed), each with exact `.sql`, `chosen_db`, `route_ok`, `ptok`, and canonical 4-worker, 60s isolated `evaluate_single_sql_instance` `score`.
- `ledger/spider2_1db_sa1_sa2_neighbors_135.jsonl`: All `135` single-DB `Spider 2.0-Lite` tasks across frozen-draft `SA1` (`75` warned = `16 Stratum J` + `59 Stratum F`, `60` unwarned), `SA2` (`NoGuard`, `StaticGuard`, `Blind1Hop`, `DiagExpand`), and PVLDB neighbor baselines (`TkBoost_Rules`, `LongContext_FullDB`), scored under the identical 4-worker, 60s isolated configuration.
- `ledger/heldout_bird220_frozen_q0.jsonl`: All `220` unmodified natural-wording questions (`20` per database across all `11` held-out `BIRD-Dev` databases, zero overlap with `OntoTrap-60` and `Spider 2.0-Lite`), holding `(db_id, Turn-1 SQL Q_0, gpt-4.1, 1 repair turn, <=1,100-char patch budget)` strictly fixed across `Q0_NoGuard`, `R0_WarnOnly`, `R1_GenericCols`, `R2_KeysBridgesOnly`, `R3_DeepColsProbesOnly`, `R4_DiagExpand_Ours`, and `R5_FullDB_Ceiling`.
- `ledger/grain_boundary_120.jsonl`: All `120` 3-regime release-boundary tasks (`40` parent-entity counts, `40` safe `1:N` detail counts, and `40` natural-phrasing sibling-multiplied detail counts) with per-task `.sql`, warnings, safe releases, tokens, and scores.
- `ledger/ehrsql2024_100.jsonl`: All `100` unmodified official `EHRSQL-2024` (`MIMIC-IV`) clinical SQL tasks documenting the semi-join null boundary (`0/100` flat-join AST triggers).
- `ledger/sql_semantics_37_audit.json`: Deterministic 37-case SQLite semantic boundary suite (`37/37` passed across `1:N` parent vs. child counts, `3`-table sibling chasms, `M:N` vs. pair counts, composite keys, `1:1` and `1:N` `LEFT JOIN` `COUNT(*)` vs. `COUNT(col)`, unrequested `SUM(DISTINCT)`, CTE/`UNION ALL` key propagation, and ambiguous target nouns).
- `results/exp2_pg16_official_spider2_e2e_summary.json`: Live PostgreSQL 16 (`54` migrated official multi-table `Spider 2.0-Lite` tasks) end-to-end `2x2` summary.

## Repository Layout

- `ledger/` — Per-task JSONL records containing predicted `.sql` queries, routed databases, warning classifications, prompt token counts, and binary execution scores.
- `scripts/recompute_all_paper_tables.py` — Deterministic zero-API-key verifier regenerating `results/canonical_paper_metrics.json`.
- `scripts/run_p17_astra_unconfounded_and_bird220.py` — End-to-end runner for the unconfounded `def_chess_db` Iso-Byte Swap and held-out `BIRD-Dev-220` frozen-draft mechanism isolation.
- `scripts/run_p17_pvldb_strong_accept_closure.py` — `SqlSemantics-37` closed-loop AST/release-gate verifier and PVLDB neighbor evaluation (`LongContext-FullDB`, `TkBoost-Rules`).
