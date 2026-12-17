# OG-SQL: Open-World Stratified Schema Slicing and Deterministic Relational Guards

Official reproducibility artifact for **PVLDB Vol. 20**: *Beyond Static Auto-Ontologies: Open-World Stratified Schema Slicing and Deterministic Relational Guards for Multi-Database LLM Agents*.

## Contents
- `scripts/`: Complete implementation of the SQL-tool-gated open-world RRF schema slicer, bottom-up `sqlglot` composite-key AST multiplicity analyzer (`Algorithm 1`), portable `Diag-Expand` (`R_target not in F_S(Q)`), 30-DB Spider 2.0-Lite evaluation, bidirectional token-budget & iso-byte swap controls, and live PostgreSQL 16 end-to-end evaluation.
- `results/`: Frozen per-experiment evaluation ledgers and statistical verification summaries.

## Quick Start
```bash
pip install -r requirements.txt
export OPENAI_API_KEY="your_api_key"
python3 scripts/exp1_bidirectional_budget_and_isoswap.py
python3 scripts/exp2_pg16_official_spider2_e2e.py
python3 scripts/exp_final_fs_release_boundary.py
```
