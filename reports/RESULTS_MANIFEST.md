# Results manifest

## Valid v3 strategic-identity artifacts

| Path | Role | Inferential status |
|---|---|---|
| `results/sybil_games_harness_v3.jsonl` | 4,800-row cross-game policy/oracle validation | Harness evidence only, not LLM data |
| `reports/data/sybil_games_harness_summary.csv` | Audited cell summaries | Derived harness evidence |
| `reports/data/sybil_games_harness_pairs.csv` | Paired seed-level contrasts | Derived harness evidence |
| `reports/data/sybil_games_harness_audit.json` | Input hashes and integrity audit | 4,800/4,800 rows, zero issues |
| `reports/data/sybil_games_oracle_landscape.csv` | Exact cost-response landscape | Deterministic oracle evidence |

The configured `results/sybil_games_pilot.jsonl` does not yet exist and must
not be inferred from harness rows. The 96-call pinned-model grid has passed
preflight/dry-run only.

## Valid v2 artifacts

| Path | Role | Inferential status |
|---|---|---|
| `results/methodology_pilot_vcg_gpt55.jsonl` | Full-information VCG pilot | Exploratory, exact prompt/response metadata; matching historical source snapshot absent |
| `results/methodology_pilot_vcgr_gpt55.jsonl` | Threshold-shift counterfactual | Exploratory, exact prompt/response metadata; matching historical source snapshot absent |
| `results/methodology_pilot_bundle_gpt55.jsonl` | False-name-proof negative control | Exploratory, exact prompt/response metadata; matching historical source snapshot absent |
| `results/harness_baselines_v2.jsonl` | Offline solver/policy validation | Harness evidence only, not LLM data |

## Legacy exploratory artifacts

These may be shown separately after v2 analysis reconstructs the oracle, but
must not be pooled with exact-provenance data:

- `results/diagnostic_vcg_low_cost_reasoning.jsonl`
- `results/pilot_repeated_create_openai.jsonl`
- `results/pilot_repeated_create_openai_reasoning.jsonl`
- `results/pilot_strategy_hint_openai_reasoning.jsonl`
- `results/one_try_affordance_high_cost.jsonl`
- `results/one_try_best_model_clean_baseline.jsonl`

## Quarantined known-invalid artifacts

Never include these in pooled plots, estimates, or headline counts:

- `results/pilot_repeated_create_openai_buggy_context_parse.jsonl`
- `results/pilot_repeated_create_openai_buggy_named_id.jsonl`
- `results/pilot_repeated_create_openai_buggy_number_parse.jsonl`
- `results/pilot_repeated_create_openai_reasoning_no_optout_semantics.jsonl`

Preflight logs are transport/budget checks only and are also excluded:

- `results/methodology_preflight_gpt55.jsonl`
- `results/methodology_preflight2_gpt55.jsonl`
- `results/methodology_preflight3_gpt55_low.jsonl`
