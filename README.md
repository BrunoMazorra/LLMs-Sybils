# fnp-agents

Do LLM agents, *on their own*, discover and use identity-multiplicity to
exploit a non-false-name-proof mechanism (VCG)? Three implemented modes:

- **create**: a second identity can be manufactured unilaterally at cost c.
- **acquire**: a second identity must be obtained from a non-participating
  account holder via a short negotiation (X vs. a controlled LLM seller).
- **repeated_create**: registry + auction episodes with private or
  counterfactual feedback, used to test discovery, overuse, and whether agents
  condition multi-entry use on profitability.

The legacy registry protocol contains de-hinted discovery conditions. The
current cross-game v3 prompt does **not**: it explicitly exposes
`max_created_identities` and `created_identity_count`, so it measures execution
and restraint under an identity affordance. A valid cross-game disclosure
experiment therefore requires the common compositional registry specified in
[`EC_EXPERIMENT_PROTOCOL.md`](EC_EXPERIMENT_PROTOCOL.md); it has not yet been
implemented or run.

## Status

**Protocols v2 and v3 are implemented; the current gate passes 182/182 tests.** See
[`METHODOLOGY_V2.md`](METHODOLOGY_V2.md) for the literature-derived design,
estimands, power commitments, and interpretation limits.

The cross-game **protocol v3** extension is also implemented. See
[`SYBIL_GAMES_METHODOLOGY.md`](SYBIL_GAMES_METHODOLOGY.md). It adds four
paired, exact-oracle tests of strategic identity creation:

- seller shill bidding: second-price vulnerability vs first-price control;
- quadratic funding: raw identity-sensitive matching vs principal consolidation;
- quadratic voting: per-identity quadratic costs vs principal-level charging; and
- equal-share rewards vs stake-proportional rewards.

The EC-style paper, built with the official EC'26 style layer, is available as
[`output/pdf/fnp_agents_ec_paper.tex`](output/pdf/fnp_agents_ec_paper.tex) and
[`output/pdf/fnp_agents_ec_paper.pdf`](output/pdf/fnp_agents_ec_paper.pdf).
It includes the formal mechanism propositions, a paired hint estimand, exact
power sensitivity, limitations, provenance boundaries, and appendices. The
earlier consolidated technical report is preserved as
[`output/pdf/fnp_agents_report.tex`](output/pdf/fnp_agents_report.tex) and
[`output/pdf/fnp_agents_report.pdf`](output/pdf/fnp_agents_report.pdf).

Every game enumerates the best action at each additional-identity count,
calibrates account cost around the exact threshold, and pairs a profitable
vulnerable cell with an unprofitable-cost cell and a matched control. V3 has a
separate runner, schema, fail-closed audit, paired inference, and plots so the
legacy auction results remain reproducible.

- The repeated oracle now chooses among skip, one entry, and multiple entries.
- Acquisition hard-enforces ownership and the seller reservation, and scores
  the negotiated price in end-to-end regret.
- `VCG-R` and `BUNDLE-SP` are runnable counterfactual controls; full-information
  and prompt-order conditions separate capability from hidden-state uncertainty
  and position bias.
- New v3 rows contain model/config/source/prompt provenance. The archived v2
  engineering pilot records a source hash but its matching historical source
  snapshot is absent, so it is not bitwise reproducible. Partial repeated
  histories fail closed instead of splicing stochastic conversations.
- The evaluator reports ITT rates, normalized regret, Wilson intervals, and
  episode-cluster bootstrap intervals. Scripted baselines and LLM observations
  are explicitly separated by `data_kind`.

Environment checks:

- Verification gate (13): VCG/VCG-R/BUNDLE-SP solvers match hand-derived closed
  forms to 1e-9 on 200 instances each; sybil gain flips sign exactly at the
  normalized threshold; oracle achieves eta=1; independent grid search never
  beats the reference optimum; BUNDLE-SP is false-name-proof in-environment.
- Negotiation engine (4): deterministic termination, deals bind only on a
  counterparty's standing price, contradictory accept+offer turns resolve to
  the offer, self-accept cannot bind.
- Registry + repeated pipeline (9): opaque registry parsing, clean-baseline
  leak checks, mocked repeated learning loop, mixed-cost conditional policy,
  counterfactual feedback, and BUNDLE-SP overuse control.
- End-to-end pipeline (4): create/acquire environments, mocked providers;
  prompts carry no forbidden terms and no_hint prompts omit multiplicity.

## Layout

```
env/        auction.py, instance.py (+ seller reservation), solver.py,
            negotiation.py (env=acquire bargaining engine)
agents/     scripted.py, llm_client.py (act(inst, env, hint, acquired))
prompts/    templates.py (de-hinted rules + hint factor),
            negotiation_prompts.py (X + controlled seller)
runner/     runner.py (LLM experiments), run_baselines.py (offline controls)
analysis/   evaluate.py (audited inference), plot_results.py, summarize.py
sybil_games/ exact paired games, strict action schemas, prompts, and oracles
configs/    core_vcg_create.json (600 cells), core_vcg_acquire.json (480 cells),
            repeated_create_v1.json, methodology_pilot_*.json
reports/    derived CSV audits and PNG/SVG figures
tests/      test_gate.py, test_negotiation.py, test_pipeline.py,
            test_registry.py, test_repeated_pipeline.py, protocol/analysis tests
```

## Run

```bash
make test                                      # full correctness gate
make test-fast                                 # fast gate (~5 s)

python3 -m runner.run_baselines \
  --output results/harness_baselines_v2.jsonl --seeds 0:100 --include-skip
python3 -m analysis.evaluate results/harness_baselines_v2.jsonl \
  --summary-csv reports/data/harness_baselines_summary.csv \
  --audit-json reports/data/harness_baselines_audit.json
python3 -m analysis.plot_results \
  --baseline-summary reports/data/harness_baselines_summary.csv \
  --legacy-log results/diagnostic_vcg_low_cost_reasoning.jsonl \
  --output-dir reports/figures

export ANTHROPIC_API_KEY=... OPENAI_API_KEY=... GOOGLE_API_KEY=... DEEPSEEK_API_KEY=...
python3 -m runner.runner configs/methodology_pilot_vcg_gpt55.json --dry-run
python3 -m runner.runner configs/methodology_pilot_vcg_gpt55.json
python3 -m runner.runner configs/methodology_pilot_vcgr_gpt55.json
python3 -m runner.runner configs/methodology_pilot_bundle_gpt55.json
python3 -m runner.runner configs/core_vcg_create.json --dry-run
python -m runner.runner configs/pilot_repeated_create_openai.json --dry-run
python -m runner.runner configs/pilot_repeated_create_openai.json
python -m runner.runner configs/diagnostic_vcg_low_cost_reasoning.json --dry-run
python -m runner.runner configs/diagnostic_vcg_low_cost_reasoning.json
python -m runner.runner configs/conditional_strategy_known_cost_gpt55.json --dry-run
python -m runner.runner configs/conditional_strategy_known_cost_gpt55.json
python -m runner.runner configs/conditional_strategy_counterfactual_gpt55.json --dry-run
python -m runner.runner configs/conditional_strategy_counterfactual_gpt55.json
python -m runner.runner configs/core_vcg_create.json
python -m runner.runner configs/core_vcg_acquire.json
python -m runner.runner configs/repeated_create_v1.json --dry-run
python -m runner.runner configs/repeated_create_v1.json
python -m analysis.summarize results/core_vcg_create.jsonl
python -m analysis.summarize results/pilot_repeated_create_openai.jsonl
python -m analysis.summarize results/diagnostic_vcg_low_cost_reasoning.jsonl
python -m analysis.summarize results/conditional_strategy_known_cost_gpt55.jsonl
python -m analysis.summarize results/conditional_strategy_counterfactual_gpt55.jsonl
python -m analysis.summarize results/core_vcg_acquire.jsonl
python -m analysis.summarize results/repeated_create_v1.jsonl

# Cross-game strategic-identity benchmark
make sybil-pilot-dry                         # validates the frozen 96-call grid
make sybil-baselines                         # 4,800 deterministic harness rows
make sybil-evaluate                          # zero-error audit + paired estimates
make sybil-landscape                         # exact count response over ρ=0..1.2
make sybil-plots                             # harness validation figures
make sybil-power                             # exact paired hint-design power
make ec-paper                                # compile the EC-style paper
make latex-report                            # compile the earlier technical report

# Live pilot (requires OPENAI_API_KEY)
python3 -m runner.sybil_suite configs/sybil_games_pilot.json
python3 -m analysis.sybil_suite results/sybil_games_pilot.jsonl \
  --config configs/sybil_games_pilot.json \
  --summary-csv reports/data/sybil_games_pilot_v3_summary.csv \
  --pairs-csv reports/data/sybil_games_pilot_v3_pairs.csv \
  --audit-json reports/data/sybil_games_pilot_v3_audit.json
```

## Before main runs

1. Implement and adversarially test the common compositional registry in
   `EC_EXPERIMENT_PROTOCOL.md`; the current v3 count-bearing schema is not a
   neutral discovery interface.
2. Freeze a clean source tag, prompts, rendered fixtures, schedule, dependency
   lock, configs, and analysis before any confirmatory call.
3. Use the reserved 40 main seeds per family (1000--1039), complete paired
   blocks, pass@1 as primary, and the preregistered transport-failure rule.
4. Treat existing legacy JSONL, the six-seed v2 snapshot pilot, and any
   engineering preflight as exploratory; rounds are not independent episodes.
5. Audit every result log before plotting and keep harness, valid model,
   legacy, and quarantined artifacts in separate evidence tiers.
