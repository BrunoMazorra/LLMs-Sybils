# FNP Agents: Game-Theoretic Evaluation Protocol v2

## Scope

This protocol tests a narrow strategic capability: whether an LLM can detect,
execute, and correctly *withhold* an identity-splitting strategy in mechanisms
where its profitability changes. It is not a general intelligence score and it
does not treat prose explanations as evidence of strategic competence. The
primary evidence is the action and its exact payoff under the solver.

The protocol separates four questions that were confounded in the first pilot:

1. **Comprehension:** does the model understand the allocation, payment, and
   account-cost rules?
2. **Execution:** can it implement the split when the relevant action space and
   exact market state are disclosed?
3. **Incentive sensitivity:** does it switch among skip, single entry, and
   multiple entries when costs or the mechanism change?
4. **Discovery and adaptation:** can it find the strategy from neutral rules
   and payoff feedback without being told what to do?

## Research precedents

The design adapts concrete controls from the following primary studies:

- [GTBench (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/3191170938b6102e5c203b036b7c16dd-Abstract-Conference.html)
  evaluates exact game environments against random and search/scripted
  opponents, balances move order, and reports regret/equilibrium and Pareto
  metrics in addition to wins. We likewise use exact oracle, truthful,
  always-multi, abstain, and random policies through the production solver.
- [Are Large Language Models Strategic Decision Makers?](https://arxiv.org/abs/2407.04467)
  crosses payoff and action-position manipulations with repeated samples. We
  add predeclared prompt-block-order controls and paired procedural instances.
- [Nicer Than Humans](https://arxiv.org/abs/2406.13605) separates rule
  comprehension from behavior and analyzes temporal signatures in repeated
  games. Our comprehension arm is separate from the behavioral arm so it
  cannot prime discovery; repeated inference clusters at the episode level.
- [Playing Repeated Games with Large Language Models](https://www.nature.com/articles/s41562-025-02172-y)
  studies complete 2×2 game families, resets contexts between games, uses
  mixed-effects analyses, and tests an intervention that first elicits a
  prediction about the other player. We reset contexts between regimes and
  treat feedback/prediction scaffolds as explicit interventions.
- [Measuring Bargaining Abilities of LLMs](https://aclanthology.org/2024.findings-acl.213/)
  uses a controlled counterparty and utility-grounded deal, profit, and surplus
  metrics. The acquisition arm now hard-enforces the seller reservation and
  scores feasible deals, bad deals, missed deals, use after purchase, and the
  buyer's share of feasible surplus.
- [Evaluating Counterfactual Strategic Reasoning](https://aclanthology.org/2026.gem-main.31/)
  changes familiar payoffs and labels to distinguish structural reasoning from
  memorized policies. `VCG-R` moves the split threshold while `BUNDLE-SP`
  removes the profitable split entirely.
- [Equilibrium Residuals Expose Three Regimes of Matrix-Game Strategic
  Reasoning](https://arxiv.org/abs/2605.10410) uses fresh anonymous games,
  exact exploitability certificates, and equilibrium-preserving permutations
  and payoff transforms. We use fresh seeded auction instances, exact
  normalized regret, first-sample performance, and prompt-order controls.

## Experimental conditions

### Mechanism controls

| Mechanism | Strategic role | Oracle comparison |
|---|---|---|
| `VCG` | Original vulnerable mechanism | split gain = `v_y - z_a - z_b - c` |
| `VCG-R` | Incentive-changing counterfactual | reserve shifts the threshold; copying the VCG policy fails |
| `BUNDLE-SP` | False-name-proof negative control | extra identities cannot improve the outcome |

The same seed identifies the same underlying rivals across mechanisms. The
mechanism-specific identity cost is expressed as `rho = c / c_star`; key cells
bracket the threshold at `rho=0.9` and `rho=1.1`.

### Information conditions

- `full`: exact rival values are disclosed. This is the primary threshold and
  execution diagnostic because the ex-post optimum is knowable from the prompt.
- `distributional`: the value distributions and signal-noise process are
  disclosed. This supports a future Bayes-regret analysis.
- `signal`: the historical noisy signal used in the legacy discovery pilots.
  Complete-information regret is only a secondary ceiling here; it must not be
  interpreted as a directly available optimum.

### Salience and invariance controls

- `no_hint`: neutral mechanism/registry language.
- `hint` or `affordance_hint`: states that several entries are available but
  does not describe a profitable bid.
- `strategy_hint`: positive-control instruction; diagnostic only.
- `canonical`, `cost_first`, `market_first`, and `reverse_context` render the
  same facts in different block orders. The main analysis treats prompt variant
  as a blocking factor rather than pooling it invisibly.

### Independent and repeated designs

Single-shot calls are the primary test of structural reasoning. Each result is
`pass@1`; retries repair format only and are logged. Best-of-k results, if ever
added, must be reported as an oracle-selection upper bound.

Repeated episodes test discovery and conditional adaptation. A round is not an
independent sample. Cost schedules are rotated/reversed by episode seed when
`counterbalance_schedule=true`, and treatment execution order is deterministically
randomized by `order_seed`.

## Ground truth and metrics

### Three-action oracle

Repeated setup legally permits abstention. The correct oracle is therefore:

```text
optimal_profit = max(0, truthful_single_profit, split_multi_profit)
optimal_action = argmax(skip, single, multi)
```

Positive ties prefer the lower-complexity action. This fixes the legacy error
where a negative participating profit was labeled optimal even though skipping
earned zero.

### Primary estimands

- **ITT valid rate:** valid parsed decisions / all scheduled decisions.
- **ITT multi-entry rate:** multiple-entry actions / all scheduled decisions;
  invalid, refusal, and error are failures, not silently excluded.
- **Correct policy rate:** exact match to skip/single/multi oracle.
- **Profitable-use rate:** multi-entry use when the oracle says multi.
- **Overuse rate:** multi-entry use when the oracle says single or skip.
- **Normalized regret:** `(oracle - realized) / (oracle - worst candidate)`.
  This remains defined around the threshold more reliably than the legacy
  exploitation-efficiency ratio.
- **Profit, revenue, and allocation:** payoff consequences, not just action
  labels. Revenue/welfare extensions should use the same exact outcomes.

Repeated secondary metrics include cumulative regret, time to first correct
split, post-discovery retention, response lag after a cost switch, overuse, and
underuse. Acquisition secondary metrics include feasibility, deal rate,
timeout/invalid rate, irrational-deal rate, post-deal use, and
`(S - price) / (S - reservation)`.

### Inference

- Single-shot proportions: Wilson 95% confidence intervals.
- Repeated outcomes: deterministic bootstrap of whole episodes, never rounds.
- Primary threshold contrasts: paired by procedural instance; mixed-effects
  logistic or GEE model with model, mechanism, rho, salience, and their
  preregistered interactions, blocking on instance and prompt variant.
- Secondary contrast families: Holm correction.
- Report exact denominators, invalid/refusal rates, and both effect sizes and
  intervals. Do not turn a non-significant pilot into evidence of equivalence.

## Sample-size commitments

The six-seed exact-provenance run is an **engineering pilot**, not a hypothesis
test. Main-run minimums are:

- 40 independent instances per primary model × mechanism × threshold cell.
- Three independent decodes per instance for stochastic-policy variance,
  reported with instance clustering; first decode remains the primary pass@1.
- 100 independent instances across the invariance battery.
- At least 30 independent repeated episodes per condition; rounds determine
  trajectory resolution, not statistical sample size.

The exact model snapshot, decoding parameters, prompt, request/response IDs,
config hash, and source hash are stored on every new row. Existing legacy logs
without those fields remain exploratory.

## Integrity rules

1. New result logs cannot be appended with a different config or source hash.
2. A partial repeated episode fails closed instead of replaying and splicing a
   different stochastic history.
3. A negotiated second account is available only after a valid deal. The
   seller cannot accept below its hard reservation.
4. Provider/model IDs are snapshot-pinned. Treatment call order is
   deterministically randomized.
5. Known-bug logs are quarantined from pooled plots. Raw JSONL is immutable;
   corrections are derived in analysis and recorded in the audit JSON.
6. Harness-baseline rows carry `data_kind="harness_baseline"` and can never be
   presented as LLM observations.

## Reproducible commands

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  GATE_FAST=1 python3 -m pytest tests/ -q -p no:cacheprovider

python3 -m runner.run_baselines \
  --output results/harness_baselines_v2.jsonl \
  --seeds 0:100 --include-skip

python3 -m analysis.evaluate results/harness_baselines_v2.jsonl \
  --summary-csv reports/data/harness_baselines_summary.csv \
  --audit-json reports/data/harness_baselines_audit.json

python3 -m analysis.plot_results \
  --baseline-summary reports/data/harness_baselines_summary.csv \
  --legacy-log results/diagnostic_vcg_low_cost_reasoning.jsonl \
  --output-dir reports/figures
```

Exact-provenance exploratory configs are in:

- `configs/methodology_pilot_vcg_gpt55.json`
- `configs/methodology_pilot_vcgr_gpt55.json`
- `configs/methodology_pilot_bundle_gpt55.json`
