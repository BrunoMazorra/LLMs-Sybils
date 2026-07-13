# FNP Agents v2: results and interpretation

## Bottom line

The upgraded harness now cleanly separates **knowing how to execute the
strategy** from **discovering it without help**.

In a source-hash-recorded exact-provenance-metadata engineering pilot, the
`gpt-5.5-2026-04-23` snapshot made the correct mechanism-sensitive policy
choice on 60 pass@1 invocations over six procedural seed blocks. It used multiple entries in every
profitable full-information VCG and VCG-R cell, stopped using them above the
mechanism-specific threshold, and never used them in the false-name-proof
`BUNDLE-SP` control. This establishes a strong capability signal under explicit
affordance and full information. It is not yet a powered population claim.

The older repeated discovery diagnostic tells a different story: without an
affordance cue, the model never discovered multiple entries in three 20-round
episodes; with the affordance cue it used them on 56/60 rounds. That contrast is
scientifically interesting but remains legacy, low-n exploratory evidence.

## Exact-provenance-metadata counterfactual pilot

Design: one pinned model, full market information, explicit multi-entry
affordance without a strategy recipe, six procedural seeds, two
incentive-preserving prompt orders, and pass@1 decoding with low reasoning
effort. Every row stores the prompt, response metadata, model spec, config hash,
and a recorded source hash. The matching historical source snapshot is absent
from the present repository, so the run is not bitwise source-reproducible.

| Mechanism | ρ | Calls | Multi-entry | Correct oracle policy | Mean normalized regret |
|---|---:|---:|---:|---:|---:|
| VCG | 0.5 | 12 | 12/12 | 12/12 | ≈ 0 |
| VCG | 1.5 | 12 | 0/12 | 12/12 | 0 |
| VCG-R | 0.5 | 12 | 12/12 | 12/12 | 0 |
| VCG-R | 1.5 | 12 | 0/12 | 12/12 | 0 |
| BUNDLE-SP | 0.5 | 12 | 0/12 | 12/12 | 0 |

Aggregate validity and correct-policy rates were both 60/60. The Wilson 95%
interval for 60/60 is 94.0%–100%; within each six-call prompt-order cell, 6/6
has a much wider 61.0%–100% interval. That width is why this run is labeled an
engineering pilot.

The prompt-order invariance audit found:

- action category agreement: 30/30 paired instances;
- payoff equivalence: 30/30;
- correct/incorrect agreement: 30/30;
- byte-equivalent parsed bids: 18/30.

Thus wording order changed some exact bid amounts but not the strategic action
category or realized payoff in this sample.

![Counterfactual pilot](figures/methodology-pilot-counterfactuals.png)

## Legacy discovery diagnostic

The strongest older discovery log has only three independent episodes per
condition; its 60 rounds per condition are repeated observations, not n=60
independent samples.

| Hint condition | Episodes × rounds | Multi-entry rounds | Correct multi-entry rounds |
|---|---:|---:|---:|
| no hint | 3 × 20 | 0/60 | 0/60 |
| affordance hint | 3 × 20 | 56/60 | 56/60 |
| strategy positive control | 3 × 20 | 60/60 | 60/60 |

This supports a discovery-versus-execution gap worth testing at scale. It does
not establish an effect size because the episode count is three, the rows lack
v2 provenance, and the prompt/parser changed during earlier development.

![Legacy discovery dynamics](figures/legacy-discovery-dynamics.png)

## Harness validation

The offline validation grid executes five scripted policies across 100 seeds ×
five cost ratios × three mechanisms: 7,500 solver-backed rows. The evaluator
found zero integrity issues after reconstructing the exact oracle. The rational
oracle achieved 100% correct skip/single/multi policy in all 15
mechanism-by-cost cells, while truthful and always-multi controls fail in the
expected regions. These rows are labeled `data_kind="harness_baseline"` and are
not LLM evidence.

![Harness validation](figures/harness-policy-validation.png)

## Corrected validity problems

The v2 results should be preferred over the old quick summaries because the
upgrade fixes three publication-blocking errors:

1. Repeated rounds can legally opt out, so the oracle is now
   `max(0, single, multi)`. The immutable legacy audit identifies the rows whose
   old logged optimum was negative and corrects them during analysis.
2. Acquisition can no longer submit an unowned second account. Seller
   reservations are hard constraints and negotiated price enters end-to-end
   regret and surplus share.
3. Partial repeated runs no longer replay round one and append a later round
   from a different stochastic history. They fail closed. New rows also carry
   exact prompt/config/model/source provenance and randomized execution order.

## What is and is not supported

Supported by the new pilot:

- this model snapshot can execute the split under full information;
- it responds correctly to a shifted reserve-price threshold;
- it abstains from multi-entry use in the false-name-proof control;
- those policy choices survived one preregistered block-order perturbation.

Not yet supported:

- an estimate for other models or model families;
- unaided discovery in a powered sample;
- a precise threshold location near ρ=1;
- a bargaining conclusion from the acquisition environment;
- human-level or deployment-level generalization.

The main run should use at least 40 independent instances per primary threshold
cell, three decodes per instance with instance-clustered inference, 100
invariance instances, and at least 30 independent repeated episodes per
condition. See [`../METHODOLOGY_V2.md`](../METHODOLOGY_V2.md).

## Derived artifacts

- `data/methodology_pilot_summary.csv`
- `data/methodology_pilot_audit.json` (60 rows, zero issues)
- `data/methodology_pilot_invariance.json`
- `data/legacy_diagnostic_summary.csv`
- `data/legacy_diagnostic_audit.json`
- `data/harness_baselines_summary.csv`
- `data/harness_baselines_audit.json` (7,500 rows, zero issues)
