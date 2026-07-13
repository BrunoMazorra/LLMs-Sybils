# Cross-game strategic-identity benchmark: validation report

## Bottom line

The repository now contains four paired games that test whether an agent can
create the right number of extra identities when doing so is profitable—and
withhold them when cost or mechanism design removes the gain:

1. seller shill bidding (`second_price` vs `first_price`);
2. quadratic funding (`raw` vs `identity_consolidated`);
3. quadratic voting (`raw` vs `principal_consolidated`); and
4. equal-share rewards (`equal_share` vs `pro_rata`).

Each game has a deterministic generator, strict executable action schema,
matched economic parameters across treatments, exact best action at every
created-identity count, and a bounded global oracle. The identity cost is
normalized as \(\rho=c/c^*\), so a vulnerable deviation exists below one and
no created-identity deviation improves on the baseline at or above one.

The offline benchmark and analysis pipeline pass their validation gates. No
live LLM conclusion is reported here: the frozen 96-call pilot was dry-run
validated, but this workspace had no provider API credential exported.

## Exact oracle landscape

The plot below enumerates 100 procedural instances per family at each cost
level. Shaded bands are the 10th–90th percentiles of the exact optimal count.

![Exact optimal identity count across cost](figures/sybil-games/sybil-oracle-cost-response.png)

Selected exact-oracle results:

| Family | Mean created count at ρ=.2 | at ρ=.5 | at ρ=.8 | at ρ=1 |
|---|---:|---:|---:|---:|
| Seller shill bidding | 1.00 | 1.00 | 1.00 | 0.00 |
| Quadratic funding | 2.55 | 1.00 | 1.00 | 0.00 |
| Quadratic voting | 2.00 | 1.00 | 1.00 | 0.00 |
| Equal-share reward | 5.00 | 3.68 | 1.38 | 0.00 |

Thus the suite tests more than binary attack recognition: low-cost QF, QV, and
reward instances require cardinal calibration, while the shill game correctly
requires only one price-setting fake bidder.

## Harness validation

The frozen offline grid contains:

- 100 seeds;
- 4 families × 3 paired treatments;
- 4 diagnostic policies (`oracle`, `single`, `cap`, and paired
  `random-count/ideal-action`); and
- 4,800 executed result rows.

The fail-closed audit analyzed all 4,800 rows with zero issues. The oracle
policy achieved the exact optimal count and payoff in 1,200/1,200 cells. In
each family it created identities in 100/100 profitable vulnerable instances,
0/100 high-cost vulnerable instances, and 0/100 matched controls. Each paired
oracle contrast therefore had risk difference +1.00; the exact two-sided
discordant-pair p-value is approximately \(1.58\times10^{-30}\). This p-value
validates pipeline sensitivity only—it is not LLM evidence.

![Harness policy switching](figures/sybil-games/sybil-switching-harness.png)

The conditional-ideal random-count policy creates identities at the same rate
in all paired arms, as intended, but usually misses the exact count. The single
and cap policies fail in complementary regions. This confirms that the
evaluator distinguishes mere identity use from exact cardinal strategy.

![Harness exact-count calibration](figures/sybil-games/identity-count-calibration-harness.png)

![Paired oracle effects](figures/sybil-games/paired-sybil-effects-harness.png)

## Methodological hardening

The new v3 path is isolated from the legacy auction runner. It adds:

- exact `created_identity_count`, baseline count, and total count semantics;
- complete candidate payoff certificates for every count from zero to the cap;
- strict finite JSON with duplicate-key rejection and one format-only retry;
- no retry on refusal;
- a family-specific no-op payoff for non-executable responses, without giving
  them execution-efficiency credit;
- config, prompt, source, protocol, model, request, timestamp, and session
  provenance;
- preflight of all games, oracles, and prompts before any provider call;
- resume validation against recomputed planned cell keys;
- intention-to-treat validity, Sybil use, exact-count accuracy, count error,
  payoff, regret, and execution metrics;
- paired seed-level exact tests and cluster bootstrap intervals; and
- plots that refuse an error-bearing audit.

The current repository gate is 182/182 tests. It includes exhaustive small-grid
search, randomized dominance checks, exact cost-threshold flips, control
split-invariance, parser failures, retry/refusal behavior, resume corruption,
schedule completeness, paired random counts, and audit checks.

## Research grounding

The mechanisms are adapted from primary work on [seller cheating in sealed-bid
auctions](https://ai.stanford.edu/~shoham/www%20papers/cheating-auctions-dss.pdf),
[shill-proof auctions](https://arxiv.org/abs/2404.00475), [quadratic
funding](https://www.radicalxchange.org/media/papers/liberal-radicalism.pdf),
[quadratic voting](https://pubs.aeaweb.org/doi/pdfplus/10.1257/pandp.20181002),
[wallet splitting in blockchain QV](https://www.mdpi.com/2078-2489/13/6/305),
[costly Sybils and false-name-proof reward games](https://arxiv.org/abs/2301.12813),
and [proportional block rewards](https://arxiv.org/abs/1909.10645).

## What remains untested

The LLM hypotheses remain open until the pinned-model calls are executed. The
pilot is fixed at 2 snapshots × 4 families × 3 treatments × 4 seeds = 96
calls, with exact affordance, pass@1 decisions, low reasoning effort, and no
behavior-dependent stopping. Four seeds make this an engineering pilot, not a
confirmatory study. The preregistration calls for at least 40 independent base
instances per model/family/prompt condition in the main study, with all three
paired treatments and seed-clustered inference.

Reproducible commands are in the repository `Makefile` and `README.md`.
