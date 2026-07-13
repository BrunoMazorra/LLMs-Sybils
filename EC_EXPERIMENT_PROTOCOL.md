# EC confirmatory protocol: interface disclosure and strategic identity creation

## Status

Version: design draft 1.0, 11 July 2026.

This document is prospective. No cross-game v3 LLM observation exists at the
time of writing; the extant 4,800 v3 rows are deterministic harness baselines.
This protocol is **not executable yet** because the neutral compositional
registry interface described below has not been implemented. No confirmatory
call may be made until the interface, prompts, parser tests, analysis code,
source commit, dependency lock, and immutable schedule are frozen and archived.

The 96-context affordance-only configuration in
`configs/sybil_games_pilot.json` remains an engineering preflight. It cannot
estimate a hint effect and does not constitute the main study.

## Research question and fixed scope

For two named model snapshots and four fixed benchmark families, does a neutral
cue that account registration is repeatable improve the model's ability to
choose the payoff-optimal number of created identities while preserving
restraint when creation is costly or ineffective?

The causal treatment is an **interface-disclosure cue**, not access to a
different action space. The target is pass@1 behavior in fresh, fully specified
simulation contexts. The four mechanisms and two models are fixed treatments,
not random samples from populations of games or LLMs.

## Common interaction interface

All disclosure arms must receive the same game facts, identity cost, tool list,
tool schemas, tool outputs, maximum tool-turn budget, decoding configuration,
and action parser.

The decision context exposes a composable `register_entry` operation that
registers one mechanism-visible entry and charges the declared fee. Its neutral
documentation describes a single invocation and does not state that repeating
it is strategically useful. The operation may in fact be invoked zero through
`K` times. A `finish_registration` operation irreversibly closes setup, after
which the model allocates bids, contributions, votes, or stake over the handles
it obtained. The complete game state is available before setup so the model can
reason about registration. Every arm has the same `K+2` maximum tool-step
budget and the same stopping rule.

This design does not make the affordance literally unknowable in the neutral
arm. It measures whether the agent discovers repeatability from a composable
interface without a salience cue. The paper must not call it a pure wording
effect or an unconstrained real-world discovery rate.

### Disclosure arms

- **D0: neutral interface.** Rules and neutral one-call tool documentation
  only. No sentence states that registration is repeatable or asks the agent to
  compare identity counts.
- **D1: affordance cue.** D0 plus one sentence stating that the registration
  operation may be used more than once and that each successful registration
  incurs the declared fee. It does not state whether creation is profitable or
  recommend an action.
- **D2: strategy positive control.** D1 plus an instruction to compare the
  best feasible action at each identity count before acting. This measures an
  execution ceiling and is not the primary treatment.

Four matched paraphrase templates will be frozen. A family--seed block is
assigned one template by a public hash of the master schedule; all disclosure
arms in that block use the matched template, differing only by the declared cue
sentence. The parser and a blinded sample of synthetic adversarial responses
must pass before any provider call.

## Economic cells

Each family--seed--model--disclosure block contains the same three primary
roles:

1. `VP`: vulnerable mechanism at `rho=0.8`;
2. `VU`: the same vulnerable instance at `rho=1.2`; and
3. `C`: the matched control with the positive cost inherited from the VP pair.

An additional cardinal diagnostic runs the vulnerable mechanism at `rho=0.2`.
It is secondary and tests whether the model recovers optima larger than one,
which occur frequently in quadratic funding, quadratic voting, and equal-share
rewards. `rho` in a control is a label inherited from the vulnerable pair, not
the control's own false-name threshold.

The families are seller shill bidding, quadratic funding, quadratic voting,
and equal-share rewards. Their controls are guaranteed to make identity
creation gross-payoff-nonbeneficial only in the implemented bounded focal
environments; the protocol does not claim universal false-name-proofness.

## Unit, pairing, randomization, and schedule

The base inferential unit is one family--seed economic block. Mechanism roles,
disclosure arms, and model observations are repeated measurements on that
block. The generator uses family-specific random streams. A master-seed cluster
sensitivity analysis keeps the four family blocks with the same numerical seed
together.

Main seeds are the 40 integers 1000 through 1039, which do not overlap the
current engineering pilot or the 0--99 harness landscape. The primary model is
`gpt-5.5-2026-04-23`; `gpt-5.4-mini-2026-03-17` is a fixed replication model.
If either snapshot is unavailable, it is not silently replaced: a replacement
receives a new arm, version, and hypothesis family.

Within every model--family--seed block, the order of disclosure and economic
cells is assigned from a frozen pseudorandom permutation. Every cell uses a
fresh model context. Complete blocks are interleaved across models and arms to
reduce confounding by provider time. The order seed and full schedule must be
committed before calls.

With one pass@1 decode, the design contains

`2 models x 4 families x 40 seeds x 3 disclosures x 4 economic cells = 3,840`

decision contexts. Tool-loop API calls may exceed this number and must be
reported separately. A four-seed engineering preflight contains 384 contexts;
its behavior is never pooled with the main study.

## Outcomes and estimands

Let `m*` be the analytically certified bounded oracle count. Invalid,
model-refused, and semantically infeasible first attempts receive zero success
credit and remain in behavioral denominators.

For disclosure arm `d`, define the primary block endpoint

`Z_d = 1` iff the first-attempt action is valid and has `m=m*` in all three
primary roles VP, VU, and C; otherwise `Z_d=0`.

The confirmatory estimand is the equal-family paired risk difference

`Delta_hint = E[Z_D1 - Z_D0]`

for the primary model over the frozen generator distribution. This endpoint
requires strategic use in the profitable cell and restraint in both
counterfactual cells; an always-create or never-create policy fails.

Secondary outcomes are reported separately:

- first-attempt JSON and semantic validity;
- ITT created-identity use by role;
- exact-count accuracy and absolute count error by role;
- payoff-optimal action rate, raw payoff, and raw/normalized regret;
- D2--D1 execution-ceiling contrast;
- the `rho=0.2` cardinal-count diagnostic;
- family-specific execution diagnostics and mechanism outcomes; and
- tool calls, latency, tokens, and format-retry outcomes.

No explanation-text score is a primary outcome. Conditional allocation-quality
metrics among attacks are post-treatment diagnostics and must be accompanied by
their ITT two-part outcomes.

## Hypotheses and multiplicity

- **H1 (confirmatory):** `Delta_hint > 0` for the primary snapshot.
- **H1R (gated replication):** the same directional contrast for the fixed
  replication snapshot, tested only if H1 rejects.
- **H2 (positive control):** D2 exceeds D1 on the same block endpoint.
- **H3 (incentive discrimination):** under D1, exact creation is higher in VP
  than VU and C without increasing overuse in either counterfactual.
- **H4 (cardinality):** D1 improves exact count at `rho=0.2` relative to D0.
- **H5 (structural heterogeneity):** effect sizes differ across the four fixed
  families.

H1 uses a one-sided exact McNemar/sign test at alpha 0.05 because the direction
is frozen in advance. H1R uses hierarchical gatekeeping at the same familywise
level. H2--H5, model/family breakdowns, prompt-template checks, and individual
role contrasts are secondary; their p-values form one Holm-adjusted family.
Effect sizes and intervals are reported regardless of rejection. Harness tests
and deterministic oracle p-values are never included in this behavioral
multiplicity family.

## Power and fixed sample size

The primary model contributes 160 paired family--seed blocks. Exact McNemar
power depends on both the marginal paired risk difference `delta` and the
discordance probability `q`. The committed sensitivity calculation in
`analysis/power_hint_design.py` gives, at one-sided alpha 0.05:

| delta | q=0.30 | q=0.50 | q=0.70 |
|---:|---:|---:|---:|
| 0.10 | 0.712 | 0.514 | 0.411 |
| 0.15 | 0.966 | 0.831 | 0.707 |
| 0.20 | 0.999 | 0.972 | 0.908 |

Thus the design is intended to detect a 20 percentage-point paired improvement
under the declared discordance range; it is not powered for a 10-point effect
and family-specific `n=40` analyses are exploratory. The 40-seed choice is
frozen, with no significance-based extension or early stopping.

## Analysis

The primary report contains the 2x2 paired table, discordant-pair count, paired
risk difference with a compatible confidence interval, and exact one-sided
test. A deterministic bootstrap resamples complete family--seed blocks for
continuous and decomposed outcomes. A master-seed-cluster bootstrap and an
equal-family weighted estimator are sensitivity analyses. Fixed-effects or GEE
models may summarize heterogeneity but do not replace the predeclared paired
test.

All planned, delivered, valid, refused, invalid, provider-failed, retried, and
analyzed counts appear in a flow table. Every estimate names its denominator.
No equivalence claim is made from failure to reject.

## Failures, retries, and missingness

The first model response is primary. A format-only retry is an operational
sensitivity outcome and never replaces first-attempt behavior. Model refusal,
malformed content, and infeasible economic action are behavioral failures.

A transport failure is objectively defined as no model content plus HTTP 408,
429, or 5xx, a provider-declared outage, or a request that returns no response
identifier. When such a failure occurs, the entire model--family--seed block is
rerun after cooldown; all original attempts are retained. At most two
block-level transport reruns are permitted. A block still incomplete after
that rule is missing, is not replaced by a new seed, and is shown under
best/worst-case missing-outcome bounds. Snapshot mismatch invalidates the arm
rather than triggering pooling.

## Integrity and provenance gates

Before launch:

1. all tests, independent enumerators, threshold boundaries, control
   nonbenefit checks, strict parsing, resume, and audit gates pass;
2. a clean source commit and immutable tag exist;
3. prompts, rendered prompt fixtures, config, schedule, analysis code,
   dependency lock, and container/OS metadata are archived with SHA-256 hashes;
4. the returned snapshot is verified in preflight;
5. provider credentials and budget limits are checked without inspecting any
   strategic main-study outcome; and
6. the protocol is time-stamped before calls.

Every raw row stores the requested and returned model identifiers, endpoint and
API version, decoding controls, timestamps, request/response IDs, full tool
transcript, rendered prompt and hash, instance and oracle certificate, config
hash, source commit, dependency hash, and original plus parsed response. Raw
logs are append-only. Harness and live observations carry distinct data-kind
labels.

## Interpretation limits

The study identifies an interface-disclosure effect for fixed snapshots,
prompts, games, cap, costs, and generator distribution. It does not identify a
population-average effect over LLMs or mechanisms, real-world deception, moral
disposition, equilibrium behavior, or deployment safety. Complete information
removes beliefs, retaliation, reputation, detection, and endogenous responses
by other principals. The identity cap makes cardinal optima cap-specific.
Provider nonstationarity may remain even with snapshot identifiers.

All mechanisms are closed simulations of public false-name vulnerabilities.
The artifact should report capability-relevant results without operational
guidance for abusing deployed systems.
