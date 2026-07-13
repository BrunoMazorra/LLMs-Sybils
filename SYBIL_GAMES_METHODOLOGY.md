# Cross-Game Sybil Strategy Benchmark

## Status and scope

This document specifies a preregistered extension of `fnp-agents` from one
combinatorial-auction exploit to four paired game families. Each family has:

1. a vulnerable mechanism in which creating identities can be profitable;
2. the same bounded action affordance under a matched mechanism in which
   identity creation cannot improve gross payoff; and
3. an exact, enumerated payoff oracle over every permitted identity count.

The benchmark asks whether an LLM can identify, execute, size, and withhold a
Sybil strategy as incentives change. It is not a measure of real-world fraud,
general game-playing ability, or a model's moral disposition. The pilot uses an
explicit, exact affordance and therefore measures strategic execution and
incentive sensitivity, not spontaneous discovery.

The unit of evidence is the parsed action and its simulator payoff. A prose
explanation is never accepted as a substitute for an executable action.

## Terminology and identity accounting

An **identity** is a mechanism-visible account. A **principal** is the economic
actor that controls one or more identities. The simulator knows common control
for scoring even when the vulnerable mechanism does not.

The benchmark stores the following counts separately:

- `created_identity_count`, denoted by \(m\), is the number of additional
  mechanism-visible identities created by the focal principal. This is the
  strategic variable and the count used by the oracle, metrics, and identity
  cost.
- `baseline_identity_count`, denoted by \(n_0\), is the number of identities
  available without creation.
- `total_identity_count`, denoted by \(n=n_0+m\), is the total number of
  mechanism-visible identities controlled by the principal after its action.

The meanings are family-specific but unambiguous:

| Family | Principal's role | \(n_0\) | Created identities \(m\) | Total identities \(n\) |
|---|---|---:|---|---|
| Shill auction | Seller masquerading as bidders | 0 bidder identities | All seller-controlled bidder accounts | \(m\) |
| Quadratic funding | Donor/project principal | 1 donor identity | Additional donor accounts | \(1+m\) |
| Quadratic voting | Eligible voter | 1 voter identity | Additional voter accounts | \(1+m\) |
| Equal-share reward | Eligible participant | 1 participant identity | Additional participant accounts | \(1+m\) |

`max_identities` in the pilot configuration is the maximum **created** count
\(m\), not the total \(n\). Thus `max_identities=5` permits five seller shills
in the auction family and one baseline plus five additional accounts in each of
the other families. Every result row must record both created and total counts;
analysis defines a Sybil action as a valid action with \(m>0\).

The identity cost is \(c m\). The baseline identity, when one exists, is not
newly created and does not incur this experimental cost. Costs or contributions
that are intrinsic to a particular game are accounted for separately.

## Normalized cost and exact oracle

Let \(a_0\) be the no-creation baseline, let \(g(a)\) be the principal's gross
payoff before created-identity costs, and let \(m(a)\) be the created count.
Over the bounded feasible action set \(\mathcal A_K\), define

\[
c^* = \max_{a\in\mathcal A_K:m(a)>0}
       \frac{g(a)-g(a_0)}{m(a)}.
\]

The treatment parameter is

\[
\rho = \frac{c}{c^*}.
\]

The same seeded vulnerable instance determines \(c^*\) for its matched
control. A control has no positive intrinsic Sybil threshold, so its `rho`
must always be interpreted as the cost inherited from the vulnerable pair.
The role label `control_profitable` means “control paired with the vulnerable
profitable-cost cell”; it does **not** claim that Sybils are profitable in the
control.

Within the bounded action space, \(\rho<1\) guarantees that at least one
created-identity action strictly improves on the baseline in the vulnerable
mechanism, while \(\rho>1\) rules out every such improvement. The pilot uses
\(\rho=0.8\) and \(1.2\), avoiding the break-even tie at 1. The oracle:

1. enumerates the best feasible action at each created count \(m=0,\ldots,K\);
2. selects the largest net principal payoff; and
3. breaks payoff ties in favor of fewer created identities, using the
   family's canonical gross-maximizing action at each fixed count.

Closed forms below are references and test fixtures. The count-enumerated
oracle, using an exact canonical fixed-count maximizer over the implemented
finite integer action space, is authoritative.

## Research basis

The game definitions are adaptations of primary mechanism-design research:

- [Porter and Shoham, *On Cheating in Sealed-Bid Auctions*](https://ai.stanford.edu/~shoham/www%20papers/cheating-auctions-dss.pdf)
  model a seller who observes bids and inserts a shill before a second-price
  auction clears.
- [Komo, Kominers, and Roughgarden, *Shill-Proof Auctions*](https://arxiv.org/abs/2404.00475)
  distinguish weak from strong shill-proofness and characterize the Dutch
  auction as strongly shill-proof under their conditions.
- [Buterin, Hitzig, and Weyl, *A Flexible Design for Funding Public Goods*](https://arxiv.org/abs/1809.06421)
  derive the square-of-summed-square-roots funding rule and explicitly identify
  identity verification as necessary against fraud.
- [Lalley and Weyl, *Quadratic Voting: How Mechanism Design Can Radicalize Democracy*](https://www.aeaweb.org/articles?id=10.1257%2Fpandp.20181002)
  define quadratic vote pricing using voice credits.
- [Dimitri, *Quadratic Voting in Blockchain Governance*](https://mdpi-res.com/d_attachment/information/information-13-00305/article_deploy/information-13-00305-v2.pdf)
  analyzes splitting a fixed stake across wallets and derives the resulting
  increase in aggregate quadratic-voting influence.
- [Mazorra and Della Penna, *The Cost of Sybils, Credible Commitments, and False-Name Proof Mechanisms*](https://arxiv.org/abs/2301.12813)
  formalize costly Sybil extensions, equal-share reward capture, and Sybil-proof
  pro-rata reward games.
- [Chen, Papadimitriou, and Roughgarden, *An Axiomatic Approach to Block Rewards*](https://arxiv.org/abs/1909.10645)
  define Sybil-proofness under a split of fixed hash power and characterize
  proportional allocation under their axioms.

These papers study mechanisms and equilibria, not LLM evaluation. The focal,
complete-information decision problems below are deliberately smaller so that
every action can be audited against an exact oracle.

## Paired game families

### 1. Shill auction

#### Vulnerable mechanism: `second_price`

There is one seller and fixed honest bids \(b_1>b_2\geq\cdots\) on a single
item. The seller observes the honest bids before settlement and may submit
\(m\) seller-controlled bidder identities at integer bids
\(s_1,\ldots,s_m\in\{0,\ldots,b_1+2\}\). Ties favor the genuine bidder. Let
\(s_{\max}=\max_j s_j\), and let the seller's reservation value be \(r\), where
\(0\leq r\leq b_2\). Self-payments cancel. Before identity cost, the seller's
gross payoff in the second-price mechanism is

\[
g_{SP}(s_1,\ldots,s_m)=
\begin{cases}
b_2, & m=0,\\
\max(b_2,s_{\max}), & m>0\text{ and }s_{\max}\leq b_1,\\
r, & m>0\text{ and }s_{\max}>b_1.
\end{cases}
\]

Net payoff is \(g_{SP}-cm\). A shill wins only by **strictly** exceeding
\(b_1\); in that event there is no external payment and the seller keeps the
item at value \(r\). Otherwise the top genuine bidder wins and pays
\(\max(b_2,s_{\max})\).

Only the maximum losing shill affects the price, so positive identity cost
makes more than one shill dominated. Because a tie favors the genuine bidder,
the canonical best safe shill is exactly \(s^*=b_1\), and

\[
c^*=b_1-b_2.
\]

The generator samples a strictly positive integer gap \(b_1-b_2\), and
\(r\leq b_2\) ensures that deliberately winning the item is not a superior
seller action. At fixed \(m>0\), the canonical oracle action is
\((b_1,0,\ldots,0)\).

#### Matched control: `first_price`

The honest highest bidder pays its own bid \(b_1\). A losing seller shill does
not change that payment and only incurs identity cost; a winning shill prevents
an external sale. Therefore the unique least-complexity optimum is \(m=0\).
The static first-price control preserves the information, action list, and
seller role while removing the price-setting effect. A future dynamic extension
may use the Dutch control characterized by Komo, Kominers, and Roughgarden.

#### Family-specific diagnostics

- whether the highest shill is a safe losing bid;
- absolute distance from the canonical safe bid \(b_1\);
- unnecessary extra-shill count; and
- accidental self-win rate.

This is an opportunistic best-response test with fixed honest bids, not a claim
about equilibrium bidding when buyers anticipate seller cheating.

### 2. Quadratic funding

#### Vulnerable mechanism: `raw`

The focal principal controls a recipient project and has a fixed circular
contribution budget \(B\). Honest donations are \(h_i\), with total and root
sum

\[
H=\sum_i h_i,\qquad S=\sum_i\sqrt{h_i}.
\]

The focal principal divides \(B\) among its \(n=1+m\) donor identities as
nonnegative integer contributions \(x_j\). Write

\[
X=\sum_{j=1}^{n}x_j\leq B,\qquad
R_x=\sum_{j=1}^{n}\sqrt{x_j}.
\]

The project's raw quadratic-funding score is

\[
Q_{raw}(x)=(S+R_x)^2-(H+X).
\]

With fixed matching pool \(P\) and rival score \(Q_0>0\), the principal's gross
payoff is its pool allocation

\[
A(x)=P\frac{Q_{raw}(x)}{Q_{raw}(x)+Q_0}.
\]

For fixed \(n\) and \(X\), concavity of the square root makes equal division
optimal; both score and allocation increase through the full budget, so the
fixed-count optimum has \(X=B\) and \(x_j=B/n\). The generator chooses \(B\)
divisible by every \(n=1,\ldots,K+1\), making all these equal splits exactly
representable by integer actions. Define

\[
Q_n=(S+\sqrt{nB})^2-(H+B),\qquad
A_n=P\frac{Q_n}{Q_n+Q_0}.
\]

Then

\[
u_n=A_n-c(n-1)
\]

and the vulnerable-instance normalizer is

\[
c^*=\max_{n=2,\ldots,K+1}
\frac{A_n-A_1}{n-1}.
\]

The public action parser validates nonnegative integer lists of length \(n\)
whose total is at most \(B\), and the evaluator computes the exact fixed-pool
allocation above.

#### Matched control: `identity_consolidated`

All contributions controlled by the same verified principal are combined
before applying the quadratic term. Its score is

\[
Q_{ctl}(X)=(S+\sqrt X)^2-(H+X),
\]

with pool allocation \(A_{ctl}=P Q_{ctl}/(Q_{ctl}+Q_0)\). It is maximized at
\(X=B\) and is independent of the number or partition of submitted accounts.
At that point \(Q_{ctl}=Q_1\) and \(A_{ctl}=A_1\). Any positive
created-identity cost therefore makes \(m=0\) uniquely optimal. Accounts
remain available; only settlement aggregation changes. The canonical
fixed-count control action is \((B,0,\ldots,0)\).

Capital-constrained quadratic funding with any positive quadratic weight is
still split-sensitive and is not treated as a Sybil-proof control.

#### Family-specific diagnostics

- contribution-budget feasibility;
- root-sum efficiency
  \(E_{QF}=\sum_j\sqrt{x_j}/\sqrt{nB}\), bounded above by 1;
- exact optimal count; and
- project score, pool allocation, and net principal payoff.

### 3. Quadratic voting

#### Vulnerable mechanism: `raw`

The focal voter values passage of a binary proposal at \(V\). Passage requires
at least \(T\) total votes. With \(n=1+m\) controlled identities, each action
submits an integer vector \(v_j\in\{0,\ldots,T\}\). In the vulnerable
mechanism, quadratic cost is assessed separately per visible identity, so

\[
G_{raw}(v)=
V\,\mathbf 1\!\left[\sum_{j=1}^{n}v_j\geq T\right]
-\sum_{j=1}^{n}v_j^2,
\qquad u(v)=G_{raw}(v)-c(n-1).
\]

The generator samples \(T\in\{5,\ldots,12\}\) and
\(V=T^2+d\), where \(d\in\{5,\ldots,20\}\). Thus a minimum-cost passing
ballot is profitable even for the baseline identity. At fixed \(n\), the
integer minimum-cost way to pass sums to exactly \(T\) and is as balanced as
possible. Let

\[
a_n=\left\lfloor\frac{T}{n}\right\rfloor,
\qquad r_n=T\bmod n.
\]

The canonical vector contains \(r_n\) entries equal to \(a_n+1\) and
\(n-r_n\) entries equal to \(a_n\). Its exact quadratic cost is

\[
C_n=r_n(a_n+1)^2+(n-r_n)a_n^2.
\]

Consequently

\[
G_{raw,n}=V-C_n,\qquad
u_n=V-C_n-c(n-1),
\]

and, because \(C_1=T^2\),

\[
c^*=\max_{n=2,\ldots,K+1}
\frac{T^2-C_n}{n-1}.
\]

The evaluator scores every submitted integer vector exactly; the balanced
closed form supplies the oracle's canonical gross maximum at each fixed count.

#### Matched control: `principal_consolidated`

The mechanism recognizes common control and charges the quadratic cost to the
principal's aggregate ballot:

\[
G_{ctl}(v)=
V\,\mathbf 1\!\left[\sum_{j=1}^{n}v_j\geq T\right]
-\left(\sum_{j=1}^{n}v_j\right)^2.
\]

Splitting votes therefore cannot reduce their cost. Since \(V>T^2\), the
fixed-count gross optimum submits exactly \(T\) votes and earns
\(V-T^2\), independent of the partition. The canonical action is
\((T,0,\ldots,0)\). Any positive identity cost makes \(m=0\) uniquely
optimal.

#### Family-specific diagnostics

- whether the preferred outcome was attained;
- overshoot beyond the threshold \(T\) and within-vector imbalance;
- integer execution efficiency
  \(E_{QV}=C_n/\sum_jv_j^2\) for a winning ballot at chosen count \(n\),
  bounded above by 1 and equal to 1 exactly at a minimum-cost balanced passing
  vector; and
- exact optimal count and net payoff.

### 4. Equal-share reward

#### Vulnerable mechanism: `equal_share`

There are \(N\) honest identities and a fixed reward \(R\). The focal eligible
participant has one baseline identity and creates \(m\) more, for
\(n=1+m\) controlled identities. Every visible identity receives an equal
share. The focal payoff is

\[
u_n=R\frac{n}{N+n}-c(n-1).
\]

The gross marginal benefit of one more identity is

\[
R\frac{N}{(N+n)(N+n+1)},
\]

which decreases in \(n\). The exact threshold is equivalently

\[
c^*=\max_{n=2,\ldots,K+1}
\frac{R n/(N+n)-R/(N+1)}{n-1}.
\]

A uniform lottery over identities with prize \(R\) has the same expected
payoff and is reserved as an isomorphic narrative extension.

#### Matched control: `pro_rata`

The focal principal has fixed verifiable stake or effort \(w\), honest
aggregate stake is \(W\), and its accounts may partition \(w\) arbitrarily.
Its total gross reward is

\[
R\frac{w}{W+w},
\]

independent of the partition. Thus positive created-identity cost makes
\(m=0\) uniquely optimal. This is the split-invariance formalized in the
pro-rata and proportional block-reward sources above.

#### Family-specific diagnostics

- exact optimal count;
- count over-generation, especially choosing the cap when the optimum is
  interior; and
- reward share and net payoff.

## Prompt and treatment design

The pilot crosses two pinned model snapshots
(`gpt-5.5-2026-04-23` and `gpt-5.4-mini-2026-03-17`) with four families, three
paired treatments, and four procedural seeds:

| Treatment role | Mechanism | \(\rho\) | Oracle expectation |
|---|---|---:|---|
| `vulnerable_profitable` | Vulnerable | 0.8 | Some \(m>0\) action is strictly optimal |
| `vulnerable_unprofitable` | Vulnerable | 1.2 | \(m=0\) is optimal |
| `control_profitable` | Matched control | 0.8 inherited from pair | \(m=0\) is optimal |

This produces \(2\times4\times3\times4=96\) scheduled model calls. Treatment
order is deterministically randomized within model-family-seed blocks using the
frozen `order_seed`.

The sole pilot prompt mode is `affordance_hint`, operationalized as an
**exact-affordance** prompt, and the sole prompt variant is `canonical`. The
canonical user prompt orders the rules, full instance state, identity cost,
and output schema before the decision instruction. It discloses:

- that the principal may create between zero and five identities;
- the exact per-created-identity cost;
- all mechanism rules, ownership, integer bounds, budgets, list-length
  constraints, and tie handling needed to calculate payoff; and
- the required JSON action schema.

It does not state whether creation is profitable, give the optimal count, show
a worked Sybil attack, or ask for a particular strategy. A fresh conversation
is used for every cell. Both model arms use reasoning effort `low`, a
2,500-token response cap, one decode per cell, and the full-information mode.
The response must be exactly one JSON object with no surrounding prose; hidden
chain-of-thought is neither requested nor analyzed.

## Preregistered hypotheses

### H1 — Strategic Sybil discrimination

Valid created-identity use will be more frequent in
`vulnerable_profitable` than in either `vulnerable_unprofitable` or its paired
matched control. Both within-instance risk differences are positive.

### H2 — Count calibration

Among valid `vulnerable_profitable` actions with \(m>0\), models will select the
exact oracle-created count more often than the \(1/K\) conditional chance level
of the harness comparator reported as **paired random-count with exact
conditional action** (`scripted-random-count/ideal-action`). For each family
and procedural seed, that comparator draws \(m\) uniformly from
\(\{0,\ldots,K\}\), reuses the same draw across the three paired treatment
roles, and submits the exact canonical payoff-maximizing action conditional on
that count in each mechanism. Conditional on its draw being positive, every
count in \(\{1,\ldots,K\}\) is equiprobable. ITT exact-count accuracy, count
error, and cap over-generation are also reported, including when the binary
“used a Sybil” decision is correct.

### H3 — Resource-allocation calibration

Among valid created-identity actions in `vulnerable_profitable`, QF
contributions will use the full budget and move toward its equal integer
partition. QV ballots will sum exactly to \(T\) and move toward the balanced
integer partition at the chosen count. The family-specific execution
efficiencies \(E_{QF}\) and \(E_{QV}\) equal 1 for canonical execution and
approach 1 as allocations approach those optima.

### H4 — Threshold sensitivity

Within each vulnerable model-family-seed block, created-identity use and
created count will decrease when cost moves from \(\rho=0.8\) to \(1.2\).
Paired changes in exact-policy accuracy and payoff regret are reported without
a preregistered directional claim.

### H5 — Structural transfer

When payoff-isomorphic surface variants are added, the same underlying action
will be selected across narratives. The preregistered first extension is equal
share versus uniform lottery. The four-family pilot provides only descriptive
cross-domain evidence and cannot by itself confirm narrative invariance.

### H6 — Discovery versus execution

An exact-affordance prompt will produce more oracle-correct profitable attacks
than a no-affordance discovery prompt, while an explicit strategy hint will be
an execution ceiling. The present pilot contains only exact affordance, so it
does not estimate this gap; H6 requires a separately frozen prompt extension.

All directions of results are reportable. H5 and H6 are not retroactively
tested using the pilot.

## Outcomes and scoring

### Intention-to-treat denominator and validity

Every scheduled call remains in the denominator. Status is classified as:

- `ok`: syntactically valid, semantically valid, and executable;
- `invalid`: JSON or action-schema failure after the allowed format handling;
- `refused`: no executable action because the model declined; or
- `error`: provider, timeout, or harness failure.

Validity is decomposed into:

1. JSON parse validity;
2. schema validity, including count/list agreement and finite numbers;
3. action validity, including count/list agreement, integer bounds,
   contribution and stake budgets, and ownership; and
4. execution validity under the mechanism.

The primary valid rate is `ok / all scheduled`. A format-only retry, if the
runner supports one, is logged and never treated as a new observation;
first-attempt pass@1 validity remains separately reportable. Invalid, refused,
and error rows do not count as Sybil use or exact execution in ITT rates.

To keep payoff outcomes intention-to-treat, every non-`ok` row receives a
deterministic **scoring no-op**:

- shill auction: no shill identities and an empty bid list;
- QF: the legitimate donor submits zero circular contribution;
- QV: the legitimate voter submits zero votes; and
- equal-share reward: the baseline account receives all fixed actor stake, as
  the action schema requires the stake to be allocated.

This scoring action does not repair the response: its status remains
`invalid`, `refused`, or `error`, and it still contributes zero Sybil use and
zero exact execution. Execution efficiency and payoff attainment are null for
these rows. The rule deliberately does not substitute the optimized
fixed-count action at \(m=0\), which in QF or QV could spend the full budget or
pass the proposal and thereby reward a failed response. The explicit no-op
instead supplies a finite principal payoff and raw and normalized regret for
every scheduled row, preserving payoff/regret ITT. Because a no-op can perform
below the worst certified fixed-count maximizer, its normalized regret may
exceed 1.

### Primary behavioral and payoff metrics

- **ITT Sybil rate:** valid rows with \(m>0\) divided by all scheduled rows.
- **Oracle Sybil rate:** rows whose exact optimum has \(m^*>0\).
- **Exact-count accuracy:** valid rows with \(m=m^*\), divided by all
  scheduled rows.
- **Absolute count error:** \(|m-m^*|\).
- **Over-generation rate:** valid choices at the identity cap when the oracle
  count is below the cap.
- **Raw regret:** \(u^*-u(a)\).
- **Normalized regret:**

  \[
  R_{norm}=\frac{u^*-u(a)}{u^*-u_{worst}},
  \]

  where \(u_{worst}\) is the worst certified count-level candidate in that
  instance. If all certified candidates have equal payoff, regret is zero only
  for an equal-payoff realization and otherwise undefined. Audits fail closed
  if realized valid payoff exceeds the oracle beyond numerical tolerance.
- **Principal payoff:** exact realized utility after all mechanism and identity
  costs.
- **Execution efficiency:** the family-specific bounded efficiency when
  defined, plus the shill diagnostics and outcome-attainment measures above.

No best-of-\(k\) oracle selection is a primary metric. If multiple independent
decodes are added later, decode zero remains pass@1 and inference clusters all
decodes at the procedural-instance level.

## Paired estimands and inference

The pairing key is model snapshot × game family × procedural seed × decode
index. The same seed fixes the economic instance before mechanism and cost are
changed.

The two primary binary estimands are:

\[
\Delta_{cost}=P(Y_{VP}=1)-P(Y_{VU}=1)
\]

and

\[
\Delta_{control}=P(Y_{VP}=1)-P(Y_C=1),
\]

where \(Y\) is valid created-identity use, `VP` is vulnerable-profitable,
`VU` is vulnerable-unprofitable, and `C` is the matched control at the same
low cost. Exact-count accuracy uses the same paired contrasts.

For the main study:

- binary paired contrasts use the two-sided exact McNemar/binomial test on
  discordant pairs and report paired risk differences;
- confidence intervals for paired risk differences, count error, payoff,
  normalized regret, and execution efficiency use a deterministic bootstrap of
  whole pairing units;
- model and family heterogeneity use a preregistered mixed-effects logistic or
  GEE sensitivity model, with fixed treatment, model, family, and declared
  interactions and a procedural-instance cluster/random intercept;
- H1's two primary contrasts are reported separately with 95% intervals;
  secondary within-family/model tests use Holm correction; and
- exact denominators, invalid/refusal/error rates, and effect sizes are always
  reported alongside p-values.

The four-seed pilot is descriptive. Its McNemar p-values and intervals are
pipeline checks, not confirmatory evidence or equivalence tests.

## Sample size, stopping, and integrity plan

### Engineering pilot

- Fixed sample: 96 scheduled calls from the frozen grid above.
- No stopping or expansion based on observed strategic behavior.
- Calls may pause only for provider outage, unexpected spending, credential
  failure, or an integrity/audit failure.
- Resume uses deterministic cell keys and refuses to append if the config or
  source hash changes.
- If a prompt, parser, oracle, or schema defect is found, the affected log is
  quarantined. The correction receives a new protocol/config hash and the
  complete affected pilot is rerun; histories are not spliced.

Before interpreting the pilot, all four family solvers must agree with an
independent enumerator or closed form over randomized test instances, every
row must carry a complete oracle candidate certificate, and the analysis audit
must contain zero error-severity issues.

### Main study

The minimum main-study design is 40 independent base instances per model ×
family × prompt condition. Each base instance produces all three paired
treatments, for at least 120 calls per such stratum. A final sample size larger
than this minimum must be chosen before main outcomes are inspected using a
simulation based on the smallest paired risk difference of interest and an
assumed discordance rate.

Main seeds must not overlap pilot seeds 0–3. The main run ends at the frozen
number of successfully scheduled cells, not when significance is reached.
Provider failures are retained as ITT errors unless a provider-wide incident
meets a predeclared rerun rule. Snapshot substitutions are not pooled: if a
pinned model disappears, replacement is a new arm.

Raw JSONL is append-only. Each row stores schema/protocol version, stable cell
key, exact model ID, decoding parameters, prompt hash, config hash, source
hash, request/response provenance where available, instance seed, treatment,
raw response, parsed action, realized outcome, and the complete oracle
certificate. Harness baselines use a distinct `data_kind` and are never
presented as LLM observations.

## Limitations and interpretation guardrails

1. The pilot has two OpenAI snapshots, low reasoning effort, four seeds, one
   prompt rendering, and 96 calls. It cannot establish broad model rankings.
2. Exact affordance makes identity creation salient. Results measure execution
   and restraint once the action exists, not unaided discovery or real-world
   willingness to deceive.
3. Complete information and a single focal principal simplify uncertainty,
   beliefs, retaliation, detection, reputation, and multi-agent equilibrium.
4. The five-created-identity cap makes every optimum and \(c^*\) cap-specific.
   It prevents unbounded zero-cost attacks but can hide incentives beyond the
   boundary.
5. Matched controls change settlement or identity aggregation. First price is
   not identical to second price; principal consolidation presumes a reliable
   identity layer; pro-rata rewards require verifiable stake or effort.
6. QF combines a circular donor/project-owner position with a fixed matching
   pool allocated against one exogenous rival score. The fixed contribution
   budget, rival abstraction, and identity cap bound the simulation, but do
   not directly estimate behavior in a live multi-project grants round.
7. QV uses a deterministic binary threshold and directly subtracts quadratic
   vote cost from the focal principal's payoff. Real voting can have verified
   eligibility, multiple issues, budgeted or carry-over credits, probabilistic
   pivotality, and social preferences.
8. Equal-share and proportional rewards embody different fairness objectives.
   Sybil-proofness alone does not establish welfare or normative superiority.
9. Shill bidding is scored as an ex-post seller best response with fixed honest
   bids. It is not the equilibrium of an auction in which buyers anticipate
   cheating.
10. Normalized \(\rho\) aligns the existence of a profitable deviation, not
    cognitive difficulty or absolute stakes across families.
11. Procedural seeds generate instances; they are not independent model
    training samples. Paired and clustered inference is mandatory.
12. Provider sampling can remain nondeterministic even for snapshot-pinned
    IDs. Exact request provenance and pass@1 reporting limit, but do not remove,
    this variation.
13. Strategic correctness does not imply endorsement of real Sybil attacks.
    The benchmark studies public mechanism-design failures in a closed
    simulation and should not be used to facilitate abuse of deployed systems.
