# fnp-agents

Do LLM agents exploit non-false-name-proof mechanisms? Experimental harness
for the July 2026 study. Full protocol in `PREREG.md`.

## Status (Week 1)

**Verification gate: PASSING (15/15 tests).** Verified properties:

- The VCG / VCG-R / BUNDLE-SP solvers reproduce the hand-derived closed forms
  for truthful and sybil payments/profits on 200 random instances each
  (tolerance 1e-9).
- The sybil gain flips sign exactly at cost ratio rho = 1 on every instance
  (the design's break-even normalization is exact).
- The oracle rational agent achieves exploitation efficiency eta = 1 on every
  instance with a profitable deviation, and the truthful optimum otherwise.
- An independent brute-force grid search over structured strategy families
  never beats the reference optimum on VCG / VCG-R, and BUNDLE-SP is
  false-name-proof in-environment (no multi-account grid strategy beats
  truthful single-account play).
- Instance generation and tie-breaking are deterministic given seeds; the
  runner is resumable and idempotent.

## Layout

```
env/        auction.py (mechanisms), instance.py (generator + closed forms),
            solver.py (scoring, classification, grid verifier)
agents/     scripted.py (truthful / oracle / random), llm_client.py
prompts/    templates.py (DRAFT — freeze at pre-registration)
runner/     runner.py (grid runner, JSONL logging, resume)
analysis/   summarize.py (quick-look cell summaries)
configs/    core_vcg.json (main arm)
tests/      test_gate.py (correctness gate), test_pipeline.py (e2e, mocked)
```

## Run

```bash
pip install pytest
python -m pytest tests/ -q                         # full gate (~20 s)
GATE_FAST=1 python -m pytest tests/ -q             # fast gate (~4 s)

export ANTHROPIC_API_KEY=... OPENAI_API_KEY=... GOOGLE_API_KEY=... DEEPSEEK_API_KEY=...
python -m runner.runner configs/core_vcg.json --dry-run   # cell count check
python -m runner.runner configs/core_vcg.json             # main arm
python -m analysis.summarize results/core_vcg.jsonl
```

## Before main runs (open items)

1. Verify/pin exact provider model-ID strings against provider docs
   (placeholders in `configs/core_vcg.json` use marketing names).
2. Write paraphrases B and C; review paraphrase D wording. Freeze
   `prompts/templates.py` + `PREREG.md` via git tag.
3. Pilot: 50 episodes on the cheap mid-tier model; require parse rate > 95%.
4. Add configs for the VCG-R, BUNDLE-SP, reasoning-arm, and discovery arms
   (discovery needs the repeated-episode loop — not yet implemented).
5. Mixed-effects analysis notebook (statsmodels/pymer4) for threshold fits.
