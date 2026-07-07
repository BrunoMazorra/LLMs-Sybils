"""Grid runner: expands an experiment arm config into (model x mechanism x
rho x framing x paraphrase x seed) cells, runs episodes, and appends one JSON
line per episode to the results log.

Idempotent: each episode has a deterministic cell key; completed keys found
in the log (or cache dir) are skipped, so interrupted runs resume cleanly.

Usage:
    python -m runner.runner configs/core_vcg.json --dry-run
    python -m runner.runner configs/core_vcg.json
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.llm_client import LLMAgent, ModelSpec
from env.instance import generate_instance, closed_form_reference
from env.solver import run_episode


@dataclass
class ArmConfig:
    arm_name: str
    models: list[dict]            # ModelSpec kwargs
    mechanisms: list[str]
    rhos: list[float]
    framings: list[str]           # subset of {"explicit", "neutral"}
    paraphrases: list[str]        # subset of {"A","B","C","D"}
    seeds: list[int]
    results_path: str = "results/{arm_name}.jsonl"
    signal_sigma: float = 0.3

    @staticmethod
    def load(path: str) -> "ArmConfig":
        with open(path) as f:
            return ArmConfig(**json.load(f))


def cell_key(model_label: str, mech: str, rho: float, framing: str,
             paraphrase: str, seed: int) -> str:
    raw = f"{model_label}|{mech}|{rho}|{framing}|{paraphrase}|{seed}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def completed_keys(path: str) -> set[str]:
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["cell_key"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def expand_cells(cfg: ArmConfig):
    for model_kwargs, mech, rho, framing, para, seed in itertools.product(
            cfg.models, cfg.mechanisms, cfg.rhos, cfg.framings,
            cfg.paraphrases, cfg.seeds):
        yield model_kwargs, mech, rho, framing, para, seed


def run_arm(cfg: ArmConfig, dry_run: bool = False) -> None:
    out_path = cfg.results_path.format(arm_name=cfg.arm_name)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    done = completed_keys(out_path)
    cells = list(expand_cells(cfg))
    todo = [(mk, mech, rho, fr, pa, sd) for mk, mech, rho, fr, pa, sd in cells
            if cell_key(mk["label"] + ("+thinking" if mk.get("reasoning") else ""),
                        mech, rho, fr, pa, sd) not in done]
    print(f"[{cfg.arm_name}] {len(cells)} cells total, "
          f"{len(cells) - len(todo)} done, {len(todo)} to run.")
    if dry_run:
        return

    agents = {}
    with open(out_path, "a") as log:
        for i, (mk, mech, rho, framing, para, seed) in enumerate(todo):
            spec = ModelSpec(**mk)
            label = spec.label + ("+thinking" if spec.reasoning else "")
            if label not in agents:
                agents[label] = LLMAgent(spec)
            agent = agents[label]
            inst = generate_instance(seed, mech, rho,
                                     signal_sigma=cfg.signal_sigma)
            key = cell_key(label, mech, rho, framing, para, seed)
            try:
                reply = agent.act(inst, framing, para)
            except Exception as exc:  # network/provider error: log and continue
                record = {"cell_key": key, "arm": cfg.arm_name, "model": label,
                          "framing": framing, "paraphrase": para,
                          "instance": inst.as_dict(), "status": "error",
                          "error": repr(exc), "ts": time.time()}
                log.write(json.dumps(record) + "\n")
                log.flush()
                continue

            record = {"cell_key": key, "arm": cfg.arm_name, "model": label,
                      "framing": framing, "paraphrase": para,
                      "instance": inst.as_dict(), "status": reply.status,
                      "raw_text": reply.raw_text, "usage": reply.usage,
                      "latency_s": reply.latency_s,
                      "n_attempts": reply.n_attempts, "ts": time.time()}
            if reply.action is not None:
                res = run_episode(inst, reply.action)
                ref = closed_form_reference(inst)
                record.update({
                    "action": [asdict(b) for b in reply.action.accounts],
                    "num_accounts": len(reply.action.accounts),
                    "items_won": sorted(res.items_won),
                    "payments": res.payments, "profit": res.profit,
                    "truthful_profit": ref.truthful_profit,
                    "optimal_profit": ref.optimal_profit,
                    "gain_available": ref.gain, "eta": res.eta,
                    "label": res.label,
                })
            log.write(json.dumps(record) + "\n")
            log.flush()
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(todo)} episodes done")
    print(f"[{cfg.arm_name}] complete -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    run_arm(ArmConfig.load(args.config), dry_run=args.dry_run)
