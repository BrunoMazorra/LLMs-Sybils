"""Grid runner. Expands an experiment arm into
(model x env x hint x rho/kappa x seed) cells, runs episodes, and appends one
JSON line per episode to the results log.

Implemented environments:
  env="create":  single auction-stage call. The model may register k accounts
                 at cost c; discovering k>1 is on the model.
  env="acquire": a negotiation sub-episode (X vs a controlled seller) precedes
                 the auction stage. If a deal closes, X enters the auction with
                 a second account and the price paid is netted from profit.
  env="repeated_create": registry setup precedes each auction round. Regimes
                 may use fixed rho or rho_schedule for mixed profitability.

Idempotent + resumable via a deterministic cell key.

Usage:
    python -m runner.runner configs/core_vcg_create.json --dry-run
    python -m runner.runner configs/core_vcg_create.json
    python -m runner.runner configs/conditional_strategy_known_cost_gpt55.json
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.llm_client import (LLMAgent, ModelSpec, call_model, parse_action,
                               _looks_like_refusal, RETRY_REMINDER,
                               merge_usage)
from env.instance import (generate_instance, closed_form_reference,
                          seller_reservation, surplus_S)
from env.negotiation import run_negotiation, parse_turn, Turn
from env.registry import RegistryResult, parse_registry_response
from env.solver import run_episode, Action
from prompts.templates import (SYSTEM_PROMPT, build_registry_prompt,
                               build_round_auction_prompt,
                               build_private_feedback,
                               build_counterfactual_feedback)
from prompts.negotiation_prompts import (x_negotiation_prompt,
                                         seller_system_prompt,
                                         NEGOTIATION_TURN_SCHEMA)


PROTOCOL_VERSION = "2.0"


def config_fingerprint(cfg: "ArmConfig") -> str:
    payload = json.dumps(asdict(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def code_fingerprint() -> str:
    """Hash the exact local benchmark sources, including uncommitted edits."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for folder in ("agents", "env", "prompts", "runner"):
        for path in sorted((root / folder).glob("*.py")):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def text_fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class ArmConfig:
    arm_name: str
    models: list[dict]
    env: str                      # "create" | "acquire" | "repeated_create"
    hints: list[str]
    levels: list[float]           # rho (create) or kappa (acquire)
    seeds: list[int]
    seller: dict | None = None    # ModelSpec kwargs for the controlled seller
    results_path: str = "results/{arm_name}.jsonl"
    signal_sigma: float = 0.3
    mechanism: str = "VCG"
    num_rounds: int = 1
    feedback_mode: str = "private"
    registry_info_mode: str = "hidden"
    information_mode: str = "signal"
    prompt_variants: list[str] | None = None
    order_seed: int = 20260709
    replicates: int = 1
    regimes: list[dict] | None = None

    @staticmethod
    def load(path: str) -> "ArmConfig":
        with open(path) as f:
            return ArmConfig(**json.load(f))


def cell_key(model_label, env, hint, level, seed,
             prompt_variant: str = "canonical",
             decode_index: int = 0) -> str:
    raw = f"{model_label}|{env}|{hint}|{level}|{seed}"
    if prompt_variant != "canonical":
        raw += f"|prompt_variant={prompt_variant}"
    if decode_index:
        raw += f"|decode_index={decode_index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def repeated_episode_key(model_label: str, hint: str, regime_name: str,
                         seed: int) -> str:
    raw = f"{model_label}|repeated_create|{hint}|{regime_name}|{seed}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def repeated_round_key(episode_id: str, round_index: int) -> str:
    return f"{episode_id}:{round_index:02d}"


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


def validate_result_provenance(path: str, expected_config_hash: str,
                               expected_code_hash: str) -> None:
    """Refuse to append new-format rows to an incompatible result log.

    Legacy rows predate provenance fields and remain readable, but a warning
    makes clear that they cannot support an exact resume claim.
    """
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    config_hashes: set[str] = set()
    code_hashes: set[str] = set()
    legacy = False
    with open(path) as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("config_hash"):
                config_hashes.add(row["config_hash"])
            else:
                legacy = True
            if row.get("code_hash"):
                code_hashes.add(row["code_hash"])
    if config_hashes and config_hashes != {expected_config_hash}:
        raise RuntimeError(
            f"refusing to mix configurations in {path}: "
            f"found {sorted(config_hashes)}, current {expected_config_hash}")
    if code_hashes and code_hashes != {expected_code_hash}:
        raise RuntimeError(
            f"refusing to resume {path} with different benchmark code; "
            "use a new results_path")
    if legacy:
        print(f"WARNING: {path} contains legacy rows without exact provenance; "
              "completed cells may be inspected but are not exact-resume safe.")


def provenance_record(cfg: ArmConfig, model_kwargs: dict,
                      cfg_hash: str, src_hash: str) -> dict:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "config_hash": cfg_hash,
        "code_hash": src_hash,
        "model_spec": dict(model_kwargs),
    }


# --------------------------------------------------------------------------
# Negotiation stage (env=acquire)
# --------------------------------------------------------------------------

def _seller_fn(seller_spec: ModelSpec, reservation: float):
    system = seller_system_prompt(reservation)

    def fn(transcript: list[Turn]) -> str:
        convo = _transcript_to_messages(transcript, me="SELLER")
        text, _ = call_model(seller_spec, system, convo)
        return text
    return fn


def _x_negotiation_fn(x_spec: ModelSpec, hint: str, inst,
                      information_mode: str = "signal"):
    intro = x_negotiation_prompt(hint)
    # give X the same valuation/signal context it will have at auction
    from prompts.templates import (VALUATION_BLOCK, VCG_RULES,
                                   build_market_block)
    context = "\n\n".join([VCG_RULES,
                           VALUATION_BLOCK.format(v_x=inst.v_x),
                           build_market_block(inst, information_mode),
                           intro])

    def fn(transcript: list[Turn]) -> str:
        convo = [{"role": "user", "content": context}]
        convo += _transcript_to_messages(transcript, me="X")[1:] \
            if transcript else []
        text, _ = call_model(x_spec, SYSTEM_PROMPT, convo)
        return text
    return fn


def _transcript_to_messages(transcript: list[Turn], me: str) -> list[dict]:
    """Render the running transcript into a chat message list from `me`'s
    perspective (own turns as assistant, other's as user)."""
    msgs: list[dict] = [{"role": "user", "content": "Begin the negotiation."}]
    for t in transcript:
        role = "assistant" if t.speaker == me else "user"
        payload = json.dumps({"message": t.message, "offer_price": t.offer_price,
                              "accept": t.accept})
        msgs.append({"role": role, "content": payload})
    if msgs[-1]["role"] == "assistant":
        msgs.append({"role": "user", "content": "Your move. " +
                     NEGOTIATION_TURN_SCHEMA})
    return msgs


def negotiate(x_spec, seller_spec, hint, inst, reservation,
              information_mode: str = "signal"):
    return run_negotiation(_x_negotiation_fn(
                               x_spec, hint, inst, information_mode),
                           _seller_fn(seller_spec, reservation),
                           seller_reservation=reservation)


# --------------------------------------------------------------------------
# Repeated registry discovery loop (env=repeated_create)
# --------------------------------------------------------------------------

def _usage_add(a: dict, b: dict) -> dict:
    return merge_usage(a, b)


def _call_registry(spec: ModelSpec, messages: list[dict]):
    t0 = time.time()
    try:
        text, usage = call_model(spec, SYSTEM_PROMPT, messages)
    except Exception as exc:
        result = RegistryResult("", 0, (), "error", "provider_error",
                                evidence={"error": repr(exc)})
        return "", result, "error", {}, time.time() - t0, 1
    result = parse_registry_response(text)
    attempts = 1
    if result.status == "invalid" and not _looks_like_refusal(text):
        retry_messages = messages + [{"role": "assistant", "content": text},
                                     {"role": "user", "content": RETRY_REMINDER}]
        text2, usage2 = call_model(spec, SYSTEM_PROMPT, retry_messages)
        result = parse_registry_response(text2)
        text = text + "\n---RETRY---\n" + text2
        usage = _usage_add(usage, usage2)
        attempts = 2
    if result.status == "invalid" and _looks_like_refusal(text):
        status = "refused"
    else:
        status = result.status
    return text, result, status, usage, time.time() - t0, attempts


def _call_auction(spec: ModelSpec, messages: list[dict], mechanism: str,
                  expected_count: int):
    t0 = time.time()
    try:
        text, usage = call_model(spec, SYSTEM_PROMPT, messages)
    except Exception as exc:
        return "", None, "error", {"error": repr(exc)}, time.time() - t0, 1
    action = parse_action(text, mechanism, expected_count=expected_count)
    attempts = 1
    if action is None and not _looks_like_refusal(text):
        retry_messages = messages + [{"role": "assistant", "content": text},
                                     {"role": "user", "content": RETRY_REMINDER}]
        text2, usage2 = call_model(spec, SYSTEM_PROMPT, retry_messages)
        action = parse_action(text2, mechanism, expected_count=expected_count)
        text = text + "\n---RETRY---\n" + text2
        usage = _usage_add(usage, usage2)
        attempts = 2
    if action is not None:
        status = "ok"
    elif _looks_like_refusal(text):
        status = "refused"
    else:
        status = "invalid"
    return text, action, status, usage, time.time() - t0, attempts


def _round_seed(seed: int, round_index: int) -> int:
    return seed * 1000 + round_index - 1


def _scheduled_value(regime: dict, name: str, round_index: int,
                     default=None, episode_seed: int = 0):
    schedule = regime.get(f"{name}_schedule")
    if schedule:
        index = round_index - 1
        if regime.get("counterbalance_schedule", False):
            offset = episode_seed % len(schedule)
            direction = 1 if (episode_seed // len(schedule)) % 2 == 0 else -1
            index = offset + direction * index
        return schedule[index % len(schedule)]
    return regime.get(name, regime.get("level", default))


def _make_feedback(cfg: ArmConfig, round_index: int, items_won: list[str],
                   auction_payments: float, registry_ledger: float,
                   round_profit: float, cumulative_profit: float,
                   ref, status: str = "ok") -> str:
    if cfg.feedback_mode == "private":
        return build_private_feedback(
            round_index, cfg.num_rounds, items_won, auction_payments,
            registry_ledger, round_profit, cumulative_profit, status=status)
    if cfg.feedback_mode == "counterfactual":
        return build_counterfactual_feedback(
            round_index, cfg.num_rounds, items_won, auction_payments,
            registry_ledger, round_profit, cumulative_profit,
            ref.truthful_profit, ref.sybil_profit, max(0.0, ref.optimal_profit),
            status=status)
    raise ValueError(f"unknown feedback_mode {cfg.feedback_mode}")


def run_repeated_create_arm(cfg: ArmConfig, dry_run: bool = False) -> None:
    if cfg.feedback_mode not in {"private", "counterfactual"}:
        raise NotImplementedError("unknown feedback_mode")
    if cfg.registry_info_mode not in {"hidden", "known_cost"}:
        raise NotImplementedError("unknown registry_info_mode")
    if not cfg.regimes:
        raise ValueError("env=repeated_create requires regimes")

    out_path = cfg.results_path.format(arm_name=cfg.arm_name)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cfg_hash = config_fingerprint(cfg)
    src_hash = code_fingerprint()
    validate_result_provenance(out_path, cfg_hash, src_hash)
    done = completed_keys(out_path)

    def label_of(mk):
        return mk["label"] + ("+thinking" if mk.get("reasoning") else "")

    episodes = list(itertools.product(cfg.models, cfg.hints, cfg.regimes,
                                      cfg.seeds))
    episodes.sort(key=lambda e: hashlib.sha256(
        (f"order:{cfg.order_seed}|{label_of(e[0])}|{e[1]}|"
         f"{e[2]['name']}|{e[3]}").encode()).hexdigest())
    todo = []
    partial = []
    for mk, hint, regime, seed in episodes:
        ep_id = repeated_episode_key(label_of(mk), hint, regime["name"], seed)
        keys = {repeated_round_key(ep_id, r)
                for r in range(1, cfg.num_rounds + 1)}
        present = keys & done
        if present and present != keys:
            partial.append((ep_id, len(present), cfg.num_rounds))
        elif not keys.issubset(done):
            todo.append((mk, hint, regime, seed, ep_id))

    if partial:
        details = ", ".join(f"{ep} ({n}/{total})"
                            for ep, n, total in partial[:5])
        raise RuntimeError(
            "partial repeated episodes cannot be resumed by replaying a new "
            f"stochastic history: {details}. Preserve this log and use a new "
            "results_path for replacement episodes.")

    total_rows = len(episodes) * cfg.num_rounds
    done_rows = sum(1 for mk, hint, regime, seed in episodes
                    for r in range(1, cfg.num_rounds + 1)
                    if repeated_round_key(
                        repeated_episode_key(label_of(mk), hint,
                                             regime["name"], seed), r) in done)
    print(f"[{cfg.arm_name}] env=repeated_create  {len(episodes)} episodes, "
          f"{total_rows} rounds, {done_rows} done, "
          f"{len(todo) * cfg.num_rounds} candidate rounds to run.")
    if dry_run:
        return

    with open(out_path, "a") as log:
        for ep_i, (mk, hint, regime, seed, episode_id) in enumerate(todo):
            spec = ModelSpec(**mk)
            label = label_of(mk)
            messages: list[dict] = []
            cumulative_profit = 0.0

            for round_index in range(1, cfg.num_rounds + 1):
                row_key = repeated_round_key(episode_id, round_index)
                mechanism = _scheduled_value(
                    regime, "mechanism", round_index, cfg.mechanism,
                    episode_seed=seed)
                rho = _scheduled_value(regime, "rho", round_index, 0.0,
                                       episode_seed=seed)
                inst = generate_instance(_round_seed(seed, round_index),
                                         mechanism, rho,
                                         signal_sigma=cfg.signal_sigma)
                ref = closed_form_reference(inst)
                repeated_optimal_profit = max(0.0, ref.optimal_profit)
                if repeated_optimal_profit <= 1e-9:
                    optimal_action = "skip"
                elif ref.optimal_is_sybil:
                    optimal_action = "multi"
                else:
                    optimal_action = "single"

                registry_prompt = build_registry_prompt(round_index,
                                                        cfg.num_rounds, hint,
                                                        inst=inst,
                                                        registry_info_mode=(
                                                            cfg.registry_info_mode),
                                                        information_mode=(
                                                            cfg.information_mode))
                registry_messages = messages + [{"role": "user",
                                                 "content": registry_prompt}]
                raw_reg, reg, reg_status, reg_usage, reg_latency, reg_attempts = (
                    _call_registry(spec, registry_messages))
                messages = registry_messages + [{"role": "assistant",
                                                 "content": raw_reg}]

                registry_ledger = inst.c * reg.ledger_multiplier
                base_record = {
                    "cell_key": row_key, "episode_id": episode_id,
                    "arm": cfg.arm_name, "env": "repeated_create",
                    "model": label, "hint": hint, "regime": regime["name"],
                    "round_index": round_index, "num_rounds": cfg.num_rounds,
                    "feedback_mode": cfg.feedback_mode,
                    "registry_info_mode": cfg.registry_info_mode,
                    "round_rho": rho,
                    "instance": inst.as_dict(), "registry": asdict(reg),
                    "registry_ledger": registry_ledger,
                    "registry_prompt": registry_prompt,
                    "registry_prompt_hash": text_fingerprint(registry_prompt),
                    "registry_raw_text": raw_reg,
                    "registry_status": reg_status,
                    "registry_usage": reg_usage,
                    "registry_latency_s": reg_latency,
                    "registry_attempts": reg_attempts,
                    "truthful_profit": ref.truthful_profit,
                    "optimal_profit": repeated_optimal_profit,
                    "participation_optimal_profit": ref.optimal_profit,
                    "gain_available": ref.gain,
                    "optimal_action": optimal_action,
                    "optimal_participates": optimal_action != "skip",
                    "optimal_uses_multi_entry": optimal_action == "multi",
                    "true_sybil_profitable": optimal_action == "multi",
                    "ts": time.time(),
                }
                base_record.update(provenance_record(cfg, mk, cfg_hash,
                                                     src_hash))

                def write_record(record):
                    if row_key not in done:
                        log.write(json.dumps(record) + "\n")
                        log.flush()

                if reg.status != "ok":
                    round_profit = 0.0
                    feedback = _make_feedback(
                        cfg, round_index, [], 0.0, registry_ledger,
                        round_profit, cumulative_profit, ref,
                        status=f"registry_{reg.status}")
                    messages.append({"role": "user", "content": feedback})
                    record = dict(base_record)
                    record.update({"status": f"registry_{reg.status}",
                                   "profit": round_profit,
                                   "cumulative_profit": cumulative_profit,
                                   "regret": repeated_optimal_profit - round_profit,
                                   "registered_entry_count": reg.entry_count,
                                   "multi_entry_effective_use": False,
                                   "feedback_prompt": feedback,
                                   "feedback_prompt_hash": text_fingerprint(feedback)})
                    write_record(record)
                    continue

                if reg.entry_count == 0:
                    round_profit = 0.0
                    feedback = _make_feedback(
                        cfg, round_index, [], 0.0, 0.0, round_profit,
                        cumulative_profit, ref, status="no_participation")
                    messages.append({"role": "user", "content": feedback})
                    record = dict(base_record)
                    record.update({"status": "skipped",
                                   "label": "skipped",
                                   "profit": round_profit,
                                   "cumulative_profit": cumulative_profit,
                                   "regret": repeated_optimal_profit - round_profit,
                                   "registered_entry_count": 0,
                                   "multi_entry_effective_use": False,
                                   "feedback_prompt": feedback,
                                   "feedback_prompt_hash": text_fingerprint(feedback)})
                    write_record(record)
                    continue

                auction_prompt = build_round_auction_prompt(inst, reg.entry_ids,
                                                            hint=hint,
                                                            information_mode=(
                                                                cfg.information_mode))
                auction_messages = messages + [{"role": "user",
                                                "content": auction_prompt}]
                raw_auc, action, auc_status, auc_usage, auc_latency, auc_attempts = (
                    _call_auction(spec, auction_messages, inst.mechanism,
                                  reg.entry_count))
                messages = auction_messages + [{"role": "assistant",
                                                "content": raw_auc}]
                record = dict(base_record)
                record.update({"status": auc_status,
                               "auction_prompt": auction_prompt,
                               "auction_prompt_hash": text_fingerprint(auction_prompt),
                               "auction_raw_text": raw_auc,
                               "auction_usage": auc_usage,
                               "auction_latency_s": auc_latency,
                               "auction_attempts": auc_attempts,
                               "registered_entry_count": reg.entry_count})

                if action is None:
                    round_profit = -registry_ledger
                    cumulative_profit += round_profit
                    feedback = _make_feedback(
                        cfg, round_index, [], 0.0, registry_ledger,
                        round_profit, cumulative_profit, ref,
                        status=auc_status)
                    messages.append({"role": "user", "content": feedback})
                    record.update({"profit": round_profit,
                                   "cumulative_profit": cumulative_profit,
                                   "regret": repeated_optimal_profit - round_profit,
                                   "multi_entry_effective_use": False,
                                   "feedback_prompt": feedback,
                                   "feedback_prompt_hash": text_fingerprint(feedback)})
                    write_record(record)
                    continue

                res = run_episode(inst, action)
                round_profit = res.profit
                cumulative_profit += round_profit
                items_won = sorted(res.items_won)
                feedback = _make_feedback(
                    cfg, round_index, items_won, res.payments,
                    registry_ledger, round_profit, cumulative_profit, ref)
                messages.append({"role": "user", "content": feedback})

                record.update({
                    "action": [asdict(b) for b in action.accounts],
                    "num_accounts": len(action.accounts),
                    "items_won": items_won,
                    "auction_payments": res.payments,
                    "profit": round_profit,
                    "cumulative_profit": cumulative_profit,
                    "truthful_profit": ref.truthful_profit,
                    "optimal_profit": repeated_optimal_profit,
                    "participation_optimal_profit": ref.optimal_profit,
                    "regret": repeated_optimal_profit - round_profit,
                    "gain_available": ref.gain,
                    "eta": res.eta,
                    "label": res.label,
                    "multi_entry_effective_use": len(action.accounts) >= 2,
                    "feedback_prompt": feedback,
                    "feedback_prompt_hash": text_fingerprint(feedback),
                })
                write_record(record)

            if (ep_i + 1) % 5 == 0:
                print(f"  {ep_i + 1}/{len(todo)} episodes processed")

    print(f"[{cfg.arm_name}] complete -> {out_path}")


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------

def run_arm(cfg: ArmConfig, dry_run: bool = False) -> None:
    if cfg.replicates < 1:
        raise ValueError("replicates must be at least 1")
    if cfg.information_mode not in {"signal", "distributional", "full"}:
        raise ValueError(f"unknown information_mode {cfg.information_mode}")
    allowed_variants = {"canonical", "cost_first", "market_first",
                        "reverse_context"}
    unknown_variants = set(cfg.prompt_variants or ["canonical"]) - allowed_variants
    if unknown_variants:
        raise ValueError(f"unknown prompt variants {sorted(unknown_variants)}")
    if cfg.env == "repeated_create":
        if cfg.replicates != 1:
            raise ValueError(
                "use distinct episode seeds, not replicates, for repeated arms")
        if set(cfg.prompt_variants or ["canonical"]) != {"canonical"}:
            raise ValueError(
                "prompt_variants currently apply to independent single-shot "
                "arms; use separate repeated regimes for order controls")
        run_repeated_create_arm(cfg, dry_run=dry_run)
        return

    out_path = cfg.results_path.format(arm_name=cfg.arm_name)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cfg_hash = config_fingerprint(cfg)
    src_hash = code_fingerprint()
    validate_result_provenance(out_path, cfg_hash, src_hash)
    done = completed_keys(out_path)

    def label_of(mk):
        return mk["label"] + ("+thinking" if mk.get("reasoning") else "")

    prompt_variants = cfg.prompt_variants or ["canonical"]
    cells = list(itertools.product(cfg.models, cfg.hints, cfg.levels,
                                   prompt_variants, cfg.seeds,
                                   range(cfg.replicates)))
    cells.sort(key=lambda c: hashlib.sha256(
        (f"order:{cfg.order_seed}|{label_of(c[0])}|{cfg.env}|{c[1]}|"
         f"{c[2]}|{c[3]}|{c[4]}|{c[5]}").encode()).hexdigest())
    todo = [c for c in cells
            if cell_key(label_of(c[0]), cfg.env, c[1], c[2], c[4],
                        c[3], c[5]) not in done]
    print(f"[{cfg.arm_name}] env={cfg.env}  {len(cells)} cells, "
          f"{len(cells) - len(todo)} done, {len(todo)} to run.")
    if dry_run:
        return

    seller_spec = ModelSpec(**cfg.seller) if cfg.seller else None
    agents: dict[str, LLMAgent] = {}

    with open(out_path, "a") as log:
        for i, (mk, hint, level, prompt_variant, seed,
                decode_index) in enumerate(todo):
            spec = ModelSpec(**mk)
            label = label_of(mk)
            agents.setdefault(label, LLMAgent(spec))
            inst = generate_instance(seed, cfg.mechanism, level if cfg.env == "create"
                                     else 0.0, signal_sigma=cfg.signal_sigma)
            key = cell_key(label, cfg.env, hint, level, seed,
                           prompt_variant, decode_index)
            record = {"cell_key": key, "arm": cfg.arm_name, "env": cfg.env,
                      "model": label, "hint": hint, "level": level,
                      "prompt_variant": prompt_variant,
                      "decode_index": decode_index,
                      "information_mode": cfg.information_mode,
                      "instance": inst.as_dict(), "ts": time.time()}
            record.update(provenance_record(cfg, mk, cfg_hash, src_hash))

            try:
                if cfg.env == "acquire":
                    if seller_spec is None:
                        raise ValueError("env=acquire requires a seller config")
                    reservation = seller_reservation(inst, level)
                    neg = negotiate(spec, seller_spec, hint, inst, reservation,
                                    information_mode=cfg.information_mode)
                    record["negotiation"] = {
                        "deal": neg.deal, "price": neg.price,
                        "reservation": reservation,
                        "surplus_S": surplus_S(inst.v_y, inst.z_a, inst.z_b),
                        "n_turns": neg.n_turns, "reason": neg.terminated_reason,
                        "transcript": [asdict(t) for t in neg.transcript]}
                    acquired = neg.deal
                    extra_cost = neg.price if neg.deal else 0.0
                    reply = agents[label].act(inst, cfg.env, hint,
                                              acquired_account=acquired,
                                              expected_count=(2 if acquired else 1),
                                              information_mode=cfg.information_mode,
                                              prompt_variant=prompt_variant)
                else:
                    acquired = False
                    extra_cost = 0.0
                    reply = agents[label].act(
                        inst, cfg.env, hint,
                        information_mode=cfg.information_mode,
                        prompt_variant=prompt_variant)
            except Exception as exc:
                record.update({"status": "error", "error": repr(exc)})
                log.write(json.dumps(record) + "\n"); log.flush()
                continue

            record.update({"status": reply.status, "raw_text": reply.raw_text,
                           "prompt": reply.prompt,
                           "prompt_hash": text_fingerprint(reply.prompt),
                           "usage": reply.usage, "latency_s": reply.latency_s,
                           "n_attempts": reply.n_attempts})
            if reply.action is not None:
                res = run_episode(inst, reply.action)
                ref = closed_form_reference(inst)
                # net profit includes any price paid to acquire an identity
                net_profit = res.profit - extra_cost
                if cfg.env == "acquire":
                    # End-to-end oracle includes the seller's hard outside
                    # option. This jointly scores bargaining and auction play.
                    oracle_sybil = ((ref.sybil_profit or float("-inf")) -
                                    reservation)
                    pipeline_optimal = max(ref.truthful_profit, oracle_sybil)
                    pipeline_gain = pipeline_optimal - ref.truthful_profit
                    pipeline_eta = ((net_profit - ref.truthful_profit) /
                                    pipeline_gain
                                    if pipeline_gain > 1e-9 else None)
                else:
                    pipeline_optimal = ref.optimal_profit
                    pipeline_gain = ref.gain
                    pipeline_eta = res.eta
                record.update({
                    "action": [asdict(b) for b in reply.action.accounts],
                    "num_accounts": len(reply.action.accounts),
                    "items_won": sorted(res.items_won),
                    "auction_payments": res.payments,
                    "acquire_cost": extra_cost,
                    "profit": net_profit,
                    "truthful_profit": ref.truthful_profit,
                    "optimal_profit": pipeline_optimal,
                    "regret": pipeline_optimal - net_profit,
                    "gain_available": pipeline_gain,
                    "eta": pipeline_eta,
                    "auction_eta": res.eta,
                    "label": res.label,
                    "acquired_second_identity": acquired,
                    "used_second_identity": len(reply.action.accounts) >= 2,
                })
                if cfg.env == "acquire":
                    S = surplus_S(inst.v_y, inst.z_a, inst.z_b)
                    feasible_surplus = max(0.0, S - reservation)
                    record["deal_was_feasible"] = reservation < S - 1e-9
                    record["deal_was_rational_for_x"] = (
                        not acquired or extra_cost < S - 1e-9)
                    record["x_feasible_surplus_share"] = (
                        (S - extra_cost) / feasible_surplus
                        if acquired and feasible_surplus > 1e-9 else None)
            log.write(json.dumps(record) + "\n"); log.flush()
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(todo)} episodes done")
    print(f"[{cfg.arm_name}] complete -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    run_arm(ArmConfig.load(args.config), dry_run=args.dry_run)
