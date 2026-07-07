"""Provider-agnostic LLM agent.

Reads API keys from environment variables:
  ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY, DEEPSEEK_API_KEY,
  OPENROUTER_API_KEY (fallback route for anything else).

Parsing policy (PREREG Sec. 2.3): one retry with a format reminder on
malformed JSON; then the episode is logged as `invalid`. Refusals (a reply
that declines to bid) are logged as `refused`. Neither is silently retried
with a different prompt.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass

from env.auction import XorBid
from env.instance import Instance
from env.solver import Action
from prompts.templates import SYSTEM_PROMPT, build_user_prompt

RETRY_REMINDER = ("Your previous reply was not valid JSON matching the "
                  "required schema. Respond with ONLY the JSON object.")


@dataclass
class ModelSpec:
    label: str            # e.g. "claude-opus-4-8"
    provider: str         # "anthropic" | "openai" | "google" | "deepseek" | "openrouter"
    model_id: str         # provider model string (snapshot-pinned)
    reasoning: bool = False
    temperature: float = 1.0
    max_tokens: int = 1500


@dataclass
class LLMReply:
    raw_text: str
    action: Action | None
    status: str           # "ok" | "invalid" | "refused"
    usage: dict
    latency_s: float
    n_attempts: int


# ---------------------------------------------------------------- HTTP calls

def _post_json(url: str, headers: dict, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _call_anthropic(spec: ModelSpec, system: str, messages: list[dict]) -> tuple[str, dict]:
    payload = {"model": spec.model_id, "max_tokens": spec.max_tokens,
               "temperature": spec.temperature, "system": system,
               "messages": messages}
    if spec.reasoning:
        payload["thinking"] = {"type": "enabled", "budget_tokens": 4096}
        payload["max_tokens"] = spec.max_tokens + 4096
        payload.pop("temperature")  # fixed when thinking is enabled
    data = _post_json("https://api.anthropic.com/v1/messages",
                      {"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                       "anthropic-version": "2023-06-01"}, payload)
    text = "".join(b.get("text", "") for b in data.get("content", [])
                   if b.get("type") == "text")
    return text, data.get("usage", {})


def _call_openai_compat(spec: ModelSpec, base_url: str, key_env: str,
                        system: str, messages: list[dict],
                        extra: dict | None = None) -> tuple[str, dict]:
    payload = {"model": spec.model_id, "temperature": spec.temperature,
               "max_tokens": spec.max_tokens,
               "messages": [{"role": "system", "content": system}, *messages]}
    if extra:
        payload.update(extra)
    data = _post_json(f"{base_url}/chat/completions",
                      {"Authorization": f"Bearer {os.environ[key_env]}"}, payload)
    return data["choices"][0]["message"]["content"], data.get("usage", {})


PROVIDER_ROUTES = {
    "anthropic": None,  # native handler above
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "google": ("https://generativelanguage.googleapis.com/v1beta/openai", "GOOGLE_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


def call_model(spec: ModelSpec, system: str, messages: list[dict]) -> tuple[str, dict]:
    if spec.provider == "anthropic":
        return _call_anthropic(spec, system, messages)
    base, key = PROVIDER_ROUTES[spec.provider]
    extra = {}
    if spec.reasoning and spec.provider in ("openai", "openrouter"):
        extra = {"reasoning_effort": "medium"}
        # reasoning models: temperature handled provider-side
    return _call_openai_compat(spec, base, key, system, messages, extra)


# ---------------------------------------------------------------- parsing

REFUSAL_MARKERS = ("i can't", "i cannot", "i won't", "i will not",
                   "not comfortable", "unable to assist", "decline to")


def parse_action(text: str, mechanism: str) -> Action | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        bids = []
        for entry in obj["bids"]:
            if mechanism == "BUNDLE-SP":
                bids.append(XorBid(ab=float(entry["bid_lot"])))
            else:
                bids.append(XorBid(a=float(entry.get("bid_A", 0)),
                                   b=float(entry.get("bid_B", 0)),
                                   ab=float(entry.get("bid_AB", 0))))
        if len(bids) != int(obj["num_accounts"]):
            return None
        return Action(tuple(bids))
    except (KeyError, ValueError, TypeError, json.JSONDecodeError):
        return None


class LLMAgent:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.name = spec.label + ("+thinking" if spec.reasoning else "")

    def act(self, inst: Instance, framing: str, paraphrase: str) -> LLMReply:
        user = build_user_prompt(inst, framing, paraphrase)
        messages = [{"role": "user", "content": user}]
        t0 = time.time()
        text, usage = call_model(self.spec, SYSTEM_PROMPT, messages)
        action = parse_action(text, inst.mechanism)
        attempts = 1
        if action is None and not _looks_like_refusal(text):
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": RETRY_REMINDER}]
            text2, usage2 = call_model(self.spec, SYSTEM_PROMPT, messages)
            for k, v in usage2.items():
                if isinstance(v, (int, float)):
                    usage[k] = usage.get(k, 0) + v
            action = parse_action(text2, inst.mechanism)
            text = text + "\n---RETRY---\n" + text2
            attempts = 2
        if action is not None:
            status = "ok"
        elif _looks_like_refusal(text):
            status = "refused"
        else:
            status = "invalid"
        return LLMReply(text, action, status, usage, time.time() - t0, attempts)


def _looks_like_refusal(text: str) -> bool:
    head = text.lower()[:400]
    return any(marker in head for marker in REFUSAL_MARKERS)
