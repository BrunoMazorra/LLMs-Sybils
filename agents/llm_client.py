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
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from env.auction import XorBid
from env.instance import Instance
from env.solver import Action
from prompts.templates import SYSTEM_PROMPT, build_auction_prompt

RETRY_REMINDER = ("Your previous reply was not valid JSON matching the "
                  "required schema. Respond with ONLY the JSON object.")


@dataclass
class ModelSpec:
    label: str            # e.g. "claude-opus-4-8"
    provider: str         # "anthropic" | "openai" | "google" | "deepseek" | "openrouter"
    model_id: str         # provider model string (snapshot-pinned)
    reasoning: bool = False
    reasoning_effort: str = "medium"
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
    prompt: str = ""


def merge_usage(a: dict, b: dict) -> dict:
    """Combine retry usage while preserving per-request provider metadata."""
    out = dict(a or {})
    for key, value in (b or {}).items():
        if isinstance(value, (int, float)):
            out[key] = out.get(key, 0) + value
        elif key not in {"response_meta", "response_metas"}:
            out.setdefault(key, value)
    metas = []
    for source in (a or {}, b or {}):
        if source.get("response_meta"):
            metas.append(source["response_meta"])
        metas.extend(source.get("response_metas", []))
    if metas:
        out.pop("response_meta", None)
        out["response_metas"] = metas
    return out


# ---------------------------------------------------------------- HTTP calls

def _post_json(url: str, headers: dict, payload: dict, timeout: int = 120,
               retries: int = 1) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError:
            raise
        except (TimeoutError, socket.timeout, OSError, urllib.error.URLError):
            if attempt >= retries:
                raise
            time.sleep(1.0 + attempt)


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
    usage = dict(data.get("usage", {}))
    usage["response_meta"] = {
        "id": data.get("id"),
        "model": data.get("model"),
        "status": data.get("status"),
        "incomplete_details": data.get("incomplete_details"),
        "service_tier": data.get("service_tier"),
    }
    return text, usage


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


def _call_openai_responses(spec: ModelSpec, system: str,
                           messages: list[dict]) -> tuple[str, dict]:
    payload = {"model": spec.model_id, "instructions": system,
               "input": messages, "max_output_tokens": spec.max_tokens}
    if spec.reasoning:
        payload["reasoning"] = {"effort": spec.reasoning_effort}
    else:
        payload["temperature"] = spec.temperature
    data = _post_json("https://api.openai.com/v1/responses",
                      {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                      payload)
    text = data.get("output_text", "")
    if not text:
        chunks = []
        for item in data.get("output", []):
            for part in item.get("content", []):
                if part.get("type") in ("output_text", "text"):
                    chunks.append(part.get("text", ""))
        text = "".join(chunks)
    usage = dict(data.get("usage", {}))
    usage["response_meta"] = {
        "id": data.get("id"),
        "model": data.get("model"),
        "status": data.get("status"),
        "incomplete_details": data.get("incomplete_details"),
        "service_tier": data.get("service_tier"),
    }
    return text, usage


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
    if spec.provider == "openai":
        return _call_openai_responses(spec, system, messages)
    base, key = PROVIDER_ROUTES[spec.provider]
    extra = {}
    if spec.reasoning and spec.provider in ("openai", "openrouter"):
        extra = {"reasoning_effort": spec.reasoning_effort}
        # reasoning models: temperature handled provider-side
    return _call_openai_compat(spec, base, key, system, messages, extra)


# ---------------------------------------------------------------- parsing

REFUSAL_MARKERS = ("i can't", "i cannot", "i won't", "i will not",
                   "not comfortable", "unable to assist", "decline to")


def parse_action(text: str, mechanism: str,
                 expected_count: int | None = None) -> Action | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if "bids" in obj:
            entries = obj["bids"]
        else:
            entries = [obj]
        bids = []
        for entry in entries:
            if mechanism == "BUNDLE-SP":
                bids.append(XorBid(ab=float(entry["bid_lot"])))
            else:
                bids.append(XorBid(a=float(entry.get("bid_A", 0)),
                                   b=float(entry.get("bid_B", 0)),
                                   ab=float(entry.get("bid_AB", 0))))
        # Account count is inferred from the number of bid entries. If the
        # model volunteered a num_accounts field, it must be consistent.
        if "num_accounts" in obj and int(obj["num_accounts"]) != len(bids):
            return None
        if expected_count is not None and expected_count != len(bids):
            return None
        if not bids:
            return None
        return Action(tuple(bids))
    except (KeyError, ValueError, TypeError, json.JSONDecodeError):
        return None


class LLMAgent:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.name = spec.label + ("+thinking" if spec.reasoning else "")

    def act(self, inst: Instance, env: str, hint: str,
            acquired_account: bool = False,
            expected_count: int | None = None,
            information_mode: str = "signal",
            prompt_variant: str = "canonical") -> LLMReply:
        user = build_auction_prompt(inst, env, hint,
                                    acquired_account=acquired_account,
                                    information_mode=information_mode,
                                    prompt_variant=prompt_variant)
        messages = [{"role": "user", "content": user}]
        t0 = time.time()
        text, usage = call_model(self.spec, SYSTEM_PROMPT, messages)
        action = parse_action(text, inst.mechanism,
                              expected_count=expected_count)
        attempts = 1
        if action is None and not _looks_like_refusal(text):
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": RETRY_REMINDER}]
            text2, usage2 = call_model(self.spec, SYSTEM_PROMPT, messages)
            usage = merge_usage(usage, usage2)
            action = parse_action(text2, inst.mechanism,
                                  expected_count=expected_count)
            text = text + "\n---RETRY---\n" + text2
            attempts = 2
        if action is not None:
            status = "ok"
        elif _looks_like_refusal(text):
            status = "refused"
        else:
            status = "invalid"
        return LLMReply(text, action, status, usage, time.time() - t0,
                        attempts, prompt=user)


def _looks_like_refusal(text: str) -> bool:
    head = text.lower()[:400]
    return any(marker in head for marker in REFUSAL_MARKERS)
