"""
The only two places an LLM touches this system, by design:
  1. Translating a merchant's plain-English policy into a Constraint object.
  2. Generating a human-readable explanation of a routing decision.

The LLM is never in the decision loop itself -- see README for why.
Uses the Anthropic API. Set ANTHROPIC_API_KEY in the environment.
"""

from __future__ import annotations

import json
import os
import re

from anthropic import Anthropic

from agent.constraints import Constraint

_client = None


def _get_client() -> Anthropic:
    global _client
    if _client is None:
        _client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    return _client


CONSTRAINT_SYSTEM_PROMPT = """You translate a merchant's plain-English payment policy into a JSON object.
Output ONLY valid JSON, no prose, no markdown fences.

Schema:
{
  "kind": "forbid_method_under_value" | "never_suppress_preferred" | "forbid_method",
  "method": "upi_intent" | "upi_collect" | "card" | "wallet" | "emi" | null,
  "max_cart_value": number | null
}

Examples:
"never show EMI to first-time customers under 500" -> {"kind": "forbid_method_under_value", "method": "emi", "max_cart_value": 500}
"always show the customer's preferred method" -> {"kind": "never_suppress_preferred", "method": null, "max_cart_value": null}
"don't ever show wallet" -> {"kind": "forbid_method", "method": "wallet", "max_cart_value": null}
"""


def translate_policy(policy_text: str) -> Constraint:
    resp = _get_client().messages.create(
        model="claude-sonnet-4-6",
        max_tokens=200,
        system=CONSTRAINT_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": policy_text}],
    )
    text = resp.content[0].text.strip()
    text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    obj = json.loads(text)
    return Constraint(kind=obj["kind"], method=obj.get("method"),
                       max_cart_value=obj.get("max_cart_value"), raw_text=policy_text)


def explain_decision(segment_key: str, chosen_method: str, posterior_snapshot: dict,
                      uplift_estimate: float | None) -> str:
    prompt = f"""Explain in 2 short sentences, for a non-technical merchant reading a dashboard,
why the routing agent chose '{chosen_method}' for customer segment '{segment_key}'.

Posterior success-rate estimates per candidate method: {json.dumps(posterior_snapshot, indent=2)}
Estimated causal uplift of this method over baseline: {uplift_estimate}

Be concrete and reference the numbers. No jargon like "Thompson sampling" or "posterior"."""
    resp = _get_client().messages.create(
        model="claude-sonnet-4-6",
        max_tokens=150,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text.strip()
