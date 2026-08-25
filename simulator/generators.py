"""
Synthetic checkout-session generator with hidden ground-truth success
probabilities per (segment x payment method).

Why this exists: the whole point of the demo is to prove the bandit
+ uplift model recover a policy that matches ground truth. So the
"true" probabilities live only here, and every downstream component
(bandit, uplift model, agent) never sees them directly -- it only
sees observed outcomes, exactly like a real production system would.
"""

import random
import uuid
from dataclasses import dataclass, field
from typing import Literal

Method = Literal["upi_intent", "upi_collect", "card", "wallet", "emi"]
METHODS: list[Method] = ["upi_intent", "upi_collect", "card", "wallet", "emi"]

NetworkQuality = Literal["good", "average", "poor"]
DeviceType = Literal["android_low", "android_high", "ios"]


@dataclass
class Segment:
    device_type: DeviceType
    network_quality: NetworkQuality
    city_tier: int  # 1, 2, or 3


# ---------------------------------------------------------------------------
# Ground truth: base success probability per method, then modifiers per
# segment attribute. This is deliberately hand-authored so we can later
# check "did the bandit learn something close to this?"
# ---------------------------------------------------------------------------

BASE_SUCCESS = {
    "upi_intent": 0.88,
    "upi_collect": 0.76,
    "card": 0.78,
    "wallet": 0.80,
    "emi": 0.66,  # lower base -- more friction, more drop-off
}

# Multiplicative modifiers. This is where the actual signal lives -- and
# it's tuned so that no single method dominates every segment, which is
# what gives the bandit real room to beat a static "always show card"
# policy. UPI intent is fastest when the network is good, but the same
# app-switch that makes it fast makes it brittle when the network is bad.
NETWORK_MODIFIER = {
    "good":    {"upi_intent": 1.05, "upi_collect": 1.00, "card": 0.95, "wallet": 1.00, "emi": 1.00},
    "average": {"upi_intent": 0.90, "upi_collect": 0.97, "card": 0.97, "wallet": 0.95, "emi": 0.97},
    "poor":    {"upi_intent": 0.62, "upi_collect": 0.88, "card": 0.98, "wallet": 0.88, "emi": 0.95},
    # ^ poor network hurts UPI intent (app-switch heavy) far more than card
}

DEVICE_MODIFIER = {
    "android_low":  {"upi_intent": 0.88, "upi_collect": 0.95, "card": 0.90, "wallet": 0.92, "emi": 0.88},
    "android_high": {"upi_intent": 1.02, "upi_collect": 1.00, "card": 1.00, "wallet": 1.00, "emi": 1.00},
    "ios":          {"upi_intent": 0.98, "upi_collect": 0.88, "card": 1.06, "wallet": 0.96, "emi": 1.02},
}

CITY_TIER_MODIFIER = {
    1: {"emi": 1.10, "card": 1.03},   # tier-1: higher AOV familiarity with EMI and cards
    2: {"emi": 1.00, "card": 1.00},
    3: {"emi": 0.78, "upi_collect": 1.08, "card": 0.92},  # tier-3 more comfortable with collect flows
}


def true_success_prob(segment: Segment, method: Method) -> float:
    p = BASE_SUCCESS[method]
    p *= NETWORK_MODIFIER[segment.network_quality][method]
    p *= DEVICE_MODIFIER[segment.device_type][method]
    p *= CITY_TIER_MODIFIER[segment.city_tier].get(method, 1.0)
    return max(0.02, min(0.98, p))


def eligible_methods(segment: Segment, cart_value: float) -> list[Method]:
    """Not every method is available to every customer -- this is what
    makes naive observational comparison confounded (eligibility isn't
    randomized), which is exactly why Idea 1 needs the uplift correction."""
    methods = ["upi_intent", "upi_collect", "card"]
    if cart_value >= 300:
        methods.append("wallet")
    if cart_value >= 1500:
        methods.append("emi")
    return methods


def sample_segment(rng: random.Random) -> Segment:
    return Segment(
        device_type=rng.choices(["android_low", "android_high", "ios"], weights=[0.45, 0.35, 0.20])[0],
        network_quality=rng.choices(["good", "average", "poor"], weights=[0.5, 0.35, 0.15])[0],
        city_tier=rng.choices([1, 2, 3], weights=[0.4, 0.35, 0.25])[0],
    )


@dataclass
class Session:
    session_id: str
    segment: Segment
    cart_value: float
    eligible: list[Method]


def generate_sessions(n: int, seed: int = 42) -> list[Session]:
    rng = random.Random(seed)
    sessions = []
    for _ in range(n):
        segment = sample_segment(rng)
        cart_value = round(rng.lognormvariate(6.0, 0.8), 2)  # skewed, INR-ish
        sessions.append(Session(
            session_id=str(uuid.uuid4()),
            segment=segment,
            cart_value=cart_value,
            eligible=eligible_methods(segment, cart_value),
        ))
    return sessions


def simulate_outcome(segment: Segment, method: Method, rng: random.Random) -> bool:
    """Draw a Bernoulli outcome from the hidden ground-truth probability."""
    p = true_success_prob(segment, method)
    return rng.random() < p
