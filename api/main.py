"""
Mocked Razorpay Checkout API + agent decision endpoint + live dashboard feed.
Run: uvicorn api.main:app --reload
"""

from __future__ import annotations

import random
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from bandit.thompson_sampling import ThompsonSamplingBandit
from agent.constraints import ConstraintLayer, Constraint
from agent.orchestrator import CheckoutRouteAgent, segment_key
from simulator.generators import Segment, Session, simulate_outcome, eligible_methods
import uuid

app = FastAPI(title="Checkout Route Optimizer")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

bandit = ThompsonSamplingBandit(seed=1)
constraints = ConstraintLayer()
agent = CheckoutRouteAgent(bandit, constraints)
rng = random.Random(123)

recent_decisions: list[dict] = []  # ring buffer for the dashboard feed


class CheckoutRequest(BaseModel):
    device_type: str
    network_quality: str
    city_tier: int
    cart_value: float
    preferred_method: Optional[str] = None


class PolicyRequest(BaseModel):
    text: str


@app.post("/checkout/route")
def route_checkout(req: CheckoutRequest):
    segment = Segment(req.device_type, req.network_quality, req.city_tier)  # type: ignore
    session = Session(
        session_id=str(uuid.uuid4()),
        segment=segment,
        cart_value=req.cart_value,
        eligible=eligible_methods(segment, req.cart_value),
    )
    decision = agent.decide(session, preferred_method=req.preferred_method)
    outcome = simulate_outcome(segment, decision.chosen_method, rng)
    agent.learn(session, decision, outcome)

    record = {
        "session_id": session.session_id,
        "segment": segment_key(session),
        "chosen_method": decision.chosen_method,
        "cart_value": req.cart_value,
        "success": outcome,
        "posterior_snapshot": decision.posterior_snapshot,
        "requires_approval": decision.requires_approval,
    }
    recent_decisions.append(record)
    if len(recent_decisions) > 200:
        recent_decisions.pop(0)
    return record


@app.get("/dashboard/feed")
def feed(limit: int = 50):
    return recent_decisions[-limit:]


@app.get("/dashboard/posteriors/{segment}")
def posteriors(segment: str):
    return bandit.posterior_means(segment)


@app.post("/policy/add")
def add_policy(req: PolicyRequest):
    """Translate a plain-English merchant policy into a hard constraint.
    Uses the LLM helper in agent/llm_tools.py (requires ANTHROPIC_API_KEY)."""
    from agent.llm_tools import translate_policy
    constraint = translate_policy(req.text)
    constraints.add(constraint)
    return {"added": constraint.__dict__}


@app.get("/health")
def health():
    return {"status": "ok", "decisions_logged": len(agent.decision_log)}
