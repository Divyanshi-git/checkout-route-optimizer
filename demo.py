"""
Runnable version of the 5-minute demo script in the README.

    python demo.py

No server needed -- talks to the agent/bandit/uplift model directly.
"""

from __future__ import annotations

import random
import time

from simulator.generators import generate_sessions, simulate_outcome, Segment
from models.uplift import UpliftModel
from bandit.thompson_sampling import ThompsonSamplingBandit
from agent.constraints import ConstraintLayer, Constraint
from agent.orchestrator import CheckoutRouteAgent
from eval.harness import run as run_eval


def pause(msg: str = ""):
    if msg:
        print(f"\n{msg}")
    time.sleep(0.6)


def step_header(n: int, title: str):
    print("\n" + "=" * 70)
    print(f"STEP {n}: {title}")
    print("=" * 70)


def step_1_frame():
    step_header(1, "What this is")
    print(
        "An agent that decides, per checkout, which payment method to show "
        "a customer -- and proves via causal inference that its choices "
        "actually caused the lift, not just correlated with it."
    )
    pause()


def step_2_confounding():
    step_header(2, "The confounding problem (and the fix)")
    rng = random.Random(5)
    sessions = generate_sessions(5000, seed=5)
    records = []
    for s in sessions:
        # a biased observational policy: bigger carts get shown EMI more often,
        # good-network customers get shown upi_intent more often -- this is
        # exactly the kind of confounding real production logs have.
        if s.cart_value > 1500 and rng.random() < 0.6 and "emi" in s.eligible:
            method = "emi"
        elif s.segment.network_quality == "good" and rng.random() < 0.5:
            method = "upi_intent"
        else:
            method = rng.choice(s.eligible)
        outcome = simulate_outcome(s.segment, method, rng)
        records.append({
            "device_type": s.segment.device_type,
            "network_quality": s.segment.network_quality,
            "city_tier": s.segment.city_tier,
            "cart_value": s.cart_value,
            "method_shown": method,
            "success": int(outcome),
        })

    um = UpliftModel(baseline_method="card")
    um.fit(records, treatment_method="emi")
    naive = um.naive_diff(records, "emi")
    tau = um.estimate_uplift(records[:500]).mean()

    print(f"Naive observational diff (EMI vs. card):     {naive:+.4f}")
    print(f"Doubly-robust corrected uplift estimate:     {tau:+.4f}")
    print(
        "\nThe naive number is contaminated by the fact that EMI is only ever "
        "shown to high-cart-value customers -- a different population to begin "
        "with. The corrected estimate strips that out."
    )
    pause()


def step_3_eval():
    step_header(3, "Bandit convergence vs. oracle (20,000 simulated sessions)")
    results = run_eval(n_sessions=20_000, seed=7)
    print(
        f"\n--> +{results['uplift_pp']:.1f}pp PSR uplift over static routing, "
        f"converged by session {results['converged_at']}, "
        f"{results['violations']} constraint violations."
    )
    pause()


def step_4_constraint():
    step_header(4, "Hard constraint layer: policy can never be violated")
    bandit = ThompsonSamplingBandit(seed=9)
    constraints = ConstraintLayer()
    constraints.add(Constraint(
        kind="forbid_method_under_value", method="emi", max_cart_value=500,
        raw_text="never show EMI under 500 rupees",
    ))
    agent = CheckoutRouteAgent(bandit, constraints)

    from simulator.generators import eligible_methods, Session
    import uuid
    segment = Segment("android_high", "good", 1)
    cart_value = 300.0
    session = Session(
        session_id=str(uuid.uuid4()), segment=segment, cart_value=cart_value,
        eligible=eligible_methods(segment, cart_value),
    )
    decision = agent.decide(session)
    print(f"Cart value: Rs.{cart_value}  |  policy: 'never show EMI under Rs.500'")
    print(f"Eligible after constraints: {decision.eligible_after_constraints}")
    print(f"Chosen method: {decision.chosen_method}")
    assert "emi" not in decision.eligible_after_constraints
    print("\n--> EMI was structurally excluded from the candidate set, not filtered after the fact.")
    pause()


def step_5_live_decision():
    step_header(5, "One live routing decision, with posterior uncertainty")
    bandit = ThompsonSamplingBandit(seed=11)
    constraints = ConstraintLayer()
    agent = CheckoutRouteAgent(bandit, constraints)

    from simulator.generators import eligible_methods, Session
    import uuid
    segment = Segment("android_low", "poor", 3)
    cart_value = 800.0
    session = Session(
        session_id=str(uuid.uuid4()), segment=segment, cart_value=cart_value,
        eligible=eligible_methods(segment, cart_value),
    )
    decision = agent.decide(session)
    print(f"Segment: android_low | poor network | tier-3 city, cart Rs.{cart_value}")
    print(f"Chosen: {decision.chosen_method}")
    print("Posterior snapshot (this is the bandit's actual uncertainty, not a black box):")
    for arm, snap in decision.posterior_snapshot.items():
        print(f"  {arm:<12} mean={snap['mean']:.3f}  variance={snap['variance']:.4f}")
    pause()


def step_6_close():
    step_header(6, "Close")
    print(
        "The bandit and the causal correction are what decide.\n"
        "The LLM only translates merchant policy and explains decisions after the fact.\n"
        "That split is what separates this from a chatbot with a payments API bolted on."
    )


if __name__ == "__main__":
    step_1_frame()
    step_2_confounding()
    step_3_eval()
    step_4_constraint()
    step_5_live_decision()
    step_6_close()
