import random
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bandit.thompson_sampling import ThompsonSamplingBandit
from agent.constraints import ConstraintLayer, Constraint
from agent.orchestrator import CheckoutRouteAgent
from simulator.generators import generate_sessions, simulate_outcome, Segment, true_success_prob


def test_bandit_learns_better_arm():
    """A bandit repeatedly shown a fixed, clearly-better arm should end
    up with a higher posterior mean for it."""
    bandit = ThompsonSamplingBandit(seed=0)
    rng = random.Random(1)
    for _ in range(500):
        bandit.update("seg_a", "good_arm", 1.0 if rng.random() < 0.9 else 0.0)
        bandit.update("seg_a", "bad_arm", 1.0 if rng.random() < 0.3 else 0.0)
    means = bandit.posterior_means("seg_a")
    assert means["good_arm"] > means["bad_arm"]


def test_constraint_forbids_emi_under_threshold():
    layer = ConstraintLayer()
    layer.add(Constraint(kind="forbid_method_under_value", method="emi", max_cart_value=500))
    allowed = layer.filter_eligible(["card", "emi", "upi_intent"], cart_value=300, preferred_method=None)
    assert "emi" not in allowed
    allowed_ok = layer.filter_eligible(["card", "emi", "upi_intent"], cart_value=2000, preferred_method=None)
    assert "emi" in allowed_ok


def test_constraint_never_violated_by_agent():
    bandit = ThompsonSamplingBandit(seed=2)
    constraints = ConstraintLayer()
    constraints.add(Constraint(kind="forbid_method_under_value", method="emi", max_cart_value=500))
    agent = CheckoutRouteAgent(bandit, constraints)

    sessions = generate_sessions(1000, seed=2)
    rng = random.Random(3)
    violations = 0
    for s in sessions:
        d = agent.decide(s)
        if d.chosen_method == "emi" and s.cart_value < 500:
            violations += 1
        outcome = simulate_outcome(s.segment, d.chosen_method, rng)
        agent.learn(s, d, outcome)
    assert violations == 0


def test_eligible_methods_respect_cart_value():
    from simulator.generators import eligible_methods
    small = eligible_methods(Segment("ios", "good", 1), cart_value=100)
    big = eligible_methods(Segment("ios", "good", 1), cart_value=5000)
    assert "emi" not in small
    assert "emi" in big


def test_ground_truth_prob_bounded():
    seg = Segment("android_low", "poor", 3)
    for method in ["upi_intent", "upi_collect", "card", "wallet", "emi"]:
        p = true_success_prob(seg, method)
        assert 0.0 < p < 1.0
