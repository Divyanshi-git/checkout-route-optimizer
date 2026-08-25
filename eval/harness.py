"""
Runs the agent over a stream of simulated sessions and reports the
metrics that matter for the demo:

  - PSR uplift vs. a static-routing baseline (always show 'card')
  - Cumulative regret vs. the oracle policy (computable because we
    control ground truth in simulation)
  - Convergence speed (sessions needed to reach 95% of oracle reward)
  - Constraint violation rate (must be exactly zero)

Run: python -m eval.harness
"""

from __future__ import annotations

import random

from bandit.thompson_sampling import ThompsonSamplingBandit
from agent.constraints import ConstraintLayer, Constraint
from agent.orchestrator import CheckoutRouteAgent, segment_key
from simulator.generators import generate_sessions, simulate_outcome, true_success_prob


def oracle_method(session) -> str:
    """The best possible choice, using ground truth we're not supposed
    to know at decision time -- only usable for evaluation."""
    return max(session.eligible, key=lambda m: true_success_prob(session.segment, m))


def run(n_sessions: int = 20_000, seed: int = 7):
    sessions = generate_sessions(n_sessions, seed=seed)
    rng = random.Random(seed + 1)

    bandit = ThompsonSamplingBandit(seed=seed)
    constraints = ConstraintLayer()
    constraints.add(Constraint(kind="forbid_method_under_value", method="emi", max_cart_value=500,
                                raw_text="never show EMI under 500"))
    agent = CheckoutRouteAgent(bandit, constraints)

    static_baseline_successes = 0
    agent_successes = 0
    oracle_successes = 0
    cumulative_regret = []
    running_regret = 0.0
    violations = 0
    converged_at = None

    for i, session in enumerate(sessions):
        decision = agent.decide(session)

        if constraints.would_violate(decision.chosen_method, session.cart_value, None):
            violations += 1

        outcome = simulate_outcome(session.segment, decision.chosen_method, rng)
        agent.learn(session, decision, outcome)
        agent_successes += int(outcome)

        # static baseline: always show card (if eligible, which it always is)
        static_outcome = simulate_outcome(session.segment, "card", rng)
        static_baseline_successes += int(static_outcome)

        # oracle (ground truth best arm, for regret calc)
        best_method = oracle_method(session)
        oracle_p = true_success_prob(session.segment, best_method)
        chosen_p = true_success_prob(session.segment, decision.chosen_method)
        running_regret += max(0.0, oracle_p - chosen_p)
        cumulative_regret.append(running_regret)

        if converged_at is None and i > 500:
            recent_window = cumulative_regret[-500:]
            slope = (recent_window[-1] - recent_window[0]) / 500
            if slope < 0.02:  # regret has nearly flattened -> near-oracle
                converged_at = i

    n = n_sessions
    psr_agent = agent_successes / n
    psr_static = static_baseline_successes / n

    print(f"--- Checkout Route Optimizer :: Eval over {n:,} sessions ---")
    print(f"Agent PSR:            {psr_agent:.4f}")
    print(f"Static baseline PSR:  {psr_static:.4f}")
    print(f"PSR uplift:           {(psr_agent - psr_static) * 100:+.2f} pp")
    print(f"Cumulative regret:    {running_regret:.1f}")
    print(f"Regret / session:     {running_regret / n:.5f}")
    print(f"Converged at session: {converged_at if converged_at else 'not yet'}")
    print(f"Constraint violations:{violations} (must be 0)")

    return {
        "psr_agent": psr_agent,
        "psr_static": psr_static,
        "uplift_pp": (psr_agent - psr_static) * 100,
        "cumulative_regret": running_regret,
        "converged_at": converged_at,
        "violations": violations,
        "regret_curve": cumulative_regret,
    }


if __name__ == "__main__":
    run()
