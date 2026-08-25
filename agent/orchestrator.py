"""
The agent loop: observe -> query bandit -> check constraints -> decide
-> log rationale -> (caller executes via action API).

This module has no FastAPI/HTTP concerns -- it's the pure decision
logic, so it's directly unit-testable and directly reusable from the
eval harness without spinning up a server.
"""

from __future__ import annotations

from dataclasses import dataclass

from bandit.thompson_sampling import ThompsonSamplingBandit
from agent.constraints import ConstraintLayer
from simulator.generators import Session


def segment_key(session: Session) -> str:
    s = session.segment
    return f"{s.device_type}|{s.network_quality}|tier{s.city_tier}"


@dataclass
class Decision:
    session_id: str
    segment_key: str
    chosen_method: str
    posterior_snapshot: dict
    eligible_after_constraints: list[str]
    requires_approval: bool = False


class CheckoutRouteAgent:
    def __init__(self, bandit: ThompsonSamplingBandit, constraints: ConstraintLayer,
                 auto_approve_below_stake: float = 5000.0):
        self.bandit = bandit
        self.constraints = constraints
        self.auto_approve_below_stake = auto_approve_below_stake
        self.decision_log: list[Decision] = []

    def decide(self, session: Session, preferred_method: str | None = None) -> Decision:
        skey = segment_key(session)
        allowed = self.constraints.filter_eligible(
            session.eligible, session.cart_value, preferred_method
        )
        if not allowed:
            # Fall back to card if constraints somehow eliminate everything
            allowed = ["card"]

        chosen, snapshot = self.bandit.select_arm(skey, allowed)

        requires_approval = session.cart_value >= self.auto_approve_below_stake

        decision = Decision(
            session_id=session.session_id,
            segment_key=skey,
            chosen_method=chosen,
            posterior_snapshot=snapshot,
            eligible_after_constraints=allowed,
            requires_approval=requires_approval,
        )
        self.decision_log.append(decision)
        return decision

    def learn(self, session: Session, decision: Decision, success: bool) -> None:
        self.bandit.update(decision.segment_key, decision.chosen_method, 1.0 if success else 0.0)
