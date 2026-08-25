"""
Hard constraint layer. The bandit can never violate a merchant rule,
no matter how good it thinks the reward would be. This sits strictly
between "bandit recommends" and "agent executes."
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Constraint:
    """A single machine-readable merchant rule.
    kind: 'forbid_method_under_value' | 'never_suppress_preferred' | 'forbid_method'
    """
    kind: str
    method: str | None = None
    max_cart_value: float | None = None
    raw_text: str = ""


class ConstraintLayer:
    def __init__(self):
        self.constraints: list[Constraint] = []

    def add(self, constraint: Constraint) -> None:
        self.constraints.append(constraint)

    def filter_eligible(self, eligible_methods: list[str], cart_value: float,
                         preferred_method: str | None) -> list[str]:
        allowed = list(eligible_methods)
        for c in self.constraints:
            if c.kind == "forbid_method_under_value" and c.method in allowed:
                if cart_value < (c.max_cart_value or 0):
                    allowed.remove(c.method)
            elif c.kind == "forbid_method" and c.method in allowed:
                allowed.remove(c.method)
            elif c.kind == "never_suppress_preferred" and preferred_method:
                if preferred_method not in allowed and preferred_method in eligible_methods:
                    allowed.append(preferred_method)
        return allowed

    def would_violate(self, chosen_method: str, cart_value: float,
                       preferred_method: str | None) -> bool:
        for c in self.constraints:
            if c.kind == "forbid_method_under_value" and c.method == chosen_method:
                if cart_value < (c.max_cart_value or 0):
                    return True
            if c.kind == "forbid_method" and c.method == chosen_method:
                return True
            if c.kind == "never_suppress_preferred" and preferred_method:
                if chosen_method != preferred_method and preferred_method == c.method:
                    return True
        return False
