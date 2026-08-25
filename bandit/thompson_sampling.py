"""
Beta-Bernoulli Thompson Sampling contextual bandit, implemented from
scratch (deliberately not using a bandit library -- the point of the
project is to demonstrate understanding of the mechanism).

Context is discretized into a segment key (device_type, network_quality,
city_tier) so each segment gets its own independent posterior per arm.
This is the simplest correct form of a "contextual" bandit: context ->
bucket -> independent bandit per bucket. Good enough for the MVP; the
uplift model (models/uplift.py) is what adds real causal correction.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class BetaPosterior:
    alpha: float = 1.0  # successes + 1 (uniform prior)
    beta: float = 1.0   # failures + 1

    def sample(self, rng: random.Random) -> float:
        return rng.betavariate(self.alpha, self.beta)

    def update(self, reward: float) -> None:
        # reward in [0, 1]; for binary success/fail this is exactly 1 or 0
        self.alpha += reward
        self.beta += (1 - reward)

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        a, b = self.alpha, self.beta
        return (a * b) / (((a + b) ** 2) * (a + b + 1))


class ThompsonSamplingBandit:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        # posteriors[segment_key][arm] -> BetaPosterior
        self.posteriors: dict[str, dict[str, BetaPosterior]] = defaultdict(dict)
        self.decision_log: list[dict] = []

    def _get_posterior(self, segment_key: str, arm: str) -> BetaPosterior:
        seg = self.posteriors[segment_key]
        if arm not in seg:
            seg[arm] = BetaPosterior()  # wide uniform prior for unseen segment/arm
        return seg[arm]

    def select_arm(self, segment_key: str, eligible_arms: list[str]) -> tuple[str, dict]:
        """Sample from each eligible arm's posterior, pick the max.
        Returns (chosen_arm, posterior_snapshot) for logging/explainability."""
        samples = {
            arm: self._get_posterior(segment_key, arm).sample(self.rng)
            for arm in eligible_arms
        }
        chosen = max(samples, key=samples.get)
        snapshot = {
            arm: {
                "mean": self._get_posterior(segment_key, arm).mean,
                "variance": self._get_posterior(segment_key, arm).variance,
                "sample": samples[arm],
            }
            for arm in eligible_arms
        }
        return chosen, snapshot

    def update(self, segment_key: str, arm: str, reward: float) -> None:
        self._get_posterior(segment_key, arm).update(reward)

    def posterior_means(self, segment_key: str) -> dict[str, float]:
        return {arm: p.mean for arm, p in self.posteriors[segment_key].items()}
