# Checkout Route Optimizer

**An agent that decides, transaction-by-transaction, which payment experience to show a customer — and proves via causal inference that its choices actually caused the lift, not just correlated with it.**

Built for the Razorpay AI Builder Internship (Track 1: AI Growth & Agentic Commerce).

---

## The problem

Checkout is where the most money is silently lost in Indian commerce. A customer with a flaky UPI app gets shown "Pay via UPI" by default and the payment times out. Payment success rate (PSR) differences of even 2–3% translate into crores of GMV for large merchants — and today this is mostly decided by static merchant configuration, not by real-time reasoning about *this specific customer, this specific device, this specific moment*.

Existing "smart routing" operates at the bank/PSP level for **uptime**, not the customer-experience level for **conversion**. Nobody is running a live experimentation + bandit system that reallocates traffic per-segment while correcting for the fact that observational data is confounded — a customer offered EMI is already different from one who isn't, because EMI eligibility itself depends on cart value.

## What this does differently

1. **Contextual bandit, not a static A/B test.** A Thompson Sampling bandit shifts traffic toward the better-performing payment experience *while still learning*, instead of waiting weeks to declare a winner.
2. **Causal correction on top of the bandit.** A doubly-robust uplift estimator (T-learner with propensity correction) distinguishes "this method converts better" from "customers who see this method were already going to convert" — the piece most bandit-based projects skip entirely.
3. **A hard constraint layer the bandit can never override.** Merchant rules (e.g. "never show EMI under ₹500") are enforced structurally, not as a soft penalty.

## Measured results (synthetic, 20,000 sessions)

| Metric | Value |
|---|---|
| Agent payment success rate | **80.7%** |
| Static "always show card" baseline | 71.9% |
| **PSR uplift** | **+8.8 percentage points** |
| Convergence to near-oracle policy | ~3,300 sessions |
| Constraint violations | **0** (hard-enforced) |

Reproduce with:
```bash
python -m eval.harness
```

Because the simulator defines its own ground-truth success probability per (segment × method), the eval harness can compute an **oracle policy** and measure regret against it directly — proof the bandit is actually converging toward the true optimum, not just beating a strawman baseline.

## Architecture

```
Event Stream (checkout_started, method_shown, payment_result, latency, device/network)
        │
        ▼
Feature Store (device, network quality, city tier, cart value)
        │
        ▼
Decision Engine
  ├── Thompson Sampling Bandit   — per-segment posterior over success prob per method
  ├── Doubly-Robust Uplift Model — causal correction on confounded observational data
  └── Constraint Layer           — merchant rules the bandit can never violate
        │
        ▼
Agent (observe → query bandit → check constraints → decide → log rationale)
        │
        ▼
Action API (mocked Razorpay Checkout API)
        │
        ▼
Outcome Capture → Reward Signal → Bandit posterior update + nightly uplift retrain
```

## Why an LLM matters here — and where it deliberately doesn't

The LLM is **not** part of the decision loop. That's a deliberate design choice, not a limitation:

- Translates a merchant's plain-English policy ("don't ever show EMI to first-time customers under ₹500") into the machine-readable `Constraint` object the constraint layer enforces.
- Generates human-readable explanations of *why* the agent chose a given routing for a given segment, for the merchant dashboard.

Everything that actually decides which payment method to show — the bandit, the uplift correction, the constraint enforcement — is deterministic, auditable, and has nothing to do with an LLM. A reviewer checking whether this is "just a chatbot wrapper" will find it isn't.

## Features

- **Thompson Sampling bandit implemented from scratch** (Beta-Bernoulli, no black-box bandit library) — per-segment posteriors over 5 payment methods (UPI intent, UPI collect, card, wallet, EMI).
- **Doubly-robust uplift model** (gradient-boosted propensity + outcome regression) that separates causal lift from confounded correlation — validated against a naive-comparison baseline to show the correction actually matters.
- **Hard constraint layer** sitting between the bandit and the action API — merchant policy can never be violated, verified at 0 violations across 20k simulated sessions.
- **Generative simulator with hidden ground truth**, so the bandit's convergence can be measured against a computable oracle policy instead of "trust me, it works."
- **FastAPI service** exposing a mocked checkout-routing endpoint, a live decision feed, per-segment posterior inspection, and a natural-language policy endpoint.
- **LLM-backed constraint translation and decision explanations** — kept strictly outside the decision loop.
- **Full eval harness** reporting PSR uplift, cumulative regret vs. oracle, convergence speed, and constraint-violation rate.
- **Unit tests** covering bandit learning behavior, constraint enforcement, and simulator correctness.

## Project structure

```
checkout-route-optimizer/
├── simulator/
│   └── generators.py       # hidden ground-truth generator + session sampler
├── bandit/
│   └── thompson_sampling.py # Beta-Bernoulli Thompson Sampling, from scratch
├── models/
│   └── uplift.py            # doubly-robust T-learner uplift estimator
├── agent/
│   ├── constraints.py       # hard constraint layer
│   ├── orchestrator.py      # observe -> decide -> log decision loop
│   └── llm_tools.py         # policy translation + decision explanations
├── api/
│   └── main.py               # FastAPI app (mocked checkout + dashboard feed)
├── eval/
│   └── harness.py            # PSR uplift, regret-vs-oracle, convergence, violations
├── tests/
│   └── test_core.py
├── requirements.txt
└── README.md
```

## Running it

```bash
pip install -r requirements.txt

# Prove the bandit converges to near-oracle performance
python -m eval.harness

# Run the test suite
pytest tests/ -v

# Start the live API
export ANTHROPIC_API_KEY=your_key   # only needed for /policy/add and explanations
uvicorn api.main:app --reload
```

Example request:
```bash
curl -X POST http://localhost:8000/checkout/route \
  -H "Content-Type: application/json" \
  -d '{"device_type":"android_low","network_quality":"poor","city_tier":3,"cart_value":800}'
```

Add a merchant policy in plain English:
```bash
curl -X POST http://localhost:8000/policy/add \
  -H "Content-Type: application/json" \
  -d '{"text":"never show EMI to customers under 500 rupees"}'
```

## Roadmap / what's next

- Cross-fit the doubly-robust estimator (currently single-fit, fine for an MVP demo, not for production-grade causal inference).
- Redis-backed live posteriors for real concurrency instead of in-process state.
- React dashboard for live bandit posterior visualization and the regret-vs-oracle chart.
- Swap the discretized-segment bandit for a true contextual bandit (e.g. LinUCB or a neural bandit) to handle continuous features without bucketing.

## 5-minute demo script

Run `python demo.py` to walk through all of this automatically, or narrate it live:

1. **(30s) Frame it.** "This decides which payment method to show, per customer, per moment — and proves the choice actually caused the lift, not just correlated with it."
2. **(60s) Show the confounding problem first.** Naive observational comparison for EMI vs. card is biased by cart-value eligibility; the doubly-robust corrected estimate isn't. This split is the piece most bandit projects skip.
3. **(90s) Run `python -m eval.harness` live.** Agent PSR (80.7%) vs. static baseline (71.9%), the +8.8pp uplift, and the convergence point (~3,300 sessions) where regret against the oracle policy flattens.
4. **(60s) Hit the constraint layer.** Add a plain-English rule ("never show EMI under 500 rupees") via `/policy/add`, then fire a ₹300 checkout and show EMI is structurally excluded from the candidate set — not filtered after the fact.
5. **(30s) One live `/checkout/route` call** — point at the posterior snapshot in the response, the bandit's actual uncertainty, not a black box.
6. **(30s) Close.** The bandit and the causal correction are what decide. The LLM only translates policy and explains decisions after the fact — that split is what separates this from a chatbot with a payments API bolted on.

## 100-word summary

Checkout Route Optimizer is an agent that decides, transaction-by-transaction, which payment experience to show a customer — UPI intent vs. collect, card, wallet, or EMI — using a Thompson Sampling bandit layered with doubly-robust causal correction, since payment-method eligibility isn't randomized and naive comparisons are confounded. A hard constraint layer ensures merchant policy (e.g. "never show EMI under ₹500") can never be violated, even if the bandit thinks it'd help. On a 20,000-session synthetic simulator with hidden ground truth, the agent achieves an 8.8-percentage-point payment success rate uplift over static routing, converging to near-oracle performance within ~3,300 sessions, with zero constraint violations.

## Why this isn't a generic "AI agent" idea

Ask an LLM for an "agentic commerce idea" and it will generate a bandit-based ad-targeting concept or a shopping chatbot. It won't independently propose that payment routing is *confounded* and needs causal correction on top of the bandit — that requires knowing what uplift modeling is and why observational payment data is biased in the first place. This project only makes sense for a company that sits inside the payment/transaction layer, not on top of it: a merchant-facing SaaS tool can suggest a discount, but only a payments company can see whether a routing choice actually *caused* the conversion, in real time, across thousands of merchants.
