# TR-Core — WAICY 2026 Global Finalist — Technical Defense
## Final Presentation Script (English, what the presenter speaks)

**Total runtime: ~5:45 (limit 6:00) · Total words: ~770 · Pace: ~130 words/min**

---

## Slide 1 — Title & Research Question (0:00 – 0:20) — 20 sec (~50 words)

"Good morning. My name is Mardon Iiminazhi Uulu, and I'm presenting TR-Core — a tabula-rasa symbolic cognitive architecture that autonomously discovers compositional rules from raw interaction, without pretrained weights, embeddings, or LLMs.

The core question of this work is: can a system with zero prior knowledge induce structural rules from uniform-random experience — and which mechanisms are necessary and sufficient to do so?"

---

## Slide 2 — The Problem (0:20 – 1:00) — 40 sec (~90 words)

"Modern AI relies on massive neural networks trained on static datasets.

These black boxes fail at structural out-of-distribution generalization. When faced with a valid but never-seen combination of known concepts, they default to memorization rather than composition.

They require massive data, lack interpretability, and cannot adapt without retraining.

For example: if a model learns that calm and guard implies approach — but never sees calm, guard, and night — a neural network will fail. Because it memorized the exact training pattern, not the compositional structure."

---

## Slide 3 — Architecture (1:00 – 2:05) — 65 sec (~145 words)

"TR-Core implements a Behavioral Program: a layer of changeable rules over a fixed substrate.

Each rule carries a condition — a conjunction of literals — an action, a status, and evidence counters.

The system modifies rules through seven development operations: CREATE, MODIFY, GENERALIZE, SPECIALIZE, COMPOSE, SPLIT, and DELETE. Rules pass through a lifecycle: LATENT, ACTIVE, RETIRED, DELETED.

The core innovation is an Apriori-style induction engine. It searches conjunctions of literals up to arity four over finite attribute domains. Coverage-based anti-monotonicity pruning tames combinatorial explosion.

An exact binomial statistical filter — p-value below one-thousandth, precision above ninety-five percent — controls false discoveries.

The COMPOSE operation conjoins rules into subprograms. This is the key mechanism for structural generalization."

---

## Slide 4 — Core Mechanism (2:05 – 3:10) — 65 sec (~145 words)

"Let me explain the induction.

The system collects unbiased explore trials — uniform-random actions with observed success or failure. For each action, it searches all single-literal and multi-literal conjunctions.

A candidate becomes a rule only if: coverage exceeds four, hits exceed five, precision exceeds ninety-five percent, and the binomial p-value against the base success rate is below one-thousandth.

The coverage floor of four induces a phase transition. The effective branching factor drops below one for arity three and above, making search tractable — from exponential worst-case to near-linear expected time.

The COMPOSE operation takes two validated rules and conjoins them. This is what enables generalization from a learned pair to a never-observed triple."

---

## Slide 5 — Demonstration (3:10 – 4:15) — 65 sec (~140 words)

"Here is the live demonstration.

The agent starts with an empty rule base. It collects experience through uniform-random actions.

After induction, it discovers rules like calm and guard implies approach — marked ACTIVE with provenance COMPOSE.

Then we test the held-out triple: calm, guard, and night implies approach. This context was never seen in training.

The system predicts approach correctly — because it composed the pair rule, not memorized the triple.

When COMPOSE is disabled, the system collapses to chance-level accuracy.

This proves COMPOSE is the causal mechanism."

---

## Slide 6 — Results (4:15 – 5:20) — 65 sec (~145 words)

"Phase three tests rare compositional rules: eight attributes, four thousand six hundred eight contexts.

TR-Core achieves zero point seven eight four balanced accuracy, versus zero point seven zero two for kNN and zero point six five nine for Random Forest.

Logistic regression and single-literal decision lists collapse to chance at zero point two.

Phase four tests structural out-of-distribution: a held-out triple with zero training support.

TR-Core achieves zero point nine five eight held-out accuracy.

The pair rule is recovered in all twenty-four seeds.

Mechanistic controls confirm the mechanism: null_bp — randomized outcomes — collapses to chance. And ab_no_compose — COMPOSE disabled — collapses to zero.

This is not correlation; it is causal evidence."

---

## Slide 7 — Conclusion (5:20 – 5:45) — 25 sec (~40 words)

"TR-Core proves that compositional generalization is possible without neural networks.

Symbolic induction with exact statistical control suffices.

COMPOSE is necessary and sufficient for structural out-of-distribution generalization.

The system is white-box by construction — every decision traceable to a rule.

Limitations: discrete attributes only, dependency on external perception layer, exponential worst-case without pruning.

Future work: hierarchical composition, lifelong memory, embodied deployment.

Thank you. I'm ready for questions."

---

## Delivery Notes

- **Pace:** ~130 words/min → 770 words ≈ 5:55. Add pauses; aim 5:30–5:50 total.
- **Numbers in words:** zero point seven eight four, zero point seven zero two, zero point six five nine, zero point two, zero point nine five eight — say slowly, clearly.
- **Pauses:** after each slide transition, ~1 second.
- **Slide 5:** live demo — speak slower during demo.
- **Slide 6:** if time is short, compress Phase 3 numbers.
- **Slide 7:** end with "Thank you. I'm ready for questions."
