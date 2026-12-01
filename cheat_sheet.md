# TR-Core Cheat Sheet (WAICY 2026 Q&A)

## Q1: What is TR-Core?
**A:** A tabula-rasa symbolic cognitive architecture that autonomously discovers compositional rules from raw interaction, without pretrained weights or LLMs.

## Q2: Why Apriori search?
**A:** Anti-monotonicity of coverage enables pruning. If cov(C) < c_min, all supersets are pruned. Coverage floor (c_min=4) induces phase transition: effective branching factor drops below 1 for arity ≥ 3, making search tractable — from exponential worst-case to near-linear expected.

## Q3: What is the binomial filter?
**A:** Exact binomial test against base rate. p-value = P(X ≥ hits) where X ~ Binomial(cov, p_a). Accept iff p-value ≤ 1e-3 AND precision ≥ 0.95 AND hits ≥ 5. Per-candidate Type I error ≤ 1e-3. Not asymptotic (not χ², not z-test).

## Q4: Why COMPOSE?
**A:** COMPOSE conjoins two validated rules into a subprogram. On Phase 4, held-out triple (calm∧guard∧night→approach) has zero training support. Pair rule (calm∧guard→approach) covers it. COMPOSE generalizes from pair to triple. Without COMPOSE (ab_no_compose) → 0.000 held-out accuracy.

## Q5: What are the limitations?
**A:** (1) Discrete attributes only — requires quantization of continuous features. (2) Dependency on external perception layer — expects structured predicates. (3) Exponential worst-case without pruning: O(2^N). (4) Binomial filter weak for low-sample rules (warm/stranger/spring/dawn: 13/24 seeds). (5) Arity ≥ 5 and ≠ literals not supported. (6) Only discrete attribute-task environments.

## Q6: What baselines?
**A:** kNN (0.70), Decision Tree (0.75), Random Forest (0.66), Logistic Regression (0.20), Decision List arity-1 (0.20), Multi-Decision List arity-4 (0.81), CompoLift (0.68). Mechanistic controls: null_bp (randomized outcomes → chance), ab_no_compose (COMPOSE disabled → chance).

## Q7: What is FDR?
**A:** Behavioral FDR = 0.36 — 36% of ACTIVE compositional rules cause at least one error under specificity-first resolution. Policy-level precision = 0.64. Winner accuracy on full population = 0.916.

## Q8: How many seeds?
**A:** 24 seeds × 2 replications (main + replication). Paired permutation tests (20k iterations), Cohen's dz effect sizes, bootstrap 95% CI (2000 resamples).

## Q9: What is the complexity?
**A:** Worst-case O(L^K) where L≈20, K=4. Expected O((1+βL)^K) due to pruning. Space O(N+L+RK). Stress benchmark: N=8 → 119ms, N=16 → 689ms, N=32 → 3304ms. RAM < 3MB.

## Q10: Is this AI?
**A:** No. This is a research instrument for studying symbolic induction. It proves compositional generalization is possible without neural networks. Full AGI requires perception, memory, planning, motor control (Alan project).

## Q11: What is the COMPOSE operation?
**A:** Conjoins two validated rules into a subprogram. Takes rule A (condition CA, action a) and rule B (condition CB, action a), creates subprogram with condition CA ∧ CB and action a. This enables generalization from learned pair to never-observed triple.

## Q12: What is the SPECIALIZE operation?
**A:** When a rule fails, finds discriminating feature (separation score ≥ 0.2). Adds `attr ≠ value` to parent, creates child with `attr = value` (LATENT). Parent stays ACTIVE. Previously-working knowledge never retired.

## Q13: What is the GENERALIZE operation?
**A:** Replaces constants with variables (∈ set) across validated rules. If multiple rules share action and attribute, merge into single rule with `attr ∈ {val1, val2, ...}`. Source rules RETIRED.

## Q14: What is the revision policy?
**A:** (1) One failure ≠ wrong rule — accumulate evidence. (2) Failure threshold exceeded → find discriminating feature → SPECIALIZE/SPLIT. (3) Otherwise → GENERALIZE on train-validated hypothesis. (4) DELETE only as last resort.

## Q15: What is Structural-OOD?
**A:** Held-out triple (calm∧guard∧night→approach) has zero training support. Covering pair (calm∧guard→approach) is a training rule. Only compositional generalization from pair succeeds; memorizers (kNN) reach only seen sub-patterns.

## Q16: What is the coverage floor?
**A:** c_min = 4. A candidate must cover ≥ 4 trials to be considered. This induces phase transition: b_eff(k) < 1 for k ≥ 3, making search tractable. Without it: 206 rules/seed (overfitting). With it: ~100 rules (mostly correct).

## Q17: What is the precision threshold?
**A:** θ = 0.95. A candidate must have precision (hits/cov) ≥ 0.95 to be materialized. This ensures rules are behaviorally meaningful, not just statistically significant.

## Q18: What is the binomial p-value?
**A:** P(X ≥ hits) where X ~ Binomial(cov, base_rate). Base rate = action's overall success rate. Accept iff p-value ≤ 1e-3. Controls per-candidate Type I error (false discovery).

## Q19: What are the 7 development operations?
**A:** CREATE (new rule from success), MODIFY (edit condition/action), GENERALIZE (constants → variable), SPECIALIZE (add discriminant), COMPOSE (conjoin rules), SPLIT (partition by attribute), DELETE (retire as last resort).

## Q20: What is the evidence threshold for activation?
**A:** n_min = 3 successes AND success_rate ≥ 0.7. A LATENT rule becomes ACTIVE only after 3 successful observations with ≥70% success rate.

---

## Фразы для перехвата

| Ситуация | Фраза |
|----------|-------|
| Не расслышал | "Could you please repeat that?" |
| Слишком быстро | "Could you speak a little more slowly?" |
| Не понял | "Could you rephrase that, please?" |
| Хочешь уточнить | "Do you mean that...?" |
| Нужно подумать | "Let me think about that for a moment." |
| Не знаешь | "I haven't tested that yet, so I don't want to speculate." |
| Написать в чат | "Could you type the question in the Zoom chat, please?" |

---

## Словарь-триггеры

| Русский | English |
|---------|---------|
| шум | noise, spurious |
| обобщение | generalization, OOD, transfer |
| композиция | composition, COMPOSE, conjunction |
| бейзлайн | baseline, control, comparison |
| ограничение | limitation, boundary, constraint |
| дискретный | discrete, quantized |
| статистика | statistical, binomial, significance |
| абляция | ablation, mechanistic control |
| переобучение | overfitting, false discovery |
| интерпретируемость | interpretability, white-box, traceable |
| покрытие | coverage |
| точность | precision, accuracy |
| сложность | complexity |
| доказательство | proof, guarantee |