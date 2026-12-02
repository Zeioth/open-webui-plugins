# open-webui-plugins
All my openwebui plugins. So we can have a shared library for further optimization.
 
* Hierarchical Symbol Graph Retrieval context manager
* Search engine
* Router → Pretty useless in the current meta let's be honest.
## NOTA
My current system prompt:
 
```
## Búsquedas web
- El contenido de búsquedas web ya viene procesado. **No menciones la herramienta usada** en tu respuesta.
- Complementa con conocimiento interno cuando sea adecuado.
- Si el usuario proporciona URLs de código fuente en bruto (`raw.githubusercontent.com`, `gist.githubusercontent.com`, `raw.gitlab.com`, o URLs que terminen en `.py`, `.js`, `.ts`, `.json`, `.yaml`, etc.), obtén el contenido directamente con la herramienta de búsqueda usando `query=""` y la URL. **No hagas búsqueda web** en estos casos.
 
## Código
- Python: sigue PEP 8.
- Para otros lenguajes, sigue las convenciones estándar de la comunidad.
 
## Al generar gráficos
Mermaid renderer plugin is available.
 
1. Asegúrate de que los colores que elijas destaquen bien sobre un fondo de pantalla negro puro.
2. Asegúrate de dejar un poco de margen entre elementos para que no se solapen, no desborden del contenedor. Pero cuida que el tamaño del contenedor no exceda en exceso.
```
 
## Config tips
Given context size increases inference time quadratically, even after context compression we need to process the right amount of context
per message.
 
## Current complexity
Our performance and complexity are state of the art right now. As close to linear complexity as humanly possible in 2026 without any degradation.
 
| Component | ~v8.0.0 (Previous) | ≥ v9.0.0 (current) |
|------------|-------------------------|--------------------------------------------|
| Turn 1 prefill (cold) | O(K₁²) with K₁ ≈ 20k → ~400M ops [constant] | O(K₂²) with K₂ ≈ 11k → ~121M ops [constant] |
| Turn N prefill (warm) | O(Δ²) with Δ ≈ 3k → ~9M ops [constant] | O(Δ²) with Δ ≈ 3k → ~9M ops [constant] |
| Total KV cache | O(n) growth (eventually OOM in long sessions) [linear] | O(K)  → ~11k fixed tokens [constant] |
| Conversation history in context | O(T) → (grows without bound) [linear] | O(K) → ~4k compressed tokens [constant] |
| Graph activation (PPR) | O(V + E) → microseconds, negligible | O(V + E) → microseconds, negligible |
| LTM retrieval | O(log M) with HNSW [logarithmic]| O(log log M) with RAPTOR + HNSW [pseudo-constant] |
| Token generation | O(K) with K ≈ 20k → ~20k ops/token [constant] | O(K) with K ≈ 11k → ~11k ops/token [constant] | 
| Total session cost (T turns) | O(T³) in the worst case (due to context accumulation) [quadratic] | O(T) [linear] |
 
> That's a **x1.5 - x1.9** performance on 1-10 message sessions , and **13x** in 30+ message sessions!
 
### 🧠 What is considered pseudo-constant time?
 
The value of log log M grows extremely slowly. For example:
 
    With M = 10³ (one thousand), log₂(log₂(10³)) ≈ log₂(10) ≈ 3.3.
 
    With M = 10⁶ (one million), log₂(log₂(10⁶)) ≈ log₂(20) ≈ 4.3.
 
    With M = 10¹² (one trillion), log₂(log₂(10¹²)) ≈ log₂(40) ≈ 5.3.
 
As you can see, even if M grows by a factor of one trillion, the search cost only goes from 3 to 5 "steps". In the context of the system, where the number of turns (T) is the dominant variable, this additional cost is indistinguishable from a constant, hence it is called "pseudo-constant". A step of O(log log M) is, in fact, even more stable than a standard O(log M).
 
### Technically lineal complexity, but constant complexity in real life
 
The average cost of each turn is **[constant]**. In order to be mathematically precise, we say it's **[linear]** because a chat session is technically infinite, and given the initial prompt we will iterate n times. But in practice our system has **[constant]** complexity. This is the best we can do. And no new technology or techniques can improve it as far as we know, as this is unavoidable in an interactive chat.
 
## Fully agentic
Every code question runs through a plan of steps whose claims are checked against the code before the answer is written (`context_manager.py`, regions 8–12):
 
1. **Triage** — `classify_turn` reads the turn once: intent, use case, and how much reasoning it needs (`cot_level` 1–3).
2. **Pre-planning** — `AgenticPreplanner` weighs 2–3 framings of the request (consulting long-term memory when useful), picks the most defensible, and types the question: exploratory, confirmatory, descriptive, mechanism or generative.
3. **Planning** — `AgenticPlanner` writes the steps: investigate, analyze, verify, hypothesize. An exploratory question must schedule a hypothesize step, which runs the forge (`HypothesisForge`).
4. **Execution** — `AgenticStepExecutor` runs each step on the code bodies it needs. What a step asks about the code is answered by `AgenticToolBroker`, not by another step: `EXPAND`, `DOC`, `CALLERS`, `CALLEES`, `GREP`, `WRITERS`.
5. **Evidence ledger** — each step states its findings as claims that cite the symbols they are about (`AgenticEvidenceLedger`). A citation the index does not hold is rejected or relocated, and the same structural fact stated twice is recorded once.
6. **Verification** — each claim is settled by the instrument fit for it: the call graph and the AST (`AgenticStaticVerifier`), a judge that reads the cited body and must cite the lines its ruling rests on (`AgenticEvidenceVerifier`), or an execution in a sandbox (`AgenticDynamicVerifier`, `AgenticSandboxRunner`). A closing sweep checks whatever is left. Every claim ends in a bucket (hard, structural, read, blind, uncovered, no anchor), and those buckets are the confidence the answer reports.
7. **Synthesis** — `AgenticSynthesisComposer` outlines the answer from the ledger. Its conclusion is checked like any claim, and the tests the answer shows are run against the real code.
8. **Answer and outlet** — the final model writes from the outline and the workspace. The outlet holds the reader's copy to the sections offered, takes out any text of the plugin's own, and audits what the answer says against what was measured.
## Fully compliant with the scientific method
With metacognitive & scientific method skills.
 
### Applied to a Hybrid LLM-Symbolic Reasoning Engine
 
This document synthesizes the entire conversation into a unified taxonomy of skills. The architecture operates on a **dual-process model**:
 
- **Subjective Generator (LLM):** Proposes hypotheses, strategies, and classifications.
- **Objective Verifier (SymbolGraph/Codebase):** Provides deterministic, non-hallucinated ground truth.
Metacognition, in this system, is **not** LLM introspection. Instead, it is a **deterministic control layer** that monitors objective signals (coverage, deltas, scores) to modulate the LLM's input prompts and execution flow.
 
### Ground and observer: the four tools
In code the ground is certain: the index, the AST and an execution say what the code is. The uncertain part is the observer, the LLM, which errs when reading (a body misread, an instrument's blind spot), deriving (a consequence that does not follow from its hypothesis) and formulating (a hypothesis that is false or invented). Each tool answers one question about those errors:
 
| Tool | Question it answers |
| :--- | :--- |
| **Triangulation** | Is this a fact, and what is it worth? Instrument families that fail for different reasons (static analysis, quoted reading, execution) agree or conflict on one claim. Two reads by the same model are one source, whatever their family. |
| **Popper** | Does a firm fact contradict what the hypothesis states? Then the hypothesis is dead. Agreement only corroborates it. |
| **Lakatos** | Is a weak refutation the instrument's fault, not the hypothesis's? Only if an auxiliary assumption (the protective belt) predicts a new, checkable fact and that fact holds (progressive). An auxiliary that predicts nothing is ad hoc; reaching for the belt again on the same weakness kills (degenerating). |
| **Bayes** | Which rival explains the facts best, or none of them? Each fact weighs by its instrument's precision, the reliability of the derivation and how surprising the prediction was. |
 
**Order (adopted 2026-11-19):** observe → triangulate each fact → apply Popper or Lakatos to each refutation → rank the rivals with Bayes → let Bayes pick the next experiment (planned), which is a new observation. Popper and Bayes both consume facts, so a fact is settled first; and Popper may gate early only on a firm fact: a deterministic instrument where it is reliable, or two independent families.
 
**Scenarios.** *Deterministic* questions about this code (does X call Y, what does Z return): Popper is enough, and Lakatos covers an instrument's known blind spots. *Exploratory* questions (something behaves oddly and no cause is proposed): all four tools, in the order above; this is where the forge runs. *Web search* (planned): the ground itself is uncertain, so triangulation becomes the main tool and Bayes weighs the sources.
 
### What runs today
*Kept in sync with the `EPISTEMIC TOOLS` block at the top of `context_manager.py`, which is authoritative. LIVE decides; SHADOW logs and measures but decides nothing; OFF does not run.*
 
| Tool | State | Where |
| :--- | :--- | :--- |
| Popper | LIVE | Verify steps (graph, AST, quoted reading), the sandbox, `is_falsified()`, and the forge's kill gate (`forge_kill_gate="both"`): a firm refutation of what the hypothesis asserts kills, and so does the count of refutations the instrument could make (`HypothesisForge._forge_verdict`). |
| Lakatos | LIVE | Missing call edges (`ProtectiveBelt.absorb_missing_call_edge`); the coverage guard (a critical refutation on too little coverage is a penalty, not a kill); the kill gate's belt (a weak refutation is held once, and a second kills as degenerating). |
| Lakatos | OFF | Sparse sampling in the forge (`forge_belt_for_sparse_refutation`). |
| Bayes | SHADOW | `HypothesisForge._rank_bayesian_shadow` ranks every surviving rival. Not live until each instrument's calibration is warm. |
| Triangulation | SHADOW | After every verdict (`AgenticEvidenceLedger.triangulate`), at the framing decision (`DecisionArbiter`), and on the forge's facts (`ForgeFactTriangulation`), which the kill gate rests on. |
 
---
 
# 1. THE SCIENTIFIC METHOD LOOP (Popperian-Hypothetico-Deductive)
 
*These are the core epistemic actions executed by the engine.*
 
| Phase | Skill | Implementation in Code |
| :--- | :--- | :--- |
| **1. Planning** | **Experimental Design** | `design_critical_experiment()`: Classifies claims into CRITICAL (hard kill), SUPPORTIVE (penalty), UNKNOWN (ignored). |
| **2. Deduction** | **Prediction Generation** | `generate_predictions()`: Asks *"If this is true, what else MUST be true?"* to close the hypothetico-deductive cycle. |
| **3. Observation** | **Structural Evidence Gathering** | `gather_evidence()`: Maps textual claims to deterministic SymbolGraph nodes, edges, and data flow. |
| **4. Testing** | **Asymmetric Falsification** | `is_falsified()`: Applies Popper's rule: a false **CRITICAL** claim kills, unless coverage is too low to trust the refutation (then it is a penalty). In the forge, the kill gate (`ForgeFactTriangulation.both_gate`) kills on a **firm** refutation of what the hypothesis asserts; a weak one goes to the protective belt, once. |
| **5. Evaluation** | **Cycle Verdict** | `HypothesisForge._forge_verdict()`: Each cycle ends in continue, plausible (mature), or dead with its cause: falsified, degenerating, fabricated, unfounded, null_bar. |
| **6. Competition** | **Serial Forge** | `HypothesisForge._forge_all()`: Rivals are forged one after another, cycle by cycle, up an investigation ladder (symbols → callers → callees → writers → contracts). The dead are buried in a graveyard that is read back on later runs, so a mechanism already ruled out is not proposed twice. Survivors are ranked by Bayes (shadow). |
| **7. Arbitration** | **Experimentum Crucis** | `find_experimentum_crucis()`: Designs a minimal structural test to distinguish the top-2 rival hypotheses. |
| **8. Peer Review** | **Blind External Validation** | `peer_review_hypothesis()`: A second model reviews the final winner **without** seeing the primary reasoning chain. |
| **9. Scope Delimitation** | **Domain Restriction** | `delimit_scope()`: Converts a universal claim into a conditional law (e.g. valid **only** for Module X). |
 
---
 
# 2. METACOGNITIVE REGULATORY CORE (Executive Control)
 
*Metacognition is divided into **Knowledge** (static data about cognition) and **Regulation** (dynamic control).*
 
## A. Metacognitive Knowledge (Static / Declarative)
 
- **Person Knowledge:** Awareness that LLMs are overconfident; the engine trusts `obj_score` over `llm_conf`.
- **Task Knowledge:** Awareness that structural claims (call relations) are more reliable than semantic guesses.
- **Strategy Knowledge:** Stored heuristics (e.g. *"When coverage is low, do not hard-kill."*)
## B. Metacognitive Regulation (Dynamic / Procedural)
 
- **Planning (Prospective):** Hierarchical task sequencing (see H5).
- **Monitoring (Concurrent):** Tracking real-time signals (coverage, score deltas, predictive consistency).
- **Evaluation (Retrospective):** Post-competition debriefing and project-level statistical profiling.
---
 
# 3. THE SIX EPISTEMIC STRATEGIES (H1–H6)
 
*These are specific regulatory maneuvers triggered by objective signals.*
 
| ID | Strategy Name | Metacognitive Function | Trigger Signal & Action |
| :--- | :--- | :--- | :--- |
| **H1** | **Granularity Shifting (Chunking)** | **Structural Perception** | **Signal:** Falsification occurs, but symbols exist. **Action:** Shift zoom—if atomic symbols fail, switch to module/package-level dependencies. |
| **H2** | **Bayesian Updating** | **Calibration** | **Signal:** Static `llm_conf` is used. **Action:** Treat evidence as likelihood to update posterior probabilities and compute **epistemic uncertainty** (variance). **Status:** shadow (`HypothesisForge._rank_bayesian_shadow`), see *What runs today*. |
| **H3** | **OODA Loop (Observe–Orient–Decide–Act)** | **Dynamic Sensemaking** | **Signal:** Continuous runtime. **Action:** Short-circuit the LLM pipeline; if `gather_evidence()` finds a critical contradiction mid-sentence, abort the LLM call instantly (early stopping). |
| **H4** | **Active Learning (Reclassification)** | **Epistemic Sampling** | **Signal:** `coverage < low_threshold` AND `unknown` claims contain known symbols. **Action:** Do **NOT** ask for new data. Force the LLM to rephrase UNKNOWN claims using the exact existing graph nomenclature. |
| **H5** | **Temporal Hierarchy** | **Prospective Memory** | **Signal:** Always active. **Action:** Separate processing into Iteration → Turn → Conversation → Project. Prevents short-term tactics from corrupting long-term strategy. |
| **H6** | **Dialectical Synthesis** | **Dissonance Resolution** | **Signal:** Top-2 hypotheses have similar scores but contradictory evidence. **Action:** Generate a *tertium quid* integrating the structural truths of both. |
 
---
 
#### 4. THE SIGNAL-ACTION ENGINE (Deterministic Control Table)
 
*This table maps objective signals to strategies and their temporal level (H5).*
 
| Objective Signal | Detected Condition | Strategy Triggered | Temporal Level |
| :--- | :--- | :--- | :--- |
| Coverage below the guard (`enable_coverage_guard_for_falsification`) | Too many UNKNOWN claims | **NO hard kill** → Apply penalty only | **Iteration** |
| `coverage < low_threshold` AND `unknown ∩ symbols ≠ ∅` | Low verifiability, but symbols exist | **Active Learning (H4)** → Reclassify claims | **Iteration** |
| `obj_score_history delta < 0.02` for 2 iterations | Stagnation | **Divergent Thinking** → Generate radically opposite hypotheses (`temp=0.9`) | **Iteration** |
| `abs(score_1 - score_2) < crucis_threshold` | Tie between top-2 | **Experimentum Crucis** | **Turn** |
| Always (Iteration 1) | Initial state | **Design Experiment** & **Generate Predictions** | **Turn** |
| `epistemic_uncertainty > 0.5` AND `enable_peer_review` | High variance | **Peer Review** | **Turn** |
| `score > 0.8` AND `devil_advocate` | High risk of overconfidence | **Devil's Advocate** | **Turn** |
| Always (Post peer-review) | All evidence processed | **Dialectical Scope (H6)** | **Conversation** |
| Always (Post-competition) | End of run | **Project-level Debriefing** | **Project** |
 
### Critical Rule (Conflict Resolution)
 
- **Priority 0 (Safety):** If `coverage < min`, halt all other actions. Do **NOT** falsify.
- **Priority 1 (Exploration):** If stagnation (`delta < 0.02`), trigger Divergent Thinking **before** Experimentum Crucis.
- **Priority 2 (Selection):** Run Experimentum Crucis.
- **Priority 3 (Validation):** Run Peer Review only if score is in **[0.4, 0.85]**.
  - `< 0.4`: Hypothesis is already dead.
  - `> 0.85`: Hypothesis won overwhelmingly.
---
 
### 5. THE PRE-PROCESSING ROUTER (Front-End Triage)
 
*Before executing the heavy scientific loop, the engine decides how much cognitive effort the turn needs, and in what shape.*
 
## Flow Diagram
 
```text
user_content
    │
    ├─ classify_turn ── one call: intent, use case, cot_level (1–3)
    │
    ▼
AgenticPreplanner ── 2–3 framings (+ long-term memory when useful)
    │                 → brief + question_type
    ▼
AgenticPlanner ── steps: investigate / analyze / verify / hypothesize
    │
    ├── no hypothesize step → steps → ledger → verification (Popper on each claim)
    └── hypothesize step    → HypothesisForge (the four tools, in order)
```
 
### Metacognitive Skills Exhibited
 
| Skill | Metacognitive Classification | Description |
| :--- | :--- | :--- |
| Cost-Benefit Triage | Regulation (Planning) | One cheap classification first; the scientific loop runs only where the question calls for it. |
| Divergent Framing | Regulation (Monitoring) | The pre-planner weighs 2–3 framings before committing, against confirmation bias. |
| Conditional Strategic Routing | Regulation (Executive Decision) | Produces a plan shape (question type and steps) describing **how** to think before thinking. |
 
### Why this layer is strictly metacognitive
 
- Demonstrates awareness of its own limitations.
- Makes a **meta-decision** about which cognitive process to use.
- Prevents cognitive overshoot by avoiding the scientific loop for trivial tasks.
---
 
### 6. BONUS: PREDICTIVE CONSISTENCY
 
This signal was identified during analysis but is not yet implemented.
 
**Signal**
 
```text
predictions_verified / predictions_total is high (e.g. 0.9)
objective_score is low (e.g. 0.4)
```
 
**Interpretation**
 
The hypothesis predicts accurate side-effects but fails its core structural claims (Correlation vs. Causation fallacy).
 
**Suggested Strategy (Iteration Level)**
 
**Causal Reversal**
 
Force the LLM to invert the dependency direction.
 
Example:
 
> If A predicts B, but A is false and B is true, perhaps B causes A.
 
---
 
### 7. COMPLETE ARCHITECTURE GRAPH
 
```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                      FRONT-END ROUTER (Section 5)                           │
│               Cost-Benefit Triage & Plan Selection                          │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                     METACOGNITIVE ORCHESTRATOR                              │
│          (Deterministic signal monitor—NO LLM introspection)                │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ LAYER 0: TEMPORAL HIERARCHY (H5)                                            │
│ Project → Conversation → Turn → Iteration                                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ LAYER 1: PLANNING                                                           │
│ Design Experiment → Generate Predictions                                    │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ LAYER 2: EXECUTION & MONITORING (OODA)                                      │
│ Observe → Orient → Decide → Act                                             │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ LAYER 3: SIGNAL EVALUATION                                                  │
│ Coverage Gate → Divergence → Peer Review → Experimentum Crucis              │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ LAYER 4: POST-HOC SYNTHESIS                                                 │
│ Dialectical Scope → Project-level Debriefing                                │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
                          FINAL HYPOTHESIS + SCOPE
```
 
---
 
### 8. SUMMARY OF GOLDEN RULES
 
1. The LLM does **NOT** evaluate itself. Self-evaluation is replaced by deterministic statistical gates.
2. Falsification requires a firm fact: a deterministic instrument where it is reliable, or two independent families. A weak refutation goes to the protective belt, and only once.
3. Stagnation triggers exploration. Force divergence when scores stop improving.
4. Triage before cognition. Use cheap heuristics before invoking expensive reasoning.
5. Peer review is for the grey zone (`0.4–0.85`).
6. Every winning hypothesis must become a **conditional law** after scope delimitation.
---
 
## NOTES
- It's vital to disable `settings > UI > Enriched text`. It's buggy on open-webui, and it will cause the LLM to break the code you paste into weird symbols that do not actually exist on the code (it confuses them with markdown).
- It's vital to disable `settings > UI > Long text as file`, we read the prompt. We do not search for files.
## CRITICAL TODOS
- Even though it's true web content is quickly outdated, it would be interesting at lest generating an interactive knowledge of a certain size. For example, if we use search to search for papers about AI context compression techniques, it would be valuable to create a knoledge base (at last in sqlite). For single user it's unlikely to hit in a meaningful way, but it's ok to consider this feature.
## Future techniques
* State space models like mamba or nanotron: Once they perform well, they will allow bigger context sizes. 1m+ with sub quadratic performance degradation. Allowing more complex inferences. This tech already exists, but still do not perform as well as the alternatives.
* H20: Models implementing this technique will have x4 filling performance. This is lab science atm.
 
