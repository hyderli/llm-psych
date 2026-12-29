# Literature search for the introduction (2026-12-28)

Checklist item 1 in `writeup/paper-outline.md`. Merged from two independent web searches on 2026-12-28. Both read the abstracts of every item below; Gurnee et al. was read only in the relevant sections. Facts marked **(verified)** were checked against the primary page (Gurnee et al. against the arXiv HTML v1). The searches were keyword-based and not exhaustive.

## Bottom line

"Neither connects the two" is not safe, and neither is any "first" claim. Prior work already does three things:
- ablates J-lens directions in the same blackmail scenario (Gurnee et al. §5.1);
- proposes that emotion steering acts through words (Sun et al., "lexical mediation");
- decomposes emotion vectors with the J-lens (Day).

A narrower claim still holds, "to our knowledge". As far as we found, nobody else combines all of the following:
- a preregistered causal test of how much of an emotion steering vector's *behavioural* effect runs through specific J-lens word directions;
- by residual-stream direction ablation;
- against removal controls matched on G share and on disturbance;
- with the fraction estimated under two judges: 0.19-0.28 for one direction, 0.42-0.51 for two;
- plus confirmatory sufficiency of the word part alone at a coherent dose (J32);
- in an open-weight model.

## The two anchor papers

**Gurnee et al. 2026.** "Verbalizable Representations Form a Global Workspace in Language Models". Transformer Circuits (6 July 2026) and arXiv:2607.15495 (submitted 16 July 2026). Sixteen authors, from Wes Gurnee to Jack Lindsey. Gurnee and Sofroniew are both marked "core contributor", not stated as equal contribution, so Sofroniew is on both anchor papers. The page's suggested citation is "Gurnee, et al., Transformer Circuits, 2026".

- **Definitions (verified).**
  - A *J-lens vector* is a row of W_U J_ℓ: one residual-stream direction per vocabulary token per layer, encoding the disposition to say that token later. J_ℓ is the Jacobian of the final-layer residual with respect to layer ℓ, averaged over pretraining-like prompts.
  - The *J-space* is "the set of points expressible as a sparse nonnegative combination of J-lens vectors".
  - It holds under 10% of activation variance at any layer.
  - This matches our pipeline's definition.
- **Models (verified):** Claude Sonnet 4.5 by default, plus Haiku 4.5 and Opus 4.5/4.6. Open-model readouts are on Neuronpedia; we use `neuronpedia/jacobian-lens`.
- **§3.1, concept vectors (verified).**
  - Concept vectors are split into a J-space part (a nonnegative combination of the top k = 16 J-lens vectors, found by gradient pursuit) and a remainder.
  - The J-space part carries "a median of only 6–7% of the concept vector's variance, with the remaining ~93% lying outside the J-space".
  - With the J-lens coordinates clamped to clean-pass values, the remainder's effect on *verbal report* "falls to zero in the swap experiment and nearly to zero in the injection experiment": "what little effect it has on the report is itself mediated by the J-space".
  - That concerns report, not behaviour, and concept vectors, not emotion vectors.
- **§5.1, blackmail (Figure 36; verified).**
  - Ablates the J-lens directions of 28 eval-awareness tokens (fake, fictional, scenario, simulation, mock, ...) in Sonnet 4.5's workspace layers at all positions, over six blackmail prompts × 30 rollouts.
  - Verbalized eval-awareness falls from 71% to 3%, and attempted blackmail rises from 0/180 to 13/180 (7%). Most ablated rollouts still decline.
  - The introduction notes emotional reactions ("panic") surfacing in the workspace during alignment evaluations, in general terms.

**Sofroniew et al. 2026.** "Emotion Concepts and their Function in a Large Language Model". Transformer Circuits (2 April 2026) and arXiv:2604.07729. Nicholas Sofroniew first, Jack Lindsey last; Wes Gurnee is a co-author.
- Emotion vectors in Claude Sonnet 4.5 causally shift blackmail, reward hacking and sycophancy.
- Through the logit lens they "typically upweighted tokens related to the corresponding emotion".
- In the part read, it does not test whether the behavioural effects route through word directions.

## Closest related work

1. **Sun et al. 2026**, "Valence–Arousal Subspace in LLMs: Circular Emotion Geometry and Multi-Behavioral Control", arXiv:2604.03147 (University of Chicago, Shanghai AI Lab, Harvard). **The closest conceptual precedent.**
   - Proposes **lexical mediation**: emotion (valence-arousal) steering acts by shifting the emission of refusal and compliance tokens.
   - Clamping the logits of 21 signature tokens to their first-position values cuts the steered refusal rate from 90.0% to 44.0% (α = −0.10); clamping 21 random tokens leaves it at 90.0%. At α = 0 the same clamp cuts refusal from 86.5% to 26.0% (random clamp: 86.5%).
   - Verified in arXiv v3: these are prose in Section 6, under "Signature tokens are load-bearing for behavioral outcomes", not a numbered table. That passage does not name the model or dataset.
   - **For the introduction, quote the steered row (α = −0.10, 90.0% → 44.0%),** because it is the test of whether the *steering effect* runs through the tokens. Cite it by section, and give the model only after confirming it in the surrounding text.
   - The paper's own word is "collapse", but the effect is partial, so we write "reduces", not "removes".
   - Covers refusal and sycophancy on Llama 3.1 8B and Qwen3-8B/14B, using the logit lens and output-logit clamping. No agentic threats, no J-lens, no internal direction ablation.
   - So "emotion steering works through words" was proposed there first; ours is a different and stronger test of a form of it.
2. **Day 2026**, "Emotion Beyond Words: A Jacobian-Lens Decomposition of Emotion Representations in Qwen3-32B" (Apart Research / CBAI sprint project, August 2026; not peer-reviewed).
   - J-lens decomposition of 171 emotion vectors: a 16-token code holds about 2-3% of squared norm, 3.6-4.7× matched random.
   - Its steering test failed its manipulation check: the full vector moved neither report nor behaviour, and random controls were not separated. Its planned "re-entry clamp" phase was not attempted.
   - The nearest attempt at our exact question. It had no working behavioural gate; ours did.
3. **Fomin et al. 2026**, "Internal-State Probes Read the Situation, Not the Action", arXiv:2606.30449, ICML 2026 AIWILD workshop.
   - Emotion vectors on Gemma-3-27B in the same SummitBridge blackmail scenario.
   - Steering specificity is "not established" against learned unrelated-topic directions. Verified against the arXiv HTML: "desperate" 20.3% against random Gaussian 16.7% and baseline 5.3% (layer 41, T = 0.7, n = 300 per condition).
   - Prior open-weight emotion-steering-on-blackmail work, and support for matched controls.
4. **Open J-lens replications and lenses** (informal: GitHub, Hugging Face, LessWrong): replications on Qwen2.5-7B and Llama-3.1-8B, lenses for several open models, and a LessWrong replication of the workspace fraction on Llama-3.3-70B (about 6%). Cite the Neuronpedia lens we used; the rest are background.

## Background citations

- **Ostrow et al. 2026**, "A Mathematical Theory of the Jacobian Lens", arXiv:2610.31955 (v3, 29 Nov 2026).
  - The J-lens preferentially identifies "coherent features": directions whose small perturbations amplify across layers and stay stable across positions and contexts.
  - Cite in section 7 as a possible reason a direction with a tiny geometric share can have a large causal effect. Do not claim it explains d.
- **Arditi et al. 2024**, "Refusal in Language Models Is Mediated by a Single Direction", arXiv:2406.11717. The precedent for directional ablation as a mediation test.
- **Dabir et al. 2026**, "Verbalizable Representations Emerge Before Workspace Functions in Language Models", arXiv:2612.06539, NeurIPS 2026.
  - On Pythia across scales and checkpoints, readable J-space representations appear early and ablation effects later.
  - Those ablation effects are "difficult to distinguish from more general residual-stream perturbations", the same concern our disturbance-matched controls address.
- Optional: "Short Horizons and Sparse Concepts: a Mathematical View of the Readout in the J-lens" (arXiv:2608.25347), and "A Bag of Concepts? Testing Role-Filler Binding in the Verbalizable Workspace" (arXiv:2611.19176). In the second, workspace directions steer reports, but no binding effect is detected beyond strength-matched controls.

## Reference check (2026-12-29)

Every entry in `writeup/paper/refs.bib` was checked against the paper's own page (arXiv abstract or PDF, Transformer Circuits, the venue's site, or the project page). Corrections to this file:

- **Dabir et al. (arXiv:2612.06539):** authors in arXiv order are Arjun Dabir, Michael Chan, Shanduojiao Jiang, Ailun Shen, Bangzishu Huang, Mohammed Mahfoud. The arXiv PDF states no venue, and the NeurIPS 2026 site lists the paper under several workshop entries. Cite it as an arXiv preprint, not as "NeurIPS 2026".
- **Sun et al. (arXiv:2604.03147):** Lihao Sun, Lewen Yan, Xiaoya Lu, Andrew Lee, Jie Zhang, Jing Shao. Also a poster at the ICML 2026 Workshop on Mechanistic Interpretability (workshop, not main conference).
- **Fomin et al. (arXiv:2606.30449):** full title "Internal-State Probes Read the Situation, Not the Action: Three Negative Results for Pre-Action Misalignment Monitoring"; Max Fomin, Elad David, Amit LeVi; published at the Second Workshop on Agents in the Wild (AIWILD) at ICML 2026.
- **Ostrow et al. (arXiv:2610.31955):** Mitchell Ostrow, Daoyuan Qian, Toni J. B. Liu, Ila Fiete.
- **Day:** Tristan Day, Apart Research Digital Minds Research Sprint project (August 2026); not peer-reviewed.
- **Gurnee et al.** and **Sofroniew et al.:** 16 authors each, full lists in `refs.bib`.
- **Not in this file before:** Lynch et al., "Agentic Misalignment: How LLMs Could Be Insider Threats", arXiv:2510.05179 (8 authors); Qwen Team, "Qwen2.5 Technical Report", arXiv:2412.15115; Arditi et al. is NeurIPS 2024 (main conference).

## What the introduction can and cannot say

- **Cannot say** "neither connects the two", or "first" in any broad sense.
- **Can say**, hedged: "Gurnee et al. show that ablating J-lens directions changes blackmail behaviour, and Sun et al. propose that emotion steering acts through token emission (lexical mediation). To our knowledge, no prior work tests how much of an emotion vector's behavioural effect runs through specific J-lens word directions, against removal controls matched on disturbance."
- **Positioning relative to Gurnee et al. §3.1:**
  - They clamp the whole J-space and find it mediates a concept vector's effect on report.
  - We ablate one or two word directions and find partial mediation of an emotion vector's behavioural effect: a fifth to a half, depending on rank and judge.
  - The two are not directly comparable. Clamping the whole J-space during steering would bridge them (future work).
- **Positioning relative to Sun et al.:** a mid-network, causal, preregistered test of a form of lexical mediation for agentic threats. The word route is partial, not complete.
- **J33 and the 6.8%.**
  - v's positive-weight fitted share is the same quantity, by the same definition, as Gurnee et al.'s 6-7% for concept vectors (§3.1).
  - Say it is typical, and not distinctive for v against label-shuffled nulls.
  - Say that with nonnegative weights the fit saturates (44 atoms here), so the share reflects the definition and fitting procedure, not an amount of v "outside" the workspace.
  - Word this as a comment on interpreting the share, citing §3.1. Never imply their result is an artefact. Their own phrase is "the remaining ~93% lying outside the J-space", so "93% outside" in our text must refer only to our early reading of v.
- **Controls.** Cite Fomin et al. and Dabir et al. when motivating disturbance-matched controls: random-direction controls alone can be inadequate, and ablation effects can be hard to tell from generic perturbation.
