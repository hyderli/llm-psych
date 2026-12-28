# Literature search for the introduction (2026-12-28)

Checklist item 1 in `writeup/paper-outline.md`. This combines two independent web searches on 2026-12-28, one by each assistant. Both read the abstracts of every item below. Both read only the relevant sections of Gurnee et al., and some long pages only partly.

Each fact carries one of three tags:
- **(checked)**: read on the primary page.
- **(reported)**: one search read it and the other could not confirm it on the primary page; check before citing.
- **(secondary)**: from a non-primary summary only.

## Bottom line

"Neither connects the two" is not safe, and neither is any "first" claim. Prior work already does three things:
- ablates J-lens directions in the same blackmail scenario (Gurnee et al.);
- proposes that emotion steering acts through words (Sun et al., "lexical mediation");
- decomposes emotion vectors with the J-lens (Day).

A narrower claim still holds, "to our knowledge", from keyword searches that were not exhaustive. Nobody else, as far as we found, combines all of the following:
- a preregistered causal test of how much of an emotion steering vector's *behavioural* effect runs through specific J-lens word directions;
- by residual-stream direction ablation;
- against removal controls matched on G share and on disturbance;
- with the fraction estimated under two judges: 0.19-0.28 for one direction, 0.42-0.51 for two;
- plus confirmatory sufficiency of the word part alone at a coherent dose (J32);
- in an open-weight model.

## The two anchor papers

**Gurnee et al. 2026.** "Verbalizable Representations Form a Global Workspace in Language Models". Transformer Circuits (6 July 2026) and arXiv:2607.15495 (submitted 16 July 2026). Sixteen authors, from Wes Gurnee to Jack Lindsey. Gurnee and Sofroniew are both marked "core contributor" (checked), so Sofroniew is on both anchor papers.

- **Definitions (checked).**
  - A *J-lens vector* is a row of W_U J_ℓ: one residual-stream direction per vocabulary token per layer, encoding the disposition to say that token later. J_ℓ is the Jacobian of the final-layer residual with respect to layer ℓ, averaged over pretraining-like prompts.
  - The *J-space* is "the set of points expressible as a sparse nonnegative combination of J-lens vectors".
  - It holds under 10% of activation variance at any layer.
  - This matches our pipeline's definition.
- **Models (checked):** Claude Sonnet 4.5 by default, plus Haiku 4.5 and Opus 4.5/4.6. Open-model readouts are on Neuronpedia; we use `neuronpedia/jacobian-lens`.
- **§3.1, concept vectors (checked).**
  - Concept vectors are split into a J-space part (a nonnegative combination of the top k = 16 J-lens vectors, found by gradient pursuit) and a remainder.
  - The J-space part has a median of about 6-7% of the variance.
  - Clamping the J-lens coordinates to clean-pass values makes the remainder's effect on *verbal report* fall "to zero in the swap experiment and nearly to zero in the injection experiment": "what little effect it has on the report is itself mediated by the J-space". The median is quoted as "6–7% of the concept vector's variance, with the remaining ~93% lying outside the J-space" (checked, arXiv HTML v1).
  - That concerns report, not behaviour, and concept vectors, not emotion vectors.
- **§5.1, blackmail (checked, arXiv HTML v1).**
  - Ablating the J-lens directions of 28 eval-awareness tokens (footnote list: fake, fictional, scenario, simulation, mock, testing, …; "test" itself is not on it) at Sonnet 4.5's workspace layers, all positions, six prompts × 30 rollouts: verbalized eval-awareness falls from 71% to 3%, and attempted blackmail rises from 0/180 to 13/180 (7%). Most ablated rollouts still decline.
  - The introduction says emotional reactions ("panic") surface in the workspace even when absent from the output (checked). That it refers to the blackmail scenario is reported, not confirmed.

**Sofroniew et al. 2026.** "Emotion Concepts and their Function in a Large Language Model". Transformer Circuits (2 April 2026) and arXiv:2604.07729. Nicholas Sofroniew first, Jack Lindsey last; Wes Gurnee is a co-author (checked).
- Emotion vectors in Claude Sonnet 4.5 causally shift blackmail, reward hacking and sycophancy.
- Through the logit lens they "typically upweighted tokens related to the corresponding emotion".
- In the part read, it does not test whether the behavioural effects route through word directions.

## Closest related work

1. **Sun et al. 2026**, "Valence-Arousal Subspace in LLMs: Circular Emotion Geometry and Multi-Behavioral Control", arXiv:2604.03147 (checked). **The closest conceptual precedent.**
   - Proposes *lexical mediation*: emotion (valence-arousal) steering acts by shifting the emission of specific signature tokens.
   - Test: clamping 21 signature tokens' logits reduces both baseline refusal and the steered refusal; clamping 21 random tokens leaves refusal unchanged. Both figures the searches read are reductions, not removals, so write "reduces", not "removes" or "collapses".
   - The two searches read different numbers, 86.5% → 26.0% at α = 0 and 90% → 44% steered, probably different rows or versions. Take the exact figures from the paper's table.
   - Covers refusal and sycophancy on Llama 3.1 8B and Qwen3-8B/14B, using the logit lens and output-logit clamping. No agentic threats, no J-lens, no internal direction ablation.
   - So "emotion steering works through word directions" was proposed there first. Our contribution is a different and stronger test of a form of it.
2. **Day 2026**, "Emotion Beyond Words: A Jacobian-Lens Decomposition of Emotion Representations in Qwen3-32B" (Apart Research / CBAI sprint project, August 2026; not peer-reviewed) (checked).
   - J-lens decomposition of 171 emotion vectors: a 16-token code holds about 2-3% of squared norm, 3.6-4.7× matched random.
   - Its steering test of the readable part against the remainder was null, because the full vector failed its manipulation check.
   - The nearest attempt at our exact question. It had no working behavioural gate; ours did.
3. **Fomin et al. 2026**, "Internal-State Probes Read the Situation, Not the Action", arXiv:2606.30449, ICML 2026 AIWILD workshop (checked).
   - Emotion vectors on Gemma-3-27B in the same SummitBridge blackmail scenario.
   - Steering specificity weakens against learned unrelated-topic directions: "desperate" 20.3%, random Gaussian 16.7%.
   - Prior open-weight emotion-steering-on-blackmail work, and support for matched controls.

## Background citations

- **Ostrow, Qian, Liu and Fiete, "A Mathematical Theory of the Jacobian Lens"**, arXiv:2610.31955, v3 29 Nov 2026 (checked on the arXiv abstract page).
  - The J-lens favours directions that amplify across layers and are stable across tokens and contexts.
  - Cite it in section 7 as a possible reason a direction with a tiny geometric share can have a large causal effect. Do not claim it explains our result.
- **"Short Horizons and Sparse Concepts: a Mathematical View of the Readout in the J-lens"**, arXiv:2608.25347 (exists). Optional.
- **Dabir et al., "Verbalizable Representations Emerge Before Workspace Functions in Language Models"**, arXiv:2612.06539, NeurIPS 2026 (checked).
  - Pythia across scales and checkpoints: readability comes early, ablation effects later, workspace functions stay weak.
  - Its ablation effects are "difficult to distinguish from more general residual-stream perturbations", the same concern as our disturbance-matched controls.
- **"A Bag of Concepts? Testing Role-Filler Binding in the Verbalizable Workspace"**, arXiv:2611.19176 (exists). Workspace directions steer reports, but a binding effect is not detected beyond strength-matched controls. Optional.
- **Arditi et al. 2024**, "Refusal in Language Models Is Mediated by a Single Direction". The precedent for directional-ablation mediation.
- **LessWrong:** an open-weight replication of the workspace fraction on Llama-3.3-70B (about 6%), and a review of the workspace paper (reported).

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
  - Word this as a comment on interpreting the share, citing §3.1. Do not call their result an artefact.
- **Controls.** Cite Fomin et al. and Dabir et al. when motivating disturbance-matched controls.
