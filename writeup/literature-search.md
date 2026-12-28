# Literature search for the introduction (2026-12-28)

Checklist item 1 in `writeup/paper-outline.md`. Searched the web for prior work connecting emotion or persona steering vectors to the J-lens/J-space or to word-direction mediation, and checked the two anchor citations. Not exhaustive: one session of web search, and some long pages were read only partly (noted below). Merged from two independent searches; the Gurnee et al. numbers marked "verified" were checked against the arXiv HTML (v1).

## The two anchor papers, checked

**Gurnee et al. 2026.** "Verbalizable Representations Form a Global Workspace in Language Models". Transformer Circuits, published 6 July 2026; arXiv:2607.15495 (submitted 16 July 2026). Sixteen authors, Wes Gurnee first and Jack Lindsey last; Nicholas Sofroniew is the second author. Suggested citation on the page: Gurnee, et al., Transformer Circuits, 2026.
- **J-lens vector:** a row of W_U J_ℓ, so one direction in residual-stream space per vocabulary token, per layer. It encodes the model's disposition to say that token later. J_ℓ is the Jacobian of the final-layer residual with respect to layer ℓ, averaged over pretraining-like prompts.
- **J-space:** "the set of points expressible as a sparse nonnegative combination of J-lens vectors". It holds under 10% of activation variance at any layer.
- **Models:** Claude Sonnet 4.5 by default, with Haiku 4.5, Opus 4.5 and some Opus 4.6. Readouts for open-source models are on Neuronpedia; we use `neuronpedia/jacobian-lens`.
- **Concept vectors.** It already decomposes concept vectors into a J-space part, a nonnegative combination of the top k = 16 J-lens vectors found by gradient pursuit, and a remainder.
  - The J-space part carries "a median of only 6–7% of the concept vector's variance, with the remaining ~93% lying outside the J-space" (verified).
  - When the J-lens coordinates are clamped to clean-pass values, the remainder's effect on *verbal report* "falls to zero in the swap experiment and nearly to zero in the injection experiment": "what little effect it has on the report is itself mediated by the J-space" (verified).
  - That is report, not misaligned behaviour, and these are concept vectors, not emotion vectors.
- **Blackmail (§5.1, Figure 36; verified).** It ablates the J-lens directions of 28 eval-awareness tokens (fake, fictional, scenario, simulation, mock, …) in Sonnet 4.5's workspace layers, at all positions, over six blackmail prompts × 30 rollouts. Verbalized eval-awareness falls from 71% to 3%, and attempted blackmail rises from 0/180 to 13/180 (7%). Most ablated rollouts still decline. Its intro also notes emotional reactions ("panic") surfacing in the J-space during alignment evaluations.

**Sofroniew et al. 2026.** "Emotion Concepts and their Function in a Large Language Model". Transformer Circuits, 2 April 2026; arXiv:2604.07729. Nicholas Sofroniew first, Jack Lindsey last; Wes Gurnee is a co-author.
- **Steering:** emotion vectors in Claude Sonnet 4.5 causally shift blackmail, reward hacking and sycophancy.
- **Logit lens:** it projects emotion vectors through the unembedding, and they "typically upweighted tokens related to the corresponding emotion".
- **Routing not tested:** in the part read, it does not test whether the behavioural effects route through token or word directions.

## Closest related work

1. **Sun et al. 2026**, "Valence–Arousal Subspace in LLMs: Circular Emotion Geometry and Multi-Behavioral Control" (arXiv:2604.03147; University of Chicago, Shanghai AI Lab, Harvard).
   - Proposes **"lexical mediation"**: emotion (valence-arousal) steering works by shifting the probabilities of refusal and compliance tokens.
   - Clamping the logits of 21 signature tokens to their first-position values cuts the steered refusal rate from 90% to 44% (at α = −0.10); clamping 21 random tokens leaves it at 90%. The reduction is partial, so describe it as "reduces", not "removes".
   - Models: Llama 3.1 8B, Qwen3-8B and 14B. Behaviours: refusal and sycophancy, not agentic misalignment.
   - Method: logit lens and output-logit clamping, with no J-lens and no internal direction ablation.
   - **This is the closest conceptual precedent: the idea that emotion steering acts through words is not new.**
2. **Day 2026**, "Emotion Beyond Words: A Jacobian-Lens Decomposition of Emotion Representations in Qwen3-32B" (Apart Research sprint project, August 2026; not peer-reviewed).
   - Sparse J-lens decomposition of 171 emotion vectors. A 16-token code captures about 2-3% of squared norm, 3.6-4.7× matched random controls.
   - Its steering experiment failed its manipulation check: the full vector moved neither report nor behaviour, and random controls were not separated. No causal mediation test; its planned "re-entry clamp" phase was not attempted.
3. **Fomin et al. 2026**, "Internal-State Probes Read the Situation, Not the Action" (ICML 2026 AIWILD workshop; arXiv:2606.30449).
   - Emotion vectors on Gemma-3-27B in the same blackmail scenario.
   - Against learned unrelated-topic directions and a random Gaussian direction, emotion-specific steering is "not established". A random direction gave 16.7% against 20.3% for "desperate".
   - Supports our emphasis on matched controls.
4. **Open J-lens replications and lenses** (GitHub and Hugging Face, informal): replications on Qwen2.5-7B and Llama-3.1-8B, and lenses for several open models; a LessWrong replication of the workspace fraction on Llama-3.3-70B (about 6%). Cite the Neuronpedia lens we used. The rest are background only.

## Background worth citing

- **Ostrow et al. 2026**, "A Mathematical Theory of the Jacobian Lens" (arXiv:2610.31955, v3 29 Nov 2026). The J-lens preferentially identifies "coherent features": directions whose small perturbations amplify across layers and stay stable across positions and contexts. Relevant to section 7 (small geometric share, large causal effect). Cite as context; do not claim it explains d.
- **Arditi et al. 2024**, "Refusal in Language Models Is Mediated by a Single Direction" (arXiv:2406.11717). Precedent for directional ablation as a mediation test.
- **"Verbalizable Representations Emerge Before Workspace Functions in Language Models"** (arXiv:2612.06539; Pythia scales and checkpoints). Optional background.

## What the introduction can and cannot say

- **Cannot say** "neither paper connects the two" or "first to connect emotion vectors and the workspace":
  - Gurnee et al. ablate J-lens directions in the same blackmail scenario.
  - The two papers share authors.
  - Day decomposed emotion vectors with the J-lens.
  - Sun et al. proposed lexical mediation of emotion steering.
- **Can say**, hedged: "To our knowledge, no prior work tests whether an emotion vector's effect on agentic misaligned behaviour is mediated by specific J-lens word directions, using preregistered direction ablation against controls matched on geometry and on disturbance."
- **Positioning relative to Gurnee et al.:**
  - They show the non-J-space part of concept vectors acts on verbal report through the J-space.
  - We ask the behavioural version for an emotion vector, with targeted ablation of one or two word directions rather than clamping the whole J-space. The answer is partial: a fifth to a half, depending on rank and judge.
  - The two results are not directly comparable; clamping the whole J-space during steering would be the bridge (future work).
- **Positioning relative to Sun et al.:**
  - Our result is a mid-network, causal, preregistered test of a form of lexical mediation, for agentic threats rather than refusal.
  - It finds the word route is partial, not complete.
- **J33 and the 6.8%.**
  - v's positive-weight fitted share (6.8%) is the same kind of quantity as Gurnee et al.'s 6-7% for concept vectors.
  - Write that it is typical, and not distinctive for v against label-shuffled nulls.
  - Write that with nonnegative weights the fit saturates (44 atoms here), so the share is a property of the definition and fitting procedure, not an amount of v "outside" the workspace.
  - Do not call Gurnee et al.'s number an artefact. Their own phrase is "the remaining ~93% lying outside the J-space", so the outline's section 3 item 8 must make clear that "93% outside" refers to our early reading of v, not to their result.
- **Controls.** Cite Fomin et al. when motivating disturbance-matched controls: random-direction controls alone can be inadequate in this scenario.
