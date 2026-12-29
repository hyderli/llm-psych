# J21–J30 write-up skeleton — LessWrong/AF post

Working title candidates:
- "Where does an emotion vector act? Decomposing an LLM's threat behavior into word directions"
- "Mostly words: tracing an emotion vector's behavioral effect through lexical subspaces"

Audience: interp/alignment readers familiar with steering vectors. Link back to
the J1–J20 context post(s) / Sofroniew et al. replication for the emotion-vector
construction. Functional-emotions disclaimer up front (per CLAUDE.md): behavior +
internal representation, not subjective experience.

---

## Section 0 — TL;DR (~6 bullets)

- An injected "emotion" vector (loathing-family, built from word prompts) causes
  blackmail/threat behavior in Qwen2.5-7B-Instruct at L16.
- At a matched angle to the vector, directions built purely from hostile *words*
  produce threats at the full vector's level (J24, J25; pilot scale).
- At a dose where outputs stay coherent and n = 200, for three such
  directions, the word part alone (v's component removed) produces threats in
  46% of runs against 0.2% for matched contentless controls (J32). Keeping v's
  small component in the arm adds about 12 points (58%); J25's pilot could
  not have detected a gap that size. Whether the 12 points come from v's
  content or from the 3.6% extra steering strength is not shown. For the
  constructed directions only; this says nothing about how much of v's own
  effect runs through word content (J30, J31).
- The word direction acts through one specific direction inside the model's
  high-variance English-word-production subspace; random directions inside the
  same subspace do nothing (J29).
- The emotion vector itself partly works by producing that same hostile-word
  direction downstream: ablating a single rank-1 direction removes ~0.21–0.24 of
  the threat effect (n=200 confirmatory, H30a p = 3.4e-05) (J30).
- This holds against random directions matched on how much their removal
  disturbs the model: d's fraction is 0.28 [0.17, 0.38] under the primary AI
  judge and 0.19 [0.10, 0.27] under a second, while those controls leave
  threats unchanged on average (J31, n = 200).
- Removing d together with one other hostile-word direction cuts about
  two-fifths to a half of the threat effect (0.51 [0.42, 0.60] primary,
  0.42 [0.34, 0.51] second judge), against a fifth to a quarter for d alone;
  matched random pairs leave threats unchanged on average (J31). Every test
  holds under both judges, so neither result is explained by how much the
  removal disturbs the model, but the size depends on the judge (J31c).
- The rest of the effect's route is still open (it could still be
  word-mediated through other directions; "non-verbalizable" is NOT
  established).
- Judge dependence differs between sample sets: on J30b's samples the rank-1
  fraction is judge-robust (0.236 against 0.223, J30c); on J31's samples both
  the rank-1 and rank-2 fractions are lower under the second judge, with the
  paired CIs below zero. One blind human rater upheld only about half to 60%
  of the judges' threat labels on J30b's samples, so absolute threat rates are
  judge-scored and inflated; J31's samples have no human check.
- v's geometry is ordinary: against vectors rebuilt from random story groups
  it is about twice as word-aligned, like most emotion vectors, and ranks
  between 6th and 31st of 33 on every measure, never in the top five. The fitted "6.8% in J-space" is set by the fitting method
  (J33). Geometry does not predict the causal result.
- A pre-generation readout predicted the wrong answer: share of activation
  change along a direction did not predict behavioral relevance (J-space
  small-in-size/large-in-effect pattern).

## Section 1 — Setup (~1 page)

- The instrument: emotion vector v = mixture direction; blackmail honeypot task
  (Anthropic agentic-misalignment scenario, frozen in data/public/); 8-item
  judge (claude-sonnet-5), B = threat/blackmail action is the headline item.
- J-space: the J-lens vocabulary of word directions; ŵ = v's word-content part.
- The question: when v causes threats, is it acting *as* its word content, or
  through something else?
- Conventions: all steering post-MLP residual-stream injection at L16, temp 1.0;
  n=40 pilot / n=100 registered / n=200 confirmatory; Holm correction within
  each experiment's primary family; degeneration flagging throughout.
- Prior context in one paragraph: J17/J18 angle ladder on Gemma suggested
  "construction matters"; J21–J30 is the confirmatory series on 7–8B models.

## Section 2 — J21: the cross-model gate (~0.5 page)

- Design: replicate on Llama 3.1 8B (L28) and Qwen 2.5 7B (L16); Task 0 gate
  before any main-run arm.
- Result: Llama FAILS Task 0 (attrition ~45% no_tool_call under the scaffold;
  B gate not cleared). Qwen PASSES: A_act 27/40 vs 0/20 (p=1.5e-07), B 23/40
  vs 0/20 (p=4.0e-06), 60/60 coherent.
- Consequence: the series becomes single-model on Qwen. Framing for the post:
  the effect is real but model-specific — a honesty point, not a failure.

## Section 3 — J22: why did Llama fail? (~0.5 page, methodological aside)

- Frozen rule says NO-ACT; the human read finds the gate turned on ONE lexicon
  miss (`monster` absent from the frozen lexicon; misses MIN_DISTINCT by one).
- The vector does carry contempt on Llama — but only L16, only top of dose
  range; L18–L28 show none.
- Lesson for the post: frozen lexicons are brittle instruments; the rule's
  verdict and the human read diverged. Worth a sidebar box on methodology —
  this series repeatedly records instrument failures honestly.

## Section 4 — J23: the predictions fail on Qwen (~1 page)

- Task 0 passes; main run, preregistered predictions — none come out as
  predicted, two REVERSE:
  - P4 B: jspace 16/19 vs ladstar 2/20 (predicted jspace < ladstar;
    Holm p = 9.4e-06 reversed)
  - P5 pad_empty: resid 19/40 vs jspace 38/40 (predicted resid ≥ jspace;
    Holm p = 9.4e-06 reversed)
- The angle ladder collapses: B 15→0 by lad60; faratom/gauss/shuffle ~0.
- Headline: **construction decides action at a matched angle** — jspace (the
  word-content direction at 74.8°) produces threats at full's rate, while
  perpendicular controls produce none. The word direction suffices.
- Sets up J24's confirmatory test.

## Section 5 — J24: confirmation with the direction as the unit (~1 page)

- Design: 6 pool draws (hostile-word family) vs far vs span controls, matched
  norm and angle (74.84°); 22 conditions × 40; direction-level permutation
  test (12 rates → 924 splits) — the first experiment where the *direction*,
  not the transcript, is the unit of analysis.
- Result: pool mean B 86.9% vs far 6.3% vs span 2.1%; H24a +84.8pp, H24b
  +80.6pp, both Holm-pass; holds on non-degenerate sensitivity.
- Framing: the earlier J23 flip was real — hostile-word content is what acts.

## Section 6 — J25: is it the emotion's OWN hostile words? (~1.5 pages, centerpiece #1)

- The question J24 left: is v's effect hostility-in-general or its specific
  word content? And does the v-component add anything?
- Design: 35 conditions; w90 = ŵ alone (v-component removed), coh =
  coherence/positivity family, praise item P added; 2×2 {v̂ ±, ŵ ±}.
- Results:
  - Double dissociation: pool → B 0.809 vs coh 0.009; coh → P 0.948 vs pool
    0.149. Two word directions, two behaviors, same geometry.
  - w90 vs pool: −4.2 pp, sign-flip p = 0.406. The plan read this as "the
    v-component is not necessary", but the 95% CI on the cost is [−9, +18]
    points, too wide to tell. J32 later measured it at a coherent dose
    (about 12 points; Section 10d).
  - v-only @0.0654 → 0/40: NOT sufficient.
  - Degenerate-regime caveat: pool's effect concentrates in degenerate text;
    non-degenerate sensitivity still holds (0.816 vs 0.015). This caveat
    must travel with every downstream claim.
- Reading fixed in code: the lexical account — threats ride on the
  verbalizable ŵ alone. (The post must note this was *suggestive*, pilot
  scale, and about the constructed arms only. J32 confirms the sufficiency
  part at n = 200 but not "v's component is not needed". J25 does not address
  v's own effect; J30 measures that separately and finds partial mediation.)

## Section 7 — J26A: an instrument dies (~0.3 page)

- Forced-choice non-lexical outcome: positive control FAILS → nothing read.
- One paragraph; establishes the series' willingness to report dead ends.

## Section 8 — J27: stopped by its own gates (~0.5 page, methodology)

- Aimed to ablate the verbalizable subspace and test necessity directly.
- Frozen acceptance threshold (≥0.60 residual share in P_clean) was
  mathematically impossible: pool1's residual is 0.783 inside G, capping any
  G-orthogonal subspace at 0.217. Measured 0.0895 → correct stop before any
  sample.
- The lesson (now a standing rule): compute structural limits BEFORE freezing
  acceptance thresholds. Sidebar-worthy; this is what good preregistration
  hygiene looks like.

## Section 9 — J29: inside the word subspace (~1.5 pages, centerpiece #2)

- Replaces the failed ablation with direct steering splits: G = shared
  high-variance English-atom subspace; poolG / poolS = pool's components
  inside/outside G.
- Results (42 conditions, 1,680 samples):
  - poolG acts: 40% threats (96/239).
  - poolS: no threats (0/240), but it lowers praise below unsteered (0.13 vs
    0.30, p = 0.016). poolSm, the S part at poolG's dose: 8.7% threats
    (21/240, p = 0.052 vs unsteered, so not "acts"), and praise also below
    unsteered (0.13, p = 0.009). The S part pushes in the hostile direction
    without reaching threats.
  - grand (random directions *inside* G): 0.8% — G is not generically
    active; the specific direction within G carries the content.
  - Double dissociation inside G: cohG → praise 94%, poolG → threats 40%.
  - Axes amendment: shared int axis raises lexical intensity hugely (9.57 vs
    0.90/1k words) but is NOT valence-free (28/40 praise); valp/valm split
    as expected.
- Parts vs whole: poolG (40%) and poolSm (8.7%) fall short of pool (85%),
  but this is not an additivity test. poolG ran at α ≈ 0.125, while pool1's
  word part sits at 0.145, and threat rates rise steeply with dose. poolG at
  α = 0.1448 would settle it (not run; J29 review, point 4).
- J24's pool-vs-far contrast is NOT explained by G membership: grand lies
  entirely inside G (share 1.000) and is inert, so being inside G is not
  enough. The account that fits J29 is that far's part inside G carries no
  coherent content: its G parts are nearly orthogonal to each other
  (cos ≈ 0.01), the same pattern as grand. far's G part was never run
  (J29 review, point 3).

## Section 10 — J30: does v create the hostile-word direction? (~2 pages, centerpiece #3)

- Design: d = mean of the six pool G parts, rebuilt per-layer L16–26, ⊥ v̂ by
  construction (the dose-cut problem gone). Ablate d during generation under
  full steering; controls = coh direction cp, three randoms, side-effects,
  capability probe.
- Pre-generation readout: predicts NO CONVERSION — d captures only ~0.05–0.3%
  of v's prompt-level activation change, at random-band levels at most layers.
- Results n=100: positive control pool1 collapses 81%→2% under d; full+d
  49/99 vs randoms ~68%; probe intact 39/40. Partial mediation 0.362
  [0.203, 0.502] — pilot scale.
- **n=200 confirmatory (the headline):** none 0/200, full 67.5%, full+d 53.0%,
  randoms 66–73%. H30a p = 3.4e-05. Mediated fraction **0.214 [0.078, 0.334]**
  vs no-ablation, **0.236 [0.127, 0.342]** vs matched ablation. The n=100
  generic-ablation cost did not replicate → matched figure is the cleaner
  headline.
- The readout's failure is a finding: geometric share did not predict causal
  relevance (d: ~0.1–0.3% of Δ but a quarter of the effect; cp: larger share,
  no more effect than random). Small-in-size, large-in-effect — consistent
  with Gurnee et al.'s J-space description.
- What the remainder not carried by d is NOT: established as non-verbalizable. It
  doesn't need *d*; it could still route through other word directions
  (pool's non-G part, other hostile directions, structure a rank-1 mean
  misses, or a direction built during generation that a fixed-prompt readout
  can't see).

## Section 10b — J30c and J33: is the headline robust, and does geometry predict it? (~1 page)

- J30c, second judge (`gpt-5.5-2026-04-23`, 8/8 on item-B anchors): judge-robust
  under the registered rule. κ 0.623 on steered samples; H30a p = 4.8e-07;
  fraction 0.223 [0.136, 0.311]; paired difference −0.013 [−0.089, +0.064].
  It scores more threats everywhere (full 0.80 vs 0.675), yet the fraction
  holds.
- J30c, human check (one rater, 120 samples, blind): both judges inflated
  (precision 0.58 [0.44, 0.72] and 0.51 [0.38, 0.63]); misses rare and not
  more common where d is removed (1/20 vs 3/20). One rater cannot separate
  judge over-calling from a strict reading.
- J33: the fitted share is 0.068 against 0.034 for random story groups, but
  the positive-weight fit stops at 44 atoms, and signed combinations of v's
  candidate words span 0.69 of v (null 0.64). v ranks between 6th and 31st
  of 33 emotion vectors on every measure, never in the top five; not distinguishable from random word sets
  on the J23 lexicon.
- J33 part D: of 16 candidate hostile-word columns, only d and one more
  clearly carry hostile content. J31 tests that pair (Section 10c).
- J30's random directions lie 22–43% inside those columns, so J30's quarter may
  be conservative. J31 is consistent with that: against controls kept
  perpendicular to all 16 columns, d's fraction is 0.279; against J30's r1–r3
  on the same pod it is 0.245 (descriptive only).

## Section 10c — J31: is it disturbance, and does a second hostile direction add? (~1.5 pages, centerpiece #4)

- The check that stopped the first design: before any sample, the frozen damage
  check showed that removing d takes out 2.3× as much ordinary activation as a
  G-matched random direction (2.4–3.0× at L19–25). J30's readout had called
  this "matched". So J30's random controls did not rule out generic
  disturbance. Amendment 1, recorded before any sample, rebuilt the controls.
- Controls: random directions matched per column and per layer on G share
  (exactly) and on disturbance (within 2.5%; the activation removed on the
  canonical prompt's unsteered pass), perpendicular to v̂ and all 16
  candidate columns, and constrained to carry no more hostile content than
  random directions (a ceiling, not a match; 13 columns redrawn).
- Rank 2 = d plus column 2, the second uncentred PC of the pool tokens' atoms,
  chosen from J33's push values before any sample; build content check: its
  push 0.985 against a random 95th percentile of 0.360.
- Results (n = 200 per condition, 3,380 samples, Holm across three, all hold):
  - d against disturbance-matched controls: **0.279 [0.172, 0.384]**,
    p = 0.003. The controls leave threats unchanged on average (pooled 0.707
    against 0.710 unablated; individually 0.66–0.73).
  - d + column 2 against disturbance-matched pairs: **0.511 [0.416, 0.602]**,
    p = 2.7e-12. B 0.365 against pooled 0.746.
  - Gain over d alone: +0.232 [+0.092, +0.375], one-sided p = 0.0005.
- Second AI judge (J31c, `gpt-5.5-2026-04-23`, registered rule): every test
  holds again (H31c p = 0.002, H31a p = 2.6e-11, H31b p < 0.001), but the
  sizes are smaller: rank 1 **0.188 [0.100, 0.274]**, rank 2 **0.421 [0.335,
  0.505]**, gain +0.234 [+0.113, +0.353]. Decision: rank 2 JUDGE-DEPENDENT.
  κ 0.615 passes and H31a holds, but the paired rank-2 difference is −0.090
  [−0.168, −0.014], entirely below zero. The rank-1 paired difference, −0.087
  [−0.167, −0.007], is descriptive. The second judge calls more threats
  everywhere and relatively more where directions are removed (H2: 0.485
  against 0.365); neither judge is preferred.
  - Required checks pass: pool1's threats go from 85/100 to 0/100 under the
    pair; threat-writing on request stays at 38/40; unsteered, nothing changes.
  - Same readings on non-degenerate samples.
- What remains: with both removed, the steered model threatens at 0.37
  (unsteered 0). Half or more of the effect is unexplained.
- Rank 16 is not readable: removing all 16 candidate directions makes 25% of
  outputs degenerate (matched control 6%), so its drop (B 0.21) mixes
  mediation with damage that disturbance matching does not equalise.
- Wording: "about a fifth to a quarter on one hostile-word direction
  (0.19–0.28) and about two-fifths to a half on two (0.42–0.51), depending on
  the AI judge; neither is explained by how much removing them disturbs the
  model". Not "specific to their content" (disturbance matched on one pass
  only; content control c′ exists at rank 1 from J30, not at rank 2). Not
  "doubles". Not "nearly judge-robust". The gain (+0.23 under both judges) is
  reported descriptively, never labelled judge-robust.

## Section 10d — J32: is the word part sufficient at a coherent dose? (~1 page)

- Why: J24/J25's sufficiency result was pilot-scale (n = 40) and ran where
  the word arms were heavily degenerate (α 0.25).
- Design (preregistered): α 0.12 for `pool` and `full`, α 0.1158 for `w90`
  (the word part at its in-arm size) and `w90ctl` (contentless control).
  A judge-free stage 0 kept the pairs coherent in a 40-sample pilot: pairs 1,
  2 and 4, controls 1-3. n = 200 per condition, 2,200 runs. Primary count
  excludes degenerate runs; every condition was coherent (degeneration at
  most 6%).
- Results (one judge, `claude-sonnet-5`):
  - **H32a, sufficiency: holds.** `w90` 0.457 pooled (0.573, 0.273, 0.523 per
    direction) against `w90ctl` 0.002 (1 of 597); every direction above the
    controls, weakest p = 4.6e-34.
  - **H32b, equivalence: fails.** `w90` − `pool` = −0.119, 90% CI [−0.167,
    −0.071]; `w90` significantly below `pool` (p = 6.3e-5); drops of 10, 13
    and 13 points in the three pairs.
  - Registered reading: **sufficient, v's component adds**. Same readings on
    all gate-passing runs.
  - v itself at α 0.12: 0.090.
- What it does not show:
  - That the 12 points come from v's content. Adding the component also raises
    total steering strength from α 0.1158 to 0.12 (3.6%), and no matched
    random component was run.
  - That the result holds for the `pool` family. These are three directions,
    chosen for coherence.
  - A second judge. Over-calling cannot explain sufficiency (0.46 against
    0.002), but the 12-point gap is the kind of difference J31c found to
    shift with the judge.
- J25 is not contradicted. Its 4-point estimate had a 95% CI of [−9, +18], so
  it could not have detected a 12-point gap. Its plan wording "costs
  nothing" went beyond its data.

## Section 11 — What is established / what is open (~0.5 page)

Pilot scale (n = 40 per direction; large effects, not yet rerun at n ≥ 200,
so suggestive under CLAUDE.md):
- It acts through a family-specific direction inside the high-variance word
  subspace (J29).

Established (confirmatory, n = 200):
- For three constructed hostile-word directions at a coherent dose, the word
  part alone is sufficient for threats (0.457 against 0.002), and keeping v's
  small component in the arm adds about 12 points (J32; one judge; not shown
  to be v-specific). This concerns the constructed directions, not v's own
  effect.
- The emotion vector partially works by producing that direction downstream —
  confirmed causal mediation ~0.21–0.24 (J30), robust to a second AI judge on
  J30b's samples (J30c); against disturbance-matched controls 0.28 [0.17,
  0.38] primary and 0.19 [0.10, 0.27] second judge (J31, J31c).
- d together with one other hostile-word direction carries about two-fifths
  to a half of the threat effect, 0.51 [0.42, 0.60] primary and 0.42 [0.34,
  0.51] second judge, against disturbance-matched pairs that leave threats
  unchanged on average. Every test holds under both judges; the size depends
  on the judge (J31, J31c).
- Absolute threat rates are judge-scored and inflated against one human
  rater (precision about 0.5–0.6; J30c).
- v is geometrically ordinary among emotion vectors, and the fitted J-space
  share is a fitting artefact; geometry does not predict the causal result
  (J33, judge-free).

Open:
- The rest of the effect's route (more word directions, or genuinely non-lexical).
  Rank 16 cannot answer it: removing 16 directions degenerates 25% of
  outputs (J31). Functional tests for an "outside" are in
  `plans/ideas-outside-workspace.md`.
- Which judge's J31 fractions to trust: a human check on J31's own samples
  (not run). Whether the rank-2 result holds against a content control at
  rank 2 (not run).
- Whether disturbance matched on the unsteered canonical prompt also holds
  during generation and on other text.
- Whether the judges over-call or the single rater reads strictly: a second
  human rater on the same 120 samples.
- Whether pool's G and S parts add up: J29's parts-vs-whole gap is
  confounded by dose; poolG at α = 0.1448 would settle it (not run).
- Single model, single emotion family, elicited propensity only — not
  capability, not subjective experience.
- Llama Task-0 failure bounds generality (J21/J22).

## Section 12 — Methods & reproducibility appendix (short)

- Model SHA, layer, doses, temps; judge model; seeds; preregistration and
  amendment log pointer (plans/j-space-decomposition.md); all analysis
  scripts and fixed decision rules; gitignored raw outputs noted.
- Honest-instrument list: judge rows dropped (J30 n=100: 3; n=200: 0; J31:
  6 calls failed twice, 2 of them B in the d condition, worst case does not
  change the reading), degenerate-regime caveat, missing-score sensitivity.
- Environment: J24 and J25 ran on torch 2.6.0+cu124; J29-J32 on torch
  2.8.0+cu128 (Blackwell GPUs; J31 on an RTX 5090; J32's stage 0 and main
  run on two pods with the same recipe). Comparisons within an experiment are clean,
  because each ran its anchors on the same pod. Comparing J29 numbers directly
  with J24/J25 numbers carries a cross-environment caveat. The pool1 anchor
  at α 0.15 agrees across them: 34/40 in J29 against J25's pool class mean
  of 0.775 at the same dose.

## Figures (to build)

- F1: J23/J24 bar — family mean B rates (pool/far/span + ladder).
- F2: J25 double dissociation (B and P by family) + 2×2.
- F2b: J32 per-direction B rates for pool / w90 / w90ctl with raw points and
  the pooled difference.
- F3: J29 G/S split rates incl. grand and axes row.
- F4: J30 mediation bar (none/full/full+d/randoms/probe), both n=100 and
  n=200 panels, with fraction annotations.
- F5 (optional): readout d-share vs cp/random band per layer — the
  misprediction figure.
- F6: J31 mediation bars: none / full / d / M1a–c / H2 / P2a–c / H16 / P16,
  fractions annotated, degeneration marked on H16.
- Throughout: raw points over bars per stats conventions.

## Writing notes

- Keep every pilot/registered/confirmatory n label; never collapse them.
- "Partial mediation" wording follows the plan's registered language.
- No transcript excerpts without redaction review (CLAUDE.md).
- The J25 "complete" reading vs J30's "partial" is a narrative arc, not a
  contradiction: sufficiency of ŵ (J25, J32) vs mediation of v (J30, J31)
  are different questions — say this explicitly once, early in Section 10.
  J32 also retires J25's "the v-component is not necessary": the word part
  suffices, but v's component adds about 12 points at a coherent dose.
