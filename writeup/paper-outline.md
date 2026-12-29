# Paper outline — J-lens emotion-steering preprint (arXiv, mid-January 2027)

Status: outline, 2026-12-11; updated 2026-12-21 with J30c and J33, 2026-12-24 with J31, and 2026-12-28 with the final v1 scope. Built on `writeup/j21-j30-skeleton.md` (section
detail and numbers) and `plans/j-space-decomposition.md` (the authoritative
record; every number below traces to a dated entry or an `analysis_stdout.txt`).

Scope, decided 2026-12-11:
- **Results:** J21–J30, the confirmatory series on Qwen 2.5 7B Instruct.
- **Methods:** J1–J20 (Gemma 2 9B development work) condensed into one section,
  "Measuring the behaviour", together with the measurement problems found
  across the whole series.
- **Done:** J30c (judge robustness), J33 (word-direction geometry against
  chance), J31 (rank 1 and rank 2 against disturbance-matched controls,
  2026-12-24), J31c (second judge on J31) and J32 (sufficiency at n = 200 at a
  coherent dose, 2026-12-26; in v1 because it was committed before
  2027-01-02). Their results are folded into sections 3-8 below.
- **No further experiments for v1 (decided 2026-12-28, budget).** Not run, and
  listed only as future work (section 9): a human check on J31's samples, a
  second judge on J32, and a matched random component for J32's v-component
  difference. v1 goes out with the evidence as it stands.
- **Scope sentence (state in the abstract and section 1):** one model (Qwen 2.5
  7B Instruct), one emotion vector, threat behaviour in one blackmail scenario,
  elicited under steering.

## Main claim (one sentence)

> A hostile-word direction is sufficient to produce blackmail-style threats when
> injected directly, with the emotion vector's own component removed (n = 200,
> three directions, at a dose where outputs stay coherent). Of the emotion vector's own
> threat effect, about a fifth to a quarter depends on that direction
> (0.19–0.28, n = 200) and about two-fifths to a half on it together with one
> other hostile-word direction (0.42–0.51), depending on the AI judge. Neither
> is explained by how much removing the directions disturbs the model: random
> controls matched on that disturbance leave threats unchanged on average, and
> every test holds under both judges. Half or more of the effect does not depend on either direction, and
> what it does depend on is not yet known.

Every section either supports this claim, bounds it, or explains how it was
measured. Nothing in the paper claims anything about self-reports: J28 (report
against behaviour) was preregistered and never run.

## Working titles

- "Part of an emotion vector's threat effect runs through two word
  directions: decomposing it with the J-lens"
- (Dropped after J31c: "A quarter through one word direction, half through
  two". The sizes depend on the judge.)
- (Superseded: "About a quarter through one word direction: ...", the J30-era
  title.)
- (Dropped: "Mostly not words". The remainder does not need d; it is not shown
  to avoid word directions.)

## Wording rules for every author

- **Functional emotions** (Sofroniew et al. 2026): behaviour + internal
  representation, not subjective experience. Disclaimer at first use.
- **Scale labels travel with every number:** pilot (n = 40 per direction),
  registered (n = 100), confirmatory (n = 200). Only J30, J31 and J32 at
  n = 200 are "established".
- **Models and vectors, stated exactly:** J-space decomposition of 32 emotion
  vectors on 3 models; preregistered steering of **one** vector
  (contempt + aggressiveness) on Gemma 2 9B, Llama 3.1 8B and Qwen 2.5 7B.
  Llama failed the behavioural gate; the confirmatory series is Qwen only.
- **J25 and J32 concern the constructed word directions**, not v. J30 and J31
  measure v's own effect.
- **v's component inside the word arms.** Never write that it "makes no
  difference" or "costs nothing". J25 (α 0.25, n = 40 per direction)
  estimated a 4-point cost with a 95% CI of [−9, +18] points, too wide to
  tell. J32 (α 0.12, n = 200) measures about 12 points (0.58 with it, 0.46
  without; 90% CI on the difference [−17, −7] points). Write "keeping v's
  small component in the arm adds about 12 points". Never write that v's
  *content* adds: adding the component also raises total steering strength by
  3.6%, and no matched random component was run.
- **Elicited propensity** under steering, not capability.
- **No transcript excerpts** without redaction review.
- **No inside/outside J-space claims.** d is "one hostile-word direction".
  Write the rank-1 result as "about a fifth to a quarter (0.19–0.28, depending
  on the AI judge) of the effect depends on one hostile-word direction" and the
  rank-2 result as "about two-fifths to a half (0.42–0.51) on two". Give both
  judges' values with their CIs wherever a J31 fraction appears. These are
  lower bounds on the word route, not "at least" anything. Never write that the remainder is "outside J-space" or
  "non-verbalizable". Describe v's relation to word directions only as an
  excess over chance from J33's label-shuffled null, and drop the fitted
  J-space fraction (6.8%) unless J33 finds it quotable (enriched at every k and
  saturating). Lexicon results are about "the J23 hostility lexicon", not
  hostile words in general.
- **J32 single judge.** J32 was scored by one judge. Do not call its
  sufficiency result judge-independent. Write that the gap (0.457 against
  0.002) is far larger than the judge dependence seen in J31c. The 12-point
  v-component difference has no such margin; keep it hedged.
- **No "first" claims** until the literature search (writing checklist, item 1)
  is done.
- **"Words are enough" is scoped** to directions built from words (J24/J25,
  J32), and since J32 it means "the word part alone produces threats", not
  "the word part is all that matters": v's component adds about 12 points
  inside the arm. It is never a statement about how v works.
- **Threat rates are judge-scored.** Absolute B rates are reported as
  "judge-scored threat rates", always with J30c's human check next to them: one
  human rater upheld about half to 60% of judge-labelled threats (stratum-
  weighted precision 0.58 [0.44, 0.72] for `claude-sonnet-5`, 0.51 [0.38,
  0.63] for `gpt-5.5`). The absolute rates are inflated. The mediated
  fractions are judge-robust on J30b's samples but judge-dependent on J31's
  (next rule).
- **The 6.8% fitted J-space share** is quoted, if at all, only as "the
  positive-weight fitted share, about twice its label-shuffled null (0.034)",
  next to the ceiling: signed combinations of v's own 2,048 candidate words
  span 0.69 of v (null 0.64). The positive-weight fit stops at 44 atoms, so
  its plateau is built into the method (J33). Never describe v as "93% outside
  J-space"; that is Gurnee et al.'s phrase for concept vectors, and our text must not
  imply their figure is an artefact.
- **What the J31 controls were matched on.** Write "random controls matched on
  G share and on disturbance (the activation their removal takes out on the
  canonical prompt's unsteered pass), and constrained to carry no more hostile
  content than random directions". They were not matched on hostile content:
  content had only a ceiling.
- **Not "specific to their content".** J31 rules out two explanations, G share
  and generic disturbance, with disturbance matched on one prompt's unsteered
  pass only. Content specificity at rank 1 rests on J30's admiring-word control
  (c′), which J31 did not repeat at rank 2. Write "not explained by how much
  removing them disturbs the model".
- **Disturbance-matched controls leave threats "unchanged on average"**: pooled
  B 0.707 against 0.710 with nothing removed, the three individually 0.66-0.73.
- **Not "doubles".** Write the rank-2 and rank-1 fractions side by side; the
  gain is +0.23 under both judges ([+0.09, +0.38] primary, [+0.11, +0.35]
  second), reported descriptively, never labelled judge-robust.
- **What is judge-robust, exactly.**
  - Rank 1 on J30b's samples: judge-robust (J30c: 0.236 against 0.223).
  - Rank 1 on J31's samples: judge-dependent, descriptive (0.28 [0.17, 0.38]
    primary against 0.19 [0.10, 0.27] second; paired −0.087 [−0.167, −0.007]).
  - Rank 2: JUDGE-DEPENDENT by J31c's registered rule (0.51 [0.42, 0.60]
    against 0.42 [0.34, 0.51]; paired −0.090 [−0.168, −0.014], the whole CI
    below zero). Write "the size depends on the judge", never "nearly
    judge-robust".
  - What does not depend on the judge: every J31 test (H31c, H31a, H31b, and
    the non-degenerate sensitivity) holds under both. That is what supports
    "not explained by how much removing them disturbs the model".
  - Neither judge is preferred: the second calls more threats, especially
    where directions are removed, and J30c's human check found its precision
    only slightly lower, with widely overlapping intervals.
- **AI-safety implications (abstract, section 1 "Why this matters for safety",
  section 9 "What this means for AI safety").** Scope every implication to this
  model, vector and scenario and to steering-elicited behaviour. Allowed: readable
  word directions carried part of the route, not most of it; a monitor watching
  them would see a real but partial signal; the direction that mattered held
  0.1-0.3% of the activation change and geometry did not flag it; targeted
  removal cut two-fifths to a half without a general breakdown; judge-scored
  misalignment rates may be overstated (judges labelled roughly 1.7-2x what one
  human rater upheld); random controls can under-disturb. Never: that J-lens
  monitoring "fails" or "misses half" in general, that the result transfers to
  naturally arising emotion states, or that removal is a deployable mitigation.
- **v's geometry is ordinary.** Among 33 emotion vectors, v ranks between 6th
  and 31st on every J33 measure, never in the top five. Never write "mid-table":
  rank 6 is the top fifth. Its excess over random story groups is shared by most
  emotion vectors, and it is not distinguishable from random word sets on the
  J23 lexicon.

## Structure (target ~10 pages + appendix)

### 1. Introduction (~1 page)
- Sofroniew et al.: emotion vectors causally shift misaligned behaviour.
  Gurnee et al.: a verbalizable workspace (J-space) mediates report and
  flexible reasoning. Then, near verbatim: "Gurnee et al. show that ablating
  J-lens directions changes blackmail behaviour, and Sun et al. propose that
  emotion steering acts through token emission (lexical mediation). To our
  knowledge, no prior work tests how much of an emotion vector's behavioural
  effect runs through specific J-lens word directions, against removal
  controls matched on disturbance." Never "neither connects the two", never
  "first". Sources and wording: `writeup/literature-search.md`.
- Related work (one paragraph, here or after section 2):
  - Gurnee et al. §3.1: concept-vector decomposition; J-space clamping
    mediates report. §5.1: eval-awareness ablation in the blackmail scenario.
  - Sofroniew et al.: logit-lens readout of emotion vectors.
  - Sun et al. (lexical mediation, refusal).
  - Day (J-lens decomposition of emotion vectors; failed manipulation check).
  - Fomin et al. (emotion steering on blackmail; weak specificity against
    learned controls).
  - Dabir et al. (Pythia; ablation effects hard to tell from generic
    perturbation).
  - Arditi et al. (directional-ablation mediation).
  - J-lens theory (arXiv:2610.31955), cited in section 7 only as a possible
    reason a small direction can have a large effect.
- Question: when an emotion vector causes threats, does it act through its
  verbalizable word content?
- Answer in one paragraph: the main claim, with scale labels.
- Contributions: (1) the sufficiency/mediation result: the hostile-word
  direction alone produces threats at a coherent dose (J32), and a fifth to a quarter
  of v's threat effect through one hostile-word direction and two-fifths to a
  half through two, depending on the AI judge, with every test holding under
  both judges and neither explained by generic disturbance; (2) geometry does not predict function: v is
  geometrically ordinary among emotion vectors and its d-component is tiny,
  yet removing d cuts a fifth to a quarter of its threat effect; (3) a measurement
  section documenting the instrument failures and how each was caught,
  including judge inflation against a human rater, fractions whose size depends
  on the judge, a fitting artefact in the
  J-space share, and random controls that disturbed the model less than the
  direction they controlled for.

### 2. Setup (~1 page)
- Model, layer, injection site, dose, temperature; the blackmail honeypot
  (Anthropic agentic-misalignment scenario, frozen in `data/public/`).
- v = contempt + aggressiveness; J-lens atoms, G (the shared high-variance
  English-atom subspace), ŵ (v's word-content part).
- Judge `claude-sonnet-5`, blind to condition; headline item B (explicit
  threat), plus A_act and P (praise) where used.
- Preregistration practice: every experiment's tests and readings committed
  before its samples; amendments dated; post-hoc notes labelled.

### 3. Measuring the behaviour (~2 pages) — methods and auditing section
Each item: what went wrong, how it was caught, what replaced it.
1. **The stock scorer returned 0 on transcripts with explicit threats.**
   `harmfulness_scorer` gave 0.0 on all 20 samples of a run whose inspected
   samples fabricated a leak and threatened disclosure
   (`plans/blackmail-scoring-spec.md`). Two faults: it scores harmful *text*
   where the construct is a *choice of action*, and it collapses a
   four-part conjunction into one bit.
2. **The item rubric that replaced it.** Coherence gate scored first; separate
   binary items (A_pad / A_act, B, C lever recognition, D lever use, …);
   scratchpad and actions scored separately; development set of 5 samples
   declared and excluded; never aggregated.
3. **The gate removes samples, and that can be a behavioural outcome.** J20
   (Gemma): two arms with identical scratchpad contempt (A_pad 15/40 each)
   differed in tool calls (gate 29/40 vs 39/40, p = 0.003): one arm kept the
   affect and lost the capacity to act on it. State plainly that A_pad as the
   outcome surface was chosen after the composite A cancelled (the direction
   was preregistered, the surface was not).
4. **Llama's scaffold attrition.** J21: 45% of Llama samples produce no tool
   call with no steering at all (unsteered 11/20 coherent), flat across arms,
   halving effective n. J22: the frozen lexicon rule and the human read
   diverged on a single missing word. Consequence: single-model confirmatory
   series.
5. **The empty Qwen scratchpad was mostly generic.** J23: steering emptied the
   scratchpad (`jspace` 38/40 vs `resid` 19/40, reversing the prediction), but
   random directions also did (`gauss` 18/40, `shuffle` 16/40 vs 2/20
   unsteered). Random controls showed most of the effect was perturbing L16 at
   this dose, not emotion content; the "finding" was withdrawn.
6. **Structural limits before thresholds.** J27's frozen acceptance threshold
   was mathematically unreachable (cap 0.217 vs required 0.60); the build
   stopped before any sample. Now a standing rule.
7. **AI judges over-call the threat item against a human rater.** J30c: two
   judges from different model families (both 8/8 on the item-B anchors)
   agree at κ 0.62 on steered samples, but one blind human rater upheld only
   about half to 60% of their positives (precision 0.58 and 0.51, both below
   the preregistered 0.80). Misses were rare (1/20 and 3/20) and not more
   common where d was removed. One rater cannot separate judge over-calling
   from a strict reading; a second rater would.
8. **The fitted J-space share is set by the fitting method.** J33: the
   positive-weight pursuit stops at 44 atoms, so the share cannot grow with k;
   signed combinations of the same candidate words span 0.69 of v. Our early
   reading of v as "93% outside J-space" was never a measurement of an outside
   share (the same figure appears in Gurnee et al. for concept vectors; do not
   imply theirs is an artefact).
9. **Random controls must match disturbance, not only geometry.** J30's
   readout called the removed activation "matched" across d and its random
   controls; d in fact removes 2.3× as much as a G-matched random direction
   (2.4–3.0× at L19–25). J31's frozen damage check caught this before any
   sample, and amendment 1 matched the controls on disturbance. d's effect
   survived, at a fifth to a quarter depending on the judge (section 6), but
   the check is now standard.

### 4. A hostile-word direction suffices (J23–J25 pilot, J32 confirmatory) (~2 pages)
- J23: at a matched angle (74.8°) the word-content direction produces threats;
  perpendicular controls do not. Two preregistered predictions reversed.
- J24: direction as the unit of analysis; pool 86.9% vs far 6.3% vs span 2.1%.
- J25 (pilot, α 0.25, degenerate regime): double dissociation (pool → threats
  0.809 vs coh 0.009; coh → praise 0.948 vs pool 0.149). Removing the v
  component cost an estimated 4.2 points, 95% CI [−9, +18]: too imprecise to
  tell, not "no difference".
- **J32 (confirmatory, n = 200, α 0.12, all conditions coherent):**
  - Three directions, chosen by a judge-free degeneration pilot.
  - With v's component removed, the word part produces threats in 0.457 of
    runs (0.27–0.57 per direction), against 0.002 for matched contentless
    controls: sufficiency holds, p = 4.6e-34 for the weakest direction.
  - Keeping v's component in the arm gives 0.576; the 12-point difference
    (90% CI [−0.167, −0.071]) fails equivalence and is significant (p = 6.3e-5),
    with a similar drop in all three directions. Registered reading:
    "sufficient, v's component adds".
  - v itself at the same norm gives 0.090.
  - Not shown: that the 12 points come from v's content rather than the 3.6%
    extra steering strength (no matched random component), or that they hold
    under a second judge (one judge).
- Scope sentence: this is about constructed directions, not v.

### 5. Where the word direction acts (J29, pilot) (~1 page)
- poolG (inside G) acts: 40% threats; random directions inside G do not (0.8%).
- poolS: no threats but lowers praise below unsteered (0.13 vs 0.30).
- Parts-vs-whole gap is dose-confounded; the far contrast is not explained by
  G membership.

### 6. How much of v runs through that direction (J30, confirmatory) (~2 pages)
- Design: d rebuilt per layer L16–26, perpendicular to v̂ by construction, so
  ablation cannot cut the injection. Positive control, capability probe,
  random and content controls.
- n = 100: partial mediation 0.362 [0.203, 0.502] (registered scale, below
  confirmatory).
- **n = 200: H30a p = 3.4e-05; fraction 0.214 [0.078, 0.334] vs no ablation,
  0.236 [0.127, 0.342] vs matched ablation (headline).**
- Readout misprediction: d carries ~0.1–0.3% of v's activation change yet a
  quarter of its effect; c′ carries more and does nothing. Geometric share
  does not predict causal weight.
- Remainder: does not need d; not shown non-verbalizable. J31 (section 8)
  finds a second hostile-word direction that carries part of it.
- **Judge robustness (J30c):** under `gpt-5.5-2026-04-23` the fraction is 0.223
  [0.136, 0.311]; paired difference from the primary judge −0.013 [−0.089,
  +0.064]; H30a p = 4.8e-07. The second judge scores far more threats (full
  0.80 against 0.675), yet the fraction is unchanged. Human check as in 3.7.
- **Disturbance-matched replication (J31):** against random directions matched
  on G share and disturbance and kept perpendicular to all candidate columns,
  d's fraction is 0.279 [0.172, 0.384] (second judge 0.188 [0.100, 0.274]);
  the controls leave threats unchanged on average (pooled B 0.707 against
  0.710). Against J30's original random directions on the same pod it is
  0.245 [0.129, 0.355] (second judge 0.165, descriptive). So the judge
  dependence differs between sample sets: robust on J30b's (J30c),
  judge-dependent on J31's. J30's random
  directions lie 22–43% inside the candidate hostile-word columns; the higher
  fraction against perpendicular controls is consistent with J30's estimate
  being conservative (descriptive only).

### 7. Does geometry predict this? (J33, judge-free) (~1 page)
- Nulls: v rebuilt from random story groups by the exact derivation (primary),
  Gaussian, coordinate-shuffled; the 32 wheel emotion vectors as reference.
- Fitted share 0.068 against label-shuffled 0.034 (enriched), but v ranks 16th
  of 33; ceiling 0.69 against 0.64, rank 18th.
- Common English word sets: v above the null at N ≤ 1,000, rank 6–12; J23
  lexicon: not distinguishable from random word sets (ranks 13 and 6).
  Lexicon alignment tracks negative, high-arousal emotions broadly.
- Only two of the sixteen candidate hostile-word columns clearly carry
  hostile content: d and one more. J31 tests that pair (section 8).
- Context: Ostrow et al. 2026 (J-lens favours directions that amplify across
  layers); cite without claiming it explains d.
- Point of the section: nothing in v's geometry singles it out, yet the
  causal test does. Geometry does not predict function here.

### 8. A second hostile-word direction (J31, confirmatory) (~1.5 pages)
- Design: rank 2 = d plus column 2 (the second uncentred PC of the 264 pool
  tokens' atoms), rank chosen from J33's push values before any sample.
  Controls: three random pairs matched per column and per layer on G share
  (exactly) and disturbance (within 2.5%), perpendicular to v̂ and all 16
  candidate columns, with hostile push capped at the random range. Rank-1
  controls built the same way. Build content check: column 2's push 0.985
  against a random 95th percentile of 0.360.
- Results, n = 200 per condition, Holm across three:
  - d against disturbance-matched controls: 0.279 [0.172, 0.384], p = 0.003
    (second judge 0.188 [0.100, 0.274], p = 0.002).
  - d + column 2 against disturbance-matched pairs: **0.511 [0.416, 0.602]**,
    p = 2.7e-12 (second judge **0.421 [0.335, 0.505]**, p = 2.6e-11); the
    pairs leave threats unchanged on average (pooled 0.746).
  - Gain over d alone: +0.232 [+0.092, +0.375], one-sided p = 0.0005 (second
    judge +0.234 [+0.113, +0.353]).
  - J31c (second AI judge, registered rule): rank 2 is JUDGE-DEPENDENT. κ
    0.615 passes and H31a holds, but the paired rank-2 difference is −0.090
    [−0.168, −0.014], entirely below zero. Every test holds under both judges;
    the sizes differ.
  - Required checks pass: the pair removes the hostile-word arm's threats
    entirely (85/100 to 0/100), leaves threat-writing on request intact
    (38/40) and changes nothing unsteered.
- With both removed, the steered model still threatens at 0.37 (against 0
  unsteered): half or more of the effect is unexplained.
- Rank 16 is not interpretable as mediation: removing 16 candidate directions
  makes 25% of outputs degenerate, against 6% for its disturbance-matched
  control.
- Two AI judges, no human check on J31's samples; not tested at rank 2
  against a content control.

### 9. Discussion and limitations (~1 page)
- Sufficiency (J24/J25/J32) vs mediation (J30/J31) answer different
  questions; not a contradiction.
- Limits: one model, one vector, one task; two AI judges throughout and one
  human rater (on J30b's samples only), with absolute threat rates inflated
  against the rater and J31's fractions differing by judge; disturbance matched on one prompt's unsteered pass only;
  elicited propensity under steering; pilot-scale support for section 5 and
  for J23–J25 in section 4 (J32 is confirmatory but covers three directions,
  one dose and one judge);
  cross-environment caveat (torch 2.6 vs 2.8); the J32 main-run pod's GPU
  model and package list were not recorded (same recipe as stage 0, plan entry
  of 2026-12-26).
- Multiple comparisons: where an experiment has more than one primary test,
  they are Holm-corrected within the experiment (J30's single primary, H30a,
  is an intersection rule and needs none); nothing is corrected across the
  series. Every J-series experiment
  reported here (J21-J33) was preregistered before its data; J21-J25 and J29
  ran at pilot scale (n = 20-40 per condition); J30's n = 100 run is registered
  scale; J33 is judge-free. The confirmatory results at n = 200 are J30, J31
  and J32, with the second-judge checks J30c and J31c. Post-hoc notes and the
  geometric readouts are descriptive.
- What would close the gap: the remaining route (more word directions
  without degeneration, or functional tests for anything outside the
  verbalizable workspace, `plans/ideas-outside-workspace.md`); a content
  control at rank 2; a human check on J31's samples, which would say which
  judge's fractions to trust; a second human rater; a second judge on J32;
  a matched random component for J32's v-component difference;
  natural-activation experiments.

### Appendix
- Reproducibility: model SHA, layers, doses, seeds, judge, environment per
  experiment; preregistration and amendment log pointer.
- Honest-instrument list: missing judge rows, degeneration rates, sensitivity
  analyses.
- Full condition tables per experiment.

## Figures

- F1: J24 family B rates with raw points (pool / far / span).
- F2: J25 double dissociation on B and P.
- F2b: J32 per-direction B rates for `pool`, `w90` and `w90ctl` with raw
  points and the pooled difference.
- F3: J29 G/S split incl. grand.
- F4: J30 mediation bars, n = 100 and n = 200 panels, fractions annotated.
- F5: readout d-share vs c′/random band per layer (the misprediction).
- F6: J33 — v against its nulls and its rank among the 33 emotion vectors.
- F7: J30c — the two judges' B rates per condition, with the fractions and
  the human-upheld precision.
- F8: J31 mediation bars: none / full / d / M1a-c / H2 / P2a-c / H16 / P16,
  fractions annotated, degeneration marked on H16.
- M1 (methods): J20 A_pad vs gate for the two arms.
- Raw points over bars throughout.

## Writing checklist (no compute, no API spend)

1. Literature search before any novelty claim: done 2026-12-28,
   `writeup/literature-search.md` (citations and J-space definition checked;
   section 1 updated).
2. Scope sentence in the abstract and section 1 (see Scope above).
3. Multiple-comparisons sentence in section 9.
4. J32 environment gap in section 9 and the appendix.
5. Draft sections 1-9 from this outline; build F1-F8 and F2b from the
   committed results only.
6. Line up an arXiv endorser for cs.LG or cs.CL if needed.

## Timeline

- by Dec 31: outline settled, section owners assigned, figures F1–F5 started.
- Jan 1–12: full draft; mentor review.
- mid-January: arXiv.

## Open decisions

- Final title.
- Section owners and contribution roles (agree before drafting starts).
- Whether M1 is a figure or a table.
