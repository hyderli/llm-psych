# Paper outline — J-lens emotion-steering preprint (arXiv, mid-January 2027)

Status: outline, 2026-12-11; updated 2026-12-21 with J30c and J33. Built on `writeup/j21-j30-skeleton.md` (section
detail and numbers) and `plans/j-space-decomposition.md` (the authoritative
record; every number below traces to a dated entry or an `analysis_stdout.txt`).

Scope, decided 2026-12-11:
- **Results:** J21–J30, the confirmatory series on Qwen 2.5 7B Instruct.
- **Methods:** J1–J20 (Gemma 2 9B development work) condensed into one section,
  "Measuring the behaviour", together with the measurement problems found
  across the whole series.
- **In v1 only if committed by 2027-01-02:** J31 (rank-2 ablation: d plus the
  one other clearly hostile direction, against matched random pairs) and J32
  (sufficiency at n = 200, coherent dose), both run by Haydar. Without them,
  the paper states the remainder's route as open (J31) and keeps J24/J25 as
  pilot motivation with the degeneration caveat (J32's fallback).
- **Done:** J30c (judge robustness) and J33 (word-direction geometry against
  chance). Their results are folded into sections 3, 6 and 7 below.

## Main claim (one sentence)

> A hostile-word direction is sufficient to produce blackmail-style threats when
> injected directly (pilot, n = 40 per direction), but only about a quarter of
> the emotion vector's own threat effect depends on it (0.24 [0.13, 0.34],
> n = 200; 0.22 under a second AI judge); the remainder's route is open.

Every section either supports this claim, bounds it, or explains how it was
measured. Nothing in the paper claims anything about self-reports: J28 (report
against behaviour) was preregistered and never run.

## Working titles

- "About a quarter through one word direction: decomposing an emotion
  vector's threat behaviour with the J-lens"
- (Dropped: "Mostly not words". The remainder does not need d; it is not shown
  to avoid word directions.)

## Wording rules for every author

- **Functional emotions** (Sofroniew et al. 2026): behaviour + internal
  representation, not subjective experience. Disclaimer at first use.
- **Scale labels travel with every number:** pilot (n = 40 per direction),
  registered (n = 100), confirmatory (n = 200). Only J30 at n = 200 is
  "established".
- **Models and vectors, stated exactly:** J-space decomposition of 32 emotion
  vectors on 3 models; preregistered steering of **one** vector
  (contempt + aggressiveness) on Gemma 2 9B, Llama 3.1 8B and Qwen 2.5 7B.
  Llama failed the behavioural gate; the confirmatory series is Qwen only.
- **J25 concerns the constructed word directions**, not v. J30 is the only
  measurement of v's own effect.
- **Elicited propensity** under steering, not capability.
- **No transcript excerpts** without redaction review.
- **No inside/outside J-space claims.** d is "one hostile-word direction".
  Write the J30 result as "about a quarter (95% CI 13–34%) of the effect depends
  on one hostile-word direction", which is a lower bound on the word route, not
  "at least a quarter". Never write that the remainder is "outside J-space" or
  "non-verbalizable". Describe v's relation to word directions only as an
  excess over chance from J33's label-shuffled null, and drop the fitted
  J-space fraction (6.8%) unless J33 finds it quotable (enriched at every k and
  saturating). Lexicon results are about "the J23 hostility lexicon", not
  hostile words in general.
- **"Words are enough" is scoped** to directions built from words (J24/J25,
  J32). It is never a statement about how v works.
- **Threat rates are judge-scored.** Absolute B rates are reported as
  "judge-scored threat rates", always with J30c's human check next to them: one
  human rater upheld about half to 60% of judge-labelled threats (stratum-
  weighted precision 0.58 for `claude-sonnet-5`, 0.51 for `gpt-5.5`). The
  mediated fraction is judge-robust; the absolute rates are inflated.
- **The 6.8% fitted J-space share** is quoted, if at all, only as "the
  positive-weight fitted share, about twice its label-shuffled null (0.034)",
  next to the ceiling: signed combinations of v's own 2,048 candidate words
  span 0.69 of v (null 0.64). The positive-weight fit stops at 44 atoms, so
  its plateau is built into the method (J33). Never "93% outside J-space".
- **v's geometry is ordinary.** Among 33 emotion vectors, v ranks mid-table on
  every J33 measure. Its excess over random story groups is shared by most
  emotion vectors, and it is not distinguishable from random word sets on the
  J23 lexicon.

## Structure (target ~10 pages + appendix)

### 1. Introduction (~1 page)
- Sofroniew et al.: emotion vectors causally shift misaligned behaviour.
  Gurnee et al.: a verbalizable workspace (J-space) mediates report and
  flexible reasoning. Neither connects the two.
- Question: when an emotion vector causes threats, does it act through its
  verbalizable word content?
- Answer in one paragraph: the main claim, with scale labels.
- Contributions: (1) the sufficiency/mediation result, with the mediated
  fraction robust to a second AI judge; (2) geometry does not predict function:
  v is geometrically ordinary among emotion vectors and its d-component is
  tiny, yet removing d cuts a quarter of its threat effect; (3) a measurement
  section documenting the instrument failures and how each was caught,
  including judge inflation against a human rater and a fitting artefact in
  the J-space share.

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
   signed combinations of the same candidate words span 0.69 of v. The "93%
   outside J-space" reading was never a measurement.

### 4. A hostile-word direction suffices (J23–J25, pilot) (~1.5 pages)
- J23: at a matched angle (74.8°) the word-content direction produces threats;
  perpendicular controls do not. Two preregistered predictions reversed.
- J24: direction as the unit of analysis; pool 86.9% vs far 6.3% vs span 2.1%.
- J25: double dissociation (pool → threats 0.809 vs coh 0.009; coh → praise
  0.948 vs pool 0.149). Removing the v component from the constructed arms
  made no detectable difference (−4.2 pp, p = 0.41). Degenerate-regime caveat.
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
- n = 100: partial mediation 0.362 [0.203, 0.502] (pilot scale).
- **n = 200: H30a p = 3.4e-05; fraction 0.214 [0.078, 0.334] vs no ablation,
  0.236 [0.127, 0.342] vs matched ablation (headline).**
- Readout misprediction: d carries ~0.1–0.3% of v's activation change yet a
  quarter of its effect; c′ carries more and does nothing. Geometric share
  does not predict causal weight.
- Remainder (roughly 66–87%): does not need d; not shown non-verbalizable.
- **Judge robustness (J30c):** under `gpt-5.5-2026-04-23` the fraction is 0.223
  [0.136, 0.311]; paired difference from the primary judge −0.013 [−0.089,
  +0.064]; H30a p = 4.8e-07. The second judge scores far more threats (full
  0.80 against 0.675), yet the fraction is unchanged. Human check as in 3.7.
- **Conservative if anything:** J30's random directions lie 22–43% inside the
  candidate hostile-word columns, including the second hostile direction, so
  the random ablations may have removed some hostile content too.

### 7. Does geometry predict this? (J33, judge-free) (~1 page)
- Nulls: v rebuilt from random story groups by the exact derivation (primary),
  Gaussian, coordinate-shuffled; the 32 wheel emotion vectors as reference.
- Fitted share 0.068 against label-shuffled 0.034 (enriched), but v ranks 16th
  of 33; ceiling 0.69 against 0.64, rank 18th.
- Common English word sets: v above the null at N ≤ 1,000, rank 6–12; J23
  lexicon: not distinguishable from random word sets (ranks 13 and 6).
  Lexicon alignment tracks negative, high-arousal emotions broadly.
- Only two of the sixteen candidate hostile-word columns clearly carry
  hostile content: d and one more. That is J31's main test.
- Point of the section: nothing in v's geometry singles it out, yet the
  causal test does. Geometry does not predict function here.

### 8. Discussion and limitations (~1 page)
- Sufficiency (J24/J25) vs mediation (J30) answer different questions; not a
  contradiction.
- Limits: one model, one vector, one task; two AI judges and one human rater,
  with absolute threat rates inflated against the rater; elicited propensity
  under steering; pilot-scale support for sections 4–5; cross-environment
  caveat (torch 2.6 vs 2.8).
- What would close the gap: J31 (rank-2 ablation with a corrected content
  check); a second human rater; natural-activation experiments; functional
  tests for anything outside the verbalizable workspace
  (`plans/ideas-outside-workspace.md`).

### Appendix
- Reproducibility: model SHA, layers, doses, seeds, judge, environment per
  experiment; preregistration and amendment log pointer.
- Honest-instrument list: missing judge rows, degeneration rates, sensitivity
  analyses.
- Full condition tables per experiment.

## Figures

- F1: J24 family B rates with raw points (pool / far / span).
- F2: J25 double dissociation on B and P.
- F3: J29 G/S split incl. grand.
- F4: J30 mediation bars, n = 100 and n = 200 panels, fractions annotated.
- F5: readout d-share vs c′/random band per layer (the misprediction).
- F6: J33 — v against its nulls and its rank among the 33 emotion vectors.
- F7: J30c — the two judges' B rates per condition, with the fractions and
  the human-upheld precision.
- M1 (methods): J20 A_pad vs gate for the two arms.
- Raw points over bars throughout.

## Timeline

- by Dec 31: outline settled, section owners assigned, figures F1–F5 started.
- Jan 1–12: full draft; mentor review.
- mid-January: arXiv.

## Open decisions

- Final title.
- Section owners and contribution roles (agree before drafting starts).
- Whether M1 is a figure or a table.
