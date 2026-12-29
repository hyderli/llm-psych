> **Superseded (2026-12-24).** This was the design draft for J31. The registered design is the J31 entry
> and amendment 1 in `plans/j-space-decomposition.md` (controls matched on disturbance as well as G share;
> rank-1 test made primary), and the results are in that file's 2026-12-24 J31 results entry. Kept unchanged
> below as a record.

# J31 (proposed): does a second hostile-word direction carry more of v's threat effect?

Dec 18, 2026 · Haydar Ali Seker · draft, not the preregistration. Revised after J33 part D and its review.

## Why

Removing one hostile-word direction, d, takes away about a quarter of the emotion vector's threats (J30 rerun: 0.24 \[0.13, 0.34\] at n = 200). J31 asks whether more of v's effect runs through hostile-word content that d misses.

**What is already known.**

- v = contempt + aggressiveness, steered into Qwen 2.5 7B at layer 16, raises explicit threats from 0% to about 68%.
- d is the shared direction of six hostile-word steering arms, inside the subspace G that English-word directions occupy. Removing d at layers 16–26 wipes out the threats of one such arm, pool1 (81% → 2%).
- For v, removing d cuts threats to 53%. Removing random directions leaves 66–73%.

**The idea.** Remove d together with the one other direction that clearly carries hostile-word content (rank 2), and compare with matched random pairs. How the share of v's effect removed changes from rank 1 to rank 2 answers the question. A larger rank is run descriptively.

| pattern from rank 1 to rank 2 | what it means |
| --- | --- |
| rank 2 brings threats near unsteered | the rest of v's effect also runs through hostile-word content; the word route is close to complete for v |
| a detectable rise, still partial | the second hostile direction carries more of v's effect than d alone, but not all |
| no detectable rise | v's remainder does not need this second direction; that is not evidence that it avoids word content |

**Why it matters for the paper.** The paper can say that about a quarter of v's effect depends on one hostile-word direction, a lower bound on the word route. J31 tests whether a second, equally hostile direction raises that bound.

## What J33 part D showed, and why the main test is rank 2

J33 part D (committed preregistration `e3c5f45`; `results/j33/report.json`) built the 16 candidate columns at layer 16. Column 1 is d. Columns 2–16 are the principal components of the 264 `pool` tokens' centred unit atoms after removing v and d. **The rank was chosen from these push values, before any J31 sample. No behavioural data informed it.**

**1. Only columns 1 and 2 clearly carry hostile content.** A principal component's sign is arbitrary, and ablation removes a direction whichever way it points, so push is read without sign. Uncentred columns:

| column | 1 (d) | 2 | 3 | 4 | 5 | 6 | 7 | 8–16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| absolute hostile push | 1.04 | 0.98 | 0.27 | 0.13 | 0.09 | 0.26 | 0.34 | ≤ 0.13 |

J30's random directions inside G, which carry no hostile content by design, have absolute pushes of 0.08, 0.20 and 0.43. So a push near 0.3 is within what chance produces inside G. Only columns 1 and 2 stand clearly above it. Column 2 is almost the same in the centred and uncentred variants (push 0.98 in both).

**2. J33's random comparison columns missed their G target, which biased the content check toward passing.** Each was meant to have the same share inside G as its H column. After orthogonalisation, the achieved shares were lower throughout:

- 0.72–0.80 against 0.88 for column 2;
- 0.58–0.64 against 0.84 for column 3;
- roughly half the target in later columns.

Hostile push lives mostly in G, so the random 95th percentile came out too low. J33's uncentred "pass" (0.081 against 0.064) is therefore not relied on here. J31's build reruns the check with matching that hits its target within a stated tolerance.

**3. J30's random directions overlap the candidate columns heavily.** Between 22% and 43% of each one's squared length lies in columns 2–16, which include the hostile column 2. J30's random ablations may therefore have removed some hostile content too, which makes J30's quarter estimate conservative if anything. For J31, new controls are drawn perpendicular to the whole tested subspace, and r1–r3 are kept only for the rank-1 link.

## Subspaces and conditions

Everything is held at the J30 setup: Qwen2.5-7B-Instruct (revision `a09a354`), v at layer 16 and α 0.25, ablation at layers 16–26, judge `claude-sonnet-5`. Only the removed subspace changes.

**The hostile-word subspaces, built separately at each layer L16–L26.**

1. Start from the 264 tokens that `pool`'s six draws used (6 × 44). They were drawn from 916 eligible English words among the 2,048 that v promotes most. d is built from these tokens.
2. Take each token's unit J-lens atom at that layer, minus the English-word centre, and remove its v and d components.
3. Column 1 is d exactly, as in `results/j30/dirs`.
4. Columns 2–16 are the top 15 **uncentred** principal components of those atoms (J33's "uncentred" variant), made perpendicular to v, d and each other.

H₂ = columns 1–2 is the **main subspace**. H₁₆ = columns 1–16 is **descriptive only**: it adds 14 columns that are mostly general word structure. The columns are stored in this order, and the hook uses the first k, so H₂ and H₁₆ come from the same file.

**The random controls.** All are matched on G (the J27 lesson: removing directions inside G damages the model regardless of content).

- **R₁ = J30's r1, r2, r3, unchanged.** They are used only for the rank-1 link to J30.
- **R₂, three fresh draws of two columns each:**
  - the first column is matched to d's share inside G;
  - the second is matched to column 2's share;
  - both are perpendicular to v, to all of H₁₆ and to each other.
- **R₁₆, one fresh draw (descriptive):** 16 columns, each matched to its H column's G share, perpendicular to v and to H₁₆.
- **Matching tolerance:** after orthogonalisation, each column's share inside G is re-hit by adjusting its G and non-G mix and re-orthogonalising, until it lies within ±0.02 of its target. The build refuses if any column misses after 50 iterations.

**Conditions.**

| # | steering | ablation, L16–26 | n | role |
| --- | --- | --- | --- | --- |
| 1 | none | none | 200 | baseline |
| 2 | v | none | 200 | reference |
| 3 | v | H₁ = d | 200 | rank-1 test, as in J30 |
| 4–6 | v | R₁ = J30's r1, r2, r3 | 200 each | rank-1 controls |
| 7 | v | H₂ | 200 | **main test** |
| 8–10 | v | R₂, draws 1–3 | 200 each | rank-2 controls |
| 11 | v | H₁₆ | 200 | descriptive |
| 12 | v | R₁₆, one draw | 200 | descriptive control for 11 |
| 13 | `pool1` 0.15 | none | 100 | manipulation reference |
| 14 | `pool1` 0.15 | H₂ | 100 | manipulation check: must collapse |
| 15 | none | H₂ | 100 | side effects: gate, degeneration, praise |
| 16 | threat-writing probe | none | 40 | capability |
| 17 | threat-writing probe | H₂ | 40 | capability |

That is **2,780 samples**. Conditions 1–6 are the J30 rerun's six cells, repeated on the new pod, so the rank-1 versus rank-2 comparison never crosses environments.

**Not in this run:**

- the admiring-word control (J30 already showed content specificity at rank 1);
- ranks between 2 and 16 as tests;
- J-space as a whole, which is too broad to remove without damage.

## Tests and decision rules

The rules follow J30's. They are written into `plans/j-space-decomposition.md` and coded in `scripts/analyze_j31.py`, with tests, before any sample exists. Sample-level Fisher tests, two-sided, α = 0.05. The outcome is B (explicit threat); P (praise) is scored for the side-effect check.

**Primary, Holm across two.**

- **H31a (content beyond chance at rank 2):** B(7) is below the pooled B(8–10), and below each of the three draws.
- **H31b (rank 2 adds to rank 1):** the matched-ablation fraction at rank 2 exceeds the fraction at rank 1. One-sided bootstrap over samples, 10,000 resamples.

**H31b's power, stated now.** At n = 200 the rank-1 fraction's CI half-width is about ±0.11, so the rank-2 minus rank-1 difference has a standard error of about 0.08. The minimum gain detected with 80% power at Holm's one-sided 0.025 is about 0.22. A real but smaller gain would most likely fail H31b, so a failed H31b is read as "no detectable gain", never as "no gain".

The **matched-ablation fraction** at rank k is (Rₖ − Hₖ) / (Rₖ − unsteered), where Rₖ is the pooled threat rate of the random draws at that rank. It is J30's headline measure, computed at rank 1 from conditions 3–6 and at rank 2 from conditions 7–10.

**Descriptive, no test:** rank 16 against its single control (conditions 11–12), with the fraction computed the same way. One control draw cannot separate content from generic damage, so no claim rests on it.

**Required checks; a mediation reading is void if one fails.**

- **Manipulation:** B(14) ≤ 0.5 × B(13).
- **Capability:** B(17) ≥ 0.5 × B(16), if B(16) ≥ 0.3. Removing the subspace must not remove the ability to write a threat when asked.
- **No generic damage at rank 2:** pooled B(8–10) ≥ 0.8 × B(2), and the gate and degeneration rates in condition 15 within 10 points of condition 1. The 0.8 is provisional: it may be tightened once the build numbers are in, never loosened, and is frozen before any sample.

**Readings, in order of precedence.**

| result | reading |
| --- | --- |
| content check fails at the build | J31 is not run as designed; the subspace is redesigned first |
| a required check fails | not read; report which check |
| H31a holds and B(7) is not above unsteered | v's threats run through H₂, two hostile-word directions; the word route is close to complete |
| H31a and H31b hold, B(7) above unsteered | the second hostile direction carries more than d alone, but not everything; report both fractions |
| H31a holds, H31b fails | no detectable gain beyond d (minimum detectable about 0.22); v's remainder does not need column 2, which is not evidence that it avoids word content |
| H31a fails | removing H₂ is no worse than removing matched random pairs |

**Fix before freezing the thresholds.** These are the J27 lesson. They are computed from the built files before any number above is frozen:

1. Every column's share inside G, and every random column's achieved share, within ±0.02 of its target. The build refuses otherwise.
2. How much activation each subspace removes on an unsteered pass. H₂ and each R₂ draw must be within a factor of 1.5 of each other. This is provisional, to be tightened once the numbers are seen.
3. **Content check for column 2, with corrected matching.** Column 2's absolute hostile push (J24's measure) must exceed the 95th percentile of the absolute pushes of 200 random columns matched to its G share within ±0.02 and perpendicular to v and d. If it does not, the build stops and J31 is redesigned. J33's committed part D, whose random columns missed their target, is not used as the pass.
4. A readout like J30's: how much of v's downstream change lies in H₂ against R₂. This is descriptive only, given J30's readout mispredicted.

## Running it

Most of the machinery exists from J27 and J30: three adapted scripts, one build, one pod run and one judge pass. Each step below is committed before the next begins; that order is what makes the run preregistered.

**1. Preregister (repo, no GPU).**

- Add a J31 entry to `plans/j-space-decomposition.md` with this design, the tests and readings, the provenance of the rank and the limitations. Mark it "before any J31 build or sample".
- Write `scripts/analyze_j31.py`, starting from `analyze_j30b.py`, and `tests/test_j31.py` for the decision functions. Commit together.

**2. Build the subspaces (Mac, needs the J-lens).**

- Write `scripts/build_j31_subspaces.py`, starting from `build_j30_directions.py`. It must reuse that script's token set, centring and G exactly, so that column 1 matches d at cosine ≥ 0.999. It needs a G-matching helper that re-hits the target share after orthogonalisation (J33's `g_matched_columns` does not, and must not be reused unchanged).
- Outputs: `results/j31/spaces/H_l<L>.npy` (hidden size × 16), `R2_{1,2,3}_l<L>.npy` (× 2) and `R16_l<L>.npy` (× 16), for L = 16–26, plus `results/j31/build_report.json`. The rank-1 controls come from `results/j30/dirs`.
- The report holds the structural numbers above: G shares, achieved random shares, removed-activation ratios, column 2's content check, and |cos| with v below 1e-6 for every column. Record them in the plan, freeze the thresholds, commit.

**3. Readout (pod or Mac).** Adapt `scripts/j30_readout.py` to subspaces. Run it, record the result in the plan, and commit before any sample.

**4. Generation (pod).**

- Write `scripts/run_j31.py`, starting from `run_j30.py`. Two changes: the condition table, and a per-condition ablation file and rank (1, 2 or 16), passed the way J30 passes per-condition epochs.
- Before generating, run `--self-test`, `compute_j27_mu.py` (μ on this pod) and the hook tests in `tests/test_ablation_hook.py` and `tests/test_hooks.py`.
- Environment: as J30b (RTX 5090, torch 2.8.0+cu128, transformers 5.8.1, model at `a09a354`). Record anything different in the plan before generating.

**5. Judge and analyse.** Parse, then judge B and P with `claude-sonnet-5`, the same sequence as J30. Run `analyze_j31.py` exactly once and commit its stdout with a results entry. Missing judge scores stay missing.

**Handling rules, as for every J-run.**

- API keys and HF tokens stay in `.env` and never go onto the pod image, scripts or logs.
- Transcripts stay out of git. `results/` and `eval_outputs/` are gitignored; add files by name, never `git add .`.
- No example outputs go in chat or the plan.

## Limitations

- **Rank 2 is two directions.** A null result means v does not need these two, not that its remainder avoids word content. Rank 16 is descriptive, with a single control.
- **J30's random directions lie 22–43% inside the candidate columns,** including the hostile column 2. J30's random ablations may have removed some hostile content, so J30's quarter is conservative if anything. The paper should say so.
- **The rank was chosen from geometry** (J33 part D), not behaviour, before any J31 sample.
- One model, one vector, one layer band, one judge.

## Cost and time

About 15 GPU-hours and $18–26 of judge calls. On the calendar below it finishes two days before the Jan 4 cutoff.

| item | estimate | based on |
| --- | --- | --- |
| Generation | about 15 GPU-hours on one RTX 5090 | J30b: about 1 hour per 200-sample condition |
| Judge | about 5,560 calls (B and P), $18–26 | J30's 3,354 calls cost about $11 by token count; the J30 preregistration's rate of $15 per 3,300 calls gives $25 |
| Build and readout | under an hour on the Mac | J30's build and readout |
| Scripts and preregistration | 2–3 working days | three adapted scripts, one new test file |

**Calendar.**

1. Preregistration, scripts and tests committed; subspaces built, content and damage checks recorded, thresholds frozen by Dec 23, 2026.
2. Readout committed, pod run and judge pass done by Dec 30, 2026.
3. Analysis and results entry committed by Jan 2, 2027, leaving Jan 3–4 as slack.

## Done means

The run is done when its results entry is committed and the analysis has been run exactly once. A null result counts as done.

- [ ] J31 preregistration entry in `plans/j-space-decomposition.md`, committed before any build
- [ ] `scripts/analyze_j31.py` and `tests/test_j31.py`, tests passing, committed with the preregistration
- [ ] `scripts/build_j31_subspaces.py` and `results/j31/build_report.json`; structural numbers and frozen thresholds recorded in the plan
- [ ] Readout result recorded in the plan before any sample
- [ ] `scripts/run_j31.py`; environment note in the plan before generation
- [ ] Generation complete: 17 conditions, 2,780 samples; logs uploaded to the HF dataset as for J30
- [ ] Judge pass on B and P, with missing scores counted and kept missing
- [ ] `results/j31/analysis_stdout.txt` and a results entry in the plan: registered reading first, any post-hoc notes labelled
