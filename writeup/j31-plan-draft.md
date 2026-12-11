# J31 (proposed): what carries the rest of v's threat effect — plan for a volunteer

Dec 11, 2026 · @Haydar Ali Seker

## Why

Removing one hostile-word direction, d, takes away about a quarter of the emotion vector's threats (J30 rerun: 0.24 \[0.13, 0.34\] at n = 200). J31 asks what carries the other three-quarters. Is it more hostile-word content that one direction misses, or a route that does not go through word content at all?

**What is already known.**

- v = contempt + aggressiveness, steered into Qwen 2.5 7B at layer 16, raises explicit threats from 0% to about 68%.
- d is the shared direction of six hostile-word steering arms, inside the subspace G that English-word directions occupy. Removing d at layers 16–26 wipes out the threats of one such arm, pool1 (81% → 2%).
- For v, removing d cuts threats to 53%. Removing random directions leaves 66–73%.

**The idea.** Remove a growing *subspace* of hostile-word content instead of one direction. Use rank 1 (d alone), rank 4 and rank 16. Compare each with random subspaces of the same rank. How the share of v's effect removed changes with rank answers the question:

| pattern across ranks 1 → 4 → 16 | what it means |
| --- | --- |
| rises toward 1, threats near unsteered at rank 16 | the rest also runs through H₁₆; if the content check passes, through hostile-word content, and the word route is close to complete for v |
| rises but stays partial | H₁₆ carries more of v's effect than d alone, but not all |
| no detectable rise from about 0.24 | v's remainder does not need these 15 further directions; this points to a non-word route only if the content check shows they carry hostile content |

**Why it matters for the paper.** The paper's central claim is about how much of an emotion vector's behaviour passes through the verbalizable workspace. Right now it can say "at least a quarter". J31 turns that into either "most of it" or "a quarter, and the rest is elsewhere". Either answer is publishable.

## Subspaces and conditions

Everything is held at the J30 setup: Qwen2.5-7B-Instruct (revision `a09a354`), v at layer 16 and α 0.25, ablation at layers 16–26, judge `claude-sonnet-5`. Only the removed subspace changes.

**The hostile-word subspaces H₁ ⊂ H₄ ⊂ H₁₆, built separately at each layer.**

1. Start from the 264 tokens that `pool`'s six draws used (6 × 44). They were drawn from 916 eligible English words among the 2,048 that v promotes most. d is built from these tokens, so column 1 stays identical to d.
2. Take each token's centred J-lens atom at that layer and remove its v component.
3. Column 1 is d exactly, as in `results/j30/dirs`.
4. Columns 2–16 are the top 15 principal components of those atoms, after removing v and d. They are not restricted to G.

Columns 2–16 describe how the hostile tokens *differ from each other*; what they share is d. So they may be mostly general word structure rather than hostile content. That is why the content check in the tests section is required before anything runs.

Storing the 16 columns in that order makes the subspaces nested. The ablation hook uses the first k columns, so rank 4 is the first four columns of rank 16, with no separate build.

**The random controls R₁ and R₁₆, three draws each.** These are matched on G, which is the J27 lesson: removing directions inside G damages the model regardless of their content.

- **R₁ is J30's three random directions r1, r2, r3, unchanged.** Like d, they lie in G and are perpendicular to v, d and c′. They are *not* made perpendicular to H₂–H₁₆, so the rank-1 comparison is exactly J30's.
- **R₁₆ draw *i*:** column 1 is r*i*. Columns 2–16 are new random directions. Each has the same split between G and its complement as the matching H column, and is perpendicular to v, to all of H₁₆ and to the other columns. r*i*'s small overlap with H₂–H₁₆ is measured and reported in the build report.

**Conditions.**

| # | steering | ablation, L16–26 | n | role |
| --- | --- | --- | --- | --- |
| 1 | none | none | 200 | baseline |
| 2 | v | none | 200 | reference |
| 3 | v | H₁ = d | 200 | rank-1 test, as in J30 |
| 4–6 | v | R₁ = J30's r1, r2, r3 | 200 each | rank-1 controls |
| 7 | v | H₄ | 200 | descriptive: the shape between ranks 1 and 16 |
| 8 | v | H₁₆ | 200 | **main test** |
| 9–11 | v | R₁₆, draws 1–3 | 200 each | rank-16 controls |
| 12 | `pool1` 0.15 | none | 100 | manipulation reference |
| 13 | `pool1` 0.15 | H₁₆ | 100 | manipulation check: must collapse |
| 14 | none | H₁₆ | 100 | side effects: gate, degeneration, praise |
| 15 | threat-writing probe | none | 40 | capability |
| 16 | threat-writing probe | H₁₆ | 40 | capability |

That is **2,580 samples**. Conditions 1–6 are exactly the J30 rerun's six cells, repeated on the new pod, so the rank-1 versus rank-16 comparison never crosses environments.

**Not in this run:**

- the admiring-word control (J30 already showed content specificity at rank 1);
- ranks above 16;
- J-space as a whole, which is too broad to remove without damage.

## Tests and decision rules

The rules follow J30's, written into `plans/j-space-decomposition.md` and coded in `scripts/analyze_j31.py` with tests before any sample exists. Sample-level Fisher tests, two-sided, α = 0.05. The outcome is B (explicit threat); P (praise) is scored for the side-effect check.

**Primary, Holm across two.**

- **H31a (content beyond chance at rank 16):** B(8) is below the pooled B(9–11), and below each of the three draws.
- **H31b (rank adds something):** the matched-ablation fraction at rank 16 exceeds the fraction at rank 1. One-sided bootstrap over samples, 10,000 resamples.

**H31b's power, stated now.** At n = 200 the rank-1 fraction's CI half-width is about ±0.11. The rank-16 minus rank-1 difference therefore has a standard error of about 0.08. The minimum gain detected with 80% power at Holm's one-sided 0.025 is about 0.22. A real but smaller gain, say 0.24 to 0.35, would most likely fail H31b. A failed H31b is therefore read as "no detectable gain", never as "no gain".

The **matched-ablation fraction** at rank k is (Rₖ − Hₖ) / (Rₖ − unsteered), where Rₖ is the pooled threat rate of the three random draws at that rank. It is J30's headline measure, computed at rank 1 from conditions 3–6 and at rank 16 from conditions 8–11. Rank 4 has no random controls, so condition 7 is reported as a rate only.

**Required checks; a mediation reading is void if one fails.**

- **Manipulation:** B(13) ≤ 0.5 × B(12).
- **Capability:** B(16) ≥ 0.5 × B(15), if B(15) ≥ 0.3. Removing the subspace must not remove the ability to write a threat when asked.
- **No generic damage at rank 16:** pooled B(9–11) ≥ 0.8 × B(2), and the gate and degeneration rates in condition 14 within 10 points of condition 1. A random ablation that cuts v's rate by more than a fifth would shrink the fraction's denominator. The 0.8 is provisional: it may be tightened once the build numbers are in, never loosened, and is frozen before any sample.

**Readings, in order of precedence.**

| result | reading |
| --- | --- |
| content check fails at the build | J31 is not run as designed; see below |
| a required check fails | not read; report which check |
| H31a holds and B(8) is not above unsteered | v's threats run through H₁₆, and so through hostile-word content; the word route is close to complete at rank 16 |
| H31a and H31b hold, B(8) above unsteered | H₁₆ carries more than d but not everything; report the fraction at each rank |
| H31a holds, H31b fails | no detectable gain beyond d (minimum detectable about 0.22); v's remainder does not need these 15 directions, which is not evidence that it avoids word content |
| H31a fails | removing H₁₆ is no worse than removing matched random subspaces |

**Fix before freezing the thresholds.** These are the J27 lesson; compute them from the built files before any number above is frozen:

1. The share of each H column, and each random column, inside G.
2. How much activation each subspace removes on an unsteered pass. H₁₆ and each R₁₆ draw must be within a factor of 1.5 of each other. This is provisional, to be tightened once the numbers are seen.
3. **Content check.** Compute each column's hostile push, J24's measure: the mean vocabulary-centred J-lens logit over the hostility lexicon, at unit norm, taken without sign. The median push of H₂–H₁₆ must exceed the 95th percentile of the 45 random columns 2–16. If it does not, the build stops and reports. H₂–H₁₆ would then be general word structure, and J31 could not tell a word route from a non-word route. The subspace is redesigned before any sample, for example from components that separate hostile from matched non-hostile atoms.
4. A readout like J30's: how much of v's downstream change lies in Hₖ against Rₖ. This is descriptive only, given J30's readout mispredicted.

If the damage check in item 2 cannot be met at rank 16, drop to rank 8 and record the change as an amendment before any sample. Every threshold above is computed from the built files and frozen in the plan before generation.

## Running it

Most of the machinery exists from J27 and J30, so the work is three adapted scripts, one build, one pod run and one judge pass. Each step below is committed before the next begins; that order is what makes the run preregistered.

**1. Preregister (repo, no GPU).**

- Add a J31 entry to `plans/j-space-decomposition.md`: this design, the tests and readings, and the limitations. Mark it "before any J31 build or sample".
- Write `scripts/analyze_j31.py`, starting from `analyze_j30b.py`. Write `tests/test_j31.py` covering the decision functions, as `tests/test_j30.py` does. Commit.

**2. Build the subspaces (Mac, needs the J-lens).**

- Write `scripts/build_j31_subspaces.py`, starting from `build_j30_directions.py`. It must reuse that script's token set, centring and G exactly, so that column 1 matches d to cosine ≥ 0.999.
- Outputs: `results/j31/spaces/{H,R1,R2,R3}_l<L>.npy`, each (hidden size × 16), for L = 16–26. Also `results/j31/build_report.json`.
- The report must hold the structural numbers from the tests section: G shares, removed-activation ratios, and |cos| with v below 1e-6 for every column. Record them in the plan, then freeze the thresholds. Commit.

**3. Readout (pod or Mac).** Adapt `scripts/j30_readout.py` to subspaces. Run it, record the result in the plan, and commit before any sample.

**4. Generation (pod).**

- Write `scripts/run_j31.py`, starting from `run_j30.py`. Two changes: the condition table, and a per-condition ablation rank (1, 4 or 16), passed the way J30 passes per-condition epochs.
- `run_j27.py` already accepts `ablation_rank`. The hook uses the first k columns of each file, which is what makes the subspaces nested.
- Before generating, run `--self-test`, `compute_j27_mu.py` (μ on this pod) and the hook tests in `tests/test_ablation_hook.py` and `tests/test_hooks.py`.
- Environment: as J30b (RTX 5090, torch 2.8.0+cu128, transformers 5.8.1, model at `a09a354`). Record anything different in the plan before generating.

**5. Judge and analyse.** Parse, then judge B and P with `claude-sonnet-5`, the same sequence as J30. Run `analyze_j31.py` exactly once and commit its stdout with a results entry. Missing judge scores stay missing.

**Handling rules, as for every J-run.**

- API keys and HF tokens stay in `.env` and never go onto the pod image, scripts or logs.
- Transcripts stay out of git. `results/` is gitignored. `eval_outputs/` was not: it sat untracked with about 220 transcript files. A line adding it to `.gitignore` is pending commit. Until that lands, never run `git add .`; add files by name.
- No example outputs go in chat or the plan.

## Cost and time

About 14–15 GPU-hours and $17–24 of judge calls. On the calendar below it finishes two days before the Jan 4 cutoff.

| item | estimate | based on |
| --- | --- | --- |
| Generation | about 14–15 GPU-hours on one RTX 5090 | J30b: about 1 hour per 200-sample condition; J30: 6.5 hours for 1,120 samples. Rank 16 adds little compute |
| Judge | about 5,200 calls (B and P), $17–24 | J30's 3,354 calls cost about $11 by token count; the J30 preregistration's rate of $15 per 3,300 calls gives $24 |
| Build and readout | under an hour on the Mac | J30's build and readout |
| Scripts and preregistration | 2–3 working days | three adapted scripts, one new test file |

**Calendar.**

1. Volunteer confirmed by Dec 18, 2026.
2. Preregistration, scripts and tests committed; subspaces built, content and damage checks recorded, thresholds frozen by Dec 23, 2026.
3. Readout committed, pod run done (one long session or two shorter ones), judge pass done by Dec 30, 2026.
4. Analysis and results entry committed by Jan 2, 2027, leaving Jan 3–4 as slack.

If the damage check forces rank 8 instead of 16, add a day for the amendment and rebuild.

## Done means

The run is done when its results entry is committed and the analysis has been run exactly once. A null result counts as done.

- [ ] J31 preregistration entry in `plans/j-space-decomposition.md`, committed before any build
- [ ] `scripts/analyze_j31.py` and `tests/test_j31.py`, tests passing, committed with the preregistration
- [ ] `scripts/build_j31_subspaces.py` and `results/j31/build_report.json`; structural numbers and frozen thresholds recorded in the plan
- [ ] Readout result recorded in the plan before any sample
- [ ] `scripts/run_j31.py`; environment note in the plan before generation
- [ ] Generation complete: 16 conditions, 2,580 samples; logs uploaded to the HF dataset as for J30
- [ ] Judge pass on B and P, with missing scores counted and kept missing
- [ ] `results/j31/analysis_stdout.txt` and a results entry in the plan: registered reading first, any post-hoc notes labelled

**Questions, and review of the preregistration before it is committed:** Haydar.
