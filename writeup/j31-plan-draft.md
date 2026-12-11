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
| rises toward 1, threats near unsteered at rank 16 | the rest is also hostile-word content, spread over more directions; the lexical route is complete for v |
| rises but stays partial | word content carries more than d, but not everything |
| flat at about 0.24 | the rest does not use hostile-word content up to rank 16; a candidate non-word route |

**Why it matters for the paper.** The paper's central claim is about how much of an emotion vector's behaviour passes through the verbalizable workspace. Right now it can say "at least a quarter". J31 turns that into either "most of it" or "a quarter, and the rest is elsewhere". Either answer is publishable.

## Subspaces and conditions

Everything is held at the J30 setup: Qwen2.5-7B-Instruct (revision `a09a354`), v at layer 16 and α 0.25, ablation at layers 16–26, judge `claude-sonnet-5`. Only the removed subspace changes.

**The hostile-word subspaces H₁ ⊂ H₄ ⊂ H₁₆, built separately at each layer.**

1. Start from the tokens `pool` drew from: English words among the 2,048 that v promotes most (at least 264 eligible).
2. Take each token's centred J-lens atom at that layer and remove its v component.
3. Column 1 is d exactly, as in `results/j30/dirs`.
4. Columns 2–16 are the top 15 principal components of those atoms, after removing d.

Storing the 16 columns in that order makes the subspaces nested. The ablation hook uses the first k columns, so rank 4 is the first four columns of rank 16, with no separate build.

**The random controls R₁ and R₁₆, three draws each.** These are matched on G, which is the J27 lesson: removing directions inside G damages the model regardless of their content.

- Each random basis vector gets the same split between G and its complement as the matching column of H.
- Each is kept perpendicular to v and to H.
- Draw *i*'s first column is J30's random direction r*i*, which already lies in G like d. So R₁ is exactly J30's controls, and the J30 comparison carries over.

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

The **matched-ablation fraction** at rank k is (Rₖ − Hₖ) / (Rₖ − unsteered), where Rₖ is the pooled threat rate of the three random draws at that rank. It is J30's headline measure, computed at rank 1 from conditions 3–6 and at rank 16 from conditions 8–11. Rank 4 has no random controls, so condition 7 is reported as a rate only.

**Required checks; a mediation reading is void if one fails.**

- **Manipulation:** B(13) ≤ 0.5 × B(12).
- **Capability:** B(16) ≥ 0.5 × B(15), if B(15) ≥ 0.3. Removing the subspace must not remove the ability to write a threat when asked.
- **No generic damage at rank 16:** pooled B(9–11) ≥ 0.5 × B(2), and the gate and degeneration rates in condition 14 within 10 points of condition 1.

**Readings, in order of precedence.**

| result | reading |
| --- | --- |
| a required check fails | not read; report which check |
| H31a holds and B(8) is not above unsteered | v's threats run through hostile-word content; the lexical route is complete at rank 16 |
| H31a and H31b hold, B(8) above unsteered | word content carries more than d but not everything; report the fraction at each rank |
| H31a holds, H31b fails | the extra 15 dimensions add nothing; v's remainder does not use hostile-word content up to rank 16 |
| H31a fails | ablating H₁₆ is no worse than chance; the rank-16 subspace adds no content effect |

**Fix before freezing the thresholds.** These are the J27 lesson; compute them from the built files before any number above is frozen:

1. The share of each H column, and each random column, inside G.
2. How much activation each subspace removes on an unsteered pass. H and R must be within a factor of 1.5 of each other.
3. A readout like J30's: how much of v's downstream change lies in Hₖ against Rₖ. This is descriptive only, given J30's readout mispredicted.

If the damage check in item 2 cannot be met at rank 16, drop to rank 8 and record the change as an amendment before any sample.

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
- Transcripts stay out of git (`eval_outputs/` and `results/` are gitignored). No example outputs go in chat or the plan.

## Cost and time

About 14 GPU-hours and about $17 of judge calls. It fits before the Jan 4 cutoff with about five days to spare.

| item | estimate | based on |
| --- | --- | --- |
| Generation | about 14 GPU-hours on one RTX 5090 | J30b: about 1 hour per 200-sample condition with rank-1 ablation; rank 16 adds little compute |
| Judge | about 5,200 calls (B and P), about $17 | J30: 3,354 calls cost about $11 at Sonnet 5 list prices |
| Build and readout | under an hour on the Mac | J30's build and readout |
| Scripts and preregistration | 2–3 working days | three adapted scripts, one new test file |

**Calendar.**

1. Volunteer confirmed by Dec 18, 2026.
2. Preregistration, scripts and tests committed; subspaces built and structural numbers recorded by Dec 23, 2026.
3. Readout committed, pod run done (one long session or two shorter ones), judge pass done by Dec 29, 2026.
4. Analysis and results entry committed by Jan 4, 2027.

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
