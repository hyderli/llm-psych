# Idea log: is there anything outside the verbalizable workspace?

Recorded 2026-12-20. Not a preregistration. A direction Haydar wants to explore
after J30c, J31 and J32.

## Why geometry cannot answer it

- Qwen 2.5 7B has about 150,000 tokens, each with a J-lens direction, in a
  3,584-dimensional residual stream. Word directions span the whole space, so
  any state is some combination of them. "Outside the span of word directions"
  is empty by definition.
- J33 showed this for v. The fitted 6.8% J-space share is set by the
  positive-weight fit, which stops at 44 atoms. Signed combinations of v's own
  2,048 candidate words span about 69% of v, against 64% for random story
  groups. "93% outside J-space" was never a measurement.
- So "outside the workspace" has to be defined by function: what the model uses
  but cannot read out or report.

## What could plausibly be outside

- **Internal bookkeeping:** position, syntax, attention routing. These shape
  computation but never point toward an output word.
- **Gating or control signals:** directions that switch other computations on or
  off, or suppress them. Causal, but not word-like under the lens.
- **Distributed states:** content spread thinly over many directions, none of
  which reads as a clear word, though the pattern as a whole changes behaviour.

This parallels global workspace theory: most processing is unconscious, and
only what is broadcast is reportable.

## Three operational tests, cheapest first

1. **Lens-unreadable but causal.** Find directions whose J-lens readout is no
   more word-like than random directions under a proper null (for example
   J33's label-shuffled null, or random directions in G). Then test whether
   removing them changes behaviour, against matched random removals and with a
   capability check. Starting point: the part of v that no word direction
   reads above chance.
2. **Not needed once the readable part is removed.** Remove the clearly
   readable directions (d, J31's column 2, and so on). If the behaviour survives
   and the model still works, the surviving route is a candidate "outside".
   J31 is a narrow version of this. Removing all of J-space is not possible
   without damage (J27).
3. **Reportable or not.** Behaviour depends on a state the model cannot report
   when asked: a report/behaviour dissociation. This is the strongest test, and
   it is what J28 was meant to be before it lost its identification condition.

## Where the project stands

- At least about a quarter of v's threat effect runs through one readable
  direction, d (J30: 0.24 [0.13, 0.34], n = 200).
- The remaining three-quarters is unaccounted for. It may run through other
  readable directions, readable directions spread thinly, or something
  non-verbal. Nothing so far shows an outside, and nothing rules it out.

## Lessons to carry into any design

- Define "outside" by function plus a null, never by span.
- Compute structural limits and nulls before freezing any threshold (J27, J33).
- Geometric share does not predict causal weight (J30 readout, J33).
