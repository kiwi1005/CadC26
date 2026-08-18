# P12 t=0.6 partial-reconstruction pilot

## Hypothesis

The frozen pool-100K checkpoint can complete one masked group when the rest of
the clean program is known, without new mask features or training.

## Changed

No model, decoder, or training code was added. The pilot reused the existing
`target_valid_mask`, Gumbel K=4 sampler, exact compiler, and deterministic
anchor-compatible relation projection.

## Experiment

- First four frozen source-heldout 106--120 block cases, seed 6501.
- Masked the largest movable group: 10, 10, 8, and 9 blocks.
- Tested K=4 with three bounded representations: synthetic known-coordinate
  anchors, known topology/aspect tokens without partial input context, and
  partial clean geometry context plus known topology/aspect tokens with global
  one-shot repacking.

## Result

- Synthetic-anchor proxy: 0/4 sources compiled; 14/16 programs were hard
  infeasible and 2/16 relation projections failed. Clean oracle aspect did not
  recover a program.
- Token-only proxy: 0/4 sources and 0/16 programs compiled.
- Correct partial-context proxy: 0/4 sources compiled; 14/16 programs were hard
  infeasible and 2/16 relation projections failed.
- Failures were movable/anchor overlaps, not area, fixed-shape, preplaced, or
  aspect violations. One inspected source retained 28--38 overlaps even with
  clean oracle aspect.

## Decision

**REJECT.** The untrained checkpoint does not perform conditional group
completion, and the slow relation-projection proxy should not be expanded to
32/512 sources or turned into a framework.

## Next experiment

Fine-tune the same checkpoint on a small training-source pool with one group
masked through the existing partial-geometry input path. Keep the four-source
K=4 compile pilot frozen as the first kill gate; require at least one source to
compile before any larger heldout run.
