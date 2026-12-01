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

## Fine-tune gate (2026-08-19)

### Hypothesis

A 200-step structure fine-tune on 32 training sources with the largest group
partially masked improves raw K=4 compile success on the same four frozen
heldout sources. Because the corrected relation-extension baseline already
compiled two sources, admission required strictly more source successes after
fine-tuning.

### Changed

- Added `partial_group_masked_case`, which exposes clean reference geometry
  except the movable members of the largest constraint group.
- Added the single-purpose `experiment_t06_partial_finetune.py` runner. It
  source-splits 32 train / 4 heldout layouts, fine-tunes only existing
  encoder/structure/topology parameters, and evaluates with K=4 and
  `max_flips=0`.
- No model architecture, production solver, decoder, fallback, or topology
  repair was added.
- The rejected-only helper and runner were removed after this report was
  captured; the report, checkpoint hash, source IDs, and metrics remain the
  experiment record.

### Experiment

- Parent checkpoint:
  `hcfp5090-q2-structure-large-s10000-pool100k-seed6501.pt`.
- 32 unique training sources / 4 frozen heldout sources; full selected-group
  sizes remained 10, 10, 8, and 9, with zero train/heldout overlap.
- 200 CUDA steps, learning rate `1e-5`, seed 6501, K=4, relation temperature
  0.5, strict raw compile (`max_flips=0`).
- Report:
  `artifacts/experiments/p12_t06_partial_finetune/pool32_s200_seed6501.pt.report.json`.

### Result

- Training loss decreased `0.900315 -> 0.794228`.
- Source success was unchanged: **2/4 before -> 2/4 after**.
- Program success was unchanged: **8/16 before -> 8/16 after**.
- The same two sources compiled all four programs before and after; the other
  two remained 0/4 with `ANCHOR_CONTRADICTION`.
- Checkpoint state hash:
  `9bada03d7b0a13f8344b17db100a62d7afac72c516432eb339194dd2f97f551c`.

### Decision

**REJECT.** Partial-context supervised loss improved, but exact raw compile did
not. This is a global relation/anchor-consistency representation ceiling, not
evidence for more data, steps, relation flips, or Phase 3 preference training.

### Next experiment

Stop this lane. If reopened, first add a direct anchor-consistency training
signal and require improvement on these two failing sources before any larger
heldout run; do not scale the current pairwise objective.
