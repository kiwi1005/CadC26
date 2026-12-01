# Fixed-Outline Operator Survey — 2026-08-23

## Scope

This survey selects deterministic, bounded extensions of the current
`BFOD -> frame -> sparse-region -> boundary` experiment lane. It excludes new
learned models, generic search frameworks, and any operator that cannot retain
the existing exact hard-feasibility admission gate.

The current S7 winners leave four capped large cases. Their exact uncapped
metrics identify grouping and boundary debt as the first shared bottlenecks;
Case 89 additionally has extreme area and HPWL debt.

| Case | Uncapped cost | Area gap | HPWL gap | Boundary | Grouping |
| --- | ---: | ---: | ---: | ---: | ---: |
| 89 | 37.401588 | 9.742527 | 8.224966 | 23 | 12 |
| 90 | 13.654122 | 4.032976 | 1.165399 | 19 | 25 |
| 94 | 20.196634 | 3.081550 | 2.826600 | 31 | 22 |
| 99 | 12.187809 | 4.434324 | 1.888124 | 22 | 14 |

Source: the checked-in [cycle-13 summary](../../../artifacts/experiments/autonomous_qor_loop/cycle13_large15_integrated_tail/summary.json).

## Ranked shortlist

### 1. Violating-group cluster refinement inside the existing frame tail

**Primary-source basis.** Xu, Guo, and Cheng select a cluster dynamically and
optimize all blocks in that cluster simultaneously, rather than relocating one
block per operation; their original algorithm targets area and interconnect
together. See [Cluster Refinement for Block Placement, DAC 1997](https://www.cecs.uci.edu/~papers/compendium94-03/papers/1997/dac97/pdffiles/47_4.pdf).

**Existing seam.** Extend `frame_core_lns()` only: choose one currently
violating group, include its minimum blocking/contact neighborhood, and apply
the existing bounded frame strategies to that joint patch. The caller already
scores at most 64 candidates and preserves accepted contact locks in
[`_frame_tail_stage()`](../../../scripts/experiment_bfod_v1.py#L376). No new
move family is required.

**Expected causal metric.** Joint motion removes the single-block relocation
confounder: `grouping_violations down -> soft penalty down -> uncapped cost
down`, without worsening boundary or MIB debt.

**Minimal test.** Case 99 first, one worst violating group, `max_candidates=64`,
then exact-score against its S7 winner. Expand unchanged to Cases 90 and 94
only if Case 99 reduces grouping debt and uncapped cost.

**Reject criterion.** Reject if Case 99 produces no hard-feasible candidate
with both fewer grouping violations and lower uncapped cost, or if every such
candidate regresses boundary or MIB debt. Do not add a larger search loop to
rescue it.

### 2. Boundary-room reassignment with preserved side order

**Primary-source basis.** Li, Yu, and Li derive boundary-room conditions and
assign constrained modules to appropriate boundary rooms so every perturbation
retains a boundary-feasible code in linear time. See the publisher record for
[VLSI Floorplanning with Boundary Constraints Based on Single-Sequence Representation](https://www.jstage.jst.go.jp/article/transfun/E92.A/9/E92.A_9_2369/_article).

**Existing seam.** `construct_boundary_slots()` already emits deterministic
side equalities and orders, but the data is currently used only by
[`_perimeter_skeleton()`](../../../scripts/experiment_bfod_v1.py#L1388).
Feed the current per-side order into
[`boundary_skeleton_candidates()`](../../../src/hcfp/boundary_skeleton.py#L30)
when selecting the witness and closed patch: enumerate the nearest vacant
predecessor/successor room before the current distance-only choice. Reuse the
existing repacker and exact verifier.

**Expected causal metric.** Order-preserving reassignment reduces destructive
boundary swaps: `boundary_violations down with grouping unchanged -> uncapped
cost down`.

**Minimal test.** Start from the winner of hypothesis 1 on Case 99 (or the S7
winner if hypothesis 1 is rejected), enumerate at most 16 ordered-room
candidates, and exact-score once. Use Case 94 as the second gate because it has
the largest remaining boundary debt.

**Reject criterion.** Reject if neither Case 99 nor Case 94 admits a
hard-feasible candidate with fewer boundary violations, unchanged grouping and
MIB debt, and lower uncapped cost. Do not replace the boundary representation.

### 3. Slack-critical bounded B*-tree subtree reinsertion

**Primary-source basis.** Adya and Markov show that a move not involving a
zero-slack block cannot reduce span in that dimension; they bias relocation of
critical blocks toward blocks with slack in the orthogonal dimension. See
[Fixed-outline Floorplanning Through Better Local Search, ICCD 2001](https://vlsicad.eecs.umich.edu/BK/parquet/iccd_2001_floorplan.pdf).
The original B*-tree work defines admissible placements as left/down compacted
and supports direct insertion, deletion, exchange, and incremental cost
evaluation; see [B*-Trees, DAC 2000](https://cecs.uci.edu/~papers/compendium94-03/papers/2000/dac00/pdffiles/27_1.pdf).

**Existing seam.** The repository already implements all subtree transpose and
reinsert variants in
[`subtree_move_variants()`](../../../src/hcfp/btree.py#L172), but
[`_tree_move_beam()`](../../../scripts/experiment_bfod_v1.py#L1152) retains only
the first transpose and no general subtree reinsert. Rank the existing variants
by whether the moved subtree contains a zero-slack block in the dominant span,
then pass only the best bounded set to the existing `pack_x_compacted()` and
`pack_y_compacted()` paths.

**Expected causal metric.** Critical-path topology change attacks the debt that
pure translation cannot: `area_gap down and/or HPWL gap down -> uncapped cost
down`, while exact verification preserves hard feasibility.

**Minimal test.** Case 89 only, because its area and HPWL gaps dominate. Compute
forward/backward x/y slack from its S7 placement, exact-score at most 32 already
implemented subtree variants, and compare with the unchanged tree beam.

**Reject criterion.** Reject if no hard-feasible variant lowers uncapped cost
without increasing boundary, grouping, or MIB debt. A second unrestricted
topology pass is not justified.

## Recommended experiment order

Run `1 -> 2 -> 3`, keeping each winner as the next incumbent. The order follows
the measured debt: shared grouping first, shared boundary second, then the
Case-89-specific area/HPWL escape. Each gate is one bounded candidate batch
with exact scoring. Reaching cost below 3 remains an empirical target, not a
claim supported by these sources; a failed gate must be rejected rather than
expanded into a new framework.
