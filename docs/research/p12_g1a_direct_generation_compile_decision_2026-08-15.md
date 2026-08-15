# P12.G1a direct-program compile decision

## Hypothesis

The frozen pool-100K structure checkpoint can sample anchor-only K=4
Sequence-Pair/aspect programs that compile one-shot without a solver seed.

## Changed

- Added the thin FULL_MASK state projection, direct program sampler/compiler,
  and source-heldout audit runner.
- K=4 uses seed `6501`, Gumbel temperature `1.0`, and no topology adaptation,
  fallback, analytic geometry, or post-model repair.

## Experiment

`artifacts/experiments/g1_direct_generation_audit/p12_g1a_direct_k4_heldout512.json`

- 512 source-heldout FloorSet-Lite cases, 106--120 blocks.
- 2,048 total programs; source IDs SHA-256
  `74fc91b0da011f3f6b3bfda521e324d56cf431d84615e2ca6d58a2a97fb58258`.

## Result

- Model compile hard-feasible: **0 / 2,048 (0.0%)**; no source had a successful
  program.
- Failures: 1,633 `ANCHOR_CONTRADICTION`, 415 `HARD_INFEASIBLE`.
- K=4 topology diversity is not the limiter: every source produced four unique
  topologies (duplicate rate 0.0%).

## Decision

**REJECT.** This is below the frozen 80% direct-compile floor. Do not run #26,
add a solver tail, use anchor adaptation, expand data, or add a model stack.

## Next experiment

Return to partial-program reconstruction near `t=0.6`: measure whether a
known anchor-compatible topology/aspect subset can be completed before adding
mask features or capacity.
