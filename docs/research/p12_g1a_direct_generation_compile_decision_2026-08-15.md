# P12.G1a direct-program compile decision

## Hypothesis

The frozen pool-100K structure checkpoint can sample anchor-only K=4
Sequence-Pair/aspect programs that compile one-shot without a solver seed.

## Changed

- Added the thin FULL_MASK state projection, direct program sampler/compiler,
  and source-heldout audit runner.
- The strict replay exposes fixed blocks by shape only; fixed non-preplaced
  coordinates are masked, while preplaced blocks retain exact `(x,y,w,h)`.
- K=4 uses seed `6501`, Gumbel temperature `1.0`, and no topology adaptation,
  fallback, analytic geometry, or post-model repair.

## Experiment

`artifacts/experiments/g1_direct_generation_audit/p12_g1a_direct_k4_maskfix512_20260818.json`

- 512 source-heldout FloorSet-Lite cases, 106--120 blocks.
- 2,048 total programs; source IDs SHA-256
  `74fc91b0da011f3f6b3bfda521e324d56cf431d84615e2ca6d58a2a97fb58258`.

## Result

- Model compile hard-feasible: **0 / 2,048 (0.0%)**; no source had a successful
  program.
- Failures: 1,644 `ANCHOR_CONTRADICTION`, 404 `HARD_INFEASIBLE`.
- K=4 topology diversity is not the limiter: every source produced four unique
  topologies (duplicate rate 0.0%).
- The selected source IDs are unchanged from the first run (SHA-256 above), so
  removing fixed-coordinate leakage did not change the gate population.

## Decision

**REJECT.** This is below the frozen 80% direct-compile floor. Do not run #26,
add a solver tail, use anchor adaptation, expand data, or add a model stack.

## Next experiment

Run the smallest `t=0.6` partial-context fine-tune on the existing checkpoint;
the no-training completion pilot is recorded separately and did not compile.
