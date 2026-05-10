# LBG Floorplan Heuristic System

This clean side project explores whether the "Learning Beyond Gradients"
heuristic-learning pattern can help CadC26/FloorSet floorplanning research.

Source article:
https://trinkle23897.github.io/learning-beyond-gradients/

## Isolation

- Git branch: `exp/lbg-heuristic-system`
- Worktree: `/home/hwchen/PROJ/CadC26-lbg`
- This project directory is intentionally separated from the existing Step7
  sidecars. Do not promote code into `src/puzzleplace/` or
  `contest_optimizer.py` until an experiment produces reproducible evidence.

## Method Translation

The borrowed method is Heuristic Learning: improve a software system through
agent-maintained code, tests, logs, replays, and memory instead of gradient
updates to neural-network weights.

For this floorplanning problem, the Heuristic System should contain:

1. State readers: case metadata, rectangle geometry, violation components,
   overlap/separation blockers, net-aware cost deltas, and replay context.
2. Programmatic actions: bounded repair moves, macro-actions, disjunctive
   blocker flips, soft-violation repairs, or closure-aware repacks.
3. Feedback channels: per-case JSONL trials, summary CSVs, regression tests,
   failure reports, and exact reproduction commands.
4. Update loop: coding-agent edits to heuristics, schemas, tests, and memory
   based on replay failures and metric deltas.
5. Compression loop: periodically remove one-off rules, merge duplicated
   diagnostics, and turn repeated failures into simpler interfaces or tests.

## Initial Loop

1. Freeze a small benchmark set and baseline replay command.
2. Define a readable state schema for the active bottleneck.
3. Implement one minimal heuristic operator outside the runtime solver path.
4. Run fixed-case replays and record every trial, including failures.
5. Convert any preserved behavior into regression tests or golden replay rows.
6. Compress the project before adding the next operator.

## Cleanliness Rules

- No empty placeholder folders.
- No temporary files committed.
- Generated experiment outputs must be intentional artifacts with a run id.
- Failed approaches stay recorded in summaries, not as dead code.
- Runtime solver behavior remains untouched unless explicitly promoted later.
