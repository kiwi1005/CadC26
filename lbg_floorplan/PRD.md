# PRD: Learning Beyond Gradients Floorplan Heuristic System

## 1. Product Summary

Build `lbg_floorplan` as an isolated Heuristic System for CadC26/FloorSet
floorplanning research. The system borrows the Learning Beyond Gradients
pattern: learning happens through maintained software structure, not gradient
updates. The updated object is the whole loop of state readers, heuristic
operators, replay harnesses, artifacts, regression tests, memory, and agent
iteration.

Source method: https://trinkle23897.github.io/learning-beyond-gradients/

## 2. Problem Statement

Current Step7 evidence says single-block local search is mathematically
exhausted on the representative cases. Strict winners now need a different
class of system:

- discrete soft-violation repair;
- bounded disjunctive blocker search;
- closure-aware repack or higher-level reformulation.

Prior work also showed that many candidate generators improve legality but
regress HPWL, bbox, soft violation, or official-like cost. The missing piece is
not another opaque scorer. It is a reproducible system that can absorb failures,
turn them into tests and memory, and compress repeated heuristics into
maintainable operators.

## 3. Goals

1. Create a clean side-project Heuristic System under `lbg_floorplan/`.
2. Freeze a benchmark, baseline command, scoring contract, artifact schema, and
   run-id convention before adding heuristics.
3. Implement one replayable operator family first, starting with active-soft
   constrained descent.
4. Record every trial, including rejected, infeasible, no-op, dominated, and
   metric-regressing candidates.
5. Convert preserved behavior into regression tests, golden rows, or explicit
   memory entries.
6. Require a compression pass before adding a second operator.
7. Keep all work sidecar-only until a later explicit promotion review.

## 4. Non-Goals

- No contest runtime integration in this project phase.
- No edits to `contest_optimizer.py`, `src/puzzleplace/optimizer/contest.py`, or
  finalizer semantics.
- No edits to `external/FloorSet/`.
- No case-specific fixes keyed by case id, exact dimensions, known validation
  quirks, or benchmark-specific topology.
- No validation-label-driven policy. Validation labels may be used for
  evaluation only, not runtime feature generation or action choice.
- No direct coordinate oracle replay.
- No scalar penalty soup as the main decision surface.
- No lowering `MEANINGFUL_COST_EPS` to rescue marginal wins.
- No second operator until the first operator has artifacts, tests, failure
  taxonomy, and a compression pass.

## 5. Users And Operating Model

Primary user: research agent/coordinator working in the isolated branch
`exp/lbg-heuristic-system`.

Operating model:

```text
frozen benchmark + baseline command
-> state extraction
-> one bounded operator
-> fixed replay
-> JSONL/CSV/Markdown summaries
-> agent reads failures and edits state/action/tests/memory
-> regression + golden replay
-> compression/refactor
-> next operator gate
```

The coordinator should split substantial work across agents:

- Method agent: keeps the Heuristic Learning loop honest.
- Interface agent: maps proposed work onto existing safe CadC26 APIs.
- Risk agent: audits leakage, false wins, overfitting, cleanup, and gates.
- Worker agents: implement disjoint files only after the plan is locked.

## 6. System Architecture

### 6.1 Project Boundary

All new side-project files live under `lbg_floorplan/` unless the user
explicitly approves a broader change.

Allowed imports from existing code:

- `src/puzzleplace/data/schema.py` for `FloorSetCase` and constraint columns.
- `src/puzzleplace/data/floorset_adapter.py` for training/validation adapters.
- `src/puzzleplace/eval/official.py` for official-like evaluation.
- `src/puzzleplace/geometry/legality.py` for hard feasibility summaries.
- Existing Step7 sidecar modules may be read or wrapped for replay/evaluation,
  but not modified, in the first PRD phase.

Critical leakage caveat:

- Do not reuse any helper that passes full validation `case.target_positions`
  into `ContestOptimizer.solve_with_report` for a live/runtime claim.
- Implement `contest_visible_target_positions(case)` before any live adapter.
  It may expose only contest-visible fixed/preplaced information, not full
  validation solution geometry.
- Validation labels may remain available to `evaluate_positions` and baseline
  extraction, but the state/action path must prove they are absent from
  operator decisions.

Forbidden dependencies:

- importing `lbg_floorplan` from contest runtime;
- modifying finalizer behavior;
- relying on untracked heavy FloorSet data in git;
- hiding fallback repair inside success metrics.

### 6.2 Heuristic System Components

State readers:

- case metadata: `case_id`, block count, benchmark tag, baseline artifact id;
- geometry: boxes, centers, bbox owners, legal area, fixed/preplaced flags;
- constraints: boundary, MIB, grouping, overlap pairs, blocker components;
- objective state: official-like cost, HPWL gap, bbox area gap, soft violation;
- net state: block-to-block edges, pin-to-block edges, hot nets, HPWL pressure;
- replay state: run id, seed, operator id, command, git hash, schema versions.

Actions:

- `active_soft_boundary_snap`: bounded move toward an active boundary target
  with HPWL/bbox/soft guards.
- `joint_push_with_obstacle`: move a soft-violating block plus the minimum
  obstructing block set.
- `hpwl_compensation`: legal small movement of connected non-boundary blocks to
  offset a soft repair's HPWL regression.
- Future gated lane: `disjunctive_blocker_flip`, choosing a bounded separation
  direction for a small blocker component.
- Future gated lane: `closure_repack`, bounded local repack on a named closure.

Feedback channels:

- per-trial JSONL with all candidates and all failures;
- per-run JSON summary with gate decisions;
- Markdown summary for human inspection;
- regression tests for schemas, operators, replay determinism, and leakage;
- golden rows for preserved wins, preserved failures, and forbidden false
  positives;
- memory documents explaining promoted and rejected directions.

Update mechanism:

- coding-agent edits to state readers, operators, schemas, tests, memory, and
  summaries;
- every edit must be followed by targeted replay or tests;
- repeated failures must become tests, normalized blocker names, or retired
  lanes.

## 7. Data And Schema Contracts

### 7.1 Input Case Contract

The canonical input is `FloorSetCase`:

- `area_targets`
- `b2b_edges`
- `p2b_edges`
- `pins_pos`
- `constraints`
- optional `target_positions` for evaluation/baseline extraction only
- optional `metrics`

Runtime state extraction must not use target positions as policy features.

### 7.2 Benchmark Contract

Milestone 0 must define:

- smoke benchmark: 2-3 cases for fast iteration;
- fixed benchmark: representative cases used for strict replay;
- holdout benchmark: cases not inspected during operator design;
- baseline source: live optimizer output or cached baseline explicitly marked;
- benchmark manifest path: `lbg_floorplan/specs/benchmark_manifest.json`.

The manifest must include case ids, source, allowed use, and whether labels are
available only for evaluation.

Initial fixed benchmark proposal:

| loader case | disk config | reason |
| ---: | ---: | --- |
| 24 | 45 | known active-soft strict-winner signal |
| 51 | 72 | known active-soft strict-winner signal |
| 76 | 97 | known active-soft strict-winner signal |
| 19 | 40 | HPWL-regression blocker |
| 25 | 46 | HPWL-regression blocker |
| 79 | 100 | multi-stage active-soft case |
| 91 | 112 | XL blocker |
| 99 | 120 | largest representative case |

Use validation loader indices as canonical ids in LBG artifacts. Disk config ids
are noted only for cross-checking.

### 7.3 State Row Contract

Minimum fields:

- `schema`
- `case_id`
- `benchmark_split`
- `state_schema_version`
- `baseline_source`
- `baseline_layout_hash`
- `block_count`
- `constraint_counts`
- `hard_feasible_before`
- `soft_counts_before`
- `objective_before`
- `candidate_context`
- `forbidden_feature_check`

### 7.4 Action Row Contract

Minimum fields:

- `action_schema_version`
- `operator_id`
- `operator_family`
- `touched_blocks`
- `target_relation`
- `displacement_budget`
- `legality_guards`
- `objective_guards`
- `random_seed`
- `precondition_status`
- `precondition_reason`

### 7.5 Trial Row Contract

Minimum fields:

- `run_id`
- `git_hash`
- `command`
- `case_id`
- `operator_id`
- `candidate_id`
- `state_schema_version`
- `action_schema_version`
- `hard_feasible_before`
- `hard_feasible_after`
- `overlap_pair_count_before`
- `overlap_pair_count_after`
- `total_overlap_area_before`
- `total_overlap_area_after`
- `cost_delta`
- `hpwl_delta`
- `bbox_delta`
- `soft_delta`
- `strict_meaningful_winner`
- `all_vector_nonregressing`
- `first_failure_stage`
- `blocker_reason`
- `fallback_fraction`
- `policy_contribution_ratio`

### 7.6 Golden Row Contract

Minimum fields:

- `golden_id`
- `source_run_id`
- `case_id`
- `layout_hash_before`
- `action_hash`
- `expected_status`
- `expected_deltas`
- `numeric_tolerance`
- `failure_reason`
- `exact_replay_command`
- `schema_versions`
- `git_hash`

## 8. Artifact Layout

Create directories only when first needed by implementation. Planned layout:

```text
lbg_floorplan/
  README.md
  PRD.md
  specs/
    benchmark_manifest.json
    schemas.md
  runs/
    <run_id>/
      config.json
      trials.jsonl
      summary.json
      summary.md
      failures.jsonl
  memory/
    decisions.md
    failure_taxonomy.json
    golden_rows.jsonl
    compression_log.md
  tests/
    ...
```

Future implementation file plan:

- `cases.py`: validation loader, benchmark manifest, visible-target masking.
- `state.py`: JSON-safe state schema.
- `evaluator.py`: thin wrapper around official-like evaluation and vector gates.
- `operators.py`: heuristic operators, starting with active-soft variants.
- `replay.py`: deterministic candidate replay and artifact writing.
- `live_adapter.py`: black-box contest optimizer baseline using masked target
  positions only.

Rules:

- no empty placeholder folders;
- no temporary dumps;
- failed approaches are summarized, then removed from executable code unless
  covered by tests or golden rows;
- manually edited summaries are not evidence.

## 9. Execution Milestones

### M0: PRD And Benchmark Freeze

Deliverables:

- `lbg_floorplan/PRD.md`;
- `lbg_floorplan/specs/benchmark_manifest.json`;
- `lbg_floorplan/specs/schemas.md`;
- exact baseline command;
- run-id convention;
- leakage checklist.

Acceptance:

- new work remains inside `lbg_floorplan/`;
- benchmark list is explicit;
- scoring uses official-like evaluator;
- labels are marked evaluation-only;
- no heuristic code is introduced before schemas and benchmark are frozen.

### M1: Replay Harness

Deliverables:

- visible-target masking utility;
- CLI runner for baseline extraction and replay;
- deterministic trial JSONL;
- summary JSON and Markdown;
- failure row emission;
- tests for schema validation and artifact parsing.

Acceptance:

- `contest_visible_target_positions(case)` excludes full validation labels;
- same command produces stable rows twice;
- all candidate statuses are preserved;
- `feature_label_leakage_count == 0`;
- failures have normalized `first_failure_stage` and `blocker_reason`;
- no contest runtime behavior changes.

### M2: First Operator, Active-Soft Constrained Descent

Deliverables:

- one active-soft operator module;
- precondition and postcondition tests;
- replay over smoke and fixed benchmark;
- per-case blocker report.

Acceptance:

- operator runs outside runtime solver;
- every action declares touched blocks and guards;
- every generated candidate is evaluated with vector deltas;
- no hidden fallback success;
- at least one strict feasible non-noop candidate on multiple cases is required
  to proceed toward expansion.

### M3: Goldenization And Anti-Forgetting

Deliverables:

- golden rows for confirmed wins, confirmed non-wins, and false-positive
  blockers;
- replay command for golden rows;
- regression tests;
- failure taxonomy.

Acceptance:

- golden replay passes twice;
- old golden rows are not broken by new edits;
- no HPWL-only success claim is accepted;
- all-vector regression counts remain visible.

### M4: Compression Pass

Deliverables:

- compressed state schema;
- merged blocker taxonomy;
- removed dead code;
- `memory/compression_log.md`.

Acceptance:

- no unused operator branches remain;
- duplicated diagnostics are merged;
- repeated failures are tests or taxonomy entries;
- replay output remains complete and easier to audit.

### M5: Second Operator Gate

Candidate lanes:

- bounded disjunctive blocker search;
- closure-aware repack;
- hybrid active-soft repair plus HPWL compensation.

Acceptance:

- M1-M4 complete;
- first operator is either promoted, retired, or explicitly bounded;
- expansion hypothesis is written before implementation;
- new operator has a disjoint module and tests.

### M6: Promotion Review

Only after reproducible evidence:

- propose an isolated promotion diff;
- include rollback plan;
- run existing Step7 and contest smoke tests;
- explicitly audit runtime contamination;
- get user approval before touching runtime solver paths.

## 10. Metrics

Primary metrics:

- `strict_meaningful_winner_count`
- `strict_meaningful_winner_case_count`
- `hard_feasible_rate`
- `cost_delta`
- `hpwl_delta`
- `bbox_delta`
- `soft_delta`

Anti-gaming metrics:

- `fallback_fraction`
- `policy_contribution_ratio`
- `repair_displacement`
- `intent_preservation_rate`
- worst-case regression count;
- per-case deltas;
- largest case share;
- holdout survival.

Leakage metric:

- `feature_label_leakage_count == 0`

Promotion cannot be based on averages alone.

## 11. Gates

Go:

- artifacts complete;
- replay reproducible;
- leakage zero;
- strict vector gate passes;
- per-case evidence is not concentrated in one case family;
- cleanup completed.

No-go:

- wins depend on case id or validation labels;
- improvements are proxy-only;
- fallback does most of the work;
- artifacts omit rejected/regressing rows;
- runtime paths must be changed before proof;
- compression fails and code keeps growing.

## 12. Risk Register

Heuristic overfitting:

- Mitigation: holdout split, largest-case-share cap, no case-id rules.

Validation leakage:

- Mitigation: feature/label separation, leakage tests, evaluation-only label
  policy.

False wins:

- Mitigation: official-like evaluator, vector deltas, hard feasibility,
  fallback attribution, deterministic replay.

Dead-code accumulation:

- Mitigation: compression gate before second operator, no placeholder folders,
  retire unproductive lanes.

Metric gaming:

- Mitigation: report HPWL, bbox, soft, cost, hard feasibility, fallback, and
  worst-case regressions separately.

Runtime contamination:

- Mitigation: no imports from runtime into `lbg_floorplan`, no promotion without
  explicit review.

Agent forgetting:

- Mitigation: golden rows, regression tests, memory decisions, compression log.

## 13. Immediate Next Task

Implement M0 only:

1. Add `lbg_floorplan/specs/benchmark_manifest.json`.
2. Add `lbg_floorplan/specs/schemas.md`.
3. Add a minimal leakage checklist.
4. Do not add operator code yet.

The first implementation PR should be judged by cleanliness, reproducibility,
and schema clarity, not by floorplanning wins.

## 14. Environment Notes

This worktree may not have `.venv/bin/python` yet. Until the environment is
installed, use `python3` with explicit `PYTHONPATH=src` for read-only checks:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m pytest -p no:cacheprovider \
  tests/test_data_adapter.py tests/test_geometry.py \
  tests/test_step7v_live_active_soft_adapter.py -q
```

If a fresh environment is needed:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r external/FloorSet/iccad2026contest/requirements.txt
python -m pip install -e .[dev]
```
