# CadC26 / HCFP-5090 Agent Contract

This repository is an ICCAD 2026 FloorSet Challenge research solver. It is not
a general-purpose product. Optimize for decisive QoR evidence while preserving
the solver boundary invariants below.

Human-facing project documentation is written in Chinese. Agent contracts,
domain context, and implementation guidance are written in English.

## Read first

- `CONTEXT.md`: canonical domain and scoring terms.
- `docs/architecture.md`: implemented architecture and directory map.
- `docs/research/README.md`: current conclusions and research index.
- `docs/research/active/autonomous_qor_loop_2026-08-20.md`: current bounded QoR
  tail and measurements.
- `docs/research/active/hcfp5090_bfod_v1_p10_progress_2026-08-14.md`: BFOD
  baseline, Case70 gates, and comparison contract.

Treat current code, exact artifacts, and fresh benchmark output as stronger
evidence than historical plans. Research records are evidence, not standing
instructions, unless this file or the active research index adopts them.

## Priority order

1. Improve official/strict FloorSet QoR.
2. Improve the high-weight 106--120 block cases.
3. Increase the number of cases below the official cost cap.
4. Preserve hard feasibility.
5. Identify the active geometry, topology, or constraint bottleneck.
6. Run the smallest informative ablation.
7. Optimize runtime only after QoR value is demonstrated.

Do not make architecture cleanliness, generality, audit completeness, or
release readiness the primary goal unless the user explicitly enters Release
Mode.

## Research discipline

Apply these as executable constraints:

- Accumulate evidence while reducing assumptions and degrees of freedom.
- Do not make a learned model relearn deterministic geometry. Models propose
  uncertain structural actions; exact decoders, verifiers, and hard constraints
  remain authoritative.
- Cut along existing obligation, component, decoder, and verifier boundaries.
  Address one measurable bottleneck at a time.
- Labels, checkpoints, and heuristics are tools. Exact outcomes, QoR, and hard
  feasibility decide whether a method survives.
- Stop expanding a method when its small gate fails. Classify the failure as
  data, representation, optimization, generalization, or decoder ceiling before
  selecting the next experiment.

Each iteration must answer: what confounder was removed, and what falsifiable
question remains?

## Default: Experiment Mode

Use this loop:

```text
Observed contradiction -> causal hypothesis -> smallest removal -> metric -> decision
```

Before editing, state the smallest change that can determine whether the idea
works. Modify an existing function before adding a framework. Prefer a local
flag or one-off script over a reusable subsystem. Do not refactor unrelated
working code or add speculative abstractions and dependencies.

Evaluate on the smallest discriminating slice: affected capped cases, one to
three representative cases, a short replay or training subset, then `large15`
when appropriate. Expand only after measurable gain. End every experiment with
`KEEP`, `MODIFY`, or `REJECT`.

## Current bounded lane

P12 is closed:

- Strict G1A anchor-only direct generation produced `0/2048` hard-feasible
  programs and is `REJECT`.
- The corrected `t=0.6` partial-reconstruction fine-tune did not improve source
  compile success: `2/4 -> 2/4`. Do not rescue P12 with more data, a larger
  model, fallback search, topology adaptation, or production integration.
- CCRL repair ordering is rejected on real P8 solver states. Structured
  corruption results do not justify integration where canonical ordering is
  already near-optimal.

The current lane is deterministic, bounded BFOD QoR work. The integrated
S6 frame tail plus S7 sparse-region/boundary tail improved `large15` mean
capped cost from `8.523840` to `7.884219` and mean uncapped cost from
`14.339405` to `10.780229`; hard feasibility remained `15/15`. Case 92 crossed
the cap at `9.789544`, so capped count is now `5 -> 4`. Cases `89`, `90`, `94`,
and `99` remain capped. Attack one measured residual debt at a time and do not
redesign the model by default.

## Solver boundary invariants

Experiment velocity never authorizes breaking these rules:

- Preserve the official `solve()` contract.
- Preserve hard feasibility, legal area, and non-overlap.
- Preserve preplaced `(x, y, w, h)` exactly.
- Preserve fixed-shape `(w, h)` exactly.
- Never memorize validation case IDs or solution fingerprints.
- Never use official validation solutions as training data.
- Preserve a known-working incumbent/fallback unless the experiment explicitly
  studies that behavior.

Keep these checks at the solver boundary. Do not spread production policy
machinery throughout the research code.

## Scope control

Unless the active experiment requires it, do not:

- perform broad cleanup or refactoring;
- build generic frameworks or speculative extension points;
- add broad defensive policy, compatibility paths, or exhaustive error handling;
- build provenance, promotion, release, or manifest systems;
- rewrite a working pipeline or modify unrelated modules;
- add exhaustive edge-case tests or long planning packages.

Record a non-blocking issue in one line and continue:

```text
Observed but not blocking current experiment: ...
```

## Verification budget

Experiment Mode verification is proportional:

1. Import, syntax, or compile smoke for changed files.
2. Targeted tests for the modified path.
3. One to three representative cases.
4. The benchmark tied directly to the hypothesis.

If the metric does not improve, stop and reject or modify the experiment; do
not spend time on exhaustive regression for rejected code.

Run full pytest, Ruff, compileall, device parity, official full benchmarks,
packaging, or provenance checks only when the user requests merge, release,
submission, or complete verification; when creating a formal checkpoint; or
when changing the official interface, hard-feasibility semantics, fixed or
preplaced semantics, or widely shared geometry primitives.

## Small Change Mode

When the user says `小改模式`:

- make only the requested change;
- do not broaden scope, refactor, or add abstractions;
- do not modify unrelated solver logic;
- run only a targeted smoke or static check;
- stop after reporting the requested result.

## Release Mode

Enter Release Mode only when the user explicitly says `Release mode`,
`完整驗證`, `準備提交`, or `準備 merge`. It may include full pytest, Ruff,
compileall, CUDA/device parity, official replay, runtime regression, submission
packaging, and checkpoint/provenance verification.

## Execution and reporting

When enough information exists, execute directly:

```text
inspect -> modify -> run -> compare -> decide
```

Fix newly found issues only when they block the experiment or violate a solver
boundary invariant. Prefer immediate QoR evidence over architecture intended
for a hypothetical future.

End each research iteration with only:

- **Hypothesis**: expected causal improvement.
- **Changed**: actual modification.
- **Experiment**: cases, training run, or benchmark.
- **Result**: before/after metrics and hard feasibility.
- **Decision**: `KEEP`, `MODIFY`, or `REJECT`.
- **Next experiment**: the most informative immediate follow-up.

Software-engineering activity is not a substitute for QoR evidence.
