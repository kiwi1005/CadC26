# Autonomous QoR Research Loop — 2026-08-20

Loop contract: use the strongest live incumbent, test one causal hypothesis with
existing operators first, admit only exact hard-feasible improvements, expand
from one case to the five-case diagnostic gate, and delete rejected probes.

## Cycle 1 — group-first frame tail

**Hypothesis**

The group-first contact winner exposes movable rigid components that the existing
`frame_core_lns` operator can improve without breaking accepted contacts.

**Changed**

Added a bounded S6 frame tail to group-first BFOD only. It exact-scores at most
64 existing frame candidates, preserves accepted contact edges, rejects any
B/G/M regression, and keeps only lower official uncapped cost.

**Experiment**

Replayed cases 70, 89, 90, 94, and 97 from the current group-first path.

**Result**

| Case | Before | After | B/G/M before | B/G/M after | Hard |
| --- | ---: | ---: | --- | --- | --- |
| 70 | 7.291623 | 7.048592 | 24/13/5 | 23/13/5 | pass |
| 89 | 9.333847 | 8.334802 | 24/17/0 | 21/17/0 | pass |
| 90 | 7.711644 | 7.481463 | 22/29/0 | 21/29/0 | pass |
| 94 | 5.693858 | 5.354030 | 28/14/0 | 26/14/0 | pass |
| 97 | 4.280192 | 4.139752 | 24/5/2 | 23/5/2 | pass |

All five stages returned KEEP; all 64 scored candidates per case preserved the
recorded contact locks. Reproduction artifact:
`artifacts/experiments/bfod_v2_groupfirst_frame_tail/summary.json`
(SHA-256 `4b2d1ed7ce0785f4ba426ca6baa50a2dabfa0ac68be3526640d3b02d2b846fcb`).

**Decision**

KEEP.

**Next experiment**

Run this unchanged tail on `large15`.

## Cycle 2 — large15 generalization

**Hypothesis**

The accepted frame tail generalizes to the 106–120 block bucket rather than
only repairing the five development diagnostics.

**Changed**

No code change.

**Experiment**

Ran the full group-first path plus S6 on test IDs 85–99 using the current
pool-100K learned large15 incumbents.

**Result**

- S6 decision: KEEP on 15/15 cases; every result remained hard feasible.
- Mean capped official cost: 8.523840 -> 8.294367.
- Mean uncapped cost: 14.339405 -> 12.049196.
- Capped cases: 5 -> 5; no new cap crossing.

Artifact: `artifacts/experiments/autonomous_qor_loop/cycle04_large15/summary.json`
(SHA-256 `8df06098b9f665a8d5c8d65877e009ce1d471458ebbc6d91d6033177150857de`).

**Decision**

KEEP as a bounded group-first cleanup tail. It improves QoR reproducibly but
does not solve the remaining cap-crossing bottleneck.

**Next experiment**

On capped test IDs 89, 90, 92, 94, and 99, classify whether the remaining debt
is grouping, boundary, area, or HPWL before adding another move family.

## Cycle 3 — bounded region and boundary tail

**Hypothesis**

After S6 preserves the improved soft-debt state, the existing sparse-region
operator can reduce HPWL without B/G/M regression, then the existing boundary
operator can remove the next boundary debt and produce a cap crossing.

**Changed**

Added an S7 group-first sidecar stage that reuses the existing sparse-region
search and boundary-skeleton candidates. Admission still requires exact hard
feasibility, non-regressing B/G/M, and lower uncapped official cost. No
production solver path, learned expert, or new move family was added.

**Experiment**

The rejected probes were stopped before integration: a second S6 frame pass
changed Case92 only from `10.192877` to `10.189171`, and a topology probe from
the weaker pre-S6 incumbent lost to S6 on all five capped cases. Starting from
the S6 winner, the Case92 sparse-region probe reached `10.096338`; a second
identical pass produced no candidate. One boundary-skeleton pass then crossed
the cap at `9.789544`.

The unchanged composition passed the capped-five gate and was then replayed
through the integrated driver on test IDs 85–99.

**Result**

- Integrated S6+S7 decision: KEEP on `15/15`; hard feasible `15/15`.
- Mean capped official cost: `8.523840 -> 7.884219`.
- Mean uncapped cost: `14.339405 -> 10.780229`.
- Capped cases: `5 -> 4`; Case92 crossed at `9.789544`.
- Remaining capped IDs: 89, 90, 94, and 99.

Artifact:
`artifacts/experiments/autonomous_qor_loop/cycle13_large15_integrated_tail/summary.json`
(SHA-256 `09b4cf83dc1092378723580e13f44550600b4f690ba24b03feab475bffea0c84`).

**Decision**

KEEP as a bounded experiment-side tail.

**Next experiment**

Use the measured residual debt of IDs 89, 90, 94, and 99 to select one existing
deterministic operator per gate. Do not add a generic repair loop or learned
expert.
