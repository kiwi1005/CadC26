from __future__ import annotations

import torch

from hcfp.case import from_official
from hcfp.direct_generation import (
    ANCHOR_CONTRADICTION,
    DirectFloorplanProgram,
    compile_direct_program,
    sample_direct_programs,
)


def test_direct_sampling_k1_is_deterministic_map() -> None:
    positive = torch.tensor(
        (
            (0.8, 0.1, 0.1),
            (0.1, 0.8, 0.1),
            (0.1, 0.1, 0.8),
        )
    )
    negative = torch.tensor(
        (
            (0.1, 0.1, 0.8),
            (0.1, 0.8, 0.1),
            (0.8, 0.1, 0.1),
        )
    )

    first = sample_direct_programs(positive, negative, torch.zeros(3), torch.ones(4), k=1, seed=7)
    second = sample_direct_programs(positive, negative, torch.zeros(3), torch.ones(4), k=1, seed=99)

    assert len(first) == 1
    assert first[0].positive.tolist() == [0, 1, 2]
    assert first[0].negative.tolist() == [2, 1, 0]
    assert first[0].topology_key == second[0].topology_key
    assert first[0].unique_topology_count == 1


def test_direct_sampling_k4_is_seeded_and_reports_diversity() -> None:
    assignment = torch.full((4, 4), 0.25)
    aspects = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    outlines = torch.arange(16, dtype=torch.float32).reshape(4, 4)

    first = sample_direct_programs(assignment, assignment, aspects, outlines, k=4, seed=11)
    replay = sample_direct_programs(assignment, assignment, aspects, outlines, k=4, seed=11)
    changed = sample_direct_programs(assignment, assignment, aspects, outlines, k=4, seed=12)

    assert [program.topology_key for program in first] == [program.topology_key for program in replay]
    assert [program.topology_key for program in first] != [program.topology_key for program in changed]
    assert first[0].log_aspect.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert first[3].outline.tolist() == [12.0, 13.0, 14.0, 15.0]
    assert first[0].unique_topology_count == len({program.topology_key for program in first})
    assert first[0].unique_topology_count > 1


def test_direct_compile_succeeds_and_preserves_preplaced_target() -> None:
    case = from_official(
        3,
        [1.0, 1.0, 1.0],
        [],
        [],
        [],
        [[0, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]],
        [[-1.0, -1.0, -1.0, -1.0], [2.0, 0.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]],
    )
    program = DirectFloorplanProgram(
        positive=torch.tensor((0, 1, 2)),
        negative=torch.tensor((0, 1, 2)),
        log_aspect=torch.zeros(3),
        outline=torch.zeros(4),
        sample_index=0,
        assignment_log_likelihood=0.0,
        topology_key=((0, 1, 2), (0, 1, 2)),
    )

    result = compile_direct_program(case, program)

    assert result.success
    assert result.placement is not None
    assert torch.equal(result.placement[case.preplaced_mask], case.target[case.preplaced_mask])


def test_direct_compile_classifies_anchor_contradiction() -> None:
    case = from_official(
        2,
        [1.0, 1.0],
        [],
        [],
        [],
        [[0, 1, 0, 0, 0], [0, 1, 0, 0, 0]],
        [[2.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]],
    )
    program = DirectFloorplanProgram(
        positive=torch.tensor((0, 1)),
        negative=torch.tensor((0, 1)),
        log_aspect=torch.zeros(2),
        outline=torch.zeros(4),
        sample_index=0,
        assignment_log_likelihood=0.0,
        topology_key=((0, 1), (0, 1)),
    )

    result = compile_direct_program(case, program)

    assert not result.success
    assert result.failure_reason == ANCHOR_CONTRADICTION
    assert result.placement is None
