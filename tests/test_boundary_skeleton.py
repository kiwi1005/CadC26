from __future__ import annotations

from types import SimpleNamespace

import torch

from hcfp.boundary_skeleton import (
    _edge_strip_splits,
    _reshape_into_boundary_slots,
    boundary_skeleton_candidates,
)
from hcfp.verify import boundary_missing, verify_feasible


def _case(boundary_bits: torch.Tensor) -> SimpleNamespace:
    n = int(boundary_bits.shape[0])
    return SimpleNamespace(
        n=n,
        normalized=False,
        area=torch.ones(n),
        fixed_mask=torch.zeros(n, dtype=torch.bool),
        preplaced_mask=torch.zeros(n, dtype=torch.bool),
        group_membership=torch.empty((0, n), dtype=torch.bool),
        mib_membership=torch.empty((0, n), dtype=torch.bool),
        boundary_bits=boundary_bits,
        b2b_weight=torch.zeros((n, n)),
    )


def test_boundary_skeleton_reassigns_left_witness_inside_same_frame() -> None:
    boxes = torch.tensor(
        [[float(index), 0.0, 1.0, 1.0] for index in range(4)],
        dtype=torch.float64,
    )
    bits = torch.zeros((4, 4), dtype=torch.bool)
    bits[2, 0] = True
    case = _case(bits)

    candidates = boundary_skeleton_candidates(case, boxes, patch_sizes=(4,))

    assert candidates
    result = candidates[0].placement
    assert verify_feasible(case, result)
    assert int(torch.count_nonzero(boundary_missing(case, result))) == 0
    assert torch.allclose(
        result[:, 2:].prod(dim=1),
        torch.ones(4, dtype=torch.float64),
    )
    assert torch.isclose(result[:, 0].min(), boxes[:, 0].min())
    assert torch.isclose(
        (result[:, 0] + result[:, 2]).max(),
        (boxes[:, 0] + boxes[:, 2]).max(),
    )


def test_boundary_skeleton_can_make_corner_witness() -> None:
    boxes = torch.tensor(
        [[float(index), 0.0, 1.0, 1.0] for index in range(4)],
        dtype=torch.float64,
    )
    bits = torch.zeros((4, 4), dtype=torch.bool)
    bits[2, [0, 2]] = True
    case = _case(bits)

    candidates = boundary_skeleton_candidates(case, boxes, patch_sizes=(4,))

    assert candidates
    assert (
        int(torch.count_nonzero(boundary_missing(case, candidates[0].placement))) == 0
    )


def test_boundary_skeleton_can_slide_one_free_block_to_required_side() -> None:
    boxes = torch.tensor(
        (
            (0.0, 0.0, 1.0, 1.0),
            (2.0, 1.0, 1.0, 1.0),
            (4.0, 3.0, 1.0, 1.0),
        ),
        dtype=torch.float64,
    )
    bits = torch.zeros((3, 4), dtype=torch.bool)
    bits[1, 2] = True
    case = _case(bits)

    candidates = boundary_skeleton_candidates(case, boxes, max_candidates=1)

    assert candidates[0].members == (1,)
    assert candidates[0].required_sides == ("top",)
    assert verify_feasible(case, candidates[0].placement)
    assert int(torch.count_nonzero(boundary_missing(case, candidates[0].placement))) == 0


def test_boundary_skeleton_can_slide_one_free_block_to_required_corner() -> None:
    boxes = torch.tensor(
        (
            (0.0, 0.0, 1.0, 1.0),
            (2.0, 2.0, 1.0, 1.0),
            (5.0, 0.0, 1.0, 1.0),
            (0.0, 4.0, 1.0, 1.0),
        ),
        dtype=torch.float64,
    )
    bits = torch.zeros((4, 4), dtype=torch.bool)
    bits[1, [1, 2]] = True
    case = _case(bits)

    candidates = boundary_skeleton_candidates(case, boxes, max_candidates=1)

    assert candidates[0].members == (1,)
    assert candidates[0].required_sides == ("right", "top")
    assert verify_feasible(case, candidates[0].placement)
    assert int(torch.count_nonzero(boundary_missing(case, candidates[0].placement))) == 0


def test_boundary_skeleton_can_handoff_one_blocking_lane_mate() -> None:
    boxes = torch.tensor(
        (
            (0.0, 2.0, 1.0, 1.0),
            (1.0, 0.0, 1.0, 1.0),
            (2.0, 0.0, 1.0, 1.0),
        ),
        dtype=torch.float64,
    )
    bits = torch.zeros((3, 4), dtype=torch.bool)
    bits[1, 1] = True
    case = _case(bits)

    candidates = boundary_skeleton_candidates(case, boxes, max_candidates=1)

    assert candidates[0].members == (1, 2)
    assert candidates[0].required_sides == ("right",)
    assert verify_feasible(case, candidates[0].placement)
    assert int(torch.count_nonzero(boundary_missing(case, candidates[0].placement))) == 0


def test_boundary_skeleton_can_zipper_same_side_witnesses() -> None:
    boxes = torch.tensor(
        (
            (4.0, 3.0, 1.0, 1.0),
            (1.0, 0.0, 1.0, 1.0),
            (0.0, 0.5, 1.0, 1.0),
        ),
        dtype=torch.float64,
    )
    bits = torch.zeros((3, 4), dtype=torch.bool)
    bits[[1, 2], 0] = True
    case = _case(bits)

    candidates = boundary_skeleton_candidates(case, boxes, max_candidates=1)

    assert candidates[0].members == (1, 2)
    assert candidates[0].required_sides == ("left",)
    assert verify_feasible(case, candidates[0].placement)
    assert int(torch.count_nonzero(boundary_missing(case, candidates[0].placement))) == 0


def test_boundary_skeleton_can_reslice_adjacent_same_side_witnesses() -> None:
    boxes = torch.tensor(
        (
            (0.0, 0.0, 2.0, 1.0),
            (0.0, 1.0, 2.0, 2.0),
        ),
        dtype=torch.float64,
    )
    bits = torch.zeros((2, 4), dtype=torch.bool)
    bits[:, 2] = True
    case = _case(bits)
    case.area = boxes[:, 2] * boxes[:, 3]

    candidates = boundary_skeleton_candidates(case, boxes, max_candidates=1)

    result = candidates[0].placement
    assert candidates[0].members == (0, 1)
    assert candidates[0].required_sides == ("top",)
    assert torch.allclose(result[:, 3], torch.full((2,), 3.0, dtype=torch.float64))
    assert torch.allclose(result[:, 2:].prod(dim=1), case.area)
    assert verify_feasible(case, result)
    assert int(torch.count_nonzero(boundary_missing(case, result))) == 0


def test_edge_strip_split_keeps_pair_whitespace_on_one_side() -> None:
    boxes = torch.tensor(
        (
            (0.0, 0.0, 2.0, 1.0),
            (2.0, 0.0, 1.0, 2.0),
        ),
        dtype=torch.float64,
    )

    candidates = _edge_strip_splits(boxes, (1, 0), "left", (0.0, 0.0, 3.0, 2.0))

    assert len(candidates) == 2
    assert all(
        torch.allclose(candidate[:, 0], torch.zeros(2, dtype=torch.float64))
        for candidate in candidates
    )
    assert all(
        torch.allclose(
            candidate[:, 2:].prod(dim=1),
            boxes[:, 2:].prod(dim=1),
        )
        for candidate in candidates
    )


def test_edge_strip_split_supports_multi_block_closure() -> None:
    boxes = torch.tensor(
        (
            (0.0, 0.0, 2.0, 1.0),
            (0.0, 1.0, 1.0, 2.0),
            (1.0, 1.0, 1.0, 2.0),
        ),
        dtype=torch.float64,
    )

    candidates = _edge_strip_splits(
        boxes,
        (0, 1, 2),
        "left",
        (0.0, 0.0, 2.0, 3.0),
    )

    assert len(candidates) == 1
    assert torch.allclose(candidates[0][:, 0], torch.zeros(3, dtype=torch.float64))
    assert torch.allclose(
        candidates[0][:, 2:].prod(dim=1),
        boxes[:, 2:].prod(dim=1),
    )


def test_boundary_skeleton_can_reshape_into_free_boundary_slot() -> None:
    boxes = torch.tensor(
        (
            (0.0, 0.0, 1.0, 4.0),
            (1.0, 2.0, 1.0, 1.0),
            (4.0, 0.0, 1.0, 4.0),
            (1.0, 0.0, 1.0, 1.0),
        ),
        dtype=torch.float64,
    )
    bits = torch.zeros((4, 4), dtype=torch.bool)
    bits[1, 3] = True
    case = _case(bits)
    case.area = boxes[:, 2] * boxes[:, 3]

    candidates = boundary_skeleton_candidates(case, boxes, max_candidates=1)

    result = candidates[0].placement
    assert candidates[0].members == (1,)
    assert candidates[0].required_sides == ("bottom",)
    assert not torch.equal(result[1, 2:4], boxes[1, 2:4])
    assert torch.isclose(result[1, 2] * result[1, 3], boxes[1, 2] * boxes[1, 3])
    assert verify_feasible(case, result)
    assert int(torch.count_nonzero(boundary_missing(case, result))) == 0


def test_boundary_slot_reshape_is_bounded_to_two_ranked_slots() -> None:
    boxes = torch.tensor(
        (
            (0.0, 0.0, 1.0, 4.0),
            (1.0, 2.0, 1.0, 1.0),
            (3.0, 0.0, 1.0, 4.0),
            (6.0, 0.0, 1.0, 4.0),
        ),
        dtype=torch.float64,
    )

    candidates = _reshape_into_boundary_slots(
        boxes,
        1,
        "bottom",
        (0.0, 0.0, 7.0, 4.0),
    )

    assert len(candidates) == 2
    assert all(
        torch.isclose(candidate[1, 1], candidate.new_tensor(0.0))
        for candidate in candidates
    )
    assert all(
        torch.isclose(
            candidate[1, 2] * candidate[1, 3], candidate.new_tensor(1.0)
        )
        for candidate in candidates
    )


def test_boundary_skeleton_keeps_equal_missing_closed_repack() -> None:
    boxes = torch.tensor(
        (
            (4.0, 8.0, 2.0, 2.0),
            (4.0, 0.0, 1.0, 8.0),
            (5.0, 0.0, 1.0, 8.0),
            (0.0, 0.0, 1.0, 1.0),
            (10.0, 0.0, 1.0, 1.0),
        ),
        dtype=torch.float64,
    )
    bits = torch.zeros((5, 4), dtype=torch.bool)
    bits[2, [0, 2]] = True
    case = _case(bits)
    case.area = boxes[:, 2] * boxes[:, 3]

    candidates = boundary_skeleton_candidates(case, boxes, max_candidates=16)
    equal_missing = [
        candidate
        for candidate in candidates
        if candidate.members == (0, 1, 2)
        and candidate.required_sides == ("top",)
        and candidate.missing_after == candidate.missing_before
    ]

    assert equal_missing
    assert verify_feasible(case, equal_missing[0].placement)
