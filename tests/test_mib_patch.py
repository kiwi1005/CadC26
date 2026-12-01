from __future__ import annotations

from types import SimpleNamespace

import torch

from hcfp.mib_patch import mib_anchor_snap_candidates
from hcfp.verify import mib_violation, verify_feasible


def test_mib_anchor_snap_preserves_top_right_corner() -> None:
    boxes = torch.tensor(
        (
            (0.0, 0.0, 2.0, 1.0),
            (4.0, 0.0, 1.9995, 1.00025),
            (8.0, 3.0, 1.0, 1.0),
        ),
        dtype=torch.float64,
    )
    case = SimpleNamespace(
        n=3,
        normalized=False,
        area=torch.tensor((2.0, 2.0, 1.0)),
        target=boxes.clone(),
        fixed_mask=torch.zeros(3, dtype=torch.bool),
        preplaced_mask=torch.tensor((True, False, False)),
        mib_membership=torch.tensor(((True, True, False),)),
        group_membership=torch.empty((0, 3), dtype=torch.bool),
        boundary_bits=torch.zeros((3, 4), dtype=torch.bool),
        b2b_weight=torch.zeros((3, 3)),
    )

    candidate = mib_anchor_snap_candidates(case, boxes)[0]

    assert candidate.members == (1,)
    assert candidate.target_shape == (2.0, 1.0)
    assert torch.allclose(
        candidate.placement[1, :2] + candidate.placement[1, 2:4],
        boxes[1, :2] + boxes[1, 2:4],
    )
    assert mib_violation(case, boxes) == 1
    assert mib_violation(case, candidate.placement) == 0
    assert verify_feasible(case, candidate.placement)


def test_mib_snap_uses_nearest_existing_peer_shape() -> None:
    boxes = torch.tensor(
        (
            (0.0, 0.0, 2.0, 1.0),
            (4.0, 0.0, 1.9, 2.0 / 1.9),
            (8.0, 0.0, 1.88, 2.0 / 1.88),
        ),
        dtype=torch.float64,
    )
    case = SimpleNamespace(
        n=3,
        normalized=False,
        area=torch.full((3,), 2.0),
        target=boxes.clone(),
        fixed_mask=torch.zeros(3, dtype=torch.bool),
        preplaced_mask=torch.tensor((True, False, False)),
        mib_membership=torch.ones((1, 3), dtype=torch.bool),
        group_membership=torch.empty((0, 3), dtype=torch.bool),
        boundary_bits=torch.zeros((3, 4), dtype=torch.bool),
        b2b_weight=torch.zeros((3, 3)),
    )

    candidate = next(
        row
        for row in mib_anchor_snap_candidates(case, boxes, max_candidates=8)
        if row.target_member == 2 and row.anchor_member == 1
    )

    assert torch.allclose(
        candidate.placement[2, :2] + 0.5 * candidate.placement[2, 2:4],
        boxes[2, :2] + 0.5 * boxes[2, 2:4],
    )
    assert torch.allclose(candidate.placement[2, 2:4], boxes[1, 2:4])
    assert mib_violation(case, boxes) == 2
    assert mib_violation(case, candidate.placement) == 1
    assert verify_feasible(case, candidate.placement)


def test_mib_snap_keeps_peer_shape_corner_alignments() -> None:
    boxes = torch.tensor(
        (
            (0.0, 0.0, 2.0, 1.0),
            (4.0, 0.0, 1.9, 2.0 / 1.9),
            (8.0, 0.0, 1.88, 2.0 / 1.88),
        ),
        dtype=torch.float64,
    )
    case = SimpleNamespace(
        n=3,
        normalized=False,
        area=torch.full((3,), 2.0),
        target=boxes.clone(),
        fixed_mask=torch.zeros(3, dtype=torch.bool),
        preplaced_mask=torch.tensor((True, False, False)),
        mib_membership=torch.ones((1, 3), dtype=torch.bool),
        group_membership=torch.empty((0, 3), dtype=torch.bool),
        boundary_bits=torch.zeros((3, 4), dtype=torch.bool),
        b2b_weight=torch.zeros((3, 3)),
    )

    candidates = [
        row
        for row in mib_anchor_snap_candidates(case, boxes, max_candidates=32)
        if row.target_member == 2 and row.anchor_member == 1
    ]
    target = boxes[2]
    peer = boxes[1]
    new_shape = peer[2:4]
    top = target[1] + target[3] - new_shape[1]

    assert any(
        torch.isclose(row.placement[2, 0], target[0])
        and torch.isclose(row.placement[2, 1], top)
        for row in candidates
    )
    assert any(
        torch.isclose(row.placement[2, 0], target[0] + target[2] - new_shape[0])
        and torch.isclose(row.placement[2, 1], top)
        for row in candidates
    )
