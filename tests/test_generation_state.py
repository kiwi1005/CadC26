from __future__ import annotations

import torch

from hcfp.case import from_official
from hcfp.generation_state import (
    anchor_only_masked_case,
    full_mask_generation_state,
)
from hcfp.model import HCFPModel, ModelConfig


def _case():
    constraints = torch.tensor(
        [
            [0, 0, -1, -1, 0],
            [1, 0, -1, -1, 1],
            [0, 1, -1, -1, 2],
            [0, 0, 3, 7, 4],
        ],
        dtype=torch.long,
    )
    targets = torch.tensor(
        [
            [10.0, 11.0, 1.0, 1.0],
            [-1.0, -1.0, 3.0, 2.0],
            [8.0, 9.0, 2.0, 4.0],
            [12.0, 13.0, 1.5, 2.5],
        ],
        dtype=torch.float32,
    )
    return from_official(
        4,
        torch.tensor([4.0, 6.0, 8.0, 5.0]),
        torch.tensor([[0.0, 3.0, 2.0], [1.0, 2.0, 1.0]]),
        torch.tensor([[0.0, 0.0, 1.0], [1.0, 3.0, 0.5]]),
        torch.tensor([[2.0, 3.0], [7.0, 5.0]]),
        constraints,
        targets,
    )


def test_anchor_only_masks_positions_except_preplaced_and_preserves_hard_shapes() -> None:
    case = _case()
    masked = anchor_only_masked_case(case)
    fixed_only = case.fixed_mask & ~case.preplaced_mask
    movable = ~(case.fixed_mask | case.preplaced_mask)

    assert torch.equal(masked.target[case.preplaced_mask], case.target[case.preplaced_mask])
    assert torch.equal(
        masked.target[fixed_only, 2:4], case.target[fixed_only, 2:4]
    )
    assert torch.equal(
        masked.target[fixed_only, :2], torch.zeros_like(masked.target[fixed_only, :2])
    )
    assert torch.equal(masked.target[movable], torch.zeros_like(masked.target[movable]))
    assert torch.equal(masked.target_valid_mask, case.preplaced_mask)
    assert torch.equal(masked.constraints, case.constraints)
    assert torch.equal(masked.group_membership, case.group_membership)
    assert torch.equal(masked.mib_membership, case.mib_membership)
    assert torch.equal(masked.boundary_bits, case.boundary_bits)


def test_anchor_only_case_is_independent_from_source_case() -> None:
    case = _case()
    masked = anchor_only_masked_case(case)

    masked.target[1, 2] = 99.0
    masked.constraints[0, 0] = 1

    assert case.target[1, 2] != 99.0
    assert int(case.constraints[0, 0]) == 0


def test_full_mask_state_has_no_program_or_decoded_geometry() -> None:
    state = full_mask_generation_state(_case(), sample_index=3)

    assert state.task_kind == "FULL_MASK"
    assert state.noise_level == 1.0
    assert state.round_index == 0
    assert state.sample_index == 3
    assert state.positive_known is None
    assert state.negative_known is None
    assert state.aspect_known is None
    assert state.decoded_placement is None


def test_anchor_only_case_feeds_existing_structure_and_topology_heads() -> None:
    masked = anchor_only_masked_case(_case())
    model = HCFPModel(
        ModelConfig(hidden_dim=16, encoder_layers=1, topology_enabled=True)
    )

    with torch.no_grad():
        output = model(masked, population=2)

    assert output.precedence_logits.shape == (masked.n, masked.n, 5)
    assert output.outline.shape == (4,)
    assert output.positive_permutation is not None
    assert output.negative_permutation is not None
    assert output.positive_permutation.shape == (masked.n, masked.n)
    assert output.negative_permutation.shape == (masked.n, masked.n)
    assert bool(torch.isfinite(output.precedence_logits).all())
    assert bool(torch.isfinite(output.outline).all())
