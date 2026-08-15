"""Anchor-only case projections for direct generation experiments."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import torch

from hcfp.case import FloorplanCase


@dataclass(frozen=True)
class GenerationState:
    """Minimal experiment input for one direct floorplan program."""

    case: FloorplanCase
    task_kind: str = "FULL_MASK"
    noise_level: float = 1.0
    round_index: int = 0
    sample_index: int = 0
    positive_known: torch.Tensor | None = None
    negative_known: torch.Tensor | None = None
    aspect_known: torch.Tensor | None = None
    decoded_placement: torch.Tensor | None = None


def anchor_only_masked_case(case: FloorplanCase) -> FloorplanCase:
    """Return a case whose movable target geometry is unavailable to the model."""

    hard = case.fixed_mask | case.preplaced_mask
    target = case.target.clone()
    target[~hard] = 0.0
    target_valid = case.target_valid_mask.clone()
    target_valid[~hard] = False

    values: dict[str, Any] = {}
    for field in fields(case):
        value = getattr(case, field.name)
        values[field.name] = value.clone() if isinstance(value, torch.Tensor) else value
    values["target"] = target
    values["target_valid_mask"] = target_valid
    return FloorplanCase(**values)


def full_mask_generation_state(
    case: FloorplanCase, *, sample_index: int = 0
) -> GenerationState:
    """Build the G1 anchor-only state without adding model-side mask features."""

    if sample_index < 0:
        raise ValueError("sample_index must be non-negative")
    return GenerationState(case=anchor_only_masked_case(case), sample_index=sample_index)
