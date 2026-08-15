"""Experiment-only direct floorplan program sampling and one-shot compile."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from hcfp.geometry import exact_shape_projection
from hcfp.topology import hard_permutation, pack_sequence_pair_with_anchors
from hcfp.verify import verify_feasible


Tensor = torch.Tensor

PROGRAM_INVALID = "PROGRAM_INVALID"
ANCHOR_CONTRADICTION = "ANCHOR_CONTRADICTION"
PACK_FAILED = "PACK_FAILED"
HARD_INFEASIBLE = "HARD_INFEASIBLE"
NONFINITE = "NONFINITE"


@dataclass(frozen=True)
class DirectFloorplanProgram:
    positive: Tensor
    negative: Tensor
    log_aspect: Tensor
    outline: Tensor
    sample_index: int
    assignment_log_likelihood: float
    topology_key: tuple[tuple[int, ...], tuple[int, ...]]
    unique_topology_count: int = 1


@dataclass(frozen=True)
class DirectCompileResult:
    program: DirectFloorplanProgram
    placement: Tensor | None
    hard_feasible: bool
    failure_reason: str | None
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.hard_feasible and self.failure_reason is None


def sample_direct_programs(
    positive_assignment: Tensor,
    negative_assignment: Tensor,
    log_aspect: Tensor,
    outline: Tensor,
    *,
    k: int = 4,
    seed: int = 0,
    temperature: float = 1.0,
    block_mask: Tensor | None = None,
    eps: float = 1.0e-12,
) -> list[DirectFloorplanProgram]:
    """Sample K complete programs from existing assignment distributions.

    K=1 is deterministic MAP.  K>1 uses fixed-seed Gumbel perturb-and-MAP and
    pairs topology sample i with aspect/outline population member i.
    """

    if k <= 0:
        raise ValueError("k must be positive")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    pos_logp = _log_probs(positive_assignment, eps=eps)
    neg_logp = _log_probs(negative_assignment, eps=eps)
    if pos_logp.shape != neg_logp.shape or pos_logp.ndim != 2 or pos_logp.shape[0] != pos_logp.shape[1]:
        raise ValueError("positive and negative assignments must both have shape [N,N]")
    n = pos_logp.shape[0]
    aspects = _population(log_aspect, width=n, k=k, name="log_aspect")
    outlines = _population(outline, width=4, k=k, name="outline")

    programs: list[DirectFloorplanProgram] = []
    for sample_index in range(k):
        if k == 1:
            positive_scores = pos_logp
            negative_scores = neg_logp
        else:
            positive_scores = pos_logp + temperature * _gumbel_like(
                pos_logp, seed + 1009 * sample_index
            )
            negative_scores = neg_logp + temperature * _gumbel_like(
                neg_logp, seed + 2003 * sample_index
            )
        positive = hard_permutation(positive_scores, block_mask)
        negative = hard_permutation(negative_scores, block_mask)
        log_likelihood = _assignment_log_likelihood(pos_logp, positive) + _assignment_log_likelihood(neg_logp, negative)
        programs.append(
            DirectFloorplanProgram(
                positive=positive,
                negative=negative,
                log_aspect=aspects[sample_index].clone(),
                outline=outlines[sample_index].clone(),
                sample_index=sample_index,
                assignment_log_likelihood=log_likelihood,
                topology_key=(tuple(map(int, positive.tolist())), tuple(map(int, negative.tolist()))),
            )
        )

    unique = len({program.topology_key for program in programs})
    return [
        DirectFloorplanProgram(
            positive=program.positive,
            negative=program.negative,
            log_aspect=program.log_aspect,
            outline=program.outline,
            sample_index=program.sample_index,
            assignment_log_likelihood=program.assignment_log_likelihood,
            topology_key=program.topology_key,
            unique_topology_count=unique,
        )
        for program in programs
    ]


def compile_direct_program(
    case: Any,
    program: DirectFloorplanProgram,
    *,
    spacing: float = 0.0,
    tolerance: float = 1.0e-6,
) -> DirectCompileResult:
    """One-shot compile: exact shape projection, anchor pack, exact verify."""

    try:
        _validate_program(case.n, program)
        dimensions = exact_shape_projection(case, program.log_aspect)
        placement = pack_sequence_pair_with_anchors(
            dimensions,
            program.positive,
            program.negative,
            case.target,
            case.preplaced_mask,
            spacing=spacing,
            tolerance=tolerance,
        )
        if not bool(torch.isfinite(placement).all()):
            return DirectCompileResult(program, None, False, NONFINITE)
    except (RuntimeError, ValueError) as exc:
        return DirectCompileResult(program, None, False, _classify_value_error(exc), str(exc))

    if not verify_feasible(case, placement):
        return DirectCompileResult(program, placement, False, HARD_INFEASIBLE)
    return DirectCompileResult(program, placement, True, None)


def _log_probs(assignment: Tensor, *, eps: float) -> Tensor:
    raw = torch.as_tensor(assignment)
    if not torch.is_floating_point(raw):
        raise ValueError("assignment must be floating point")
    probs = raw.to(dtype=torch.float32)
    if probs.ndim != 2 or probs.shape[0] != probs.shape[1]:
        raise ValueError("assignment must have shape [N,N]")
    if not bool(torch.isfinite(probs).all()):
        raise ValueError("assignment must be finite")
    if bool((probs < 0.0).any()):
        raise ValueError("assignment probabilities must be non-negative")
    return probs.clamp_min(eps).log()


def _population(value: Tensor, *, width: int, k: int, name: str) -> Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if tensor.ndim == 1:
        if tensor.shape != (width,):
            raise ValueError(f"{name} must have shape [{width}] or [K,{width}]")
        return tensor.unsqueeze(0).expand(k, -1)
    if tensor.ndim == 2 and tensor.shape[1] == width and tensor.shape[0] >= k:
        return tensor[:k]
    raise ValueError(f"{name} must have shape [{width}] or at least [{k},{width}]")


def _gumbel_like(reference: Tensor, seed: int) -> Tensor:
    generator = torch.Generator(device=reference.device).manual_seed(int(seed))
    uniform = torch.rand(reference.shape, generator=generator, device=reference.device, dtype=reference.dtype)
    uniform = uniform.clamp_(1.0e-12, 1.0 - 1.0e-12)
    return -torch.log(-torch.log(uniform))


def _assignment_log_likelihood(logp: Tensor, permutation: Tensor) -> float:
    ranks = torch.arange(permutation.numel(), device=permutation.device)
    return float(logp[permutation, ranks].sum().detach().cpu())


def _validate_program(n: int, program: DirectFloorplanProgram) -> None:
    if program.log_aspect.shape != (n,):
        raise ValueError("program log_aspect must have shape [N]")
    if program.outline.shape != (4,):
        raise ValueError("program outline must have shape [4]")
    if not bool(torch.isfinite(program.log_aspect).all()) or not bool(torch.isfinite(program.outline).all()):
        raise ValueError("program contains nonfinite values")
    for name, permutation in (("positive", program.positive), ("negative", program.negative)):
        raw = torch.as_tensor(permutation)
        if raw.dtype != torch.long:
            raise ValueError(f"{name} permutation must use torch.long dtype")
        perm = raw.to(device="cpu")
        if perm.shape != (n,):
            raise ValueError(f"{name} permutation must have shape [N]")
        if sorted(map(int, perm.detach().cpu().tolist())) != list(range(n)):
            raise ValueError(f"{name} permutation must contain every block exactly once")


def _classify_value_error(exc: ValueError) -> str:
    message = str(exc).lower()
    if "nonfinite" in message or "finite" in message:
        return NONFINITE
    if "anchor" in message or "preplaced" in message or "fixed coordinates contradict" in message:
        return ANCHOR_CONTRADICTION
    if "permutation" in message or "program" in message or "log_aspect" in message or "outline" in message:
        return PROGRAM_INVALID
    return PACK_FAILED
