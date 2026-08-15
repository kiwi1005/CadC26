#!/usr/bin/env python3
"""G1 direct-generation source-heldout compile audit.

This is a no-solver-invocation audit over FloorSet-Lite sources.  It samples
held-out 106--120 block cases, masks movable target geometry, calls
``hcfp.direct_generation`` for exactly K=4 seed-fixed Gumbel programs, and
summarizes compile/uniqueness/likelihood records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterable

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hcfp.checkpoint import RUNTIME_NORMALIZATION, load_checkpoint  # noqa: E402
from hcfp.data import file_sha256  # noqa: E402
from hcfp.direct_generation import (  # noqa: E402
    compile_direct_program,
    sample_direct_programs,
)
from hcfp.floorset_lite import iter_floorset_lite_with_source  # noqa: E402
from hcfp.generation_state import anchor_only_masked_case  # noqa: E402
from hcfp.repair.dataset import (  # noqa: E402
    SPLIT_VERSION,
    source_split,
    validate_training_root,
)


DEFAULT_CHECKPOINT = (
    "artifacts/checkpoints/"
    "hcfp5090-q2-structure-large-s10000-pool100k-seed6501.pt"
)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    root = validate_training_root(args.floorset_lite_root)
    model, metadata = load_checkpoint(
        args.checkpoint,
        expected_normalization=RUNTIME_NORMALIZATION,
        map_location="cpu",
    )
    model.eval()

    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    examined = 0
    split_counts = {"train": 0, "heldout": 0}
    with torch.inference_mode():
        for sample, _source in iter_floorset_lite_with_source(
            root,
            limit=None,
            seed=args.seed,
            score_aware=False,
            min_blocks=args.min_blocks,
            max_blocks=args.max_blocks,
        ):
            examined += 1
            split, digest = source_split(sample.sample_id)
            split_counts[split] = split_counts.get(split, 0) + 1
            if split != "heldout":
                continue
            masked = anchor_only_masked_case(sample.case)
            programs = _sample_programs(
                model=model,
                case=masked,
                k=args.k,
                seed=args.seed,
                temperature=args.temperature,
                sample_id=sample.sample_id,
            )
            rows.append(
                _source_record(
                    sample_id=sample.sample_id,
                    split_digest=digest,
                    block_count=sample.case.n,
                    programs=programs,
                    k=args.k,
                )
            )
            if len(rows) >= args.limit:
                break

    _validate_report_rows(rows, args.k)
    report = {
        "schema_version": 1,
        "purpose": "G1 direct generation source-heldout compile audit",
        "mode": "no_solver_invocation_source_audit",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "checkpoint_metadata": {
            "state_hash": metadata["state_hash"],
            "trained_heads": metadata["trained_heads"],
            "capabilities": metadata["capabilities"],
        },
        "floorset_lite_root": str(root),
        "source_split_version": SPLIT_VERSION,
        "selection": {
            "split": "heldout",
            "seed": args.seed,
            "temperature": args.temperature,
            "k": args.k,
            "limit": args.limit,
            "min_blocks": args.min_blocks,
            "max_blocks": args.max_blocks,
            "examined": examined,
            "split_counts_examined": split_counts,
            "sample_ids_sha256": _sha256_lines(row["sample_id"] for row in rows),
        },
        "input_contract": {
            "anchor_only_masked_case": True,
            "source_fp_sol_used_by_runner": False,
            "source_labels_used_by_runner": False,
            "forbidden": [
                "official validation/test roots",
                "analytic/safe_shelf/P8 seeds",
                "handcrafted order variants",
                "fallback geometry",
                "official QoR scoring",
            ],
        },
        "elapsed_seconds": time.perf_counter() - started,
        "summary": _aggregate(rows),
        "rows": rows,
    }
    _validate_report(report, args.k)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"sources": len(rows), "summary": report["summary"]}, indent=2))
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--floorset-lite-root", default="artifacts/floorset-v10")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=_positive, required=True)
    parser.add_argument("--seed", type=int, default=6501)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--k", type=_positive, default=4)
    parser.add_argument("--min-blocks", type=_positive, default=106)
    parser.add_argument("--max-blocks", type=_positive, default=120)
    args = parser.parse_args(argv)
    if args.k != 4:
        parser.error("G1 #25 audit is frozen at --k 4")
    if args.temperature <= 0.0:
        parser.error("--temperature must be positive")
    if args.max_blocks < args.min_blocks:
        parser.error("--max-blocks must be >= --min-blocks")
    return args


def _sample_programs(
    *,
    model: Any,
    case: Any,
    k: int,
    seed: int,
    temperature: float,
    sample_id: str,
) -> list[dict[str, Any]]:
    output = model(case, population=k)
    if output.positive_permutation is None or output.negative_permutation is None:
        raise RuntimeError("checkpoint does not expose dual-permutation topology")
    programs = sample_direct_programs(
        output.positive_permutation,
        output.negative_permutation,
        output.log_aspect_residual.clamp(-4.0, 4.0),
        output.outline,
        k=k,
        seed=seed,
        temperature=temperature,
        block_mask=case.block_mask,
    )
    return [
        _program_record(sample_id, program, compile_direct_program(case, program))
        for program in programs
    ]


def _program_record(sample_id: str, program: Any, result: Any) -> dict[str, Any]:
    return {
        "program_index": program.sample_index,
        "compiled": result.success,
        "failure_reason": result.failure_reason,
        "likelihood": None,
        "log_likelihood": program.assignment_log_likelihood,
        "topology_sha256": _topology_hash(program.positive, program.negative),
        "positive_sha256": _tensor_sha256(program.positive),
        "negative_sha256": _tensor_sha256(program.negative),
        "placement_sha256": (
            _tensor_sha256(result.placement)
            if result.placement is not None
            else None
        ),
        "record": {
            "sample_id": sample_id,
            "unique_topology_count": program.unique_topology_count,
            "compile_error": result.error,
        },
    }


def _source_record(
    *,
    sample_id: str,
    split_digest: str,
    block_count: int,
    programs: list[dict[str, Any]],
    k: int,
) -> dict[str, Any]:
    hashes = [row["topology_sha256"] for row in programs if row["topology_sha256"]]
    unique = len(set(hashes))
    compiled = sum(1 for row in programs if row["compiled"])
    return {
        "sample_id": sample_id,
        "source_id": ":".join(sample_id.split(":")[:2]),
        "source_split": "heldout",
        "source_split_digest": split_digest,
        "block_count": block_count,
        "program_count": len(programs),
        "compiled_count": compiled,
        "compile_rate": compiled / k,
        "unique_topology_count": unique,
        "duplicate_topology_count": k - unique,
        "duplicate_topology_rate": (k - unique) / k,
        "programs": programs,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"sources": 0}
    k = int(rows[0]["program_count"])
    total = len(rows) * k
    compiled = sum(int(row["compiled_count"]) for row in rows)
    unique = sum(int(row["unique_topology_count"]) for row in rows)
    likelihoods = [
        float(program["likelihood"])
        for row in rows
        for program in row["programs"]
        if program["likelihood"] is not None
    ]
    log_likelihoods = [
        float(program["log_likelihood"])
        for row in rows
        for program in row["programs"]
        if program["log_likelihood"] is not None
    ]
    return {
        "sources": len(rows),
        "programs": total,
        "compiled": compiled,
        "compile_rate": compiled / total,
        "unique_topology_mean": unique / len(rows),
        "duplicate_topology_rate": 1.0 - unique / total,
        "mean_likelihood": _mean(likelihoods),
        "mean_log_likelihood": _mean(log_likelihoods),
    }


def _validate_report_rows(rows: list[dict[str, Any]], k: int) -> None:
    if not rows:
        raise RuntimeError("no heldout source cases selected")
    bad = [row["sample_id"] for row in rows if row["program_count"] != k]
    if bad:
        raise RuntimeError(f"program count drift for sources: {bad[:8]}")
    if any(row["source_split"] != "heldout" for row in rows):
        raise RuntimeError("non-heldout source entered audit rows")


def _validate_report(report: dict[str, Any], k: int) -> None:
    rows = report["rows"]
    total = sum(row["program_count"] for row in rows)
    expected = len(rows) * k
    if total != expected or report["summary"]["programs"] != expected:
        raise RuntimeError("report program totals are inconsistent")


def _topology_hash(positive: torch.Tensor | None, negative: torch.Tensor | None) -> str | None:
    if positive is None or negative is None:
        return None
    return _tensor_sha256(torch.stack((positive.reshape(-1), negative.reshape(-1))))


def _tensor_sha256(value: torch.Tensor) -> str:
    raw = value.contiguous().view(torch.uint8).reshape(-1)
    return hashlib.sha256(bytes(raw.tolist())).hexdigest()


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _sha256_lines(values: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode()).hexdigest()


def _positive(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
