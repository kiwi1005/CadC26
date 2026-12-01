from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from experiment_bfod_v1 import (  # noqa: E402
    _admitted,
    _directional_rigid_contact_candidates,
)
from hcfp.case import from_official  # noqa: E402
from hcfp.contact_synthesis import synthesize_contact_obligations  # noqa: E402


def test_admission_allows_only_nonincreasing_total_soft_trade() -> None:
    before = {
        "hard_feasible": True,
        "boundary_violations": 2,
        "grouping_violations": 1,
        "mib_violations": 0,
        "total_soft_violations": 3,
        "uncapped_cost": 5.0,
    }
    traded = {
        **before,
        "boundary_violations": 1,
        "grouping_violations": 2,
        "uncapped_cost": 4.9,
    }

    assert _admitted(before, traded, None)
    assert not _admitted(
        before,
        {**traded, "grouping_violations": 3, "total_soft_violations": 4},
        None,
    )


def test_directional_contact_fallback_uses_non_greedy_side() -> None:
    case = from_official(
        4,
        torch.ones(4),
        [],
        [],
        [],
        [
            [0, 0, 0, 1, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
    )
    placements = torch.tensor(
        [
            [0.0, 0.0, 1.0, 1.0],
            [3.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
            [2.0, 0.0, 1.0, 1.0],
        ],
        dtype=torch.float64,
    )
    raw_case = SimpleNamespace(
        n=case.n,
        fixed_mask=case.fixed_mask,
        preplaced_mask=case.preplaced_mask,
        boundary_bits=case.boundary_bits,
        group_membership=case.group_membership,
        mib_membership=case.mib_membership,
        area=torch.ones(4),
    )
    context = SimpleNamespace(case=case, raw_case=raw_case)

    candidates = _directional_rigid_contact_candidates(
        context,
        placements,
        synthesize_contact_obligations(case, placements),
        budget=8,
    )

    assert candidates
    assert any(candidate["details"]["side"] in {"left", "right"} for candidate in candidates)
