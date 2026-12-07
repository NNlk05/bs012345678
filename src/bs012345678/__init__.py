"""Endemic pattern bounds and verification tools for B/S012345678 in INT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bs012345678.rle import BASELINE_RLES, parse_rle, to_rle, verify_baseline_rles, verify_endemic
from bs012345678.upper_bound import parse_candidates_file


def main() -> None:
    """Verify known patterns and report current lower and upper bound certificates."""
    parser = argparse.ArgumentParser(description="Verify B/S012345678 INT endemic bounds.")
    parser.add_argument(
        "--lb-log",
        default="results/lower_bound_log.json",
        help="Path to saved lower bound certificate log.",
    )
    parser.add_argument(
        "--ub-log",
        default="results/upper_bound_candidates.txt",
        help="Path to saved upper bound search candidates.",
    )
    args = parser.parse_args()

    verify_baseline_rles()
    print(f"Verified all {len(BASELINE_RLES)} baseline 68-cell RLEs (101/101 nonempty D8 orbits).")

    ub_path = Path(args.ub_log)
    best_ub = 68
    if ub_path.exists():
        endemic, near_miss = parse_candidates_file(ub_path)
        verified_improved: list[tuple[int, str]] = []
        for _, rle in endemic:
            cells = parse_rle(rle)
            pop, cov, missing, _ = verify_endemic(cells)
            if cov == 101 and not missing and pop < 68:
                verified_improved.append((pop, to_rle(cells)))
        if verified_improved:
            best_ub = min(p for p, _ in verified_improved)
            print(f"Verified improved upper bound: N <= {best_ub} ({len(verified_improved)} pattern(s)):")
            for pop, rle in verified_improved:
                print(f"--- pop={pop} ---\n{rle}")
        else:
            best_nm = min((m for _, m, _ in near_miss), default=None)
            print(f"Upper bound remains N <= 68 (near-miss candidates logged: {len(near_miss)}, min missing={best_nm}).")

    lb_path = Path(args.lb_log)
    if lb_path.exists():
        data = json.loads(lb_path.read_text())
        print(f"Lower bound log ({lb_path}): proven N >= {data.get('proven_lower_bound')}")
        print(f"  LP-infeasible for b <= {data.get('lp_min_feasible_b', 31) - 1}")
        for m_str, rows in data.get("slice_results", {}).items():
            refuted = [r["b"] for r in rows if r["status"] in ("INFEASIBLE", "INFEASIBLE_LP", "INFEASIBLE_U_BOUNDS")]
            open_b = [(r["b"], r["status"]) for r in rows if r["status"] not in ("INFEASIBLE", "INFEASIBLE_LP", "INFEASIBLE_U_BOUNDS")]
            print(f"  M={m_str}: refuted b={refuted}, remaining={open_b}")
    else:
        print(f"No lower bound log found at {lb_path}.")


if __name__ == "__main__":
    main()
