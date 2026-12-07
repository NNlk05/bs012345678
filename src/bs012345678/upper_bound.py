"""Constructive upper bound search (C++ PAWS/SA + CP-SAT LNS) and verification."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path
from typing import Any

from ortools.sat.python import cp_model

from bs012345678.rle import (
    ALL_BLOCKS,
    BASELINE_RLES,
    BLK_TO_ORBIT_ID,
    NONEMPTY_ORBITS,
    Cell,
    parse_rle,
    to_rle,
    verify_endemic,
)


def parse_candidates_file(path: Path) -> tuple[list[tuple[int, str]], list[tuple[int, int, str]]]:
    """Parse ENDEMIC and NEAR_MISS entries written by cpp/search_ub."""
    endemic: list[tuple[int, str]] = []
    near_miss: list[tuple[int, int, str]] = []
    if not path.exists():
        return endemic, near_miss

    text = path.read_text()
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    for blk in blocks:
        lines = blk.splitlines()
        hdr = lines[0]
        rle = "\n".join(lines[1:])
        m_end = re.match(r"# ENDEMIC K=(\d+)", hdr)
        if m_end:
            endemic.append((int(m_end.group(1)), rle))
            continue
        m_nm = re.match(r"# NEAR_MISS K=(\d+) missing=(\d+)", hdr)
        if m_nm:
            near_miss.append((int(m_nm.group(1)), int(m_nm.group(2)), rle))
    return endemic, near_miss


def lns_window_optimize(
    seed_cells: set[Cell],
    target_max_pop: int = 67,
    window_size: int = 9,
    stride: int = 2,
    per_window_seconds: float = 0.6,
    max_total_seconds: float = 25.0,
) -> tuple[int, set[Cell]] | None:
    """Slide a CP-SAT re-optimization window over seed_cells looking for endemic pop <= target_max_pop."""
    t0 = time.time()
    min_r = min(r for r, _ in seed_cells)
    max_r = max(r for r, _ in seed_cells)
    min_c = min(c for _, c in seed_cells)
    max_c = max(c for _, c in seed_cells)

    best_cells = set(seed_cells)

    for wr in range(min_r - 1, max_r - window_size + 3, stride):
        for wc in range(min_c - 1, max_c - window_size + 3, stride):
            if time.time() - t0 > max_total_seconds:
                return None

            affected_centers = {
                (r, c)
                for r in range(wr - 1, wr + window_size + 1)
                for c in range(wc - 1, wc + window_size + 1)
            }

            fixed_orbit_counts = [0] * (len(NONEMPTY_ORBITS) + 1)
            for r in range(min_r - 1, max_r + 2):
                for c in range(min_c - 1, max_c + 2):
                    if (r, c) in affected_centers:
                        continue
                    m = 0
                    bit = 0
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if (r + dr, c + dc) in best_cells:
                                m |= 1 << bit
                            bit += 1
                    oid = BLK_TO_ORBIT_ID[m]
                    if oid:
                        fixed_orbit_counts[oid] += 1

            missing_outside = [oid for oid in range(1, 102) if fixed_orbit_counts[oid] == 0]
            fixed_outside_pop = sum(
                1
                for (r, c) in best_cells
                if not (wr <= r < wr + window_size and wc <= c < wc + window_size)
            )
            if not missing_outside and fixed_outside_pop <= target_max_pop:
                new_cells = {
                    (r, c)
                    for (r, c) in best_cells
                    if not (wr <= r < wr + window_size and wc <= c < wc + window_size)
                }
                pop, cov, missing, _ = verify_endemic(new_cells)
                if cov == 101 and not missing and pop <= target_max_pop:
                    return (pop, new_cells)

            if fixed_outside_pop > target_max_pop:
                continue

            model = cp_model.CpModel()
            x = {
                (r, c): model.NewBoolVar(f"x_{r}_{c}")
                for r in range(wr, wr + window_size)
                for c in range(wc, wc + window_size)
            }
            win_pop = sum(x.values())
            model.Add(fixed_outside_pop + win_pop <= target_max_pop)

            def get_cell(r: int, c: int) -> cp_model.IntVar | int:
                if wr <= r < wr + window_size and wc <= c < wc + window_size:
                    return x[(r, c)]
                return 1 if (r, c) in best_cells else 0

            missing_set = set(missing_outside)
            oid_bools: dict[int, list[cp_model.IntVar]] = {oid: [] for oid in missing_outside}
            always_covered: set[int] = set()

            for (r, c) in sorted(affected_centers):
                nb = [get_cell(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
                var_positions = [k for k in range(9) if not isinstance(nb[k], int)]
                fixed_positions = [(k, nb[k]) for k in range(9) if isinstance(nb[k], int)]
                if not var_positions:
                    m = sum((nb[k] << k) for k in range(9))
                    oid = BLK_TO_ORBIT_ID[m]
                    if oid in missing_set:
                        always_covered.add(oid)
                    continue

                sub_vars = [nb[k] for k in var_positions]
                possible_by_oid: dict[int, list[tuple[int, ...]]] = {}
                for m in range(512):
                    blk = ALL_BLOCKS[m]
                    if any(blk[k] != val for k, val in fixed_positions):
                        continue
                    oid = BLK_TO_ORBIT_ID[m]
                    if oid in missing_set and oid not in always_covered:
                        possible_by_oid.setdefault(oid, []).append(tuple(blk[k] for k in var_positions))

                for oid, rows in possible_by_oid.items():
                    for r_idx, tup in enumerate(rows):
                        rlit = model.NewBoolVar(f"r_{r}_{c}_{oid}_{r_idx}")
                        for sv, val in zip(sub_vars, tup):
                            model.Add(sv == val).OnlyEnforceIf(rlit)
                        oid_bools[oid].append(rlit)

            feasible_missing = True
            for oid in missing_outside:
                if oid in always_covered:
                    continue
                if not oid_bools[oid]:
                    feasible_missing = False
                    break
                model.AddBoolOr(oid_bools[oid])
            if not feasible_missing:
                continue

            model.Minimize(win_pop)
            solver = cp_model.CpSolver()
            solver.parameters.num_search_workers = 4
            solver.parameters.max_time_in_seconds = per_window_seconds
            st = solver.Solve(model)
            if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                new_cells = {
                    (r, c)
                    for (r, c) in best_cells
                    if not (wr <= r < wr + window_size and wc <= c < wc + window_size)
                }
                for (r, c), var in x.items():
                    if solver.Value(var):
                        new_cells.add((r, c))
                pop, cov, missing, _ = verify_endemic(new_cells)
                if cov == 101 and not missing and pop <= target_max_pop:
                    print(f"   LNS found {pop}-cell endemic pattern at window ({wr},{wc})!")
                    return (pop, new_cells)

    return None


def run_upper_bound_search(
    cpp_seconds: int = 60,
    lns_seconds: float = 20.0,
    out_file: str | Path = "results/upper_bound_candidates.txt",
) -> dict[str, Any]:
    """Compile and run C++ PAWS/SA search, then run CP-SAT LNS and verify results."""
    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    bin_path = Path("cpp/search_ub")
    src_path = Path("cpp/search_ub.cpp")
    print("Compiling cpp/search_ub.cpp...")
    subprocess.run(
        ["g++", "-O3", "-march=native", "-std=c++17", "-pthread", str(src_path), "-o", str(bin_path)],
        check=True,
    )

    print(f"Running C++ PAWS/SA search for {cpp_seconds}s on 4 threads...")
    proc = subprocess.run(
        [str(bin_path), str(cpp_seconds), "4", str(out_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    print(proc.stdout.strip())

    endemic, near_miss = parse_candidates_file(out_path)
    verified_endemic: list[dict[str, Any]] = []
    for k_claim, rle in endemic:
        cells = parse_rle(rle)
        pop, cov, missing, _ = verify_endemic(cells)
        if cov == 101 and not missing:
            verified_endemic.append({"pop": pop, "rle": to_rle(cells)})

    if not verified_endemic:
        miss1_seeds = [rle for k, m, rle in near_miss if m == 1 and k <= 67][:6]
        if miss1_seeds:
            print(f"Running CP-SAT 9x9 LNS on {len(miss1_seeds)} K=67 missing=1 candidates (budget {lns_seconds}s)...")
            t_start = time.time()
            for idx, rle in enumerate(miss1_seeds):
                rem = lns_seconds - (time.time() - t_start)
                if rem <= 1.0:
                    break
                res = lns_window_optimize(
                    parse_rle(rle),
                    target_max_pop=67,
                    window_size=9,
                    stride=2,
                    per_window_seconds=0.6,
                    max_total_seconds=rem / max(1, len(miss1_seeds) - idx),
                )
                if res is not None:
                    pop, cells = res
                    v_pop, cov, missing, _ = verify_endemic(cells)
                    if cov == 101 and not missing and v_pop < 68:
                        verified_endemic.append({"pop": v_pop, "rle": to_rle(cells)})
                        break

    if not verified_endemic:
        print(f"Running CP-SAT 9x9 LNS on baseline RLEs (budget {lns_seconds}s)...")
        t_start = time.time()
        for idx, rle in enumerate(BASELINE_RLES, start=1):
            rem = lns_seconds - (time.time() - t_start)
            if rem <= 1.0:
                break
            res = lns_window_optimize(
                parse_rle(rle),
                target_max_pop=67,
                window_size=9,
                stride=2,
                per_window_seconds=0.6,
                max_total_seconds=rem / max(1, 4 - idx),
            )
            if res is not None:
                pop, cells = res
                v_pop, cov, missing, _ = verify_endemic(cells)
                if cov == 101 and not missing and v_pop < 68:
                    verified_endemic.append({"pop": v_pop, "rle": to_rle(cells)})
                    break

    best_ub = min((e["pop"] for e in verified_endemic), default=68)
    print(f"Best verified upper bound: {best_ub}")
    return {
        "best_upper_bound": best_ub,
        "verified_improved_patterns": verified_endemic,
        "near_miss_count": len(near_miss),
        "best_near_miss_missing": min((m for _, m, _ in near_miss), default=None),
    }


if __name__ == "__main__":
    run_upper_bound_search(cpp_seconds=75, lns_seconds=25.0)
