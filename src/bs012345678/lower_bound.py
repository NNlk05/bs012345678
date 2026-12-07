"""Rigorous LP + sliced CP-SAT lower bound prover for B/S012345678 INT."""

from __future__ import annotations

import json
import math
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

from ortools.linear_solver import pywraplp
from ortools.sat.python import cp_model

from bs012345678.rle import (
    ALL_BLOCKS,
    B1C_CYC,
    B1C_SET,
    BASELINE_RLES,
    BLK_TO_IDX,
    CAN_BE_BOUND,
    INTERIOR_BLKS,
    LEFT_ZERO_BLKS,
    NONEMPTY_ORBITS,
    TOP_ZERO_BLKS,
    compute_block_counts,
    d8_orbit,
    flip,
    parse_rle,
    rot90,
)


def _compute_d_max() -> dict[int, int]:
    """For each block X in CAN_BE_BOUND, count rotations whose top 2 rows can extend to {B0} U B1c."""
    res: dict[int, int] = {}
    for i in CAN_BE_BOUND:
        cur = ALL_BLOCKS[i]
        cnt_dirs = 0
        for _ in range(4):
            if any(
                BLK_TO_IDX[((top3 & 1), (top3 >> 1) & 1, (top3 >> 2) & 1) + cur[:6]] in (0, *B1C_SET)
                for top3 in range(8)
            ):
                cnt_dirs += 1
            cur = rot90(cur)
        res[i] = cnt_dirs
    assert Counter(res.values()) == {1: 40, 2: 16, 3: 4}
    return res


D_MAX: dict[int, int] = _compute_d_max()


def f_max_interior(b: int) -> int:
    """Exact Z^2 vertex-isoperimetric upper bound on |int(S)| given |bound(S)| <= b."""
    return ((b - 2) ** 2 + 4) // 8


def _overlap_groups() -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[int]]]:
    """Return L, R (3x2 horizontal) and T, B (2x3 vertical) block index lists for nonzero 6-bit A."""
    left_g: list[list[int]] = []
    right_g: list[list[int]] = []
    top_g: list[list[int]] = []
    bot_g: list[list[int]] = []
    for a in range(1, 64):
        bits = tuple((a >> k) & 1 for k in range(6))
        left_g.append(
            [
                i
                for i in range(1, 512)
                if (
                    ALL_BLOCKS[i][0],
                    ALL_BLOCKS[i][1],
                    ALL_BLOCKS[i][3],
                    ALL_BLOCKS[i][4],
                    ALL_BLOCKS[i][6],
                    ALL_BLOCKS[i][7],
                )
                == bits
            ]
        )
        right_g.append(
            [
                i
                for i in range(1, 512)
                if (
                    ALL_BLOCKS[i][1],
                    ALL_BLOCKS[i][2],
                    ALL_BLOCKS[i][4],
                    ALL_BLOCKS[i][5],
                    ALL_BLOCKS[i][7],
                    ALL_BLOCKS[i][8],
                )
                == bits
            ]
        )
        top_g.append([i for i in range(1, 512) if ALL_BLOCKS[i][:6] == bits])
        bot_g.append([i for i in range(1, 512) if ALL_BLOCKS[i][3:] == bits])
    return left_g, right_g, top_g, bot_g


LEFT_G, RIGHT_G, TOP_G, BOT_G = _overlap_groups()
BLOCK_POP = [sum(ALL_BLOCKS[i]) for i in range(512)]


def _orient_cells_d8_wlog(cells: set[tuple[int, int]]) -> set[tuple[int, int]]:
    """Orient a finite cell set into its WLOG D8 orientation matching B1c symmetry breaking."""
    def rot_cells(cs: set[tuple[int, int]]) -> set[tuple[int, int]]:
        return {(c, -r) for r, c in cs}

    def flip_cells(cs: set[tuple[int, int]]) -> set[tuple[int, int]]:
        return {(r, -c) for r, c in cs}

    cur = cells
    candidates: list[set[tuple[int, int]]] = []
    for _ in range(4):
        candidates.append(cur)
        candidates.append(flip_cells(cur))
        cur = rot_cells(cur)

    for cand in candidates:
        cnts = compute_block_counts(cand)
        b0, b1, b2, b3 = (cnts.get(idx, 0) for idx in B1C_CYC)
        if b0 >= b1 and b0 >= b2 and b0 >= b3 and b1 >= b3:
            return cand
    raise RuntimeError("No D8 orientation satisfied B1c symmetry breaking")


def lp_bounds_for_slice(target_m: int, b_val: int) -> tuple[int, int, int] | None:
    """Compute iterated GLOP bounds (u_min, u_max, p_min) for fixed (M, b), or None if infeasible."""
    lp = pywraplp.Solver.CreateSolver("GLOP")
    N = [None] + [lp.NumVar(0.0, lp.infinity(), f"N_{i}") for i in range(1, 512)]
    for orb in NONEMPTY_ORBITS:
        lp.Add(sum(N[BLK_TO_IDX[b]] for b in orb) >= 1.0)
    for L, R, T, B in zip(LEFT_G, RIGHT_G, TOP_G, BOT_G):
        lp.Add(sum(N[i] for i in L) == sum(N[i] for i in R))
        lp.Add(sum(N[i] for i in T) == sum(N[i] for i in B))
    for i in B1C_CYC:
        lp.Add(N[i] >= 1.0)
    lp.Add(sum(BLOCK_POP[i] * N[i] for i in range(1, 512)) == 9.0 * target_m)
    lp.Add(sum(N[i] for i in CAN_BE_BOUND) == float(b_val))
    lp.Add(sum(N[i] for i in INTERIOR_BLKS) <= float(f_max_interior(b_val)))

    U_expr = sum(N[i] for i in range(1, 512))
    P_expr = sum(N[i] for i in LEFT_ZERO_BLKS) + sum(N[i] for i in TOP_ZERO_BLKS)
    D_expr = sum(D_MAX[i] * N[i] for i in CAN_BE_BOUND)

    u_min = 94 + b_val
    p_min = math.ceil(2.0 * math.sqrt(u_min))
    c_p = lp.Add(P_expr >= float(p_min))
    c_d = lp.Add(D_expr >= float(2 * p_min))

    for _ in range(8):
        lp.Minimize(U_expr)
        if lp.Solve() != pywraplp.Solver.OPTIMAL:
            return None
        new_u_min = max(u_min, math.ceil(lp.Objective().Value() - 1e-6))
        new_p_min = math.ceil(2.0 * math.sqrt(new_u_min))
        if new_u_min == u_min and new_p_min == p_min:
            break
        u_min = new_u_min
        p_min = new_p_min
        c_p.SetBounds(float(p_min), lp.infinity())
        c_d.SetBounds(float(2 * p_min), lp.infinity())

    lp.Maximize(U_expr)
    if lp.Solve() != pywraplp.Solver.OPTIMAL:
        return None
    u_max = math.floor(lp.Objective().Value() + 1e-6)
    return (u_min, u_max, p_min)


def _verify_scf_tree_flow(cnts: dict[int, int], is_horiz: bool) -> None:
    """Verify an explicit BFS spanning-tree SCF flow from state 0 exists for block counts cnts."""
    edges_by_u: dict[int, list[tuple[int, int]]] = {s: [] for s in range(64)}
    active_states: set[int] = set()
    for i, val in cnts.items():
        if val <= 0:
            continue
        b = ALL_BLOCKS[i]
        if is_horiz:
            u = (b[0] << 0) | (b[1] << 1) | (b[3] << 2) | (b[4] << 3) | (b[6] << 4) | (b[7] << 5)
            v = (b[1] << 0) | (b[2] << 1) | (b[4] << 2) | (b[5] << 3) | (b[7] << 4) | (b[8] << 5)
        else:
            u = sum(b[k] << k for k in range(6))
            v = sum(b[k + 3] << k for k in range(6))
        edges_by_u[u].append((v, i))
        if u:
            active_states.add(u)
        if v:
            active_states.add(v)

    parent_edge: dict[int, tuple[int, int]] = {}
    children: dict[int, list[int]] = {s: [] for s in range(64)}
    order: list[int] = []
    q = deque([0])
    seen = {0}
    while q:
        u = q.popleft()
        for v, idx in edges_by_u[u]:
            if v not in seen:
                seen.add(v)
                parent_edge[v] = (u, idx)
                children[u].append(v)
                order.append(v)
                q.append(v)
    assert active_states <= seen, "Active state unreachable from B0"
    subtree_sz = {s: 1 for s in active_states}
    for v in reversed(order):
        u, idx = parent_edge[v]
        assert 1 <= subtree_sz[v] <= 63 * cnts[idx]
        if u:
            subtree_sz[u] += subtree_sz[v]


def sanity_check_rles() -> list[dict[str, Any]]:
    """Verify all three baseline 68-cell RLEs satisfy every MILP constraint."""
    summaries: list[dict[str, Any]] = []
    for idx, rle in enumerate(BASELINE_RLES, start=1):
        cells = _orient_cells_d8_wlog(parse_rle(rle))
        cnts = compute_block_counts(cells)
        pop = len(cells)
        assert sum(BLOCK_POP[i] * cnts.get(i, 0) for i in range(1, 512)) == 9 * pop
        for orb in NONEMPTY_ORBITS:
            assert sum(cnts.get(BLK_TO_IDX[b], 0) for b in orb) >= 1
        for L, R, T, B in zip(LEFT_G, RIGHT_G, TOP_G, BOT_G):
            assert sum(cnts.get(i, 0) for i in L) == sum(cnts.get(i, 0) for i in R)
            assert sum(cnts.get(i, 0) for i in T) == sum(cnts.get(i, 0) for i in B)
        b0, b1, b2, b3 = (cnts.get(i, 0) for i in B1C_CYC)
        assert min(b0, b1, b2, b3) >= 1
        assert b0 >= b1 and b0 >= b2 and b0 >= b3 and b1 >= b3

        b_val = sum(cnts.get(i, 0) for i in CAN_BE_BOUND)
        i_val = sum(cnts.get(i, 0) for i in INTERIOR_BLKS)
        u_val = sum(cnts.values())
        lz_val = sum(cnts.get(i, 0) for i in LEFT_ZERO_BLKS)
        tz_val = sum(cnts.get(i, 0) for i in TOP_ZERO_BLKS)
        d_val = sum(D_MAX[i] * cnts.get(i, 0) for i in CAN_BE_BOUND)

        assert i_val <= f_max_interior(b_val)
        bounds = lp_bounds_for_slice(pop, b_val)
        assert bounds is not None
        u_min, u_max, p_min = bounds
        assert u_min <= u_val <= u_max
        assert lz_val + tz_val >= p_min
        assert d_val >= 2 * p_min
        for d in (11, 12, 13, 14):
            rhs = min(d * math.ceil(2.0 * math.sqrt(u)) - u for u in range(u_min, u_max + 1))
            assert d * (lz_val + tz_val) - u_val >= rhs
            assert d * d_val - 2 * u_val >= 2 * rhs
        _verify_scf_tree_flow(cnts, True)
        _verify_scf_tree_flow(cnts, False)
        summaries.append(
            {
                "rle_index": idx,
                "pop": pop,
                "B": b_val,
                "I_forced": i_val,
                "f_max": f_max_interior(b_val),
                "U": u_val,
                "U_bounds": [u_min, u_max],
                "LZ": lz_val,
                "TZ": tz_val,
                "D": d_val,
            }
        )
    return summaries


def lp_sweep_by_b(b_min: int = 1, b_max: int = 60) -> list[dict[str, Any]]:
    """Sweep continuous LP minimum M across boundary values b in [b_min, b_max] via GLOP."""
    lp = pywraplp.Solver.CreateSolver("GLOP")
    N = [None] + [lp.NumVar(0.0, lp.infinity(), f"N_{i}") for i in range(1, 512)]
    for orb in NONEMPTY_ORBITS:
        lp.Add(sum(N[BLK_TO_IDX[b]] for b in orb) >= 1.0)
    for L, R, T, B in zip(LEFT_G, RIGHT_G, TOP_G, BOT_G):
        lp.Add(sum(N[i] for i in L) == sum(N[i] for i in R))
        lp.Add(sum(N[i] for i in T) == sum(N[i] for i in B))
    for i in B1C_CYC:
        lp.Add(N[i] >= 1.0)

    c_B = lp.Constraint(0.0, 0.0)
    c_I = lp.Constraint(0.0, 0.0)
    for i in CAN_BE_BOUND:
        c_B.SetCoefficient(N[i], 1.0)
    for i in INTERIOR_BLKS:
        c_I.SetCoefficient(N[i], 1.0)

    # Also enforce LZ + TZ >= ceil(2*sqrt(94+b))
    c_P = lp.Constraint(0.0, lp.infinity())
    for i in LEFT_ZERO_BLKS:
        c_P.SetCoefficient(N[i], c_P.GetCoefficient(N[i]) + 1.0)
    for i in TOP_ZERO_BLKS:
        c_P.SetCoefficient(N[i], c_P.GetCoefficient(N[i]) + 1.0)

    obj = lp.Objective()
    for i in range(1, 512):
        obj.SetCoefficient(N[i], BLOCK_POP[i] / 9.0)
    obj.SetMinimization()

    results: list[dict[str, Any]] = []
    for b in range(b_min, b_max + 1):
        imax = f_max_interior(b)
        c_B.SetBounds(float(b), float(b))
        c_I.SetBounds(0.0, float(imax))
        c_P.SetBounds(float(math.ceil(2.0 * math.sqrt(94 + b))), lp.infinity())
        st = lp.Solve()
        if st == pywraplp.Solver.OPTIMAL:
            results.append({"b": b, "f_max": imax, "feasible": True, "lp_min_M": obj.Value()})
        else:
            results.append({"b": b, "f_max": imax, "feasible": False, "lp_min_M": None})
    return results


def _find_disconnected_components(cnts: dict[int, int]) -> tuple[list[set[int]], list[set[int]]]:
    """Find active 3x2 / 2x3 components disconnected from state 0 in horizontal & vertical multigraphs."""
    def check_graph(is_horiz: bool) -> list[set[int]]:
        adj: dict[int, set[int]] = {s: set() for s in range(64)}
        active_nodes: set[int] = set()
        for idx, val in cnts.items():
            if val <= 0:
                continue
            b = ALL_BLOCKS[idx]
            if is_horiz:
                u = (b[0] << 0) | (b[1] << 1) | (b[3] << 2) | (b[4] << 3) | (b[6] << 4) | (b[7] << 5)
                v = (b[1] << 0) | (b[2] << 1) | (b[4] << 2) | (b[5] << 3) | (b[7] << 4) | (b[8] << 5)
            else:
                u = sum(b[k] << k for k in range(6))
                v = sum(b[k + 3] << k for k in range(6))
            adj[u].add(v)
            adj[v].add(u)
            if u:
                active_nodes.add(u)
            if v:
                active_nodes.add(v)

        seen_from_zero: set[int] = {0}
        q = deque([0])
        while q:
            cur = q.popleft()
            for nxt in adj[cur]:
                if nxt not in seen_from_zero:
                    seen_from_zero.add(nxt)
                    q.append(nxt)

        unreached = active_nodes - seen_from_zero
        comps: list[set[int]] = []
        while unreached:
            seed = next(iter(unreached))
            comp = {seed}
            cq = deque([seed])
            while cq:
                cur = cq.popleft()
                for nxt in adj[cur]:
                    if nxt in unreached and nxt not in comp:
                        comp.add(nxt)
                        cq.append(nxt)
            unreached -= comp
            comps.append(comp)
        return comps

    return check_graph(True), check_graph(False)


_4X4_CACHE: dict[str, Any] | None = None


def _get_4x4_tables() -> dict[str, Any]:
    """Lazily precompute 4x4 -> (TL, TR, BL, BR, L4x3, R4x3, T3x4, B3x4) tables."""
    global _4X4_CACHE
    if _4X4_CACHE is not None:
        return _4X4_CACHE

    quads: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)]
    overlaps: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)]
    by_quad: list[list[list[int]]] = [[[] for _ in range(512)] for _ in range(4)]

    for m in range(1, 65536):
        l = (
            (m & 7)
            | (((m >> 4) & 7) << 3)
            | (((m >> 8) & 7) << 6)
            | (((m >> 12) & 7) << 9)
        )
        r = (
            ((m >> 1) & 7)
            | (((m >> 5) & 7) << 3)
            | (((m >> 9) & 7) << 6)
            | (((m >> 13) & 7) << 9)
        )
        t = m & 0xFFF
        b = m >> 4
        tl = l & 0x1FF
        tr = r & 0x1FF
        bl = (l >> 3) & 0x1FF
        br = (r >> 3) & 0x1FF
        quads.append((tl, tr, bl, br))
        overlaps.append((l, r, t, b))
        if tl:
            by_quad[0][tl].append(m)
        if tr:
            by_quad[1][tr].append(m)
        if bl:
            by_quad[2][bl].append(m)
        if br:
            by_quad[3][br].append(m)

    _4X4_CACHE = {"quads": quads, "overlaps": overlaps, "by_quad": by_quad}
    return _4X4_CACHE


def _check_4x4_liftable(cnts: dict[int, int], b_val: int) -> bool:
    """Test whether a 3x3 block distribution N(X) lifts to consistent 4x4 block counts."""
    tbl = _get_4x4_tables()
    overlaps = tbl["overlaps"]
    by_quad0 = tbl["by_quad"][0]

    lp = pywraplp.Solver.CreateSolver("HIGHS_LINEAR_PROGRAMMING")
    Q = [None] + [lp.NumVar(0.0, lp.infinity(), f"Q_{m}") for m in range(1, 65536)]

    left_4x3: list[list[int]] = [[] for _ in range(4096)]
    right_4x3: list[list[int]] = [[] for _ in range(4096)]
    top_3x4: list[list[int]] = [[] for _ in range(4096)]
    bot_3x4: list[list[int]] = [[] for _ in range(4096)]

    for m in range(1, 65536):
        l, r, t, b = overlaps[m]
        if l:
            left_4x3[l].append(m)
        if r:
            right_4x3[r].append(m)
        if t:
            top_3x4[t].append(m)
        if b:
            bot_3x4[b].append(m)

    for k in range(1, 4096):
        c1 = lp.Constraint(0.0, 0.0)
        for m in left_4x3[k]:
            c1.SetCoefficient(Q[m], 1.0)
        for m in right_4x3[k]:
            c1.SetCoefficient(Q[m], -1.0)
        c2 = lp.Constraint(0.0, 0.0)
        for m in top_3x4[k]:
            c2.SetCoefficient(Q[m], 1.0)
        for m in bot_3x4[k]:
            c2.SetCoefficient(Q[m], -1.0)

    for x in range(1, 512):
        c3 = lp.Constraint(float(cnts.get(x, 0)), float(cnts.get(x, 0)))
        for m in by_quad0[x]:
            c3.SetCoefficient(Q[m], 1.0)

    st = lp.Solve()
    return st == pywraplp.Solver.OPTIMAL


def _find_4x4_cuts(
    cnts: dict[int, int],
    target_m: int,
    b_val: int,
) -> tuple[list[tuple[int, list[int]]], bool]:
    """Generate exact 4x4 support cuts when a connected 3x3 solution fails 4x4 liftability.

    Returns (single_block_cuts, active_subspace_infeasible), where each entry in
    single_block_cuts is (x, Z_hit) denoting N(x) <= 3 * sum_{z in Z_hit} N(z).
    """
    tbl = _get_4x4_tables()
    quads = tbl["quads"]
    overlaps = tbl["overlaps"]
    by_quad = tbl["by_quad"]

    s_plus = {x for x, v in cnts.items() if v > 0}
    s_plus_0 = s_plus | {0}
    s_zero = {x for x in range(1, 512) if x not in s_plus}

    single_cuts: list[tuple[int, list[int]]] = []
    for x in sorted(s_plus):
        for role in range(4):
            z_hit: list[int] = []
            z_hit_set: set[int] = set()
            all_blocked = True
            for m in by_quad[role][x]:
                q = quads[m]
                other_s0 = [q[j] for j in range(4) if j != role and q[j] in s_zero]
                if not other_s0:
                    all_blocked = False
                    break
                chosen = next((z for z in other_s0 if z in z_hit_set), other_s0[0])
                if chosen not in z_hit_set:
                    z_hit_set.add(chosen)
                    z_hit.append(chosen)
            if all_blocked and z_hit:
                single_cuts.append((x, z_hit))
                break

    if single_cuts:
        return single_cuts, False

    # Fallback: test active-subspace 4x4 LP restricted to quadrants in S_+ U {0}
    active_4x4 = [
        m
        for m in range(1, 65536)
        if all(q in s_plus_0 for q in quads[m])
    ]
    lp = pywraplp.Solver.CreateSolver("GLOP")
    Q = {m: lp.NumVar(0.0, lp.infinity(), f"Q_{m}") for m in active_4x4}

    left_4x3: dict[int, list[int]] = {}
    right_4x3: dict[int, list[int]] = {}
    top_3x4: dict[int, list[int]] = {}
    bot_3x4: dict[int, list[int]] = {}
    tl_map: dict[int, list[int]] = {}

    for m in active_4x4:
        l, r, t, b = overlaps[m]
        if l:
            left_4x3.setdefault(l, []).append(m)
        if r:
            right_4x3.setdefault(r, []).append(m)
        if t:
            top_3x4.setdefault(t, []).append(m)
        if b:
            bot_3x4.setdefault(b, []).append(m)
        tl = quads[m][0]
        if tl:
            tl_map.setdefault(tl, []).append(m)

    for k in set(left_4x3) | set(right_4x3):
        lp.Add(sum(Q[m] for m in left_4x3.get(k, [])) == sum(Q[m] for m in right_4x3.get(k, [])))
    for k in set(top_3x4) | set(bot_3x4):
        lp.Add(sum(Q[m] for m in top_3x4.get(k, [])) == sum(Q[m] for m in bot_3x4.get(k, [])))

    for orb in NONEMPTY_ORBITS:
        ms = [m for blk in orb for m in tl_map.get(BLK_TO_IDX[blk], [])]
        if not ms:
            return [], True
        lp.Add(sum(Q[m] for m in ms) >= 1.0)

    for i in B1C_CYC:
        ms = tl_map.get(i, [])
        if not ms:
            return [], True
        lp.Add(sum(Q[m] for m in ms) >= 1.0)

    lp.Add(
        sum(BLOCK_POP[x] * Q[m] for x, ms in tl_map.items() for m in ms) == 9.0 * target_m
    )
    lp.Add(
        sum(Q[m] for x in CAN_BE_BOUND for m in tl_map.get(x, [])) == float(b_val)
    )
    lp.Add(
        sum(Q[m] for x in INTERIOR_BLKS for m in tl_map.get(x, [])) <= float(f_max_interior(b_val))
    )

    st = lp.Solve()
    return [], (st != pywraplp.Solver.OPTIMAL)


def solve_slice(
    target_m: int,
    b_val: int,
    time_limit: float = 140.0,
    num_workers: int = 4,
) -> dict[str, Any]:
    """Solve exact feasibility of population target_m with boundary sum B_sum == b_val."""
    t0 = time.time()
    bounds = lp_bounds_for_slice(target_m, b_val)
    if bounds is None:
        return {
            "M": target_m,
            "b": b_val,
            "status": "INFEASIBLE_LP",
            "elapsed": round(time.time() - t0, 3),
        }

    u_min, u_max, p_min = bounds
    if u_max < u_min:
        return {
            "M": target_m,
            "b": b_val,
            "status": "INFEASIBLE_U_BOUNDS",
            "elapsed": round(time.time() - t0, 3),
        }

    model = cp_model.CpModel()
    N = {i: model.NewIntVar(0, 45, f"N_{i}") for i in range(1, 512)}
    for orb in NONEMPTY_ORBITS:
        model.Add(sum(N[BLK_TO_IDX[blk]] for blk in orb) >= 1)
    for L, R, T, B in zip(LEFT_G, RIGHT_G, TOP_G, BOT_G):
        model.Add(sum(N[i] for i in L) == sum(N[i] for i in R))
        model.Add(sum(N[i] for i in T) == sum(N[i] for i in B))
    for i in B1C_CYC:
        model.Add(N[i] >= 1)

    # WLOG D8 symmetry breaking on B1c
    model.Add(N[B1C_CYC[0]] >= N[B1C_CYC[1]])
    model.Add(N[B1C_CYC[0]] >= N[B1C_CYC[2]])
    model.Add(N[B1C_CYC[0]] >= N[B1C_CYC[3]])
    model.Add(N[B1C_CYC[1]] >= N[B1C_CYC[3]])

    model.Add(sum(N[i] for i in CAN_BE_BOUND) == b_val)
    model.Add(sum(N[i] for i in INTERIOR_BLKS) <= f_max_interior(b_val))
    model.Add(sum(BLOCK_POP[i] * N[i] for i in range(1, 512)) == 9 * target_m)

    U_expr = sum(N[i] for i in range(1, 512))
    LZ_expr = sum(N[i] for i in LEFT_ZERO_BLKS)
    TZ_expr = sum(N[i] for i in TOP_ZERO_BLKS)
    D_expr = sum(D_MAX[i] * N[i] for i in CAN_BE_BOUND)
    model.Add(U_expr >= u_min)
    model.Add(U_expr <= u_max)
    model.Add(LZ_expr + TZ_expr >= p_min)
    model.Add(D_expr >= 2 * p_min)
    for d in (11, 12, 13, 14):
        rhs = min(d * math.ceil(2.0 * math.sqrt(u)) - u for u in range(u_min, u_max + 1))
        model.Add(d * (LZ_expr + TZ_expr) - U_expr >= rhs)
        model.Add(d * D_expr - 2 * U_expr >= 2 * rhs)

    # Iterative subtour elimination + 4x4 liftability loop if FEASIBLE
    subtour_iters = 0
    cuts_4x4_iters = 0
    while True:
        rem = time_limit - (time.time() - t0)
        if rem <= 0.1:
            return {
                "M": target_m,
                "b": b_val,
                "status": "UNKNOWN",
                "subtour_iters": subtour_iters,
                "cuts_4x4_iters": cuts_4x4_iters,
                "elapsed": round(time.time() - t0, 3),
            }
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = num_workers
        solver.parameters.max_time_in_seconds = rem
        st = solver.Solve(model)
        sname = solver.StatusName(st)
        if sname not in ("OPTIMAL", "FEASIBLE"):
            return {
                "M": target_m,
                "b": b_val,
                "status": sname,
                "subtour_iters": subtour_iters,
                "cuts_4x4_iters": cuts_4x4_iters,
                "elapsed": round(time.time() - t0, 3),
            }

        cnts = {i: solver.Value(N[i]) for i in range(1, 512) if solver.Value(N[i]) > 0}
        h_comps, v_comps = _find_disconnected_components(cnts)
        if not h_comps and not v_comps:
            liftable = _check_4x4_liftable(cnts, b_val)
            if liftable:
                return {
                    "M": target_m,
                    "b": b_val,
                    "status": "FEASIBLE_CONNECTED_4X4",
                    "liftable_4x4": True,
                    "subtour_iters": subtour_iters,
                    "cuts_4x4_iters": cuts_4x4_iters,
                    "elapsed": round(time.time() - t0, 3),
                    "counts": cnts,
                }
            single_cuts, sub_infeas = _find_4x4_cuts(cnts, target_m, b_val)
            if single_cuts:
                cuts_4x4_iters += 1
                for x_blk, z_hit in single_cuts:
                    model.Add(N[x_blk] <= 3 * sum(N[z] for z in z_hit))
                continue
            if sub_infeas:
                cuts_4x4_iters += 1
                s_zero = [z for z in range(1, 512) if z not in cnts]
                model.Add(sum(N[z] for z in s_zero) >= 1)
                continue
            return {
                "M": target_m,
                "b": b_val,
                "status": "FEASIBLE_CONNECTED_4X4_UNLIFT_NO_CUT",
                "liftable_4x4": False,
                "subtour_iters": subtour_iters,
                "cuts_4x4_iters": cuts_4x4_iters,
                "elapsed": round(time.time() - t0, 3),
                "counts": cnts,
            }

        # Add valid Eulerian cut: for any subset W subseteq {1..63} with 0 not in W,
        # if any block inside W is used (sum_{inside} N > 0), then at least 1 edge must enter W!
        subtour_iters += 1
        for is_horiz, comps in ((True, h_comps), (False, v_comps)):
            for W in comps:
                entering: list[int] = []
                inside: list[int] = []
                for i in range(1, 512):
                    b = ALL_BLOCKS[i]
                    if is_horiz:
                        u = (b[0] << 0) | (b[1] << 1) | (b[3] << 2) | (b[4] << 3) | (b[6] << 4) | (b[7] << 5)
                        v = (b[1] << 0) | (b[2] << 1) | (b[4] << 2) | (b[5] << 3) | (b[7] << 4) | (b[8] << 5)
                    else:
                        u = sum(b[k] << k for k in range(6))
                        v = sum(b[k + 3] << k for k in range(6))
                    if u not in W and v in W:
                        entering.append(i)
                    elif u in W and v in W:
                        inside.append(i)
                if inside:
                    model.Add(45 * len(inside) * sum(N[i] for i in entering) >= sum(N[i] for i in inside))


def prove_lower_bound(
    target_ms: tuple[int, ...] = (62, 63),
    slice_time_limit: float = 60.0,
    log_path: str | Path = "results/lower_bound_log.json",
) -> dict[str, Any]:
    """Run full verification: RLE sanity checks, GLOP sweep, and sliced CP-SAT refutation."""
    print("1. Sanity checking baseline 68-cell RLEs against all constraints...")
    rle_checks = sanity_check_rles()
    for row in rle_checks:
        print("  ", row)
    c1 = compute_block_counts(_orient_cells_d8_wlog(parse_rle(BASELINE_RLES[0])))
    assert _check_4x4_liftable(c1, rle_checks[0]["B"]), "Baseline RLE 1 must be 4x4 liftable"
    sc1, si1 = _find_4x4_cuts(c1, 68, rle_checks[0]["B"])
    assert not sc1 and not si1, "Baseline RLE 1 must not trigger any 4x4 cut"

    print("2. Sweeping continuous LP relaxation (GLOP) across b = 1..60...")
    lp_rows = lp_sweep_by_b(1, 60)
    feasible_lp = [r for r in lp_rows if r["feasible"]]
    min_b = feasible_lp[0]["b"]
    print(f"   LP feasible starting at b = {min_b} (b <= {min_b - 1} LP-infeasible).")

    slice_results: dict[int, list[dict[str, Any]]] = {}
    proven_lb = 62
    for target_m in target_ms:
        cand_bs = sorted([r["b"] for r in feasible_lp if r["lp_min_M"] <= target_m + 1e-9], reverse=True)
        print(f"3. Testing integer feasibility of M = {target_m} on LP-active slices b = {cand_bs}...")
        m_rows: list[dict[str, Any]] = []
        all_refuted = True
        for b_val in cand_bs:
            res = solve_slice(target_m, b_val, time_limit=slice_time_limit)
            m_rows.append({k: v for k, v in res.items() if k != "counts"})
            print(f"   M={target_m}, b={b_val:2d}: {res['status']} ({res['elapsed']}s)")
            if res["status"] not in ("INFEASIBLE", "INFEASIBLE_LP", "INFEASIBLE_U_BOUNDS"):
                all_refuted = False
                if res["status"].startswith("FEASIBLE_CONNECTED"):
                    print(f"   -> Found connected 3x3 solution at M={target_m}, b={b_val}; liftable_4x4={res.get('liftable_4x4')}")
                    break
        slice_results[target_m] = m_rows
        if all_refuted:
            proven_lb = target_m + 1
            print(f"   >>> PROVEN: No endemic pattern exists with M = {target_m} -> N >= {proven_lb}!")
        else:
            print(f"   --- Did not fully refute M = {target_m}; stopping lower bound sweep.")
            break

    out = {
        "proven_lower_bound": proven_lb,
        "rle_sanity_checks": rle_checks,
        "lp_min_feasible_b": min_b,
        "lp_sweep": lp_rows,
        "slice_results": slice_results,
    }
    lp_file = Path(log_path)
    lp_file.parent.mkdir(parents=True, exist_ok=True)
    lp_file.write_text(json.dumps(out, indent=2))
    print(f"Saved lower bound log to {lp_file}")
    return out


if __name__ == "__main__":
    prove_lower_bound(target_ms=(62,), slice_time_limit=140.0)
