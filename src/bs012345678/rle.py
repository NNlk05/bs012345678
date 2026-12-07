"""D8 orbit enumeration, 3x3 block classification, and RLE utilities for B/S012345678 INT."""

from __future__ import annotations

import re
from typing import Iterable

Block = tuple[int, ...]
Cell = tuple[int, int]

BASELINE_RLES: list[str] = [
    "6bo$7bo$5b3o2bo$2b5ob2obo$2b4ob3o2bo$2ob4o3bo$4bob3ob5o$2bo4bobo2bo$5b6obo$4b2obob2o$3bob3obo$4bo$3bob3obo$4bo$5bobo!",
    "5bo$7b2o$3b2obo$3bobob2obo$3b2obo4bo$b3ob2obob3o$o3b2o2bob2o$2b5obobo2bo$ob3ob5obobo$2b5obo2b2o$3b2o2b2obobo$7b3o$6bo2bo!",
    "7bobo$7bobo$2bobobob4o$bo5bo3b2o$o2b2obob4o$2b2o4bobo$bo2b8obo$4b3obob2obo$3b5obo3bo$2bob2ob2o2b2o$4bo2b3o$4bobob2o$6b2o!",
]


def rot90(blk: Block) -> Block:
    """Rotate a 3x3 row-major block 90 degrees clockwise."""
    return tuple(blk[(2 - c) * 3 + r] for r in range(3) for c in range(3))


def flip(blk: Block) -> Block:
    """Flip a 3x3 row-major block horizontally (left-right)."""
    return tuple(blk[r * 3 + (2 - c)] for r in range(3) for c in range(3))


def d8_orbit(blk: Block) -> frozenset[Block]:
    """Return the full D8 orbit of a 3x3 block."""
    res: set[Block] = set()
    cur = blk
    for _ in range(4):
        res.add(cur)
        res.add(flip(cur))
        cur = rot90(cur)
    return frozenset(res)


ALL_BLOCKS: list[Block] = [tuple((m >> i) & 1 for i in range(9)) for m in range(512)]
BLK_TO_IDX: dict[Block, int] = {b: i for i, b in enumerate(ALL_BLOCKS)}
NONEMPTY_ORBITS: list[frozenset[Block]] = sorted(
    {d8_orbit(b) for b in ALL_BLOCKS if any(b)},
    key=lambda orb: min(orb),
)
BLK_TO_ORBIT_ID: list[int] = [0] * 512
for _oid, _orb in enumerate(NONEMPTY_ORBITS, start=1):
    for _b in _orb:
        BLK_TO_ORBIT_ID[BLK_TO_IDX[_b]] = _oid

# Cyclic 90-degree rotation order of B1c (dead center, single corner live):
# top-left -> top-right -> bottom-right -> bottom-left.
B1C_CYC: list[int] = [
    BLK_TO_IDX[(1, 0, 0, 0, 0, 0, 0, 0, 0)],
    BLK_TO_IDX[(0, 0, 1, 0, 0, 0, 0, 0, 0)],
    BLK_TO_IDX[(0, 0, 0, 0, 0, 0, 0, 0, 1)],
    BLK_TO_IDX[(0, 0, 0, 0, 0, 0, 1, 0, 0)],
]
B1C_SET: frozenset[int] = frozenset(B1C_CYC)


def _compute_can_be_bound() -> list[int]:
    """Identify blocks outside {B0} U B1c that can be orthogonally adjacent to {B0} U B1c."""
    res: list[int] = []
    for i, b in enumerate(ALL_BLOCKS):
        if i == 0 or i in B1C_SET:
            continue
        cur = b
        ok = False
        for _ in range(4):
            for top3 in range(8):
                nb = ((top3 & 1), (top3 >> 1) & 1, (top3 >> 2) & 1) + cur[:6]
                nb_idx = BLK_TO_IDX[nb]
                if nb_idx == 0 or nb_idx in B1C_SET:
                    ok = True
                    break
            if ok:
                break
            cur = rot90(cur)
        if ok:
            res.append(i)
    return res


CAN_BE_BOUND: list[int] = _compute_can_be_bound()
CAN_BE_BOUND_SET: frozenset[int] = frozenset(CAN_BE_BOUND)
INTERIOR_BLKS: list[int] = [
    i for i in range(1, 512) if i not in B1C_SET and i not in CAN_BE_BOUND_SET
]
LEFT_ZERO_BLKS: list[int] = [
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
    == (0, 0, 0, 0, 0, 0)
]
TOP_ZERO_BLKS: list[int] = [
    i for i in range(1, 512) if ALL_BLOCKS[i][:6] == (0, 0, 0, 0, 0, 0)
]


def parse_rle(rle: str) -> set[Cell]:
    """Parse a Golly-format RLE string (body or with header) into (row, col) live cell coords."""
    lines = [
        line.strip()
        for line in rle.strip().splitlines()
        if line.strip() and not line.strip().startswith("#") and not line.strip().startswith("x")
    ]
    body = "".join(lines)
    cells: set[Cell] = set()
    r, c = 0, 0
    for cnt_s, ch in re.findall(r"(\d*)([bo\$!])", body):
        cnt = int(cnt_s) if cnt_s else 1
        if ch == "b":
            c += cnt
        elif ch == "o":
            for _ in range(cnt):
                cells.add((r, c))
                c += 1
        elif ch == "$":
            r += cnt
            c = 0
        elif ch == "!":
            break
    return cells


def to_rle(cells: Iterable[Cell], rule: str = "B/S012345678") -> str:
    """Encode a finite set of (row, col) live cells as a Golly RLE string."""
    cell_set = set(cells)
    if not cell_set:
        return f"x = 0, y = 0, rule = {rule}\n!"
    min_r = min(r for r, _ in cell_set)
    max_r = max(r for r, _ in cell_set)
    min_c = min(c for _, c in cell_set)
    max_c = max(c for _, c in cell_set)
    height = max_r - min_r + 1
    width = max_c - min_c + 1

    rows_str: list[str] = []
    for r in range(min_r, max_r + 1):
        row_bits = [1 if (r, c) in cell_set else 0 for c in range(min_c, max_c + 1)]
        while row_bits and row_bits[-1] == 0:
            row_bits.pop()
        if not row_bits:
            rows_str.append("")
            continue
        runs: list[str] = []
        cur = row_bits[0]
        run_len = 1
        for bit in row_bits[1:]:
            if bit == cur:
                run_len += 1
            else:
                ch = "o" if cur else "b"
                runs.append(f"{run_len if run_len > 1 else ''}{ch}")
                cur = bit
                run_len = 1
        ch = "o" if cur else "b"
        runs.append(f"{run_len if run_len > 1 else ''}{ch}")
        rows_str.append("".join(runs))

    # Merge consecutive empty lines into run-length encoded '$'
    parts: list[str] = []
    idx = 0
    while idx < len(rows_str):
        if idx < len(rows_str) - 1:
            empty_count = 1
            parts.append(rows_str[idx])
            while idx + empty_count < len(rows_str) - 1 and rows_str[idx + empty_count] == "":
                empty_count += 1
            parts.append(f"{empty_count if empty_count > 1 else ''}$")
            idx += empty_count
        else:
            parts.append(rows_str[idx])
            idx += 1
    body = "".join(parts) + "!"
    return f"x = {width}, y = {height}, rule = {rule}\n{body}"


def compute_block_counts(cells: Iterable[Cell]) -> dict[int, int]:
    """Return counts N(X) of all nonempty 3x3 blocks X (1..511) in the pattern."""
    cell_set = set(cells)
    if not cell_set:
        return {}
    min_r = min(r for r, _ in cell_set) - 1
    max_r = max(r for r, _ in cell_set) + 1
    min_c = min(c for _, c in cell_set) - 1
    max_c = max(c for _, c in cell_set) + 1
    counts: dict[int, int] = {}
    for r in range(min_r, max_r + 1):
        for c in range(min_c, max_c + 1):
            m = 0
            bit = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (r + dr, c + dc) in cell_set:
                        m |= 1 << bit
                    bit += 1
            if m:
                counts[m] = counts.get(m, 0) + 1
    return counts


def verify_endemic(cells: Iterable[Cell]) -> tuple[int, int, list[int], dict[int, int]]:
    """Verify whether a finite cell set is endemic to B/S012345678 in INT.

    Returns (population, covered_orbits_count, missing_orbit_ids, block_counts).
    """
    cell_set = set(cells)
    counts = compute_block_counts(cell_set)
    seen_orbits: set[int] = set()
    for blk_idx in counts:
        oid = BLK_TO_ORBIT_ID[blk_idx]
        if oid:
            seen_orbits.add(oid)
    missing = [oid for oid in range(1, len(NONEMPTY_ORBITS) + 1) if oid not in seen_orbits]
    return len(cell_set), len(seen_orbits), missing, counts


def verify_baseline_rles() -> None:
    """Assert classification counts and verify all three baseline 68-cell RLEs."""
    assert len(NONEMPTY_ORBITS) == 101
    assert len(B1C_CYC) == 4
    assert len(CAN_BE_BOUND) == 60
    assert len({BLK_TO_ORBIT_ID[i] for i in CAN_BE_BOUND}) == 10
    assert len(INTERIOR_BLKS) == 447
    assert len({BLK_TO_ORBIT_ID[i] for i in INTERIOR_BLKS}) == 90

    for idx, rle in enumerate(BASELINE_RLES, start=1):
        cells = parse_rle(rle)
        pop, cov, missing, _ = verify_endemic(cells)
        assert pop == 68, f"Baseline RLE {idx} pop={pop} != 68"
        assert cov == 101 and not missing, f"Baseline RLE {idx} missing orbits: {missing}"
        # Also verify round-trip to_rle -> parse_rle
        rt_cells = parse_rle(to_rle(cells))
        min_r = min(r for r, _ in cells)
        min_c = min(c for _, c in cells)
        norm_orig = {(r - min_r, c - min_c) for r, c in cells}
        assert rt_cells == norm_orig, f"Round-trip RLE mismatch on baseline {idx}"


if __name__ == "__main__":
    verify_baseline_rles()
    print(
        f"Verified classification: {len(NONEMPTY_ORBITS)} orbits, "
        f"|B1c|={len(B1C_CYC)}, |B|={len(CAN_BE_BOUND)} (10 orbits), "
        f"|I|={len(INTERIOR_BLKS)} (90 orbits). All 3 baseline 68-cell RLEs verified."
    )
