#!/usr/bin/env python3
"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads a batch of cases from /input/<id>.in (one file per run) and writes
one answer line per case to /output/<id>.out. Standard input is closed and
standard output is not read by the grader, so files are the whole interface.
The directories come from MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR when the
harness sets them (they hold /input and /output in the grading container,
and the host directories under the kit's process driver); otherwise the
/container defaults /input and /output are used.

Method choice per case (every case meets at least one of the four bounds):
  * all usable items fit            -> their total value
  * n * W small                     -> DP over capacities (list-comprehension
                                       inner loop; weight-class trimming when
                                       many items share small weights)
  * n * total value small           -> DP over values (min weight per value)
  * n <= 30                         -> meet in the middle
The cheapest estimated method wins. All methods are exact.
"""

import os
import sys
from bisect import bisect_right

INF64 = 1 << 62


def solve_capacity(items, W):
    """DP over capacities. items: list of (weight, value). Returns max value."""
    n = len(items)
    if n > 300:
        # Trim: per weight class keep only the top W//w values. Any feasible
        # solution takes at most W//w items of weight w, and the best k of a
        # class are its top k values, so this is exact and can cut the work
        # by an order of magnitude when many items share small weights.
        byw = {}
        for w, v in items:
            lst = byw.get(w)
            if lst is None:
                byw[w] = [v]
            else:
                lst.append(v)
        kept = []
        append = kept.append
        for w, vs in byw.items():
            k = W // w
            if len(vs) > k:
                vs.sort(reverse=True)
                vs = vs[:k]
            for v in vs:
                append((w, v))
        items = kept
    dp = [0] * (W + 1)
    for w, v in items:
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def solve_value(items, W, total_v):
    """DP over values: dp[x] = min weight achieving value x. Returns max value."""
    dp = [INF64] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp)]
    # Largest value whose min weight fits: scan from the top in blocks
    # (min() is C speed) so only the block holding the answer is scanned
    # element by element.
    B = 1024
    hi = total_v
    while hi >= 0:
        lo = hi - B + 1
        if lo < 0:
            lo = 0
        if min(dp[lo:hi + 1]) <= W:
            for x in range(hi, lo - 1, -1):
                if dp[x] <= W:
                    return x
        hi = lo - 1
    return 0


def _subsets(part, W):
    res = [(0, 0)]
    for w, v in part:
        res += [(a + w, b + v) for a, b in res if a + w <= W]
    return res


def solve_mitm(items, W):
    """Meet in the middle for n <= 30."""
    h = len(items) // 2
    left = _subsets(items[:h], W)
    right = _subsets(items[h:], W)
    right.sort()
    bw = []
    bv = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            bw.append(w)
            bv.append(v)
    ans = 0
    br = bisect_right
    for w, v in left:
        i = br(bw, W - w) - 1
        if i >= 0:
            t = v + bv[i]
            if t > ans:
                ans = t
    return ans


def solve_frontier(items, W):
    """Pareto-frontier DP: exact fallback for any case. Keeps the list of
    (weight, value) pairs no other pair beats; size stays small in practice
    and never depends on W or the total value."""
    front = [(0, 0)]
    for w, v in items:
        cand = [(a + w, b + v) for a, b in front if a + w <= W]
        if not cand:
            continue
        merged = sorted(front + cand)
        new = []
        best = -1
        for a, b in merged:
            if b > best:
                best = b
                new.append((a, b))
        front = new
    return front[-1][1] if front else 0


def solve_case(items, W):
    """items: usable (weight <= W, value > 0) items as (w, v) tuples."""
    n = len(items)
    if n == 0 or W == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    cap = n * W
    val = n * total_v
    # Estimated times: capacity cell ~50ns, value cell ~100ns (big-int adds),
    # meet-in-the-middle subset ~1.3us. Pick the cheapest applicable method.
    best_cost = None
    method = 3  # 0 capacity, 1 value, 2 mitm, 3 frontier fallback
    if cap <= 2000000:
        best_cost = cap
        method = 0
    if val <= 2000000:
        c = val * 2
        if best_cost is None or c < best_cost:
            best_cost = c
            method = 1
    if n <= 30:
        c = (1 << (n // 2 + 1)) * 26
        if best_cost is None or c < best_cost:
            best_cost = c
            method = 2
    if method == 0:
        return solve_capacity(items, W)
    if method == 1:
        return solve_value(items, W, total_v)
    if method == 2:
        return solve_mitm(items, W)
    # No bound met (the rules say this cannot happen): exact fallback.
    return solve_frontier(items, W)


def solve_file(in_path):
    with open(in_path, "rb") as f:
        nums = list(map(int, f.read().split()))
    p = 0
    t = nums[p]
    p += 1
    out = []
    append = out.append
    for _ in range(t):
        n = nums[p]
        W = nums[p + 1]
        p += 2
        items = []
        iappend = items.append
        for _ in range(n):
            w = nums[p]
            v = nums[p + 1]
            p += 2
            if w <= W and v > 0:
                iappend((w, v))
        append(str(solve_case(items, W)))
    return "\n".join(out) + "\n"


def main(argv):
    if len(argv) > 1:
        in_path = argv[1]
        out_path = argv[2] if len(argv) > 2 else None
        if out_path is None:
            base = os.path.basename(in_path)
            out_path = base[:-3] + ".out" if base.endswith(".in") else base + ".out"
        with open(out_path, "w") as f:
            f.write(solve_file(in_path))
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        res = solve_file(os.path.join(in_dir, fn))
        with open(os.path.join(out_dir, fn[:-3] + ".out"), "w") as f:
            f.write(res)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
