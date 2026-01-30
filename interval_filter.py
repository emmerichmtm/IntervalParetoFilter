#!/usr/bin/env python3
"""
interval_filter.py

Interval filters for pre-selection in constrained (multiobjective) minimization.

This implements the "certainly reject" and "certainly select" logic for a
shortlist of size mu from N candidates, using axis-aligned interval boxes for
m objective functions and q inequality constraints g_j(x) <= 0.

Input: list of boxes, each given as (lower_bounds, upper_bounds) where both are
iterables of length m+q:
  - first m coordinates: objectives (minimization)
  - remaining q coordinates: constraints (<= 0 is feasible)

Outputs:
  - indices of candidates certainly included in the mu-best
  - indices of candidates certainly rejected (cannot be in the mu-best)

See README.md for details.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple, Set, Literal


FeasTier = Literal["CF", "PF", "CI"]  # certainly feasible, possibly feasible, certainly infeasible


@dataclass(frozen=True)
class IntervalBox:
    """Axis-aligned interval box in R^(m+q)."""
    lb: Tuple[float, ...]
    ub: Tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.lb) != len(self.ub):
            raise ValueError("lb and ub must have the same length.")
        for i, (a, b) in enumerate(zip(self.lb, self.ub)):
            if a > b:
                raise ValueError(f"Invalid interval at dim {i}: lb={a} > ub={b}.")


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """
    Pareto dominance for minimization:
    a dominates b if a_i <= b_i for all i and strict for at least one i.
    """
    le_all = True
    strict = False
    for ai, bi in zip(a, b):
        if ai > bi:
            le_all = False
            break
        if ai < bi:
            strict = True
    return le_all and strict


def feasibility_tier(box: IntervalBox, m: int, q: int) -> FeasTier:
    """
    Classify feasibility from constraint intervals (g_j <= 0):
      - certainly feasible (CF): for all j, ub_gj <= 0
      - certainly infeasible (CI): for some j, lb_gj > 0
      - possibly feasible (PF): otherwise (interval crosses boundary for >=1 constraint)
    """
    if q == 0:
        return "CF"
    glb = box.lb[m:m+q]
    gub = box.ub[m:m+q]
    if any(lb > 0.0 for lb in glb):
        return "CI"
    if all(ub <= 0.0 for ub in gub):
        return "CF"
    return "PF"


def interval_preselect(
    boxes: Sequence[Tuple[Iterable[float], Iterable[float]]],
    mu: int,
    m: int,
    q: int,
) -> Tuple[Set[int], Set[int]]:
    """
    Interval filter for selecting "certainly included" and "certainly rejected"
    candidates when choosing mu best out of N=len(boxes).

    The logic follows:
      - Reject all certainly infeasible candidates (CI).
      - Use "certain dominance" lifted to boxes:
          i certainly dominates j (same feasibility tier) iff
              ub_obj(i) dominates lb_obj(j).
      - Feasibility priority: CF is always preferred over PF; CI is never selected.
        (So CF certainly dominates PF, and both dominate CI.)
      - Certainly rejected:
          j is certainly rejected if at least mu other candidates are certainly preferred to j
          (or j is CI).
      - Certainly included:
          j is certainly included in the mu-best if j is CF and j is certainly preferred to
          at least N-mu other candidates.

    Returns: (certainly_included_indices, certainly_rejected_indices)
    """
    if mu <= 0:
        raise ValueError("mu must be positive.")
    N = len(boxes)
    if mu > N:
        raise ValueError(f"mu={mu} cannot exceed N={N}.")
    if m < 1:
        raise ValueError("m must be >= 1.")
    if q < 0:
        raise ValueError("q must be >= 0.")

    iboxes: List[IntervalBox] = []
    for k, (lb, ub) in enumerate(boxes):
        lb_t = tuple(float(x) for x in lb)
        ub_t = tuple(float(x) for x in ub)
        if len(lb_t) != m + q or len(ub_t) != m + q:
            raise ValueError(f"Box {k} has length {len(lb_t)}; expected {m+q}.")
        iboxes.append(IntervalBox(lb_t, ub_t))

    tiers: List[FeasTier] = [feasibility_tier(b, m, q) for b in iboxes]

    def certainly_preferred(i: int, j: int) -> bool:
        """True if candidate i is certainly preferred over j (interval-based)."""
        ti, tj = tiers[i], tiers[j]
        if ti == "CI":
            return False
        if tj == "CI":
            return True
        if ti == "CF" and tj == "PF":
            return True
        if ti == "PF" and tj == "CF":
            return False
        # same tier (CF/CF or PF/PF): use certain dominance test ub(i) dominates lb(j)
        obj_ub_i = iboxes[i].ub[:m]
        obj_lb_j = iboxes[j].lb[:m]
        return dominates(obj_ub_i, obj_lb_j)

    certainly_rejected: Set[int] = set()
    certainly_included: Set[int] = set()

    # Certainly rejected
    for j in range(N):
        if tiers[j] == "CI":
            certainly_rejected.add(j)
            continue
        better = 0
        for i in range(N):
            if i == j:
                continue
            if certainly_preferred(i, j):
                better += 1
                if better >= mu:
                    certainly_rejected.add(j)
                    break

    # Certainly included
    need = N - mu  # "lambda" in a (mu+lambda) selection
    for j in range(N):
        if tiers[j] != "CF":
            continue
        beaten = 0
        for i in range(N):
            if i == j:
                continue
            if certainly_preferred(j, i):
                beaten += 1
                if beaten >= need:
                    certainly_included.add(j)
                    break

    return certainly_included, certainly_rejected


def _pretty_box(box: IntervalBox, m: int, q: int) -> str:
    objs = ", ".join(f"[{box.lb[i]:.2f},{box.ub[i]:.2f}]" for i in range(m))
    cons = ", ".join(f"[{box.lb[m+j]:.2f},{box.ub[m+j]:.2f}]" for j in range(q))
    if q:
        return f"obj:({objs})  g:({cons})"
    return f"obj:({objs})"


def main() -> None:
    # Example: N=8 candidates, m=2 objectives, q=1 constraint, shortlist mu=3.
    m, q, mu = 2, 1, 3

    # Each entry: (lb, ub) with length m+q.
    # Constraints are g(x) <= 0.  Here we use one constraint.
    boxes = [
        # 0: A (certainly feasible, very good)
        ([0.90, 0.90, -0.50], [1.00, 1.00, -0.10]),
        # 1: B (certainly feasible)
        ([1.00, 1.10, -0.30], [1.10, 1.20, -0.05]),
        # 2: C (certainly feasible)
        ([1.05, 1.00, -0.40], [1.15, 1.10, -0.10]),
        # 3: D (certainly feasible, clearly worse)
        ([2.00, 2.00, -0.20], [2.20, 2.20, -0.05]),
        # 4: E (possibly feasible, interval crosses 0)
        ([1.60, 1.60, -0.20], [1.80, 1.90,  0.30]),
        # 5: F (certainly infeasible -> automatically rejected)
        ([1.20, 1.20,  0.10], [1.30, 1.40,  0.40]),
        # 6: G (certainly feasible, dominated by good ones)
        ([1.20, 2.00, -0.20], [1.40, 2.30, -0.05]),
        # 7: H (certainly feasible, mixed)
        ([0.95, 1.50, -0.30], [1.05, 1.70, -0.05]),
    ]

    included, rejected = interval_preselect(boxes, mu=mu, m=m, q=q)

    # Print report
    iboxes = [IntervalBox(tuple(lb), tuple(ub)) for lb, ub in boxes]
    tiers = [feasibility_tier(b, m, q) for b in iboxes]
    print(f"N={len(boxes)}, mu={mu}, m={m}, q={q}")
    print()
    for i, b in enumerate(iboxes):
        flags = []
        if i in included:
            flags.append("CERTAINLY_INCLUDED")
        if i in rejected:
            flags.append("CERTAINLY_REJECTED")
        flag_s = ", ".join(flags) if flags else "-"
        print(f"{i:2d}  tier={tiers[i]:2s}  {flag_s:20s}  {_pretty_box(b, m, q)}")

    print("\nCertainly included indices:", sorted(included))
    print("Certainly rejected indices:", sorted(rejected))
    print("Remaining (need further ranking/evaluation):",
          [i for i in range(len(boxes)) if i not in included and i not in rejected])


if __name__ == "__main__":
    main()
