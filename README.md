# Interval filter for “certainly select / certainly reject” (boxes with objectives + constraints)

https://emmerix.net/2026/01/29/interval-filters-for-pre-selection-in-model-assisted-constrained-pareto-optimization/

This tiny project implements the **interval-filter rules** for pre-selection in a \(\mu+\lambda\) style selection,
using **axis-aligned confidence boxes** (lower/upper bounds) for **multiobjective minimization** plus
inequality constraints \(g_j(x)\le 0\).

The implementation follows the logic described in *Interval Filters for Pre-Selection in Model-Assisted Constrained Pareto Optimization* (see the accompanying PDF, especially the “certainly reject” and “where this fits in \(\mu+\lambda\) selection” parts).

## What it does

Given `N` candidates and a target shortlist size `mu` (choose the **mu best**), each candidate is represented by:

- `m` objective intervals \([lb_i, ub_i]\) (minimization)
- `q` constraint intervals \([lb_{g_j}, ub_{g_j}]\) for inequality constraints \(g_j(x)\le 0\)

The filter returns two index sets:

- **certainly included**: candidates that are guaranteed to be in the final top-`mu` selection
- **certainly rejected**: candidates that can never be in the top-`mu` selection

The remaining candidates need further ranking/evaluation (e.g., true evaluations, expected improvement, centroid sorting, etc.).

## Feasibility tiers

Constraints are handled in 3 tiers:

- **CF** (certainly feasible): for all \(j\), `ub_gj <= 0`
- **CI** (certainly infeasible): for some \(j\), `lb_gj > 0`  → **always certainly rejected**
- **PF** (possibly feasible): otherwise (interval crosses 0 for at least one constraint)

Selection priority is `CF > PF > CI`.

## Certain dominance test (boxes)

For minimization, candidate `a` **certainly dominates** candidate `x` (within the same feasibility tier) if:

- `ub_obj(a)` dominates `lb_obj(x)` in the Pareto sense

i.e., even if `a` realizes its **worst case** and `x` realizes its **best case**, `a` still wins.

## Rules used here (as implemented)

Let `N = len(boxes)` and `need = N - mu` (this is \(\lambda\) in \(\mu+\lambda\) selection).

- **Certainly rejected** if:
  - candidate is **CI**, or
  - at least `mu` other candidates are **certainly preferred** to it

- **Certainly included** if:
  - candidate is **CF**, and
  - it is **certainly preferred** to at least `need` other candidates

“Certainly preferred” uses feasibility tier priority first, and otherwise uses the certain dominance test above.

## Run the example

```bash
python interval_filter.py
```

You should see something like:

- candidate `0` becomes **certainly included**
- several clearly worse / infeasible candidates become **certainly rejected**
- the remaining ones are “undecided” and need further work

## API

The core function is:

```python
included, rejected = interval_preselect(boxes, mu=mu, m=m, q=q)
```

Where `boxes` is a list of `(lb, ub)` pairs, each of length `m+q`.

## Notes

- This is an **O(N² · m)** implementation (fine for typical pre-screen sizes).
- If you want “possibly reject” logic too, it can be added by swapping the dominance test to the
  existential variant (see the PDF).

