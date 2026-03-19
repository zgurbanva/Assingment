"""
Assignment 2 - Emergency Aid Delivery (0/1)
Extension B: Conflicts (Mutual Exclusion)

Problem summary:
- Each district has a cost and value.
- Budget is limited.
- Choose districts to maximize value under budget.
- This file implements:
  1) Exact Dynamic Programming solver.
  2) Multiple Greedy heuristic solvers.
- Extension rule in this file:
  Some district pairs cannot both be selected.

Design note for conflict enforcement:
- If (a, b) is a conflict pair, selecting a forbids b and vice versa.
- We enforce this rule in BOTH DP and greedy:
  - DP checks conflicts against the currently chosen mask before taking an item.
  - Greedy checks conflict feasibility before accepting each candidate item.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Iterable, List, Sequence, Set, Tuple


@dataclass(frozen=True)
class TestCase:
    """Container for one test scenario."""

    name: str
    costs: List[int]
    values: List[int]
    budget: int
    conflicts: List[Tuple[int, int]]


def validate_inputs(costs: Sequence[int], values: Sequence[int], conflicts: Iterable[Tuple[int, int]]) -> None:
    """Basic input validation to ensure conflict pairs are well-defined."""
    if len(costs) != len(values):
        raise ValueError("costs and values must have same length")
    if any(c < 0 for c in costs):
        raise ValueError("costs must be non-negative")
    if any(v < 0 for v in values):
        raise ValueError("values must be non-negative")

    n = len(costs)
    for a, b in conflicts:
        if a < 0 or a >= n or b < 0 or b >= n:
            raise ValueError(f"invalid conflict pair: ({a}, {b})")
        if a == b:
            raise ValueError(f"self-conflict is invalid: ({a}, {b})")


def build_conflict_neighbors(n: int, conflicts: Iterable[Tuple[int, int]]) -> List[Set[int]]:
    """Convert conflict pair list into adjacency sets for fast feasibility checks."""
    neighbors: List[Set[int]] = [set() for _ in range(n)]
    for a, b in conflicts:
        neighbors[a].add(b)
        neighbors[b].add(a)
    return neighbors


def exact_dp_with_conflicts(
    costs: Sequence[int],
    values: Sequence[int],
    budget: int,
    conflicts: List[Tuple[int, int]],
) -> Tuple[int, List[int], int]:
    """
    Exact DP solver under conflict constraints.

    State definition:
    - i: current district index
    - remaining_budget: remaining budget
    - chosen_mask: bitmask of districts already selected among [0..i-1]

    Transition:
    - Skip district i.
    - Take district i only if:
      1) it fits in remaining budget,
      2) none of i's conflict neighbors are in chosen_mask.

    This remains exact because all legal take/skip combinations are explored.
    """
    validate_inputs(costs, values, conflicts)
    n = len(costs)
    neighbors = build_conflict_neighbors(n, conflicts)

    @lru_cache(maxsize=None)
    def dp(i: int, remaining_budget: int, chosen_mask: int) -> Tuple[int, int]:
        # Return (best_value_from_here, best_mask_additions_from_here).
        if i == n:
            return 0, 0

        best_value, best_additions = dp(i + 1, remaining_budget, chosen_mask)

        if costs[i] <= remaining_budget:
            conflict_found = any((chosen_mask >> nb) & 1 for nb in neighbors[i])
            if not conflict_found:
                take_value_rest, take_additions_rest = dp(
                    i + 1,
                    remaining_budget - costs[i],
                    chosen_mask | (1 << i),
                )
                take_value = values[i] + take_value_rest
                if take_value > best_value:
                    best_value = take_value
                    best_additions = take_additions_rest | (1 << i)

        return best_value, best_additions

    best_value, additions_mask = dp(0, budget, 0)
    selected = [i for i in range(n) if (additions_mask >> i) & 1]
    total_cost = sum(costs[i] for i in selected)
    return best_value, selected, total_cost


def greedy_with_conflicts(
    costs: Sequence[int],
    values: Sequence[int],
    budget: int,
    conflicts: List[Tuple[int, int]],
    score_fn: Callable[[int], float],
) -> Tuple[int, List[int], int]:
    """
    Greedy heuristic under conflict constraints.

    Steps:
    - Sort all districts by a rule-specific score.
    - For each candidate in order, select it iff:
      1) budget allows it,
      2) it does not conflict with any selected district.

    This is heuristic and may be suboptimal because early local choices can block
    globally better combinations.
    """
    validate_inputs(costs, values, conflicts)
    n = len(costs)
    neighbors = build_conflict_neighbors(n, conflicts)

    selected: Set[int] = set()
    remaining_budget = budget
    order = sorted(range(n), key=lambda i: score_fn(i), reverse=True)

    for item in order:
        if costs[item] > remaining_budget:
            continue
        if any(nb in selected for nb in neighbors[item]):
            continue
        selected.add(item)
        remaining_budget -= costs[item]

    selected_sorted = sorted(selected)
    total_value = sum(values[i] for i in selected_sorted)
    total_cost = sum(costs[i] for i in selected_sorted)
    return total_value, selected_sorted, total_cost


def ratio(values: Sequence[int], costs: Sequence[int], i: int) -> float:
    """Safe value/cost ratio helper."""
    return float("inf") if costs[i] == 0 else values[i] / costs[i]


def run_compare(cases: Sequence[TestCase]) -> None:
    """
    Run exact DP and all greedy strategies on each case.

    Printed summary includes:
    - DP best value
    - each greedy value
    - gap% = (DP - Greedy) / DP * 100, with safe handling when DP is zero
    """
    for case in cases:
        costs = case.costs
        values = case.values
        budget = case.budget
        conflicts = case.conflicts

        dp_value, dp_selected, dp_cost = exact_dp_with_conflicts(costs, values, budget, conflicts)

        greedy_strategies = {
            "highest_value": lambda i: float(values[i]),
            "lowest_cost": lambda i: float(-costs[i]),
            "highest_ratio": lambda i: ratio(values, costs, i),
        }

        print("=" * 90)
        print(f"Case: {case.name}")
        print(f"Budget={budget}")
        print(f"Costs={costs}")
        print(f"Values={values}")
        print(f"Conflicts={conflicts}")
        print("-" * 90)
        print(f"DP -> value={dp_value}, cost={dp_cost}, selected={dp_selected}")

        for strategy_name, strategy in greedy_strategies.items():
            g_value, g_selected, g_cost = greedy_with_conflicts(costs, values, budget, conflicts, strategy)
            gap = 0.0 if dp_value == 0 else ((dp_value - g_value) / dp_value) * 100.0
            print(
                f"Greedy[{strategy_name}] -> value={g_value}, cost={g_cost}, "
                f"selected={g_selected}, gap%={gap:.2f}"
            )


def build_test_cases() -> List[TestCase]:
    """
    Provide at least 5 test cases including a crafted greedy-failure case.

    Crafted failure intuition:
    - In `Greedy Failure (Conflicts)`, district 0 has very high value/cost and may be
      picked early by greedy. But district 0 conflicts with both districts 1 and 2.
    - The pair [1,2] together is better than choosing district 0, and DP finds it.
    """
    return [
        TestCase(
            name="Basic Conflicts",
            costs=[2, 3, 4, 5],
            values=[4, 5, 8, 9],
            budget=9,
            conflicts=[(1, 2)],
        ),
        TestCase(
            name="Sparse Conflicts",
            costs=[1, 2, 3, 4, 5],
            values=[2, 4, 4, 7, 10],
            budget=10,
            conflicts=[(0, 3), (2, 4)],
        ),
        TestCase(
            name="Budget Tight With Conflicts",
            costs=[4, 5, 6, 3],
            values=[7, 9, 10, 4],
            budget=9,
            conflicts=[(0, 1), (1, 2)],
        ),
        TestCase(
            name="Conflict Chain",
            costs=[2, 2, 2, 2, 2],
            values=[3, 3, 3, 3, 9],
            budget=6,
            conflicts=[(0, 1), (1, 2), (2, 3)],
        ),
        TestCase(
            name="Greedy Failure (Conflicts)",
            costs=[5, 5, 5, 2],
            values=[11, 8, 8, 1],
            budget=10,
            conflicts=[(0, 1), (0, 2)],
        ),
    ]


def main() -> None:
    """Entry point for compare mode."""
    cases = build_test_cases()
    run_compare(cases)


if __name__ == "__main__":
    main()
