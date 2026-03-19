"""
Assignment 2 - Emergency Aid Delivery (0/1)
Extension A: Dependencies (Prerequisites)

Problem summary:
- Each district consumes some budget (cost) and produces some benefit (value).
- We need to choose districts under budget B while maximizing total value.
- This file implements:
  1) An exact Dynamic Programming solver.
  2) Multiple Greedy heuristic solvers.
- Extension rule in this file:
  A district may require one or more prerequisite districts.

Design note for dependency enforcement:
- A district i can only be selected if every district in prerequisites[i] is also selected.
- We enforce this rule in BOTH DP and greedy:
  - DP checks prerequisites before taking a district in each state.
  - Greedy computes the full prerequisite closure before adding a candidate district.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Dict, List, Sequence, Set, Tuple


@dataclass(frozen=True)
class TestCase:
    """Container for a single test scenario."""

    name: str
    costs: List[int]
    values: List[int]
    budget: int
    prerequisites: Dict[int, List[int]]


def validate_inputs(costs: Sequence[int], values: Sequence[int], prerequisites: Dict[int, List[int]]) -> None:
    """Basic safety checks to avoid invalid test definitions."""
    if len(costs) != len(values):
        raise ValueError("costs and values must have same length")
    if any(c < 0 for c in costs):
        raise ValueError("costs must be non-negative")
    if any(v < 0 for v in values):
        raise ValueError("values must be non-negative")

    n = len(costs)
    for item, reqs in prerequisites.items():
        if item < 0 or item >= n:
            raise ValueError(f"invalid prerequisite key: {item}")
        for req in reqs:
            if req < 0 or req >= n:
                raise ValueError(f"invalid prerequisite target: {req}")
            if req == item:
                raise ValueError(f"district {item} cannot require itself")


def detect_cycle(prerequisites: Dict[int, List[int]], n: int) -> None:
    """Reject cyclic dependency graphs because they make selection logically impossible."""
    graph = {i: prerequisites.get(i, []) for i in range(n)}
    visiting = set()
    visited = set()

    def dfs(node: int) -> None:
        if node in visiting:
            raise ValueError("cyclic prerequisite relation detected")
        if node in visited:
            return

        visiting.add(node)
        for nxt in graph[node]:
            dfs(nxt)
        visiting.remove(node)
        visited.add(node)

    for i in range(n):
        if i not in visited:
            dfs(i)


def exact_dp_with_dependencies(
    costs: Sequence[int],
    values: Sequence[int],
    budget: int,
    prerequisites: Dict[int, List[int]],
) -> Tuple[int, List[int], int]:
    """
    Exact solver using DP + memoization.

    State definition:
    - i: current district index being considered (0..n)
    - remaining_budget: budget left
    - chosen_mask: bitmask of districts already chosen among [0..i-1]

    Why this is exact:
    - At each district, we branch on skip / take (when legal).
    - We explore all legal combinations under budget.
    - Memoization avoids recomputing identical subproblems.

    Returns:
    - best_value: optimal total value
    - selected: sorted list of selected district indices
    - total_cost: sum of selected district costs
    """
    validate_inputs(costs, values, prerequisites)
    n = len(costs)
    detect_cycle(prerequisites, n)

    @lru_cache(maxsize=None)
    def dp(i: int, remaining_budget: int, chosen_mask: int) -> Tuple[int, int]:
        # Return (best_value_from_here, best_mask_additions_from_here).
        if i == n:
            return 0, 0

        # Option 1: skip district i.
        best_value, best_additions = dp(i + 1, remaining_budget, chosen_mask)

        # Option 2: take district i only if budget and prerequisite constraints allow it.
        if costs[i] <= remaining_budget:
            reqs = prerequisites.get(i, [])
            prereqs_satisfied = all((chosen_mask >> req) & 1 for req in reqs)
            if prereqs_satisfied:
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


def prerequisite_closure(item: int, prerequisites: Dict[int, List[int]]) -> Set[int]:
    """Return all prerequisites needed by `item` (transitive closure), including the item itself."""
    closure: Set[int] = set()
    stack = [item]
    while stack:
        current = stack.pop()
        if current in closure:
            continue
        closure.add(current)
        for req in prerequisites.get(current, []):
            stack.append(req)
    return closure


def greedy_with_dependencies(
    costs: Sequence[int],
    values: Sequence[int],
    budget: int,
    prerequisites: Dict[int, List[int]],
    score_fn: Callable[[int], float],
) -> Tuple[int, List[int], int]:
    """
    Greedy heuristic with dependency awareness.

    Key rule:
    - When considering district i, we add i together with all still-missing prerequisites.
    - If that package fits remaining budget, we take it; otherwise, skip it.

    Important caveat:
    - This is heuristic: local score ordering can lock the algorithm into suboptimal choices.
    """
    validate_inputs(costs, values, prerequisites)
    n = len(costs)
    detect_cycle(prerequisites, n)

    selected: Set[int] = set()
    remaining_budget = budget

    order = sorted(range(n), key=lambda i: score_fn(i), reverse=True)

    for item in order:
        if item in selected:
            continue

        needed = prerequisite_closure(item, prerequisites) - selected
        package_cost = sum(costs[i] for i in needed)
        if package_cost <= remaining_budget:
            selected.update(needed)
            remaining_budget -= package_cost

    selected_sorted = sorted(selected)
    total_value = sum(values[i] for i in selected_sorted)
    total_cost = sum(costs[i] for i in selected_sorted)
    return total_value, selected_sorted, total_cost


def ratio(values: Sequence[int], costs: Sequence[int], i: int) -> float:
    """Safe value/cost ratio; free items get +inf to prioritize obvious gains."""
    return float("inf") if costs[i] == 0 else values[i] / costs[i]


def run_compare(cases: Sequence[TestCase]) -> None:
    """
    Run DP and all greedy strategies on each case and print gap summary.

    gap% formula:
    gap% = (DP - Greedy) / DP * 100
    If DP is zero, gap is defined as 0.0 to avoid division by zero.
    """
    for case in cases:
        costs = case.costs
        values = case.values
        budget = case.budget
        prerequisites = case.prerequisites

        dp_value, dp_selected, dp_cost = exact_dp_with_dependencies(costs, values, budget, prerequisites)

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
        print(f"Prerequisites={prerequisites}")
        print("-" * 90)
        print(f"DP -> value={dp_value}, cost={dp_cost}, selected={dp_selected}")

        for strategy_name, strategy in greedy_strategies.items():
            g_value, g_selected, g_cost = greedy_with_dependencies(costs, values, budget, prerequisites, strategy)
            gap = 0.0 if dp_value == 0 else ((dp_value - g_value) / dp_value) * 100.0
            print(
                f"Greedy[{strategy_name}] -> value={g_value}, cost={g_cost}, "
                f"selected={g_selected}, gap%={gap:.2f}"
            )


def build_test_cases() -> List[TestCase]:
    """
    Provide at least 5 test cases, including one crafted greedy failure case.

    Crafted failure intuition:
    - In case `Greedy Failure (Dependencies)`, district 4 has a high standalone score,
      but it requires district 0. Taking that package first consumes budget and blocks
      the better combination [1,2,3].
    - DP still finds the optimal feasible subset because it explores both take/skip branches.
    """
    return [
        TestCase(
            name="Simple Chain",
            costs=[2, 3, 4, 5],
            values=[3, 5, 6, 9],
            budget=9,
            prerequisites={2: [0], 3: [1]},
        ),
        TestCase(
            name="Two-Level Dependency",
            costs=[2, 2, 3, 6, 4],
            values=[2, 2, 6, 13, 7],
            budget=10,
            prerequisites={2: [0], 3: [2], 4: [1]},
        ),
        TestCase(
            name="Dense Prerequisites",
            costs=[1, 2, 2, 3, 4, 5],
            values=[1, 3, 4, 5, 8, 9],
            budget=10,
            prerequisites={3: [1], 4: [1, 2], 5: [0, 4]},
        ),
        TestCase(
            name="Tight Budget",
            costs=[3, 4, 5, 6],
            values=[4, 5, 10, 11],
            budget=7,
            prerequisites={2: [0], 3: [1]},
        ),
        TestCase(
            name="Greedy Failure (Dependencies)",
            costs=[3, 4, 4, 4, 5],
            values=[2, 7, 7, 7, 12],
            budget=12,
            prerequisites={4: [0]},
        ),
    ]


def main() -> None:
    """Entry point for compare mode."""
    cases = build_test_cases()
    run_compare(cases)


if __name__ == "__main__":
    main()
