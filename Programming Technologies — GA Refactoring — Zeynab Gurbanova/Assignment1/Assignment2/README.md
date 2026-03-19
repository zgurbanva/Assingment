# Assignment2 - Emergency Aid Optimization (0/1 Knapsack Variants)

This folder implements the emergency aid district selection problem using:
- Dynamic Programming (exact optimization)
- Greedy heuristics (approximate optimization)

The implementation is split into two files so each extension is clearly demonstrated and easy to grade.

## Folder Contents

1. `dependencies.py`
- Extension A: Dependencies (Prerequisites)
- Example: district 8 requires district 3
- Includes:
  - exact DP solver
  - greedy solver with multiple strategies
  - compare mode over 5 test cases
  - crafted greedy-failure test case

2. `conflicts.py`
- Extension B: Conflicts (Mutual Exclusion)
- Example: district 2 conflicts with district 5
- Includes:
  - exact DP solver
  - greedy solver with multiple strategies
  - compare mode over 5 test cases
  - crafted greedy-failure test case

---

## Problem Definition

Input:
- `cost[i]`: budget needed to serve district `i`
- `value[i]`: benefit gained if district `i` is served
- `B`: total budget

Goal:
- select a subset of districts such that total cost <= `B`
- maximize total value

This is a 0/1 knapsack-style problem (each district can be selected at most once).

---

## File 1: `dependencies.py`

### What this file solves
This file solves the base knapsack problem with prerequisite constraints:
- A district can be chosen only if all its required districts are also chosen.

### Core components

1. `TestCase` dataclass
- Stores one experiment: name, costs, values, budget, prerequisite mapping.

2. `validate_inputs(...)`
- Checks data consistency and index validity.
- Ensures no self-dependency and valid lengths.

3. `detect_cycle(...)`
- Detects cycles in dependency graph.
- Important because cyclic prerequisites are logically infeasible.

4. `exact_dp_with_dependencies(...)`
- Exact DP with memoization (`lru_cache`).
- DP state:
  - current index `i`
  - remaining budget
  - selected bitmask
- Transition:
  - skip item
  - take item only if:
    - budget is enough
    - all prerequisites are already selected
- Returns:
  - optimal value
  - selected districts
  - total used cost

5. `prerequisite_closure(...)`
- Computes transitive prerequisite set for a candidate district.
- Used by greedy to include missing required districts.

6. `greedy_with_dependencies(...)`
- Greedy strategy runner with dependency enforcement.
- For candidate district `i`:
  - compute closure package (i + all needed prerequisites not yet selected)
  - add package only if it fits remaining budget
- Returns:
  - achieved value
  - selected districts
  - used cost

7. Greedy scoring rules
- Highest value first
- Lowest cost first
- Highest value/cost ratio first

8. `run_compare(...)`
- Runs DP and all greedy rules on each test case.
- Prints summary with gap metric:
  - `gap% = (DP - Greedy) / DP * 100`
  - safe handling when DP is 0.

9. `build_test_cases(...)`
- Provides 5 cases including a crafted greedy-failure case.

### Why greedy can fail in this file
Greedy may choose a high-local-score district that requires extra prerequisite cost, consuming budget and blocking a better combination. DP still finds the global optimum by exploring all valid branches.

---

## File 2: `conflicts.py`

### What this file solves
This file solves knapsack with mutual exclusion constraints:
- Some district pairs cannot be selected together.

### Core components

1. `TestCase` dataclass
- Stores one experiment: name, costs, values, budget, conflict pairs.

2. `validate_inputs(...)`
- Validates lengths, non-negative values, pair indices, and no self-conflict.

3. `build_conflict_neighbors(...)`
- Converts conflict pair list into adjacency sets for fast checks.

4. `exact_dp_with_conflicts(...)`
- Exact DP with memoization.
- DP state:
  - current index `i`
  - remaining budget
  - selected bitmask
- Transition:
  - skip item
  - take item only if:
    - budget is enough
    - no conflicting selected district exists
- Returns optimal value, selected districts, total cost.

5. `greedy_with_conflicts(...)`
- Sorts districts by a score rule.
- Adds a district only if:
  - budget allows
  - no conflict with already selected districts

6. Greedy scoring rules
- Highest value first
- Lowest cost first
- Highest value/cost ratio first

7. `run_compare(...)`
- Same summary style as dependencies file.
- Reports DP value, each greedy value, and gap percentage.

8. `build_test_cases(...)`
- Provides 5 cases including a crafted greedy-failure case.

### Why greedy can fail in this file
Greedy can pick a very attractive district that conflicts with two medium districts whose combined value is better. DP finds the better global combination.

---

## Algorithmic Notes (for report quality)

### Dynamic Programming
- Strength: guarantees optimal result among all feasible subsets.
- Cost: larger state space than greedy.
- Suitable as the reference baseline for comparison.

### Greedy Heuristics
- Strength: fast and simple.
- Limitation: no global optimality guarantee.
- Best used for quick approximations or large-scale scenarios where exact DP may be costly.

---

## Time Complexity (high-level)

Let `N` be number of districts and `B` budget.

- DP versions (with selected mask in state): exponential in worst case due to combinational state growth, but memoization reduces repeated work significantly in practice.
- Greedy versions: dominated by sorting, typically `O(N log N)`, plus constraint checks.

---

## How to Run

From Assignment2 directory:

```bash
python dependencies.py
python conflicts.py
```

Each command prints per-case comparison tables.

---

## Output Interpretation

For each test case, output includes:
- case metadata (budget, costs, values, constraints)
- DP result: value, cost, selected districts
- greedy results for each strategy
- `gap%` from DP baseline

Interpretation:
- smaller gap = better greedy quality
- gap = 0% means greedy matched optimal DP on that case

---

## Checklist Against Assignment Requirements

- Dynamic programming exact solver: Yes (both files)
- Returns best value + selected districts: Yes
- Greedy with at least 2 strategies: Yes (3 strategies)
- Greedy returns value + selected districts + cost: Yes
- Extension logic enforced in DP and greedy: Yes
  - `dependencies.py` for prerequisites
  - `conflicts.py` for mutual exclusion
- Compare mode with at least 5 test cases: Yes
- Gap metric included: Yes
- Crafted greedy failure case included and explained: Yes
- Extensive comments in code: Yes

---

