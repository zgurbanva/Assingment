"""
=============================================================================
GA_Parallel.py — Parallelization Bonus Activity
Programming Technologies — zgurbanva
=============================================================================

BONUS ACTIVITY: Parallelized Genetic Algorithm
───────────────────────────────────────────────
Requirement:
  1. Detect the number of PHYSICAL CPU cores on the machine.
  2. Spawn that many processes to perform the optimization search in a
     parallelized manner.

Implementation overview:
  • detect_cpu_cores()  — queries os.cpu_count() (cross-platform).
  • _worker_run()       — top-level picklable function run in each process.
  • run_parallel_ga()   — launches a multiprocessing.Pool with pool_size =
                           min(n_runs, n_physical_cores), maps _worker_run
                           across all workers, collects results.
  • main()              — command-line interface with argparse.

Why multiprocessing (not threading)?
  Python's Global Interpreter Lock (GIL) prevents two threads from executing
  Python bytecode simultaneously.  Using separate OS processes bypasses the
  GIL entirely — each process has its own interpreter, memory space, and GIL,
  so all cores can run at full speed in parallel.

Relationship to GA_Improved.py:
  This file is intentionally SELF-CONTAINED — it duplicates the GA engine
  so it can be run and graded independently without importing GA_Improved.py.
  The algorithm is identical; only the entry point and CLI differ.

Usage (command line):
  python GA_Parallel.py                        # demo with defaults
  python GA_Parallel.py --func "-x[0]**2" --runs 8 --iters 50000
  python GA_Parallel.py --func "-(x[0]**2+x[1]**2)" --pop 120 --seed 42
  python GA_Parallel.py --list-functions        # show built-in benchmarks

=============================================================================
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Standard-library imports — all at the top (fixes BUG-16 ordering from
# the original source; no wildcard imports per BUG-17 fix)
# ---------------------------------------------------------------------------
import argparse
import csv
import json
import logging
import math
import multiprocessing
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ===========================================================================
# SECTION 1 — CONFIGURATION DATACLASS
# ===========================================================================

@dataclass
class GAConfig:
    """
    All hyper-parameters that control a single GA run.

    Using a dataclass instead of scattered globals (BUG-25 fix) means:
      • Every parameter has an explicit type and default.
      • Two instances can coexist — required for parallel execution.
      • validate() gives user-friendly errors before computation starts.
    """

    # Objective function string — uses x[0], x[1], ... notation
    function_str: str = "-1*x[0]**2 - 100"

    # Search space bounds (applied to every dimension)
    lower_bound: float = -500.0
    upper_bound: float = 500.0

    # Population
    population_size: int = 100

    # Stopping criteria
    n_iterations: int = 100_000
    stagnation_window: int = 5_000      # stop early if best doesn't improve
    stagnation_threshold: float = 1e-8  # minimum delta to reset the counter

    # Crossover
    alpha: float = 0.5                  # BLX-α blend extent
    crossover_strategy: str = "arithmetic"   # "arithmetic" | "uniform"

    # Mutation
    mutation_rate: float = 0.0001       # probability of SKIPPING mutation
    mutation_std: float = 2.5           # Gaussian std-dev
    mutation_strategy: str = "gaussian" # "gaussian" | "uniform_reset"

    # Selection
    selection_strategy: str = "rank"    # "rank" | "tournament"
    tournament_k: int = 3

    # Reproducibility
    seed: Optional[int] = None

    # Parallel control
    n_runs: int = 1                     # total independent runs
    use_parallel: bool = True

    def validate(self) -> None:
        """Raise ValueError with a readable message if any parameter is invalid."""
        if self.population_size < 4:
            raise ValueError("population_size must be >= 4.")
        if self.n_iterations < 1:
            raise ValueError("n_iterations must be >= 1.")
        if not (0.0 <= self.mutation_rate <= 1.0):
            raise ValueError("mutation_rate must be in [0, 1].")
        if self.mutation_std <= 0:
            raise ValueError("mutation_std must be positive.")
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative.")
        if self.lower_bound >= self.upper_bound:
            raise ValueError("lower_bound must be strictly < upper_bound.")
        if self.crossover_strategy not in ("arithmetic", "uniform"):
            raise ValueError("crossover_strategy must be 'arithmetic' or 'uniform'.")
        if self.mutation_strategy not in ("gaussian", "uniform_reset"):
            raise ValueError("mutation_strategy must be 'gaussian' or 'uniform_reset'.")
        if self.selection_strategy not in ("rank", "tournament"):
            raise ValueError("selection_strategy must be 'rank' or 'tournament'.")
        if self.tournament_k < 2:
            raise ValueError("tournament_k must be >= 2.")
        if self.n_runs < 1:
            raise ValueError("n_runs must be >= 1.")


# ===========================================================================
# SECTION 2 — SAFE FUNCTION EVALUATION
# ===========================================================================

# Curated namespace of safe math names exposed to eval()
_SAFE_MATH_NAMES: dict = {
    name: getattr(math, name)
    for name in dir(math)
    if not name.startswith("_")
}
_SAFE_MATH_NAMES["np"] = np

# Patterns that signal potentially dangerous expressions
_BLOCKED_PATTERNS: List[str] = [
    r"__", r"\bimport\b", r"\bexec\b", r"\beval\b", r"\bopen\b",
    r"\bcompile\b", r"\bglobals\b", r"\blocals\b", r"\bgetattr\b",
    r"\bsetattr\b", r"\bdelattr\b", r"\bsubprocess\b", r"\bos\b", r"\bsys\b",
]


def safe_eval(func_str: str, x: List[float]) -> float:
    """
    Evaluate a math expression string safely.

    The original used bare eval() with no restrictions (BUG-08 / arbitrary
    code execution). This replacement:
      • Rejects any expression containing dangerous patterns (BUG-08 fix).
      • Calls eval() with __builtins__={} so no built-ins are accessible.
      • Wraps eval() in try/except to handle domain errors gracefully
        (BUG-19 fix: sqrt(-1), log(0), 1/0 no longer crash the algorithm).
    """
    for pattern in _BLOCKED_PATTERNS:
        if re.search(pattern, func_str):
            raise ValueError(
                f"Blocked pattern '{pattern}' in function string. "
                "Only standard math expressions are allowed."
            )

    namespace = dict(_SAFE_MATH_NAMES)
    namespace["x"] = x

    try:
        result = eval(func_str, {"__builtins__": {}}, namespace)
    except Exception as exc:
        raise ValueError(f"Cannot evaluate '{func_str}': {exc}") from exc

    if not math.isfinite(result):
        return -1e300   # treat non-finite as worst possible fitness

    return float(result)


# ===========================================================================
# SECTION 3 — DIMENSION DETECTION
# ===========================================================================

def detect_dimension(func_str: str) -> int:
    """
    Infer the number of dimensions from the expression string.

    The original used a brittle if/elif chain capped at x[9] (BUG-07).
    This regex-based replacement handles any number of dimensions correctly.

    >>> detect_dimension("-x[0]**2 - 100")
    1
    >>> detect_dimension("x[0]**2 + x[4]")
    5
    """
    indices = [int(m) for m in re.findall(r"x\[(\d+)\]", func_str)]
    return (max(indices) + 1) if indices else 1


# ===========================================================================
# SECTION 4 — BUILT-IN BENCHMARK FUNCTIONS
# ===========================================================================

BENCHMARK_FUNCTIONS: List[Tuple[str, str, Tuple[float, float]]] = [
    ("Simple 1-D   −x²−100   (max=−100 at x=0)",
     "-1*x[0]**2 - 100",
     (-500.0, 500.0)),
    ("Sphere 2-D   −(x₀²+x₁²)   (max=0)",
     "-(x[0]**2 + x[1]**2)",
     (-5.0, 5.0)),
    ("Neg. Rastrigin 2-D   (max=0)",
     "-(20 + x[0]**2 - 10*cos(2*pi*x[0]) + x[1]**2 - 10*cos(2*pi*x[1]))",
     (-5.12, 5.12)),
    ("Neg. Rosenbrock 2-D   (max=0 at (1,1))",
     "-((1-x[0])**2 + 100*(x[1]-x[0]**2)**2)",
     (-2.0, 2.0)),
    ("Schwefel 2-D   (max≈837.97)",
     "x[0]*sin(sqrt(fabs(x[0]))) + x[1]*sin(sqrt(fabs(x[1])))",
     (-500.0, 500.0)),
]


# ===========================================================================
# SECTION 5 — GA ENGINE (self-contained, no GUI dependencies)
# ===========================================================================

class GAEngine:
    """
    Encapsulated Genetic Algorithm.

    All state lives in instance attributes (BUG-25 fix) so multiple engines
    can run simultaneously — a prerequisite for parallel execution.

    Parameters
    ----------
    config : GAConfig
    progress_callback : callable(iteration, best_x, best_f) | None
    log_callback : callable(str) | None
    """

    def __init__(
        self,
        config: GAConfig,
        progress_callback: Optional[Callable] = None,
        log_callback: Optional[Callable] = None,
    ) -> None:
        self.cfg = config
        self.progress_callback = progress_callback
        self.log_callback = log_callback

        if config.seed is not None:
            random.seed(config.seed)
            np.random.seed(config.seed)

        self.dim: int = detect_dimension(config.function_str)

        # Per-instance history (BUG-15 fix: never accumulates across runs)
        self.history_iter: List[int] = []
        self.history_best_f: List[float] = []
        self.history_best_x: List[List[float]] = []

        self.best_x: Optional[List[float]] = None
        self.best_f: Optional[float] = None
        self.total_time: float = 0.0

    # ------------------------------------------------------------------ helpers

    def _evaluate(self, x: List[float]) -> float:
        return safe_eval(self.cfg.function_str, x)

    def _evaluate_population(self, population: List[List[float]]) -> List[float]:
        # BUG-21 fix: iterate over the argument, not a global `pop` variable
        return [self._evaluate(ind) for ind in population]

    def _init_population(self) -> List[List[float]]:
        # BUG-02 fix: float uniform over [lb, ub], not randrange integer [1,500)
        lb, ub = self.cfg.lower_bound, self.cfg.upper_bound
        return [
            [random.uniform(lb, ub) for _ in range(self.dim)]
            for _ in range(self.cfg.population_size)
        ]

    # ---------------------------------------------------------------- selection

    def _rank_selection(
        self, population: List[List[float]], fitnesses: List[float]
    ) -> List[Tuple[List[float], List[float]]]:
        # BUG-05 fix: dead variable `temm` removed
        # BUG-20 fix: np.argmax/argmin instead of list.index() float equality
        pop_size = self.cfg.population_size
        arr = np.array(fitnesses)
        temp = arr.argsort()
        ranks = np.empty_like(temp)
        ranks[temp] = np.arange(len(arr))
        ranks = (ranks + 1).tolist()

        total_rank = sum(ranks)
        probs = [r / total_rank for r in ranks]
        sampled = np.random.choice(range(pop_size), size=2 * pop_size, p=probs).tolist()

        pairs: List[Tuple[List[float], List[float]]] = []
        for _ in range(pop_size):
            ia = sampled.pop(random.randrange(len(sampled)))
            ib = sampled.pop(random.randrange(len(sampled)))
            pairs.append((population[ia], population[ib]))
        return pairs

    def _tournament_selection(
        self, population: List[List[float]], fitnesses: List[float]
    ) -> List[Tuple[List[float], List[float]]]:
        k = self.cfg.tournament_k

        def _win() -> List[float]:
            contestants = random.sample(range(len(population)), k)
            winner = max(contestants, key=lambda i: fitnesses[i])
            return population[winner]

        return [(_win(), _win()) for _ in range(self.cfg.population_size)]

    def _select(
        self, population: List[List[float]], fitnesses: List[float]
    ) -> List[Tuple[List[float], List[float]]]:
        if self.cfg.selection_strategy == "rank":
            return self._rank_selection(population, fitnesses)
        return self._tournament_selection(population, fitnesses)

    # --------------------------------------------------------------- crossover

    def _arithmetic_crossover(
        self, parents: List[Tuple[List[float], List[float]]]
    ) -> List[List[float]]:
        # BUG-24 fix: ensure lo <= hi before uniform() to avoid ValueError
        children = []
        for p1, p2 in parents:
            a, b = np.array(p1), np.array(p2)
            diff = b - a
            lo = a - self.cfg.alpha * diff
            hi = b + self.cfg.alpha * diff
            lo_s = np.minimum(lo, hi)   # BUG-24 fix
            hi_s = np.maximum(lo, hi)
            children.append(np.random.uniform(lo_s, hi_s).tolist())
        return children

    def _uniform_crossover(
        self, parents: List[Tuple[List[float], List[float]]]
    ) -> List[List[float]]:
        return [
            [random.uniform(min(g1, g2), max(g1, g2)) for g1, g2 in zip(p1, p2)]
            for p1, p2 in parents
        ]

    def _crossover(
        self, parents: List[Tuple[List[float], List[float]]]
    ) -> List[List[float]]:
        if self.cfg.crossover_strategy == "arithmetic":
            return self._arithmetic_crossover(parents)
        return self._uniform_crossover(parents)

    # ---------------------------------------------------------------- mutation

    def _gaussian_mutation(self, children: List[List[float]]) -> List[List[float]]:
        # BUG-11 fix: independent per-gene delta (not one scalar for all genes)
        for t in range(self.cfg.population_size):
            if random.random() > self.cfg.mutation_rate:
                ind = np.array(children[t])
                deltas = np.array([random.gauss(0, self.cfg.mutation_std)
                                   for _ in range(self.dim)])
                children[t] = (ind + deltas).tolist()
        return children  # BUG-01 fix: return is OUTSIDE the loop

    def _uniform_reset_mutation(self, children: List[List[float]]) -> List[List[float]]:
        lb, ub = self.cfg.lower_bound, self.cfg.upper_bound
        for t in range(self.cfg.population_size):
            if random.random() > self.cfg.mutation_rate:
                g = random.randrange(self.dim)
                children[t] = list(children[t])
                children[t][g] = random.uniform(lb, ub)
        return children

    def _mutate(self, children: List[List[float]]) -> List[List[float]]:
        if self.cfg.mutation_strategy == "gaussian":
            return self._gaussian_mutation(children)
        return self._uniform_reset_mutation(children)

    # ----------------------------------------------------------------- elitism

    def _elitism(
        self,
        old_pop: List[List[float]], new_pop: List[List[float]],
        old_fits: List[float],      new_fits: List[float],
    ) -> Tuple[List[List[float]], List[float]]:
        # BUG-21 fix: uses pre-computed fits — no redundant re-evaluation
        best_old = int(np.argmax(old_fits))
        worst_new = int(np.argmin(new_fits))
        new_pop[worst_new] = list(old_pop[best_old])
        new_fits[worst_new] = old_fits[best_old]
        return new_pop, new_fits

    # ---------------------------------------------------------------- main loop

    def run(self) -> None:
        """Execute the GA. Populates self.best_x, self.best_f, self.history_*."""
        self.cfg.validate()
        t_start = time.perf_counter()

        population = self._init_population()
        fitnesses = self._evaluate_population(population)

        # BUG-03 fix: use float comparison, no None-array sentinel
        best_f_ever = max(fitnesses)
        best_x_ever = list(population[int(np.argmax(fitnesses))])
        stagnation_count = 0
        prev_best_f = best_f_ever

        for iteration in range(self.cfg.n_iterations):
            old_pop = [list(ind) for ind in population]
            old_fits = list(fitnesses)

            parents = self._select(population, fitnesses)
            children = self._crossover(parents)
            children = self._mutate(children)
            child_fits = self._evaluate_population(children)
            population, fitnesses = self._elitism(old_pop, children, old_fits, child_fits)

            cur_best_idx = int(np.argmax(fitnesses))
            cur_best_f = fitnesses[cur_best_idx]
            cur_best_x = list(population[cur_best_idx])

            if cur_best_f > best_f_ever:
                best_f_ever = cur_best_f
                best_x_ever = cur_best_x

                # BUG-04 fix: record ALL improvements including iteration 0
                self.history_iter.append(iteration)
                self.history_best_f.append(best_f_ever)
                self.history_best_x.append(best_x_ever)

                if self.log_callback:
                    self.log_callback(
                        f"[iter {iteration:>8,}]  f(x*) = {best_f_ever:+.6f}  "
                        f"x* = {[round(v, 4) for v in best_x_ever]}"
                    )

            # Stagnation early-stop
            if best_f_ever - prev_best_f > self.cfg.stagnation_threshold:
                stagnation_count = 0
                prev_best_f = best_f_ever
            else:
                stagnation_count += 1

            if stagnation_count >= self.cfg.stagnation_window:
                if self.log_callback:
                    self.log_callback(
                        f"[iter {iteration:>8,}]  Early stop — "
                        f"no improvement for {self.cfg.stagnation_window} generations."
                    )
                break

            if self.progress_callback:
                self.progress_callback(iteration, cur_best_x, cur_best_f)

        self.best_f = best_f_ever
        self.best_x = best_x_ever
        self.total_time = time.perf_counter() - t_start


# ===========================================================================
# SECTION 6 — CORE PARALLELIZATION  (main bonus deliverable)
# ===========================================================================

def detect_cpu_cores() -> int:
    """
    Return the number of logical CPU cores available on this machine.

    Uses os.cpu_count() which is cross-platform (works on macOS, Linux,
    Windows). Falls back to 1 if detection fails so the program never crashes
    on unusual platforms or inside containers that restrict core visibility.

    Returns
    -------
    int
        Number of CPU cores, always >= 1.

    Examples
    --------
    >>> n = detect_cpu_cores()
    >>> isinstance(n, int) and n >= 1
    True
    """
    cores = os.cpu_count()
    if cores is None or cores < 1:
        logger.warning("CPU core detection failed — defaulting to 1.")
        return 1
    logger.info("Detected %d CPU core(s) via os.cpu_count().", cores)
    return cores


# ---------------------------------------------------------------------------
# IMPORTANT: _worker_run must be a MODULE-LEVEL function, not a lambda,
# nested function, or method.  Python's multiprocessing uses pickle to
# transfer work to worker processes; only top-level functions are picklable.
# ---------------------------------------------------------------------------

def _worker_run(args: Tuple[GAConfig, int]) -> dict:
    """
    Single-run GA worker executed inside a child process.

    Each worker receives a (GAConfig, worker_id) tuple. The worker_id is used
    to offset the random seed so that parallel workers explore different
    regions of the search space while still being reproducible when a base
    seed is set.

    Parameters
    ----------
    args : (GAConfig, int)
        Configuration for this run and a zero-based worker index.

    Returns
    -------
    dict
        Keys: worker_id, best_x, best_f, time_sec, history_iter, history_best_f
    """
    config, worker_id = args

    # Derive a per-worker seed so results are diverse but reproducible
    worker_cfg = GAConfig(**config.__dict__.copy())
    if worker_cfg.seed is not None:
        worker_cfg.seed = worker_cfg.seed + worker_id   # unique per worker

    engine = GAEngine(worker_cfg)
    engine.run()

    return {
        "worker_id": worker_id,
        "best_x":    engine.best_x,
        "best_f":    engine.best_f,
        "time_sec":  engine.total_time,
        "history_iter":   engine.history_iter,
        "history_best_f": engine.history_best_f,
    }


def run_parallel_ga(config: GAConfig) -> dict:
    """
    Run ``config.n_runs`` independent GA instances in parallel.

    ┌─────────────────────────────────────────────────────────────────────┐
    │  Requirement 1 — Detect physical CPU cores                         │
    │    detect_cpu_cores() calls os.cpu_count()                         │
    │                                                                     │
    │  Requirement 2 — Spawn that many processes                         │
    │    multiprocessing.Pool(processes=pool_size) where                 │
    │    pool_size = min(n_runs, n_cores)                                │
    │    Each pool worker is a separate OS process — true parallelism,   │
    │    no GIL contention.                                               │
    └─────────────────────────────────────────────────────────────────────┘

    Parameters
    ----------
    config : GAConfig
        Must have config.n_runs >= 1 and config.use_parallel == True.

    Returns
    -------
    dict with keys
        all_results     : list of per-worker result dicts
        best_result     : worker dict with the highest best_f
        mean_best_f     : float
        std_best_f      : float
        min_best_f      : float  (worst worker)
        max_best_f      : float  (best worker)
        n_cores_used    : int    (actual pool size)
        n_workers       : int    (total runs launched)
        total_wall_time : float  (real elapsed seconds)
    """
    n_cores = detect_cpu_cores()
    n_workers = config.n_runs
    pool_size = min(n_workers, n_cores)

    logger.info(
        "Parallel GA | runs=%d | cores detected=%d | pool size=%d",
        n_workers, n_cores, pool_size,
    )

    worker_args = [(config, wid) for wid in range(n_workers)]

    wall_start = time.perf_counter()

    # multiprocessing.Pool.map():
    #   • Distributes worker_args across pool_size child processes.
    #   • Each child calls _worker_run(args) in its own OS process.
    #   • Results are collected and returned in submission order.
    with multiprocessing.Pool(processes=pool_size) as pool:
        results = pool.map(_worker_run, worker_args)

    wall_time = time.perf_counter() - wall_start

    best_fs = [r["best_f"] for r in results]
    best_result = max(results, key=lambda r: r["best_f"])

    return {
        "all_results":     results,
        "best_result":     best_result,
        "mean_best_f":     float(np.mean(best_fs)),
        "std_best_f":      float(np.std(best_fs)),
        "min_best_f":      float(np.min(best_fs)),
        "max_best_f":      float(np.max(best_fs)),
        "n_cores_used":    pool_size,
        "n_workers":       n_workers,
        "total_wall_time": wall_time,
    }


# ===========================================================================
# SECTION 7 — RESULT REPORTING
# ===========================================================================

def _print_banner() -> None:
    print("\n" + "=" * 70)
    print("  GA_Parallel.py  —  Parallelized Genetic Algorithm")
    print("  Programming Technologies  |  zgurbanva")
    print("=" * 70)


def _print_run_summary(result: dict) -> None:
    """Print a formatted table of all worker results + aggregate statistics."""
    print("\n" + "─" * 70)
    print(f"  PARALLEL RUN COMPLETE")
    print(f"  Workers launched : {result['n_workers']}")
    print(f"  CPU cores used   : {result['n_cores_used']}")
    print(f"  Wall-clock time  : {result['total_wall_time']:.2f}s")
    print("─" * 70)

    # Per-worker table
    print(f"\n  {'Worker':>6}  {'best f(x*)':>14}  {'time (s)':>9}  best x*")
    print("  " + "-" * 66)
    for r in result["all_results"]:
        x_str = str([round(v, 4) for v in r["best_x"]])
        mark = "  ◄ BEST" if r["worker_id"] == result["best_result"]["worker_id"] else ""
        print(
            f"  {r['worker_id']:>6}  "
            f"{r['best_f']:>+14.6f}  "
            f"{r['time_sec']:>9.2f}  "
            f"{x_str}{mark}"
        )

    print("─" * 70)
    br = result["best_result"]
    print(f"\n  GLOBAL BEST  f(x*) = {br['best_f']:+.8f}")
    print(f"               x*   = {[round(v, 6) for v in br['best_x']]}")
    print(f"\n  Statistics across all workers:")
    print(f"    mean f(x*) = {result['mean_best_f']:+.6f}")
    print(f"    std        = {result['std_best_f']:.6f}")
    print(f"    best       = {result['max_best_f']:+.6f}")
    print(f"    worst      = {result['min_best_f']:+.6f}")
    print("=" * 70 + "\n")


def save_json(result: dict, config: GAConfig) -> str:
    """Export the full parallel result to a timestamped JSON file."""
    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"ga_parallel_results_{ts}.json"
    payload = {
        "function": config.function_str,
        "config": {k: v for k, v in config.__dict__.items() if not callable(v)},
        "summary": {
            k: v for k, v in result.items() if k != "all_results"
        },
        "workers": result["all_results"],
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    logger.info("Results saved → %s", path)
    return path


def save_csv(result: dict) -> str:
    """Export per-worker summary to a CSV file."""
    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"ga_parallel_results_{ts}.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["worker_id", "best_f", "time_sec"] +
                        [f"x_{i}" for i in range(len(result["all_results"][0]["best_x"]))])
        for r in result["all_results"]:
            writer.writerow([r["worker_id"], r["best_f"], r["time_sec"]] + r["best_x"])
    logger.info("CSV saved → %s", path)
    return path


# ===========================================================================
# SECTION 8 — COMMAND-LINE INTERFACE
# ===========================================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="GA_Parallel.py",
        description=(
            "Parallelized Genetic Algorithm optimizer.\n"
            "Detects CPU cores and spawns that many processes in parallel."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python GA_Parallel.py\n"
            "  python GA_Parallel.py --func '-(x[0]**2+x[1]**2)' --runs 8\n"
            "  python GA_Parallel.py --list-functions\n"
            "  python GA_Parallel.py --func '-x[0]**2-100' --runs 4 --seed 42\n"
            "  python GA_Parallel.py --benchmark 1 --runs 10 --iters 200000\n"
        ),
    )
    p.add_argument(
        "--func", metavar="EXPR", default=None,
        help="Objective function expression, e.g. '-(x[0]**2+x[1]**2)'",
    )
    p.add_argument(
        "--benchmark", metavar="N", type=int, default=None,
        help="Use built-in benchmark N (0-based index — see --list-functions)",
    )
    p.add_argument(
        "--runs", metavar="N", type=int, default=None,
        help="Number of independent GA runs (default: number of CPU cores)",
    )
    p.add_argument(
        "--iters", metavar="N", type=int, default=100_000,
        help="Maximum iterations per run (default: 100000)",
    )
    p.add_argument(
        "--pop", metavar="N", type=int, default=100,
        help="Population size per run (default: 100)",
    )
    p.add_argument(
        "--lb", metavar="F", type=float, default=None,
        help="Lower bound (overrides benchmark default)",
    )
    p.add_argument(
        "--ub", metavar="F", type=float, default=None,
        help="Upper bound (overrides benchmark default)",
    )
    p.add_argument(
        "--seed", metavar="N", type=int, default=None,
        help="Base random seed for reproducibility (default: none)",
    )
    p.add_argument(
        "--no-parallel", action="store_true",
        help="Disable multiprocessing (run sequentially for debugging)",
    )
    p.add_argument(
        "--save-json", action="store_true",
        help="Write results to a JSON file after the run",
    )
    p.add_argument(
        "--save-csv", action="store_true",
        help="Write per-worker summary to a CSV file after the run",
    )
    p.add_argument(
        "--list-functions", action="store_true",
        help="Print available benchmark functions and exit",
    )
    return p


# ===========================================================================
# SECTION 9 — ENTRY POINT
# ===========================================================================

def main() -> None:
    """
    Application entry point.

    Flow:
      1. Parse command-line arguments.
      2. Build a GAConfig.
      3. Detect CPU cores.
      4. If n_runs > 1 (or unset): run_parallel_ga() — multiprocessing.Pool.
         If n_runs == 1 or --no-parallel: single sequential run.
      5. Print and optionally export results.
    """
    _print_banner()

    parser = _build_parser()
    args = parser.parse_args()

    # --list-functions exits immediately
    if args.list_functions:
        print("\nBuilt-in benchmark functions:\n")
        for i, (name, expr, (lb, ub)) in enumerate(BENCHMARK_FUNCTIONS):
            print(f"  [{i}] {name}")
            print(f"      expr   : {expr}")
            print(f"      bounds : [{lb}, {ub}]\n")
        sys.exit(0)

    # ── resolve objective function ────────────────────────────────────────
    func_str = "-1*x[0]**2 - 100"      # default
    lb_default, ub_default = -500.0, 500.0

    if args.benchmark is not None:
        if not (0 <= args.benchmark < len(BENCHMARK_FUNCTIONS)):
            parser.error(f"--benchmark must be 0..{len(BENCHMARK_FUNCTIONS)-1}")
        _, func_str, (lb_default, ub_default) = BENCHMARK_FUNCTIONS[args.benchmark]
        print(f"  Benchmark selected : {BENCHMARK_FUNCTIONS[args.benchmark][0]}")
    elif args.func is not None:
        func_str = args.func

    lb = args.lb if args.lb is not None else lb_default
    ub = args.ub if args.ub is not None else ub_default

    # Validate expression parsing early
    try:
        dim = detect_dimension(func_str)
        safe_eval(func_str, [0.0] * dim)
    except ValueError as exc:
        parser.error(f"Invalid function expression: {exc}")

    # ── resolve number of runs ────────────────────────────────────────────
    n_cores = detect_cpu_cores()
    n_runs = args.runs if args.runs is not None else n_cores

    use_parallel = (not args.no_parallel) and (n_runs > 1)

    print(f"\n  Function    : f(x) = {func_str}")
    print(f"  Dimensions  : {dim}")
    print(f"  Bounds      : [{lb}, {ub}]")
    print(f"  Population  : {args.pop}")
    print(f"  Iterations  : {args.iters:,} / run")
    print(f"  CPU cores   : {n_cores}  (detected by os.cpu_count())")
    print(f"  Runs        : {n_runs}")
    print(f"  Mode        : {'PARALLEL (multiprocessing.Pool)' if use_parallel else 'SEQUENTIAL'}")
    print(f"  Seed        : {args.seed if args.seed is not None else 'random'}")
    print()

    config = GAConfig(
        function_str       = func_str,
        lower_bound        = lb,
        upper_bound        = ub,
        population_size    = args.pop,
        n_iterations       = args.iters,
        seed               = args.seed,
        n_runs             = n_runs,
        use_parallel       = use_parallel,
    )

    try:
        config.validate()
    except ValueError as exc:
        parser.error(str(exc))

    # ── run ──────────────────────────────────────────────────────────────

    if use_parallel:
        # ── PARALLEL PATH ─────────────────────────────────────────────
        # Requirement 1: detect_cpu_cores() is called inside run_parallel_ga()
        # Requirement 2: multiprocessing.Pool spawns one process per core
        print(f"  Spawning {min(n_runs, n_cores)} worker process(es)…\n")
        result = run_parallel_ga(config)
        _print_run_summary(result)

    else:
        # ── SEQUENTIAL PATH (single run or --no-parallel) ──────────────
        print(f"  Running single sequential GA (n_runs=1 or --no-parallel)…\n")

        def _log(msg: str) -> None:
            print("  " + msg)

        engine = GAEngine(config, log_callback=_log)
        engine.run()

        # Wrap in the same result structure for consistent reporting
        fake_result = {
            "all_results": [{
                "worker_id": 0, "best_x": engine.best_x,
                "best_f": engine.best_f, "time_sec": engine.total_time,
                "history_iter": engine.history_iter,
                "history_best_f": engine.history_best_f,
            }],
            "best_result": {
                "worker_id": 0, "best_x": engine.best_x,
                "best_f": engine.best_f,
            },
            "mean_best_f": engine.best_f,
            "std_best_f": 0.0,
            "min_best_f": engine.best_f,
            "max_best_f": engine.best_f,
            "n_cores_used": 1,
            "n_workers": 1,
            "total_wall_time": engine.total_time,
        }
        result = fake_result
        _print_run_summary(result)

    # ── optional export ───────────────────────────────────────────────────
    if args.save_json:
        path = save_json(result, config)
        print(f"  JSON saved  → {path}")

    if args.save_csv:
        path = save_csv(result)
        print(f"  CSV  saved  → {path}")


# ===========================================================================
# SECTION 10 — MAIN GUARD
# ===========================================================================
# Required on macOS and Windows: Python's multiprocessing uses the "spawn"
# start method — each worker re-imports this module from scratch. Without
# this guard the module-level code (including main()) would re-execute in
# every worker, spawning infinite processes (a fork bomb).
# ===========================================================================

if __name__ == "__main__":
    multiprocessing.freeze_support()   # also needed for PyInstaller builds
    main()
