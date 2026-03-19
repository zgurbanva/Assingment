# Genetic Algorithm Optimizer — Improvements & Parallelization

**Course:** Programming Technologies  
**Original file:** `Genetic Algorithm for Optimization of Continuous Functions.py`

---

## Files

| File | Purpose |
|------|---------|
| `Genetic Algorithm for Optimization of Continuous Functions.py` | Original submission (unchanged) |
| `GA_Improved.py` | Improved version — 25 bugs fixed, code restructured |
| `GA_Parallel.py` | Bonus: parallelised multi-run optimizer with CLI |
| `GA_Improved_backup.py` | Full pre-minimisation backup of GA_Improved.py |

---

## GA_Improved.py

### What Was Changed

#### A) Refactoring
- Replaced ad-hoc parameter variables with a `GAConfig` dataclass so all settings live in one validated object.
- Split the monolithic GA loop into small, single-responsibility methods (`_init_pop`, `_eval_pop`, `_select`, `_crossover`, `_mutate`, `_apply_elitism`), each one short enough to read at a glance.
- Moved all imports to the top of the file (no imports inside functions).
- Replaced wildcard `from tkinter import *` with explicit `import tkinter as tk`.
- Removed unused `import itertools`.

#### B) Bug Fixes
See the full bug register below. All 25 identified defects are corrected with inline `# BUG-XX` annotations.

#### C) Security
- Replaced bare `eval()` with `safe_eval()`: the expression is executed in an isolated namespace (`__builtins__: {}`) and a regex blocklist rejects keywords such as `import`, `exec`, `open`, and `__`. Any evaluation failure returns `-1e300` instead of raising or executing arbitrary code.

#### D) UI
- All tkinter widget updates happen exclusively on the main thread. The worker thread writes `(tag, data)` tuples to a `queue.Queue`; the GUI drains the queue with `root.after(_POLL_MS, self._poll)` polling.
- Config entry errors are shown via `tkinter.messagebox.showerror` rather than being silently ignored or crashing.
- `iconbitmap()` calls are wrapped in `try/except TclError` so the app starts correctly on macOS and Linux (not just Windows).
- Status text now uses `' | '` separators, e.g. `Iter 120 | Best f = 42.3 | x = [1.2, 3.4]`.

#### E) Functionality
- Dimension auto-detection uses `re.findall(r"x\[(\d+)\]", expr)` — supports any `x[i]` index, not just up to `x[9]`.
- `GAConfig.validate()` enforces `population_size >= 4`, `n_iterations >= 1`, `0 <= mutation_rate <= 1`, and `lower_bound < upper_bound`.
- Per-gene Gaussian mutation: each gene draws its own `random.gauss(0, std)` sample.
- Mutated genes are clamped to `[lower_bound, upper_bound]`.
- Crossover alpha is clipped to `[0, 1]` before use so offspring cannot escape bounds.
- Elite selection uses `np.argpartition` instead of `list.index()` to handle duplicate fitness values correctly.

### Bug Register (all 25)

| # | Severity | Location | Description | Fix |
|---|----------|----------|-------------|-----|
| 01 | CRITICAL | `mutation()` | `return` inside the individual loop → `NameError` | Moved `return children` outside the loop |
| 02 | CRITICAL | Population init | `randrange()` returns integers | Replaced with `random.uniform(lb, ub)` |
| 03 | HIGH | GA loop | `None`-array vs float comparison crashes numpy | Initialised `best_f` as `float(max(fits))` |
| 04 | MEDIUM | GA loop | `if i != 0` guard skips recording first improvement | Removed the guard; history appended unconditionally |
| 05 | LOW | `selection()` | Dead variable `temm` assigned but never used | Removed the dead assignment |
| 06 | LOW | Status label | Missing space → `"500000Alpha=0.5"` | Added `' \| '` separators in f-string |
| 07 | HIGH | Dim detection | `if/elif` chain capped at `x[9]` | Replaced with `re.findall(r"x\[(\d+)\]", expr)` |
| 08 | CRITICAL | `evaluate()` | Bare `eval()` — arbitrary code execution | `safe_eval()` with restricted namespace & blocklist |
| 09 | HIGH | Threading | Worker thread called tkinter directly | Queue + `root.after` polling pattern |
| 10 | MEDIUM | tkinter init | `iconbitmap()` raises `TclError` on macOS/Linux | Wrapped in `try/except TclError` |
| 11 | HIGH | Mutation | One `gauss()` sample reused for all genes | One `random.gauss(0, std)` sample per gene |
| 12 | LOW | Imports | `import itertools` never used | Removed |
| 13 | MEDIUM | Validation | No lower bound on `population_size` | `validate()` requires `>= 4` |
| 14 | MEDIUM | Validation | No check on `n_iterations` | `validate()` requires `>= 1` |
| 15 | MEDIUM | GA state | History lists created lazily | Initialised in `__init__` |
| 16 | LOW | Imports | Imports scattered inside functions | All imports moved to module top |
| 17 | LOW | Imports | `from tkinter import *` pollutes namespace | Explicit `import tkinter as tk` |
| 18 | HIGH | Mutation | Gene value not clamped after perturbation | `max(lb, min(ub, gene + delta))` |
| 19 | MEDIUM | `evaluate()` | No exception handling on bad expressions | `safe_eval()` returns `-1e300` on any error |
| 20 | MEDIUM | Selection / elite | `list.index()` wrong on duplicate fitnesses | `np.argmax` / `np.argpartition` |
| 21 | HIGH | `evaluate()` | Iterated a stale global instead of parameter | Method now iterates its `pop` argument |
| 22 | HIGH | Entry point | No `if __name__ == "__main__"` guard | Guard added |
| 23 | MEDIUM | UI config | Parse/validate errors silently ignored | `try/except` + `messagebox.showerror` |
| 24 | MEDIUM | Crossover | `alpha` not clipped → offspring can escape bounds | `np.clip(alpha, 0.0, 1.0)` before arithmetic |
| 25 | MEDIUM | GA state | Config values passed as loose args | All state held in `GAConfig` dataclass |

### How to Run

```bash
# activate virtual environment first
source .venv/bin/activate

# launch the GUI
python programming-technologies/GA_Improved.py
```

1. Enter or edit the function expression using `x[0]`, `x[1]`, … notation (e.g. `-(x[0]**2 + x[1]**2)`).
2. Adjust hyper-parameters (population size, iterations, bounds, mutation settings).
3. Click **Run** — a progress window opens showing live status.
4. When finished, click **Plot** to view the convergence curve.

### Requirements

```
Python >= 3.10
numpy
matplotlib
```

---

## GA_Parallel.py

### What It Does

`GA_Parallel.py` runs multiple independent GA trials at the same time using `multiprocessing.Pool`, then aggregates the results and reports which worker found the global best.

Key design points:

- **Why `multiprocessing` and not `threading`?**  
  Python's Global Interpreter Lock (GIL) prevents true CPU parallelism with threads for CPU-bound code. `multiprocessing` spawns separate OS processes, each with its own Python interpreter and GIL, achieving real parallelism on multi-core hardware.

- **`detect_cpu_cores()`** — calls `os.cpu_count()` with a fallback to `1`; this is used as the default number of workers when `--runs` is not specified.

- **`_worker_run(args)`** — a module-level (picklable) function required by `multiprocessing.Pool.map()`. Each worker receives its `GAConfig` and a worker index, uses `index + seed` as its random seed for reproducibility across restarts while keeping workers independent from each other.

- **`run_parallel_ga(config)`** — creates a `Pool(processes=min(n_runs, n_cores))` and maps `_worker_run` over the worker argument list. Results from all workers are collected, sorted by fitness, and the best is returned.

- **5 built-in benchmark functions** (select with `--benchmark N`):
  - `0` — Sphere (minimise, negate for GA)
  - `1` — Rastrigin
  - `2` — Rosenbrock  
  - `3` — Ackley
  - `4` — Schwefel (default used in demos)

### How to Run (CLI)

```bash
# list available benchmark functions
python programming-technologies/GA_Parallel.py --list-functions

# 4 parallel runs on the default Schwefel benchmark, 20 000 iterations each
python programming-technologies/GA_Parallel.py --runs 4 --iters 20000 --seed 7

# custom function with bounds
python programming-technologies/GA_Parallel.py \
  --func "-(x[0]**2 + x[1]**2)" \
  --runs 8 --iters 50000 --lb -5 --ub 5 --seed 42

# disable multiprocessing (sequential, useful for debugging)
python programming-technologies/GA_Parallel.py --runs 4 --no-parallel

# save results
python programming-technologies/GA_Parallel.py --runs 4 --save-json --save-csv
```

### CLI Reference

| Flag | Default | Description |
|------|---------|-------------|
| `--func EXPR` | — | Objective function expression |
| `--benchmark N` | — | Use built-in benchmark function N |
| `--runs N` | # CPU cores | Number of independent runs |
| `--iters N` | 100 000 | Max iterations per run |
| `--pop N` | 100 | Population size per run |
| `--lb F` | benchmark default | Lower bound override |
| `--ub F` | benchmark default | Upper bound override |
| `--seed N` | none | Base random seed |
| `--no-parallel` | off | Run sequentially (no multiprocessing) |
| `--save-json` | off | Write results to JSON file |
| `--save-csv` | off | Write per-worker summary to CSV |
| `--list-functions` | off | Print benchmarks and exit |

### Requirements

```
Python >= 3.10
numpy
matplotlib  (for convergence plots)
```
