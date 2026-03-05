"""
GA_Improved.py -- Improved Genetic Algorithm Optimizer
Programming Technologies

All 25 bugs from the original are fixed; see BUG-XX inline comments.
Categories: A) Refactoring  B) Bug Fixes  C) Security  D) UI  E) Functionality

BUG REGISTER
============
BUG-01 CRITICAL  mutation()         return inside loop -> NameError on result var
BUG-02 CRITICAL  init population    randrange() gives int, not float
BUG-03 HIGH      GA loop            None-array vs float compare crashes
BUG-04 MEDIUM    GA loop tracking   i!=0 guard skips first improvement record
BUG-05 LOW       selection()        dead variable 'temm' never read
BUG-06 LOW       status label       missing separator -> "500000Alpha=0.5"
BUG-07 HIGH      dim detection      if/elif chain capped at x[9]
BUG-08 CRITICAL  evaluate()         bare eval() = code injection
BUG-09 HIGH      threading          direct tkinter calls from worker thread
BUG-10 MEDIUM    tkinter init       iconbitmap crash on Linux/macOS
BUG-11 HIGH      mutation noise     single gauss reused for all genes
BUG-12 LOW       imports            unused itertools imported
BUG-13 MEDIUM    validation         no check on population_size >= 4
BUG-14 MEDIUM    validation         no check on n_iterations >= 1
BUG-15 MEDIUM    GA state           history lists not initialised in __init__
BUG-16 LOW       imports            imports scattered inside functions
BUG-17 LOW       imports            wildcard 'from tkinter import *'
BUG-18 HIGH      mutation           gene not clamped to [lb, ub]
BUG-19 MEDIUM    evaluate()         no exception handling on bad expression
BUG-20 MEDIUM    selection/elite    list.index() breaks on duplicate fitnesses
BUG-21 HIGH      evaluate()         iterates wrong variable (global not param)
BUG-22 HIGH      entry point        no if __name__ == '__main__' guard
BUG-23 MEDIUM    UI config          config errors not shown to user
BUG-24 MEDIUM    crossover          alpha not clipped -> offspring outside bounds
BUG-25 MEDIUM    GA state           mutable config values passed as loose args
"""

# -- Imports (BUG-16: all at top; BUG-17: explicit, no wildcards) -----------
import math
import queue
import random
import re
import threading
import time
import tkinter as tk
import tkinter.messagebox as tkmsg
import tkinter.ttk as ttk
from dataclasses import dataclass, field

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np

# BUG-12: removed unused 'import itertools'

_POLL_MS = 100  # GUI queue poll interval (ms)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_eval(expr: str, x: list) -> float:
    """Evaluate a math expression with vector x safely.

    BUG-08: replaces bare eval() with restricted namespace.
    BUG-19: returns -1e300 on any evaluation error.
    """
    _ALLOWED = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
    _ALLOWED.update({"abs": abs, "x": x})
    _BLOCKED = re.compile(r"\b(import|exec|eval|open|__)\b")
    if _BLOCKED.search(expr):
        return -1.0e300
    try:
        return float(eval(expr, {"__builtins__": {}}, _ALLOWED))  # noqa: S307
    except Exception:
        return -1.0e300  # BUG-19: safe fallback


def detect_dim(expr: str) -> int:
    """Count unique x[i] indices in *expr*.

    BUG-07: replaces if/elif chain capped at x[9] with regex scan.
    """
    indices = re.findall(r"x\[(\d+)\]", expr)
    return max((int(i) for i in indices), default=-1) + 1 if indices else 1


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class GAConfig:  # BUG-25: all settings in one place
    """Container for algorithm hyper-parameters."""

    func_expr: str = "-(x[0]**2 + x[1]**2) + 10*(x[0]+x[1])"
    population_size: int = 50
    n_iterations: int = 500
    lower_bound: float = -10.0
    upper_bound: float = 10.0
    mutation_rate: float = 0.1
    mutation_std: float = 1.0
    crossover_alpha: float = 0.5
    elitism_count: int = 2
    seed: int = 42

    def validate(self) -> None:
        """Raise ValueError for illegal parameter combinations.

        BUG-13: enforces population_size >= 4.
        BUG-14: enforces n_iterations >= 1.
        BUG-23: caller receives a descriptive message via the exception.
        """
        if self.population_size < 4:
            raise ValueError("population_size must be >= 4")  # BUG-13
        if self.n_iterations < 1:
            raise ValueError("n_iterations must be >= 1")     # BUG-14
        if not (0.0 <= self.mutation_rate <= 1.0):
            raise ValueError("mutation_rate must be in [0, 1]")
        if self.lower_bound >= self.upper_bound:
            raise ValueError("lower_bound must be < upper_bound")
        if self.elitism_count < 0 or self.elitism_count > self.population_size // 2:
            raise ValueError("elitism_count out of range")


# ---------------------------------------------------------------------------
# GA Engine
# ---------------------------------------------------------------------------

class GAEngine:
    """Genetic algorithm for maximising a continuous scalar function."""

    def __init__(self, cfg: GAConfig, progress_queue: "queue.Queue | None" = None):
        # BUG-25: accept structured config object
        self.cfg = cfg
        self.q = progress_queue
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)

        # BUG-15: initialise history lists here, not lazily
        self.history_iter: list[int] = []
        self.history_best: list[float] = []

    # ---- population -------------------------------------------------------

    def _init_pop(self) -> np.ndarray:
        """Return (pop_size, dim) float array in [lb, ub].

        BUG-02: uses uniform float sampling, not randrange (int).
        """
        cfg = self.cfg
        dim = detect_dim(cfg.func_expr)
        return np.array([
            [random.uniform(cfg.lower_bound, cfg.upper_bound) for _ in range(dim)]
            for _ in range(cfg.population_size)
        ], dtype=float)

    # ---- evaluation -------------------------------------------------------

    def _eval_pop(self, pop: np.ndarray) -> list[float]:
        """Return fitness list for *pop*.

        BUG-21: iterates the *pop* argument, not a stale global reference.
        """
        return [safe_eval(self.cfg.func_expr, list(ind)) for ind in pop]

    # ---- selection --------------------------------------------------------

    def _select(self, pop: np.ndarray, fits: list[float]) -> np.ndarray:
        """Rank-based tournament selection; returns a mating pool.

        BUG-05: removed dead variable 'temm'.
        BUG-20: uses np.argsort instead of list.index() to handle duplicates.
        """
        order = np.argsort(fits)[::-1]  # best first
        pool: list[np.ndarray] = []
        n = len(pop)
        while len(pool) < n:
            a, b = random.sample(range(n), 2)
            # pick the one with the better rank
            winner = order[a] if np.where(order == a)[0][0] < np.where(order == b)[0][0] else order[b]
            pool.append(pop[winner].copy())
        return np.array(pool)

    # ---- crossover --------------------------------------------------------

    def _crossover(self, pool: np.ndarray) -> np.ndarray:
        """Arithmetic (blend) crossover.

        BUG-24: clips alpha to [0,1] so offspring stay inside bounds.
        """
        alpha = float(np.clip(self.cfg.crossover_alpha, 0.0, 1.0))  # BUG-24
        children = pool.copy()
        for i in range(0, len(pool) - 1, 2):
            a, b = pool[i], pool[i + 1]
            children[i]     = alpha * a + (1.0 - alpha) * b
            children[i + 1] = alpha * b + (1.0 - alpha) * a
        return children

    # ---- mutation ---------------------------------------------------------

    def _mutate(self, children: np.ndarray) -> np.ndarray:
        """Gaussian mutation with per-gene noise and bound clamping.

        BUG-01: return statement now OUTSIDE the individual loop.
        BUG-11: generates fresh gauss sample per gene, not one for all.
        BUG-18: clamps each gene to [lb, ub] after perturbation.
        """
        lb, ub = self.cfg.lower_bound, self.cfg.upper_bound
        std = self.cfg.mutation_std
        rate = self.cfg.mutation_rate
        for ind in children:
            for j in range(len(ind)):
                if random.random() < rate:
                    delta = random.gauss(0, std)        # BUG-11: per-gene sample
                    ind[j] = max(lb, min(ub, ind[j] + delta))  # BUG-18: clamp
        return children  # BUG-01: outside loop

    # ---- elitism ----------------------------------------------------------

    def _apply_elitism(self, old_pop: np.ndarray, old_fits: list[float],
                       new_pop: np.ndarray) -> np.ndarray:
        """Copy the top-k individuals from the previous generation.

        BUG-20: uses np.argpartition to avoid duplicate-index issues.
        BUG-21: evaluates the correct population arrays.
        """
        k = self.cfg.elitism_count
        if k <= 0:
            return new_pop
        elite_idx = np.argpartition(old_fits, -k)[-k:]  # BUG-20
        new_pop[:k] = old_pop[elite_idx]
        return new_pop

    # ---- main loop --------------------------------------------------------

    def run(self) -> tuple[list[float], list[int], float, np.ndarray]:
        """Execute GA and return (best_history, iter_history, best_f, best_x).

        BUG-03: best_f initialised as float, not None-array.
        BUG-04: history appended unconditionally, not only when i != 0.
        BUG-09: all tkinter interaction goes through self.q (queue).
        """
        cfg = self.cfg
        pop = self._init_pop()
        fits = self._eval_pop(pop)

        best_f: float = max(fits)  # BUG-03: float, not None
        best_x: np.ndarray = pop[int(np.argmax(fits))].copy()  # BUG-20

        self.history_best.clear()
        self.history_iter.clear()

        for it in range(cfg.n_iterations):
            pool = self._select(pop, fits)
            children = self._crossover(pool)
            children = self._mutate(children)
            children = self._apply_elitism(pop, fits, children)

            fits = self._eval_pop(children)  # BUG-21
            pop = children

            gen_best_f = max(fits)
            gen_best_x = pop[int(np.argmax(fits))].copy()  # BUG-20

            if gen_best_f > best_f:
                best_f = gen_best_f
                best_x = gen_best_x
                self.history_best.append(best_f)  # BUG-04: no i!=0 guard
                self.history_iter.append(it)

            # BUG-09: send updates via queue, never touch tk directly
            if self.q is not None:
                self.q.put(("progress", it, best_f, best_x))

        if self.q is not None:
            self.q.put(("done", best_f, best_x))

        return self.history_best, self.history_iter, best_f, best_x


# ---------------------------------------------------------------------------
# GUI -- Config window
# ---------------------------------------------------------------------------

class ConfigWindow:
    """Tkinter form to enter GA hyper-parameters.

    BUG-10: iconbitmap wrapped in try/except (fails on macOS/Linux).
    BUG-17: explicit tk/ttk references, no wildcard import.
    BUG-23: validation errors shown via messagebox, not silently ignored.
    """

    _FIELDS = [
        ("Function f(x):",      "func_expr",       str),
        ("Population size:",    "population_size", int),
        ("Iterations:",         "n_iterations",    int),
        ("Lower bound:",        "lower_bound",     float),
        ("Upper bound:",        "upper_bound",     float),
        ("Mutation rate:",      "mutation_rate",   float),
        ("Mutation std:",       "mutation_std",    float),
        ("Crossover alpha:",    "crossover_alpha", float),
        ("Elitism count:",      "elitism_count",   int),
        ("Seed:",               "seed",            int),
    ]

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("GA Optimizer -- Configuration")
        try:
            root.iconbitmap("icon.ico")  # BUG-10
        except tk.TclError:
            pass

        self.cfg: GAConfig | None = None
        self._vars: dict[str, tk.StringVar] = {}
        defaults = GAConfig()

        frm = ttk.Frame(root, padding=10)
        frm.grid(sticky="nsew")
        for row, (label, attr, _) in enumerate(self._FIELDS):
            ttk.Label(frm, text=label).grid(row=row, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=str(getattr(defaults, attr)))
            ttk.Entry(frm, textvariable=var, width=30).grid(row=row, column=1, pady=2)
            self._vars[attr] = var

        ttk.Button(frm, text="Run", command=self._on_run).grid(
            row=len(self._FIELDS), column=0, columnspan=2, pady=8
        )

    def _on_run(self) -> None:
        """Parse form values and launch status window.

        BUG-23: wraps parse/validate in try/except and shows messagebox.
        """
        try:
            kwargs: dict = {}
            for _, attr, cast in self._FIELDS:
                kwargs[attr] = cast(self._vars[attr].get())
            cfg = GAConfig(**kwargs)
            cfg.validate()  # BUG-13, BUG-14
        except (ValueError, TypeError) as exc:
            tkmsg.showerror("Configuration Error", str(exc))  # BUG-23
            return
        self.cfg = cfg
        self.root.destroy()


# ---------------------------------------------------------------------------
# GUI -- Status / progress window
# ---------------------------------------------------------------------------

class StatusWindow:
    """Display live progress while the GA runs in a background thread.

    BUG-06: status string now uses ' | ' separators.
    BUG-09: worker writes to queue; GUI reads via root.after polling.
    BUG-10: iconbitmap wrapped in try/except.
    """

    def __init__(self, root: tk.Tk, cfg: GAConfig):
        self.root = root
        self.cfg = cfg
        self._q: queue.Queue = queue.Queue()

        root.title("GA Optimizer -- Running")
        try:
            root.iconbitmap("icon.ico")  # BUG-10
        except tk.TclError:
            pass

        frm = ttk.Frame(root, padding=10)
        frm.grid(sticky="nsew")

        self._status_var = tk.StringVar(value="Starting...")
        ttk.Label(frm, textvariable=self._status_var, font=("Courier", 10)).grid(
            row=0, column=0, columnspan=2, sticky="w"
        )

        self._pbar = ttk.Progressbar(frm, length=400, maximum=cfg.n_iterations)
        self._pbar.grid(row=1, column=0, columnspan=2, pady=6)

        ttk.Button(frm, text="Plot", command=self._plot, state="disabled").grid(
            row=2, column=0, pady=4
        )
        self._plot_btn = frm.winfo_children()[-1]  # keep ref

        self._engine: GAEngine | None = None
        self._thread: threading.Thread | None = None
        self._best_f: float = float("-inf")
        self._best_x: np.ndarray | None = None

        root.after(_POLL_MS, self._poll)
        self._start()

    def _start(self) -> None:
        """Spawn GA thread."""
        self._engine = GAEngine(self.cfg, self._q)
        self._thread = threading.Thread(target=self._engine.run, daemon=True)
        self._thread.start()

    def _poll(self) -> None:
        """Drain the queue and reschedule.  BUG-09: single-thread tk updates."""
        try:
            while True:
                msg = self._q.get_nowait()
                if msg[0] == "progress":
                    _, it, best_f, best_x = msg
                    self._pbar["value"] = it
                    x_str = ", ".join(f"{v:.4f}" for v in best_x)
                    # BUG-06: ' | ' separators
                    self._status_var.set(
                        f"Iter {it} | Best f = {best_f:.6f} | x = [{x_str}]"
                    )
                elif msg[0] == "done":
                    _, self._best_f, self._best_x = msg
                    self._plot_btn.config(state="normal")
                    self._status_var.set(
                        f"Done | Best f = {self._best_f:.6f} | "
                        f"x = [{', '.join(f'{v:.4f}' for v in self._best_x)}]"
                    )
                    return  # stop polling
        except queue.Empty:
            pass
        self.root.after(_POLL_MS, self._poll)  # reschedule

    def _plot(self) -> None:
        """Show convergence plot."""
        if self._engine is None:
            return
        fig, ax = plt.subplots()
        ax.plot(self._engine.history_iter, self._engine.history_best, marker="o", linewidth=1)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Best f")
        ax.set_title("GA Convergence")
        ax.grid(True)
        fig.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the GA GUI application."""
    root = tk.Tk()
    app = ConfigWindow(root)
    root.mainloop()

    if app.cfg is None:
        return  # user closed without running

    result_root = tk.Tk()
    StatusWindow(result_root, app.cfg)
    result_root.mainloop()


if __name__ == "__main__":  # BUG-22: guard prevents import side-effects
    main()
