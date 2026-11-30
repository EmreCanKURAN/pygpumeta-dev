"""Result of an optimisation run."""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["OptimizeResult", "TerminationReason"]


class TerminationReason(enum.Enum):
    """Why a run ended."""

    MAX_ITER = "the maximum number of iterations was reached"
    TARGET = "the target value was reached"
    STALLED = "the best value stopped improving"
    MAX_TIME = "the time limit was reached"
    CALLBACK = "the callback requested a stop"
    IN_PROGRESS = "the run has not finished"


@dataclass(frozen=True)
class OptimizeResult:
    """Outcome of an optimisation run.

    Attributes
    ----------
    x : numpy.ndarray, shape (dim,)
        Best position found.
    fun : float
        Objective value at ``x``.
    history : numpy.ndarray
        Best value found so far, recorded every ``history_every`` iterations
        and once more when the run ends.
    nfev : int
        Number of objective evaluations.
    nit : int
        Number of iterations carried out.
    runtime : float
        Seconds spent iterating, without kernel compilation.
    compile_time : float
        Seconds spent compiling kernels for this run; zero when they were
        already compiled.
    termination : TerminationReason
        Why the run ended.
    seed : int
        Seed of the run.
    algorithm : str
        Name of the algorithm.
    selection : str
        Description of the selection operator.
    constraint_violation : float
        Total constraint violation at ``x``; zero without constraints.
    feasible : bool
        Whether ``x`` satisfies all constraints.
    values : tuple
        ``x`` as Python values: floats, ints for integer variables and the
        chosen entry for categorical variables.
    history_every : int
        Interval, in iterations, between the entries of ``history``.
    trajectory : numpy.ndarray or None
        Positions of the whole population at the start of every recorded
        iteration, one record per entry of ``history``: the first is the
        initial population, the last the final one. Shape
        ``(len(history), pop_size, dim)``, inside the bounds and with integer
        and categorical variables decoded. None unless the run was started
        with ``record_trajectory=True``.

    Notes
    -----
    With constraints, ``fun`` is the objective at ``x`` alone, while
    ``history`` records the value the optimizer minimised: objective plus
    penalty, or, with the feasibility rule, ``1e150 * (1 + violation)`` for
    as long as the best position is infeasible.
    """

    x: NDArray[np.float64]
    fun: float
    history: NDArray[np.float64]
    nfev: int
    nit: int
    runtime: float
    compile_time: float
    termination: TerminationReason
    seed: int
    algorithm: str
    selection: str
    constraint_violation: float = 0.0
    feasible: bool = True
    values: tuple[Any, ...] = ()
    history_every: int = 1
    trajectory: NDArray[np.float64] | None = None

    @property
    def message(self) -> str:
        """Human-readable reason for the end of the run."""
        return self.termination.value

    @property
    def history_iterations(self) -> NDArray[np.int64]:
        """Iteration at which each entry of ``history`` was recorded.

        Entries are taken at iterations 0, ``history_every``,
        ``2 * history_every`` and so on; a finished run adds one entry for
        its final state, at ``nit``.
        """
        iterations = np.arange(len(self.history), dtype=np.int64) * self.history_every
        if len(iterations) and self.termination is not TerminationReason.IN_PROGRESS:
            iterations[-1] = self.nit
        return iterations

    def plot_convergence(self, **kwargs: Any) -> tuple[Any, Any]:
        """Plot the convergence history of this run.

        A shorthand for :func:`pygpumeta.viz.plot_convergence`, which
        documents the keyword arguments. Needs matplotlib, installed with
        ``pip install "pygpumeta[viz]"``.

        Returns
        -------
        fig : matplotlib.figure.Figure
        ax : matplotlib.axes.Axes
        """
        from pygpumeta.viz import plot_convergence

        return plot_convergence(self, **kwargs)

    def __repr__(self) -> str:
        return (
            f"OptimizeResult(fun={self.fun!r}, nit={self.nit}, nfev={self.nfev}, "
            f"runtime={self.runtime:.3f}s, termination={self.termination.name}, "
            f"algorithm={self.algorithm!r}, selection={self.selection!r}, dim={self.x.size})"
        )
