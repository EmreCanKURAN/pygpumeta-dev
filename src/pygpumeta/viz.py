"""Plots of optimisation results.

The functions need matplotlib, an optional dependency::

    pip install "pygpumeta[viz]"

They are meant as a starting point for figures in papers: every function
draws into an axes you pass or creates one, returns ``(fig, ax)`` and never
calls ``plt.show()``. Figure size, fonts and the output format are left to
matplotlib's settings, so a journal style sheet applies as usual::

    fig, ax = pygpumeta.viz.plot_convergence(results, log_scale=True)
    ax.set_title("Rastrigin, 30 variables")
    fig.savefig("convergence.pdf")

Nothing here touches the GPU; the functions read the arrays stored in
:class:`~pygpumeta.OptimizeResult`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pygpumeta import _problem, benchmarks
from pygpumeta._result import OptimizeResult

__all__ = ["plot_comparison", "plot_convergence", "plot_swarm_2d"]

# Seven hues that stay distinguishable under the common colour vision
# deficiencies, in the order in which series are assigned. Further series
# reuse them with another line style, so that colour is never the only
# difference between two curves.
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
LINE_STYLES = ("-", "--", "-.", ":")
_INK = "#333333"
_GRID = "#e3e3e3"

Results = OptimizeResult | Sequence[OptimizeResult] | Mapping[str, Any]
_Array = NDArray[np.float64]


def plot_convergence(
    results: Results,
    *,
    ax: Any = None,
    log_scale: bool = False,
    band: str | None = "iqr",
    optimum: float | None = None,
) -> tuple[Any, Any]:
    """Plot the best value against the iteration.

    Parameters
    ----------
    results : OptimizeResult, sequence of OptimizeResult, or mapping
        One run gives one curve. A sequence of runs, typically the same
        setting with different seeds, gives one curve with a band. A mapping
        from labels to a run or a sequence of runs gives one curve per label,
        for comparing algorithms or settings.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; a new figure is created if omitted.
    log_scale : bool, default False
        Use a logarithmic value axis. All plotted values must be positive;
        pass ``optimum`` to plot the distance to a known optimum.
    band : {"iqr", "std", None}, default "iqr"
        What several runs are reduced to. ``"iqr"`` draws the median and
        shades the range between the quartiles, ``"std"`` draws the mean and
        shades one standard deviation either side, None draws the median
        alone.
    optimum : float, optional
        Known optimal value; the curves then show ``|value - optimum|``.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes

    Notes
    -----
    The curves use ``OptimizeResult.history``, which with constraints holds
    the value the optimizer minimised (objective plus penalty), not the
    plain objective. Runs of one group are cut to the length of the
    shortest, which matters when a stopping rule ended some of them early.
    """
    if band not in ("iqr", "std", None):
        raise ValueError(f"band must be 'iqr', 'std' or None, got {band!r}")
    groups = _groups(results)
    curves = {label: _curves(label, runs, optimum) for label, runs in groups.items()}
    if log_scale:
        for label, (_, values) in curves.items():
            if not (values > 0.0).all():
                raise ValueError(
                    f"log_scale=True needs positive values, but {label!r} has values of zero "
                    "or below; pass optimum=... to plot the distance to the optimum, or use "
                    "log_scale=False"
                )
    fig, ax = _axes(ax)
    for number, (label, (iterations, values)) in enumerate(curves.items()):
        colour, style = _series_style(number)
        if band == "std":
            centre = values.mean(axis=0)
            spread = values.std(axis=0)
            low, high = centre - spread, centre + spread
        else:
            low, centre, high = np.percentile(values, [25.0, 50.0, 75.0], axis=0)
        if band is not None and len(values) > 1:
            if log_scale:
                # The lower edge of mean minus deviation can fall below zero.
                low = np.maximum(low, np.finfo(float).tiny)
            ax.fill_between(iterations, low, high, color=colour, alpha=0.15, linewidth=0)
        ax.plot(iterations, centre, color=colour, linestyle=style, linewidth=2.0, label=label)
    if log_scale:
        ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Distance to the optimum" if optimum is not None else "Best value")
    _finish(ax, legend=len(curves) > 1)
    return fig, ax


def plot_comparison(
    results: Results,
    *,
    ax: Any = None,
    points: bool = True,
    log_scale: bool = False,
    optimum: float | None = None,
) -> tuple[Any, Any]:
    """Compare the final values of groups of runs with box plots.

    Parameters
    ----------
    results : mapping, sequence of OptimizeResult, or OptimizeResult
        A mapping from labels to sequences of runs gives one box per label.
        A sequence of runs gives a single box.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; a new figure is created if omitted.
    points : bool, default True
        Draw every run as a point over its box. The horizontal spread of the
        points is only there to separate them.
    log_scale : bool, default False
        Use a logarithmic value axis. All plotted values must be positive.
    optimum : float, optional
        Known optimal value; the boxes then show ``|value - optimum|``.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes

    Notes
    -----
    The boxes use ``OptimizeResult.fun``. The box spans the quartiles, the
    line inside is the median and the whiskers reach to the furthest run
    within 1.5 times the interquartile range.
    """
    groups = _groups(results)
    finals = {}
    for label, runs in groups.items():
        values = np.array([run.fun for run in runs], dtype=np.float64)
        finals[label] = np.abs(values - optimum) if optimum is not None else values
    if log_scale and not all((values > 0.0).all() for values in finals.values()):
        raise ValueError(
            "log_scale=True needs positive values; pass optimum=... to plot the distance to "
            "the optimum, or use log_scale=False"
        )
    fig, ax = _axes(ax)
    places = np.arange(1, len(finals) + 1)
    boxes = ax.boxplot(
        list(finals.values()),
        positions=places,
        widths=0.5,
        patch_artist=True,
        showfliers=not points,
        medianprops={"color": _INK, "linewidth": 1.5},
        whiskerprops={"color": _INK, "linewidth": 1.0},
        capprops={"color": _INK, "linewidth": 1.0},
        flierprops={"markeredgecolor": _INK, "markersize": 4},
    )
    jitter = np.random.RandomState(0)
    for number, (box, place, values) in enumerate(
        zip(boxes["boxes"], places, finals.values(), strict=True)
    ):
        colour, _ = _series_style(number)
        box.set(facecolor=colour, alpha=0.3, edgecolor=_INK, linewidth=1.0)
        if points:
            offsets = jitter.uniform(-0.12, 0.12, len(values))
            ax.scatter(
                place + offsets, values, s=22, color=colour, edgecolor="white", linewidth=0.6,
                zorder=3,
            )  # fmt: skip
    ax.set_xticks(places)
    ax.set_xticklabels(list(finals))
    if log_scale:
        ax.set_yscale("log")
    ax.set_ylabel("Distance to the optimum" if optimum is not None else "Final value")
    _finish(ax, legend=False, grid_axis="y")
    return fig, ax


def plot_swarm_2d(
    objective: str | Callable[[Any], Any],
    bounds: Any,
    *,
    result: OptimizeResult | None = None,
    positions: ArrayLike | None = None,
    ax: Any = None,
    resolution: int = 200,
    levels: int = 15,
    log_scale: bool = False,
    colorbar: bool = True,
) -> tuple[Any, Any]:
    """Draw the contours of a two-dimensional objective and a population on it.

    Parameters
    ----------
    objective : str or callable
        Name of a built-in test function, or a callable that maps a NumPy
        array of shape ``(n, 2)`` to ``n`` values. The callable is evaluated
        on the CPU, on a grid of ``resolution * resolution`` points.
    bounds : (lower, upper) or array_like of shape (2, 2)
        Region to draw: one pair for both variables or one pair per
        variable.
    result : OptimizeResult, optional
        A run on a two-dimensional problem. Its best position is marked. If
        it was made with ``record_trajectory=True`` and ``positions`` is not
        given, its first and last recorded populations are drawn.
    positions : array_like, optional
        Positions to draw: shape ``(n, 2)`` for one population, or
        ``(records, n, 2)`` for a recorded trajectory, of which the first
        and the last record are drawn.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; a new figure is created if omitted.
    resolution : int, default 200
        Number of grid points per axis.
    levels : int, default 15
        Number of contour levels.
    log_scale : bool, default False
        Space the contour levels logarithmically; the objective must be
        positive on the grid.
    colorbar : bool, default True
        Add a colour bar for the objective values.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes

    Raises
    ------
    ValueError
        If the bounds, the result or the positions are not two-dimensional.
    """
    lower, upper = _bounds_2d(bounds)
    if result is not None and result.x.size != 2:
        raise ValueError(
            f"plot_swarm_2d needs a two-dimensional problem, but the result has "
            f"{result.x.size} variables"
        )
    if positions is None and result is not None:
        positions = result.trajectory
    first, last = _populations(positions)
    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 2:
        raise ValueError(f"resolution must be an integer of at least 2, got {resolution!r}")

    _pyplot()

    xs = np.linspace(lower[0], upper[0], resolution)
    ys = np.linspace(lower[1], upper[1], resolution)
    grid_x, grid_y = np.meshgrid(xs, ys)
    grid = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    surface = _evaluate(objective, grid).reshape(resolution, resolution)

    options: dict[str, Any] = {"cmap": "viridis"}
    if log_scale:
        if not (surface > 0.0).all():
            raise ValueError(
                "log_scale=True needs an objective that is positive on the whole region"
            )
        from matplotlib import colors, ticker

        options["norm"] = colors.LogNorm(vmin=float(surface.min()), vmax=float(surface.max()))
        options["locator"] = ticker.LogLocator(numticks=levels)
    else:
        options["levels"] = levels
    fig, ax = _axes(ax)
    filled = ax.contourf(grid_x, grid_y, surface, **options)
    if colorbar:
        fig.colorbar(filled, ax=ax, label="Objective value")

    handles = []
    if first is not None:
        handles.append(
            ax.scatter(
                first[:, 0],
                first[:, 1],
                s=16,
                facecolor="none",
                edgecolor="white",
                linewidth=0.8,
                label="First record",
            )
        )
    if last is not None:
        label = "Last record" if first is not None else "Population"
        handles.append(
            ax.scatter(
                last[:, 0],
                last[:, 1],
                s=18,
                color="white",
                edgecolor=_INK,
                linewidth=0.6,
                label=label,
            )
        )
    if result is not None:
        handles.append(
            ax.scatter(
                [result.x[0]],
                [result.x[1]],
                s=140,
                marker="*",
                color="#f2a600",
                edgecolor=_INK,
                linewidth=0.8,
                zorder=4,
                label="Best position",
            )
        )
    ax.set_xlim(lower[0], upper[0])
    ax.set_ylim(lower[1], upper[1])
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    if handles:
        # Above the axes, so that it hides no part of the region; the dark
        # frame keeps the white markers visible.
        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.01),
            ncol=len(handles),
            borderaxespad=0.0,
            facecolor="#3b3b3b",
            edgecolor="none",
            framealpha=1.0,
            labelcolor="white",
        )
    return fig, ax


# ------------------------------------------------------------------ internals


def _pyplot() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "plotting needs matplotlib, which is not installed. Install it with: "
            'pip install "pygpumeta[viz]"'
        ) from exc
    return plt


def _axes(ax: Any) -> tuple[Any, Any]:
    plt = _pyplot()
    if ax is None:
        fig, ax = plt.subplots()
        return fig, ax
    return ax.figure, ax


def _series_style(number: int) -> tuple[str, str]:
    colour = PALETTE[number % len(PALETTE)]
    style = LINE_STYLES[(number // len(PALETTE)) % len(LINE_STYLES)]
    return colour, style


def _finish(ax: Any, *, legend: bool, grid_axis: str = "both") -> None:
    """Apply the restrained look shared by the line and box plots."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis=grid_axis, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if legend:
        ax.legend(frameon=False)


def _groups(results: Any) -> dict[str, list[OptimizeResult]]:
    """Turn the accepted forms of ``results`` into labelled lists of runs."""
    if isinstance(results, OptimizeResult):
        return {results.algorithm: [results]}
    if isinstance(results, Mapping):
        if not results:
            raise ValueError("results is empty")
        return {str(label): _runs(runs, f"results[{label!r}]") for label, runs in results.items()}
    runs = _runs(results, "results")
    names = {run.algorithm for run in runs}
    return {names.pop() if len(names) == 1 else "runs": runs}


def _runs(value: Any, name: str) -> list[OptimizeResult]:
    if isinstance(value, OptimizeResult):
        return [value]
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise TypeError(
            f"{name} must be an OptimizeResult or a sequence of them, got {type(value).__name__}"
        )
    runs = list(value)
    if not runs:
        raise ValueError(f"{name} contains no runs")
    for run in runs:
        if not isinstance(run, OptimizeResult):
            raise TypeError(f"{name} must contain OptimizeResult objects, got {type(run).__name__}")
    return runs


def _curves(
    label: str, runs: list[OptimizeResult], optimum: float | None
) -> tuple[NDArray[np.int64], _Array]:
    """Return the iterations and the histories of a group as one array, one row per run."""
    length = min(len(run.history) for run in runs)
    if length == 0:
        raise ValueError(f"{label!r} contains a run without a recorded history")
    if len({run.history_every for run in runs}) > 1:
        raise ValueError(
            f"the runs of {label!r} were recorded with different values of history_every"
        )
    # The entry for the final state sits at nit, which may differ between
    # runs that stopped early; the longest-running one that is cut defines
    # the axis, so the shared part lines up.
    iterations = max(runs, key=lambda run: len(run.history)).history_iterations[:length]
    values = np.stack([np.asarray(run.history[:length], dtype=np.float64) for run in runs])
    if optimum is not None:
        values = np.abs(values - optimum)
    return iterations, values


def _bounds_2d(bounds: Any) -> tuple[_Array, _Array]:
    try:
        pair = np.shape(bounds) == (2,)
    except ValueError:
        pair = False
    lower, upper, _ = _problem._resolve_bounds(bounds, 2 if pair else None)
    if len(lower) != 2:
        raise ValueError(
            f"plot_swarm_2d needs a two-dimensional problem, but bounds describes "
            f"{len(lower)} variables"
        )
    return lower, upper


def _populations(positions: Any) -> tuple[_Array | None, _Array | None]:
    """Return the first and the last population to draw; the first only for a trajectory."""
    if positions is None:
        return None, None
    array = np.asarray(positions, dtype=np.float64)
    if array.ndim not in (2, 3) or array.shape[-1] != 2 or array.size == 0:
        raise ValueError(
            "positions must have shape (n, 2) or (records, n, 2) for a two-dimensional "
            f"problem, got shape {array.shape}"
        )
    if array.ndim == 2:
        return None, array
    return (array[0] if len(array) > 1 else None), array[-1]


def _evaluate(objective: Any, grid: _Array) -> _Array:
    if isinstance(objective, str):
        return benchmarks.evaluate(objective, grid)
    if not callable(objective):
        raise TypeError(
            "objective must be the name of a built-in function or a callable, got "
            f"{type(objective).__name__}"
        )
    values = np.asarray(objective(grid), dtype=np.float64)
    if values.shape != (len(grid),):
        raise ValueError(
            f"the objective must return one value per row, an array of shape ({len(grid)},), "
            f"got shape {values.shape}"
        )
    return values
