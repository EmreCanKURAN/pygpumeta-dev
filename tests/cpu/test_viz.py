"""The plotting functions, drawn with matplotlib's headless backend."""

from __future__ import annotations

import sys

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import pygpumeta  # noqa: E402
from pygpumeta import viz  # noqa: E402
from pygpumeta._result import OptimizeResult, TerminationReason  # noqa: E402


def sphere(x):
    return (x * x).sum(axis=1)


def runs(algorithm, seeds=3, **options):
    options = {"dim": 2, "pop_size": 16, "max_iter": 30, "mode": "host", **options}
    return [
        pygpumeta.minimize(
            sphere, (-3.0, 3.0), algorithm=algorithm, selection="native", seed=seed, **options
        )
        for seed in range(seeds)
    ]


def made(history, fun=None, every=1, nit=None, algorithm="gwo"):
    history = np.asarray(history, dtype=np.float64)
    return OptimizeResult(
        x=np.zeros(2), fun=history[-1] if fun is None else fun, history=history, nfev=0,
        nit=len(history) - 1 if nit is None else nit, runtime=0.0, compile_time=0.0,
        termination=TerminationReason.MAX_ITER, seed=0, algorithm=algorithm, selection="native",
        history_every=every,
    )  # fmt: skip


@pytest.fixture(autouse=True)
def close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


@pytest.fixture(scope="module")
def pso():
    return runs("pso")


@pytest.fixture(scope="module")
def de():
    return runs("de")


def assert_figure(returned):
    fig, ax = returned
    assert isinstance(fig, Figure) and isinstance(ax, Axes) and ax.figure is fig
    return fig, ax


# -------------------------------------------------------------- convergence


def test_convergence_of_one_run(pso):
    _, ax = assert_figure(viz.plot_convergence(pso[0]))
    (line,) = ax.lines
    assert np.array_equal(line.get_xdata(), pso[0].history_iterations)
    assert np.array_equal(line.get_ydata(), pso[0].history)
    assert ax.get_xlabel() == "Iteration" and ax.get_ylabel() == "Best value"
    # One curve needs no legend and no band.
    assert ax.get_legend() is None and not ax.collections


def test_result_method_delegates(pso):
    _, ax = assert_figure(pso[0].plot_convergence(log_scale=True))
    assert ax.get_yscale() == "log" and len(ax.lines) == 1


def test_convergence_of_several_seeds_draws_median_and_quartiles(pso):
    _, ax = assert_figure(viz.plot_convergence(pso))
    histories = np.stack([r.history for r in pso])
    assert np.allclose(ax.lines[0].get_ydata(), np.median(histories, axis=0))
    (band,) = ax.collections
    vertices = band.get_paths()[0].vertices[:, 1]
    assert vertices.min() == pytest.approx(np.percentile(histories, 25, axis=0).min())
    assert vertices.max() == pytest.approx(np.percentile(histories, 75, axis=0).max())


def test_convergence_with_mean_and_standard_deviation(pso):
    _, ax = viz.plot_convergence(pso, band="std")
    histories = np.stack([r.history for r in pso])
    assert np.allclose(ax.lines[0].get_ydata(), histories.mean(axis=0))
    assert len(ax.collections) == 1
    _, ax = viz.plot_convergence(pso, band=None)
    assert not ax.collections


def test_convergence_comparison_from_a_mapping(pso, de):
    _, ax = assert_figure(
        viz.plot_convergence({"PSO": pso, "DE": de, "one run": pso[0]}, log_scale=True)
    )
    assert [line.get_label() for line in ax.lines] == ["PSO", "DE", "one run"]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["PSO", "DE", "one run"]
    # Fixed colours in the order of the mapping; bands only for groups of runs.
    assert [line.get_color() for line in ax.lines] == list(viz.PALETTE[:3])
    assert len(ax.collections) == 2 and ax.get_yscale() == "log"


def test_more_series_than_colours_differ_by_line_style():
    results = {f"s{i}": made([3.0, 2.0, 1.0 + i]) for i in range(9)}
    _, ax = viz.plot_convergence(results)
    styles = [(line.get_color(), line.get_linestyle()) for line in ax.lines]
    assert len(set(styles)) == 9
    assert styles[7] == (viz.PALETTE[0], "--")


def test_convergence_draws_into_given_axes_and_does_not_show(pso, monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda *a, **k: pytest.fail("show must not be called"))
    fig, (left, right) = plt.subplots(1, 2)
    returned_fig, returned_ax = viz.plot_convergence(pso, ax=right)
    assert returned_fig is fig and returned_ax is right and not left.lines and right.lines
    assert plt.get_fignums() == [fig.number]


def test_distance_to_the_optimum_and_log_scale_errors():
    _, ax = viz.plot_convergence(made([5.0, 3.0, 2.0]), optimum=2.5)
    assert ax.lines[0].get_ydata().tolist() == [2.5, 0.5, 0.5]
    assert ax.get_ylabel() == "Distance to the optimum"
    with pytest.raises(ValueError, match="log_scale=True needs positive values, but 'gwo' has"):
        viz.plot_convergence(made([1.0, 0.0, -1.0]), log_scale=True)
    _, ax = viz.plot_convergence(made([1.0, 0.0, -1.0]), log_scale=True, optimum=-2.0)
    assert ax.get_yscale() == "log"


def test_runs_of_unequal_length_are_cut_to_the_shortest():
    long = made([9.0, 7.0, 5.0, 3.0, 1.0], nit=4)
    short = made([8.0, 6.0, 4.0], nit=2)
    _, ax = viz.plot_convergence([long, short], band=None)
    assert ax.lines[0].get_xdata().tolist() == [0, 1, 2]
    assert ax.lines[0].get_ydata().tolist() == [8.5, 6.5, 4.5]


def test_history_interval_sets_the_iteration_axis():
    _, ax = viz.plot_convergence(made([4.0, 3.0, 2.0, 1.0], every=10, nit=25))
    assert ax.lines[0].get_xdata().tolist() == [0, 10, 20, 25]
    with pytest.raises(ValueError, match="different values of history_every"):
        viz.plot_convergence([made([2.0, 1.0], every=1), made([2.0, 1.0], every=5)])


@pytest.mark.parametrize(
    ("results", "error", "message"),
    [
        ({}, ValueError, "results is empty"),
        ([], ValueError, "results contains no runs"),
        ({"a": []}, ValueError, r"results\['a'\] contains no runs"),
        ([1.0, 2.0], TypeError, "results must contain OptimizeResult objects, got float"),
        ("gwo", TypeError, "must be an OptimizeResult or a sequence of them, got str"),
        ({"a": 3}, TypeError, r"results\['a'\] must be an OptimizeResult or a sequence"),
    ],
)
def test_invalid_results(results, error, message):
    for function in (viz.plot_convergence, viz.plot_comparison):
        with pytest.raises(error, match=message):
            function(results)


def test_invalid_band():
    with pytest.raises(ValueError, match="band must be 'iqr', 'std' or None, got 'minmax'"):
        viz.plot_convergence(made([2.0, 1.0]), band="minmax")


# --------------------------------------------------------------- comparison


def test_comparison_boxes_and_points(pso, de):
    _, ax = assert_figure(viz.plot_comparison({"PSO": pso, "DE": de}))
    assert [t.get_text() for t in ax.get_xticklabels()] == ["PSO", "DE"]
    assert ax.get_ylabel() == "Final value"
    points = [c for c in ax.collections if len(c.get_offsets()) == 3]
    assert len(points) == 2
    assert sorted(points[0].get_offsets()[:, 1]) == sorted(r.fun for r in pso)
    assert len(ax.patches) == 2


def test_comparison_without_points_and_with_options(pso):
    _, ax = viz.plot_comparison(pso, points=False, log_scale=True, optimum=-1.0)
    assert not ax.collections and ax.get_yscale() == "log"
    assert ax.get_ylabel() == "Distance to the optimum"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["pso"]
    with pytest.raises(ValueError, match="log_scale=True needs positive values"):
        viz.plot_comparison({"a": [made([1.0], fun=0.0)]}, log_scale=True)


# -------------------------------------------------------------------- swarm


def test_swarm_contours_of_a_builtin_function():
    fig, ax = assert_figure(viz.plot_swarm_2d("rastrigin", (-5.12, 5.12), resolution=40))
    assert ax.get_xlim() == (-5.12, 5.12) and ax.get_ylim() == (-5.12, 5.12)
    assert ax.get_legend() is None and len(fig.axes) == 2  # the plot and its colour bar


def test_swarm_with_a_recorded_trajectory():
    result = runs("pso", seeds=1, record_trajectory=True)[0]
    _, ax = assert_figure(
        viz.plot_swarm_2d(sphere, [(-3.0, 3.0), (-3.0, 3.0)], result=result, resolution=30)
    )
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["First record", "Last record", "Best position"]
    scatters = [c for c in ax.collections if c.get_label() in labels]
    assert np.array_equal(scatters[0].get_offsets(), result.trajectory[0])
    assert np.array_equal(scatters[1].get_offsets(), result.trajectory[-1])
    assert scatters[2].get_offsets().tolist() == [result.x.tolist()]


def test_swarm_with_one_population_and_without_colour_bar():
    population = np.random.RandomState(0).uniform(-1.0, 1.0, (20, 2))
    fig, ax = viz.plot_swarm_2d(
        lambda x: sphere(x) + 1.0, (-1.0, 1.0), positions=population, colorbar=False,
        log_scale=True, resolution=21,
    )  # fmt: skip
    assert len(fig.axes) == 1
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Population"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"bounds": [(-1, 1)] * 3}, "bounds describes 3 variables"),
        ({"positions": np.zeros((5, 3))}, r"got shape \(5, 3\)"),
        ({"positions": np.zeros((4, 5, 3))}, r"got shape \(4, 5, 3\)"),
        ({"positions": np.zeros(4)}, r"got shape \(4,\)"),
        ({"resolution": 1}, "resolution must be an integer of at least 2"),
    ],
)
def test_swarm_needs_two_dimensions(kwargs, message):
    arguments = {"objective": sphere, "bounds": (-1.0, 1.0), **kwargs}
    with pytest.raises(ValueError, match=message):
        viz.plot_swarm_2d(**arguments)


def test_swarm_rejects_results_and_objectives_of_the_wrong_kind():
    three = runs("pso", seeds=1, dim=3)[0]
    with pytest.raises(ValueError, match="the result has 3 variables"):
        viz.plot_swarm_2d(sphere, (-3.0, 3.0), result=three)
    with pytest.raises(ValueError, match="must return one value per row"):
        viz.plot_swarm_2d(lambda x: x, (-1.0, 1.0), resolution=10)
    with pytest.raises(TypeError, match="objective must be the name of a built-in function"):
        viz.plot_swarm_2d(3, (-1.0, 1.0))
    with pytest.raises(ValueError, match="log_scale=True needs an objective that is positive"):
        viz.plot_swarm_2d(sphere, (-1.0, 1.0), log_scale=True, resolution=11)
    import matplotlib.pyplot as plt

    # A rejected call leaves no empty figure behind.
    assert plt.get_fignums() == []


# ------------------------------------------------------- optional dependency


def test_missing_matplotlib_is_explained(monkeypatch, pso):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    message = r'plotting needs matplotlib.*pip install "pygpumeta\[viz\]"'
    with pytest.raises(ImportError, match=message):
        viz.plot_convergence(pso)
    with pytest.raises(ImportError, match=message):
        pso[0].plot_convergence()
    with pytest.raises(ImportError, match=message):
        viz.plot_comparison(pso)
    with pytest.raises(ImportError, match=message):
        viz.plot_swarm_2d(sphere, (-1.0, 1.0))


def test_importing_the_package_and_viz_does_not_import_matplotlib():
    from isolation import run_without_gpu_libraries

    out = run_without_gpu_libraries(
        "import sys, pygpumeta, pygpumeta.viz\n"
        "print(any(m.split('.')[0] == 'matplotlib' for m in sys.modules))\n"
    )
    assert out.strip() == "False"
