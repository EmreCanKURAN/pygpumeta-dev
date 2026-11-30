"""Recording of the convergence history and of the population trajectory."""

from __future__ import annotations

import numpy as np
import pytest
from test_kernel_calls import device  # noqa: F401 - fixture

import pygpumeta
from pygpumeta import TerminationReason
from pygpumeta.space import Integer, Real


def sphere(x):
    return (x * x).sum(axis=1)


def run(algorithm="pso", **options):
    options = {"dim": 2, "pop_size": 12, "max_iter": 10, "mode": "host", **options}
    return pygpumeta.minimize(
        sphere, (-3.0, 3.0), algorithm=algorithm, selection="native", **options
    )


@pytest.mark.parametrize(
    ("max_iter", "every", "expected"),
    [(10, 1, [*range(10), 10]), (10, 3, [0, 3, 6, 9, 10]), (9, 3, [0, 3, 6, 9]), (1, 1, [0, 1])],
)
def test_history_iterations(max_iter, every, expected):
    result = run(max_iter=max_iter, history_every=every)
    assert result.history_every == every
    assert result.history_iterations.tolist() == expected
    assert len(result.history) == len(expected)


def test_history_iterations_of_a_run_stopped_early_and_of_one_in_progress():
    stopped = run(max_iter=500, target=1e-3)
    assert stopped.termination is TerminationReason.TARGET
    assert stopped.history_iterations[-1] == stopped.nit < 500
    assert stopped.history_iterations[:-1].tolist() == list(range(len(stopped.history) - 1))
    opt = pygpumeta.PSO(sphere, (-3.0, 3.0), dim=2, pop_size=12, max_iter=10, mode="host")
    opt.step()
    opt.step()
    assert opt.result().history_iterations.tolist() == [0, 1]


def test_trajectory_is_off_by_default():
    assert run().trajectory is None


@pytest.mark.parametrize("algorithm", ["pso", "de"])
@pytest.mark.parametrize("every", [1, 4])
def test_trajectory_lines_up_with_the_history(algorithm, every):
    result = run(algorithm, history_every=every, record_trajectory=True)
    assert result.trajectory.shape == (len(result.history), 12, 2)
    assert (result.trajectory >= -3.0).all() and (result.trajectory <= 3.0).all()
    # The best position of the run is one of the recorded positions or was
    # visited between two records; with every iteration recorded and the
    # final population evaluated, the best value appears in the records.
    if every == 1:
        recorded = sphere(result.trajectory.reshape(-1, 2)).min()
        assert recorded <= result.history[0]
    # Recording does not change the run.
    plain = run(algorithm, history_every=every)
    assert plain.fun == result.fun and np.array_equal(plain.history, result.history)


def test_trajectory_holds_decoded_positions_inside_the_bounds():
    result = pygpumeta.minimize(
        lambda x: (x[:, 0] - 0.5) ** 2 + (x[:, 1] - 3.0) ** 2,
        [Real(-1.0, 1.0), Integer(0, 6)],
        algorithm="de",
        pop_size=10,
        max_iter=5,
        mode="host",
        record_trajectory=True,
    )
    integers = result.trajectory[:, :, 1]
    assert (
        np.array_equal(integers, np.rint(integers)) and integers.min() >= 0 and integers.max() <= 6
    )


@pytest.mark.parametrize("algorithm", ["abc", "gwo", "woa", "sca", "ssa", "hho"])
def test_kernel_algorithms_record_the_device_population(device, algorithm):  # noqa: F811
    result = pygpumeta.minimize(
        "sphere", dim=2, algorithm=algorithm, pop_size=10, max_iter=6, history_every=2,
        record_trajectory=True,
    )  # fmt: skip
    # Iterations 0, 2 and 4, and the final state.
    assert result.trajectory.shape == (4, 10, 2) and result.history.shape == (4,)
    assert result.history_iterations.tolist() == [0, 2, 4, 6]


def test_record_trajectory_must_be_a_bool():
    with pytest.raises(TypeError, match="record_trajectory must be True or False, got 1"):
        pygpumeta.GWO("sphere", dim=2, record_trajectory=1)


def test_first_record_is_the_initial_population_and_the_last_the_final_one():
    opt = pygpumeta.PSO(
        sphere, (-3.0, 3.0), dim=2, pop_size=12, max_iter=10, mode="host", selection="native",
        record_trajectory=True,
    )  # fmt: skip
    opt._ensure_started()
    initial = opt._x.copy()
    result = opt.run()
    assert np.array_equal(result.trajectory[0], initial)
    assert np.array_equal(result.trajectory[-1], opt._x)
    # Drawn uniformly from the box: no clustering around the best position.
    assert np.ptp(result.trajectory[0], axis=0).min() > 3.0


def test_records_are_the_populations_behind_the_history():
    # PSO evaluates the population it holds at the start of an iteration, so
    # the best value recorded for iteration k is the best over records 0..k.
    result = run("pso", max_iter=25, record_trajectory=True)
    best_of_record = np.array([sphere(record).min() for record in result.trajectory])
    assert np.array_equal(np.minimum.accumulate(best_of_record), result.history)
