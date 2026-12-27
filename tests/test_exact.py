"""Four independent routes have to agree: state vector, Pauli propagation, Braket and the walk."""

import numpy as np
import pytest
from braket.circuits import Circuit, FreeParameter, observables
from braket.devices import LocalSimulator

from qml_preflight import Model, UnsupportedCircuit, estimate, from_braket
from qml_preflight.exact import loss_and_grad
from qml_preflight.surrogate import propagate

ONE = ["H", "S", "Si", "X", "Y", "Z", "V", "Vi"]
TWO = ["CNot", "CZ", "CY", "Swap"]


def random_model(seed, n=4, gates=30):
    rng = np.random.default_rng(seed)
    m = Model(n)
    for _ in range(gates):
        a, b = (int(q) for q in rng.choice(n, 2, replace=False))
        kind = rng.integers(4)
        if kind == 0:
            m.cliff(ONE[rng.integers(8)], a)
        elif kind == 1:
            m.cliff(TWO[rng.integers(4)], a, b)
        elif kind == 2:
            m.rot("XYZ"[rng.integers(3)], a)
        else:
            m.rot(["XX", "YY", "ZZ"][rng.integers(3)], a, b)
    observable = {0: "XYZ"[seed % 3], 2: "XYZ"[seed // 3 % 3]}
    return m, observable, rng.uniform(-np.pi, np.pi, m.parameters)


@pytest.mark.parametrize("seed", range(12))
def test_three_simulators_agree(seed):
    m, observable, theta = random_model(seed)
    loss = loss_and_grad(m, observable, theta)[0][0]
    c = m.to_braket(theta)
    word = getattr(observables, observable[0])() @ getattr(observables, observable[2])()
    c.expectation(word, target=[0, 2])
    assert LocalSimulator().run(c, shots=0).result().values[0] == pytest.approx(loss, abs=1e-9)
    assert propagate(m, observable, theta, m.n)[0] == pytest.approx(loss, abs=1e-9)


def test_gradient_against_the_shift_rule():
    m, observable, theta = random_model(8)
    grad = loss_and_grad(m, observable, theta)[1][0]
    for k in range(m.parameters):
        up, down = theta.copy(), theta.copy()
        up[k] += np.pi / 2
        down[k] -= np.pi / 2
        shift = (loss_and_grad(m, observable, up)[0] - loss_and_grad(m, observable, down)[0]) / 2
        assert grad[k] == pytest.approx(shift[0], abs=1e-9)


@pytest.mark.parametrize("seed,spread", [(1, None), (8, None), (3, 0.4), (4, 0.4)])
def test_walk_matches_averages_over_angles(seed, spread):
    m, observable, _ = random_model(seed)
    rng = np.random.default_rng(seed)
    shape = (6000, m.parameters)
    theta = rng.uniform(-np.pi, np.pi, shape) if spread is None else rng.normal(0, spread, shape)
    loss, grad = loss_and_grad(m, observable, theta)
    e = estimate(m, observable, 60000, spread)
    error = np.hypot((loss**2).std() / 6000**0.5, e.second_moment_error)
    assert abs(e.second_moment - (loss**2).mean()) < 5 * error + 1e-12
    errors = np.hypot((grad**2).std(0) / 6000**0.5, e.grad_error)
    assert (abs(e.grad_second_moment - (grad**2).mean(0)) < 5 * errors + 1e-12).all()


def test_predicted_cutoff_error():
    m, observable, _ = random_model(6)
    theta = np.random.default_rng(0).uniform(-np.pi, np.pi, (800, m.parameters))
    exact = loss_and_grad(m, observable, theta)[0]
    e = estimate(m, observable, 60000)
    for w in (1, 2, 3):
        gap = np.array([propagate(m, observable, t, w)[0] for t in theta]) - exact
        error = np.hypot((gap**2).std() / 800**0.5, e.cut_standard_error[w])
        assert abs((gap**2).mean() - e.cut_error[w]) < 5 * error + 1e-9


def test_braket_round_trip():
    m, _, _ = random_model(2)
    assert from_braket(m.to_braket()).ops == m.ops


@pytest.mark.parametrize("gate", ["rx", "ry", "rz", "xx", "yy", "zz"])
@pytest.mark.parametrize("turns", [1, 2, 3])
def test_fixed_quarter_turns_become_clifford_gates(gate, turns):
    qubits = (0,) if len(gate) == 2 and gate[0] == "r" else (0, 1)

    def build(angle):
        c = Circuit().h(0).h(1)
        c.rz(0, 0.3).ry(1, 0.7)
        getattr(c, gate)(*qubits, angle)
        return c

    full = build(turns * np.pi / 2)
    template = Circuit().h(0).h(1).rz(0, FreeParameter("t0")).ry(1, FreeParameter("t1"))
    getattr(template, gate)(*qubits, turns * np.pi / 2)
    m = from_braket(template)
    for observable in ({0: "X"}, {0: "Y"}, {0: "Z"}, {1: "X"}, {0: "Z", 1: "Y"}):
        word = None
        for p in observable.values():
            one = getattr(observables, p)()
            word = one if word is None else word @ one
        c = full.copy().expectation(word, target=list(observable))
        want = LocalSimulator().run(c, shots=0).result().values[0]
        assert loss_and_grad(m, observable, [0.3, 0.7])[0][0] == pytest.approx(want, abs=1e-9)


def test_what_would_bias_the_estimate_is_rejected():
    t = FreeParameter("t")
    with pytest.raises(UnsupportedCircuit, match="more than one gate"):
        from_braket(Circuit().rx(0, t).rx(1, t))
    with pytest.raises(UnsupportedCircuit, match="fixed angle"):
        from_braket(Circuit().rx(0, 0.3).rz(0, t))
    with pytest.raises(UnsupportedCircuit, match="not supported"):
        from_braket(Circuit().t(0).rx(0, t))
