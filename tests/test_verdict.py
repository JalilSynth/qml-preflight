from math import comb

import pytest

from qml_preflight import Model, preflight
from qml_preflight.families import convolutional, hardware_efficient, ising, matchgate
from qml_preflight.orbit import orbit_size
from qml_preflight.verdict import PRICES, light_cone


def test_global_observable_is_flat():
    m = hardware_efficient(40, 2)
    assert preflight(m, {q: "Z" for q in range(40)}).verdict == "flat"


def test_shallow_circuit_fits_in_a_laptop():
    r = preflight(hardware_efficient(100, 2), {50: "Z"})
    assert r.verdict == "laptop" and r.light_cone <= 10


@pytest.mark.parametrize("n", [6, 10, 26])
def test_free_fermions_are_recognized(n):
    # A pair of neighbouring Z is a product of two Majorana operators in this basis.
    assert orbit_size(ising(n, 3), {0: "Z", 1: "Z"}) == comb(2 * n, 2)
    assert orbit_size(matchgate(n, 3), {0: "Z"}) == comb(2 * n, 2)


def test_orbit_stops_at_the_limit():
    assert orbit_size(convolutional(12), {0: "Z"}, limit=1000) is None


def test_deep_ising_chain_is_a_laptop_problem():
    r = preflight(ising(30, 30), {0: "Z", 1: "Z"})
    assert r.verdict == "laptop" and r.orbit == comb(60, 2)


def test_light_cone():
    m = Model(4).cliff("CZ", 0, 1).cliff("CZ", 2, 3).rot("X", 1)
    assert light_cone(m, {1: "Z"}) == {0, 1}


def test_cost_adds_up():
    m = hardware_efficient(6, 2)
    r = preflight(m, {3: "Z"}, device="IonQ Forte", steps=10)
    task, shot = PRICES["IonQ Forte"]
    circuits = 2 * m.parameters
    assert r.cost_per_step == pytest.approx(
        circuits * (task + max(100, r.shots_per_circuit) * shot)
    )
    assert r.cost_total == pytest.approx(10 * r.cost_per_step)
