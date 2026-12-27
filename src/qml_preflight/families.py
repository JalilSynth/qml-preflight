"""Circuit families from the literature, used to test the estimate and as examples."""

import numpy as np

from .circuit import Model


def hardware_efficient(n, layers):
    m = Model(n)
    for _ in range(layers):
        for q in range(n):
            m.rot("Y", q).rot("Z", q)
        for first in (0, 1):
            for q in range(first, n - 1, 2):
                m.cliff("CZ", q, q + 1)
    for q in range(n):
        m.rot("Y", q)
    return m


def ising(n, layers):
    """Alternating ZZ and X rotations with independent angles, starting from the plus state."""
    m = Model(n)
    for q in range(n):
        m.cliff("H", q)
    for _ in range(layers):
        for q in range(n - 1):
            m.rot("ZZ", q, q + 1)
        for q in range(n):
            m.rot("X", q)
    return m


def matchgate(n, layers):
    """Free fermions: XX and YY between neighbours plus Z, simulable at any depth."""
    m = Model(n)
    for q in range(0, n, 2):
        m.cliff("X", q)
    for _ in range(layers):
        for first in (0, 1):
            for q in range(first, n - 1, 2):
                m.rot("XX", q, q + 1).rot("YY", q, q + 1)
        for q in range(n):
            m.rot("Z", q)
    return m


def convolutional(n, layers=1):
    """Convolutions and pooling that halve the active qubits until qubit 0 is left."""
    m = Model(n)
    active = list(range(n))
    while len(active) > 1:
        for _ in range(layers):
            for first in (0, 1):
                for a, b in zip(active[first::2], active[first + 1 :: 2], strict=False):
                    for q in (a, b):
                        m.rot("X", q).rot("Z", q)
                    m.rot("ZZ", a, b).rot("XX", a, b)
        for a, b in zip(active[::2], active[1::2], strict=False):
            m.rot("X", b).cliff("CNot", b, a)
        active = active[::2]
    m.rot("X", 0)
    return m


def scrambled(n, gates, seed=0):
    """Rotations around random Pauli pairs on random qubits, with no geometry."""
    rng = np.random.default_rng(seed)
    m = Model(n)
    for q in range(n):
        m.rot("Y", q)
    for _ in range(gates):
        a, b = (int(q) for q in rng.choice(n, 2, replace=False))
        m.rot("XYZ"[rng.integers(3)], a).rot(["XX", "YY", "ZZ"][rng.integers(3)], a, b)
    return m


def every(n):
    """Name, model, observable and angle spread for each member of the test suite at size n."""
    local, pair, everywhere = {0: "Z"}, {0: "Z", 1: "Z"}, {q: "Z" for q in range(n)}
    middle = {n // 2: "Z"}
    return [
        ("hardware efficient, 2 layers", hardware_efficient(n, 2), middle, None),
        ("hardware efficient, n layers", hardware_efficient(n, n), middle, None),
        (
            "hardware efficient, 2 layers, all qubits read",
            hardware_efficient(n, 2),
            everywhere,
            None,
        ),
        ("hardware efficient, n layers, small angles", hardware_efficient(n, n), middle, 0.1),
        ("ising, 2 layers", ising(n, 2), pair, None),
        ("ising, n layers", ising(n, n), pair, None),
        ("matchgate, n layers", matchgate(n, n), local, None),
        ("convolutional", convolutional(n), local, None),
        ("scrambled, 4n gates", scrambled(n, 4 * n), local, None),
    ]
