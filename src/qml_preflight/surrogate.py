"""Truncated Pauli propagation: the classical simulator that the report offers instead of a QPU."""

from functools import cache

import numpy as np

_BIT = {"I": (0, 0), "X": (1, 0), "Y": (1, 1), "Z": (0, 1)}


def _mul_phase(x1, z1, x2, z2):
    """Exponent of i in P1 P2 = i^e P3, with Y stored as x = z = 1."""
    y1, y2 = x1 & z1, x2 & z2
    x3, z3 = x1 ^ x2, z1 ^ z2
    e = y1.bit_count() + y2.bit_count() - (x3 & z3).bit_count() + 2 * (z1 & x2).bit_count()
    return e % 4


def _matrix(name):
    from .exact import _G1, _P

    if name in _G1:
        return _G1[name]
    if name == "Swap":
        return np.eye(4)[[0, 2, 1, 3]]
    u = np.eye(4, dtype=complex)
    u[2:, 2:] = _P[name.replace("CNot", "CX")[1]]
    return u


@cache
def _table(name):
    """Gate^dagger P Gate for every local string, worked out from the matrices."""
    from .exact import _P

    one = {_BIT[p]: _P.get(p, np.eye(2)) for p in _BIT}
    u = _matrix(name)
    if len(u) == 2:
        local = {(k,): m for k, m in one.items()}
    else:
        local = {(j, k): np.kron(one[j], one[k]) for j in one for k in one}
    out = {}
    for key, m in local.items():
        image = u.conj().T @ m @ u
        for other, w in local.items():
            overlap = np.trace(w @ image).real / len(u)
            if abs(overlap) > 0.5:
                out[key] = (overlap < 0, other)
    return out


def _conj(name, qubits, x, z):
    """Gate^dagger P Gate for a string P, returned with its sign."""
    minus, image = _table(name)[tuple((x >> q & 1, z >> q & 1) for q in qubits)]
    for q, (a, b) in zip(qubits, image, strict=True):
        x = x & ~(1 << q) | a << q
        z = z & ~(1 << q) | b << q
    return minus, x, z


def propagate(model, observable, theta, max_weight, floor=0.0):
    """Expectation value on the all zeros state, dropping strings heavier than max_weight."""
    x = z = 0
    for q, p in observable.items():
        a, b = _BIT[p]
        x |= a << q
        z |= b << q
    terms = {(x, z): 1.0}
    largest = 1
    for op in reversed(model.ops):
        new = {}
        if op[0] == "cliff":
            for (x, z), c in terms.items():
                s, x, z = _conj(op[1], op[2], x, z)
                new[x, z] = -c if s else c
        else:
            gx = gz = 0
            for p, q in zip(op[1], op[2], strict=True):
                a, b = _BIT[p]
                gx |= a << q
                gz |= b << q
            cos, sin = np.cos(theta[op[3]]), np.sin(theta[op[3]])
            for (x, z), c in terms.items():
                if ((x & gz).bit_count() + (z & gx).bit_count()) % 2 == 0:
                    new[x, z] = new.get((x, z), 0.0) + c
                    continue
                new[x, z] = new.get((x, z), 0.0) + c * cos
                # exp(i t G/2) P exp(-i t G/2) = cos(t) P + sin(t) i G P
                sign = 1.0 if (_mul_phase(gx, gz, x, z) + 1) % 4 == 0 else -1.0
                key = (x ^ gx, z ^ gz)
                new[key] = new.get(key, 0.0) + c * sin * sign
        terms = {
            k: c
            for k, c in new.items()
            if (k[0] | k[1]).bit_count() <= max_weight and abs(c) > floor
        }
        largest = max(largest, len(terms))
    return sum(c for (x, _), c in terms.items() if x == 0), largest
