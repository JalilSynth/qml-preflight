"""Count the Pauli strings that the observable can ever turn into.

Move every Clifford gate to the end of the circuit, so that only Pauli rotations remain. The
observable then evolves inside the set of strings reached by multiplying it with the rotations that
do not commute with it. When that set is small the circuit can be simulated exactly at any depth
and any angle. Free fermion circuits are the best known example.
"""

import numpy as np

from .paths import _clifford


def _rows(n, pauli, qubits):
    x, z = np.zeros((1, n), bool), np.zeros((1, n), bool)
    for p, q in zip(pauli, qubits, strict=True):
        x[0, q], z[0, q] = p in "XY", p in "ZY"
    return x, z


def pauli_frame(model, observable):
    """Rotation strings and observable after the Clifford gates are moved out of the way."""
    rot = [op for op in model.ops if op[0] == "rot"]
    x = np.zeros((len(rot) + 1, model.n), bool)
    z = np.zeros_like(x)
    x[-1], z[-1] = (v[0] for v in _rows(model.n, observable.values(), observable))
    later = len(rot)
    for op in reversed(model.ops):
        if op[0] == "rot":
            later -= 1
            x[later], z[later] = (v[0] for v in _rows(model.n, op[1], op[2]))
        else:
            a, b = x[later:], z[later:]
            _clifford(op[1], list(op[2]), a, b)
    return np.concatenate([x, z], 1)


def orbit_size(model, observable, limit=200_000):
    """Size of the reachable set, or None when it passes the limit."""
    n = model.n
    frame = pauli_frame(model, observable)
    gens = np.unique(frame[:-1], axis=0)
    swapped = np.concatenate([gens[:, n:], gens[:, :n]], 1).astype(np.float32)
    packed_gens = np.packbits(gens, axis=1)
    width = packed_gens.shape[1]
    kind = np.dtype((np.void, width))
    known = np.packbits(frame[-1:], axis=1).copy().view(kind).ravel()
    fresh = known
    while len(fresh):
        found = []
        for start in range(0, len(fresh), 4096):
            rows = fresh[start : start + 4096].view(np.uint8).reshape(-1, width)
            full = np.unpackbits(rows, axis=1, count=2 * n).astype(np.float32)
            i, j = np.nonzero((full @ swapped.T).astype(np.int32) & 1)
            for a in range(0, len(i), 10**6):
                new = rows[i[a : a + 10**6]] ^ packed_gens[j[a : a + 10**6]]
                found.append(np.unique(np.ascontiguousarray(new).view(kind).ravel()))
            if sum(map(len, found)) > 50 * limit:
                return None
        if not found:
            break
        fresh = np.setdiff1d(np.unique(np.concatenate(found)), known)
        known = np.union1d(known, fresh)
        if len(known) > limit:
            return None
    return len(known)
