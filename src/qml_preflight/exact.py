"""Reference answers from full state vectors, used only to test the estimate."""

import numpy as np

_P = {
    "X": np.array([[0, 1], [1, 0]], complex),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1.0 + 0j, -1]),
}
_H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
_G1 = _P | {
    "H": _H,
    "S": np.diag([1, 1j]),
    "Si": np.diag([1, -1j]),
    "V": _H @ np.diag([1, 1j]) @ _H,
    "Vi": _H @ np.diag([1, -1j]) @ _H,
    "I": np.eye(2),
}


def _one(psi, u, q):
    """psi has shape (batch, 2, ..., 2) and u is (2, 2)."""
    return np.moveaxis(np.tensordot(psi, u, ([q + 1], [1])), -1, q + 1)


def _pauli(psi, pauli, qubits):
    for p, q in zip(pauli, qubits, strict=True):
        psi = _one(psi, _P[p], q)
    return psi


def _apply(psi, op, theta, sign=1):
    if op[0] == "rot":
        angle = sign * theta[:, op[3]].reshape((-1,) + (1,) * (psi.ndim - 1)) / 2
        return np.cos(angle) * psi - 1j * np.sin(angle) * _pauli(psi, op[1], op[2])
    name, q = op[1], op[2]
    if len(q) == 1:
        u = _G1[name]
        return _one(psi, u if sign > 0 else u.conj().T, q[0])
    a, b = q[0] + 1, q[1] + 1
    if name == "Swap":
        return np.swapaxes(psi, a, b)
    out = psi.copy()
    on = [slice(None)] * psi.ndim
    on[a] = 1
    sub = psi[tuple(on)]
    axis = b if b < a else b - 1
    u = _P[name.replace("CNot", "CX")[1]]
    out[tuple(on)] = np.moveaxis(np.tensordot(sub, u, ([axis], [1])), -1, axis)
    return out


def loss_and_grad(model, observable, theta):
    """Loss and full gradient by the adjoint method, for a batch of angle vectors."""
    theta = np.atleast_2d(theta)
    psi = np.zeros((len(theta),) + (2,) * model.n, complex)
    psi[(slice(None),) + (0,) * model.n] = 1
    for op in model.ops:
        psi = _apply(psi, op, theta)
    qubits, pauli = list(observable), "".join(observable.values())
    lam = _pauli(psi, pauli, qubits)
    axes = tuple(range(1, psi.ndim))
    loss = np.real((psi.conj() * lam).sum(axes))
    grad = np.zeros((len(theta), model.parameters))
    for op in reversed(model.ops):
        if op[0] == "rot":
            grad[:, op[3]] = np.imag((lam.conj() * _pauli(psi, op[1], op[2])).sum(axes))
        psi, lam = _apply(psi, op, theta, -1), _apply(lam, op, theta, -1)
    return loss, grad
