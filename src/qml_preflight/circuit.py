"""A small circuit format: Clifford gates and Pauli rotations, each rotation with its own angle.

Braket circuits are translated into it. Anything the method cannot treat exactly is rejected with
an explanation instead of being approximated in silence.
"""

from dataclasses import dataclass, field

import numpy as np

CLIFFORD = {"H", "S", "Si", "X", "Y", "Z", "V", "Vi", "CNot", "CZ", "CY", "Swap", "I"}
ROTATION = {"Rx": "X", "Ry": "Y", "Rz": "Z", "XX": "XX", "YY": "YY", "ZZ": "ZZ", "PhaseShift": "Z"}


class UnsupportedCircuit(ValueError):
    """The circuit is outside what the estimate can treat without bias."""


@dataclass
class Model:
    """ops holds ("cliff", name, qubits) and ("rot", pauli, qubits, index_of_the_angle)."""

    n: int
    ops: list = field(default_factory=list)
    names: list = field(default_factory=list)

    @property
    def parameters(self):
        return len(self.names)

    def cliff(self, name, *qubits):
        if name not in CLIFFORD:
            raise UnsupportedCircuit(f"{name} is not a supported Clifford gate")
        self.ops.append(("cliff", name, tuple(qubits)))
        return self

    def rot(self, pauli, *qubits, name=None):
        index = len(self.names)
        self.names.append(name or f"t{index}")
        self.ops.append(("rot", pauli, tuple(qubits), index))
        return self

    def two_qubit_gates(self):
        return sum(len(op[2]) == 2 for op in self.ops)

    def to_braket(self, theta=None):
        from braket.circuits import Circuit, FreeParameter

        c = Circuit()
        for q in range(self.n):
            c.i(q)
        for op in self.ops:
            if op[0] == "cliff":
                getattr(c, op[1].lower())(*op[2])
            else:
                angle = FreeParameter(self.names[op[3]]) if theta is None else float(theta[op[3]])
                gate = {"X": "rx", "Y": "ry", "Z": "rz"}.get(op[1], op[1].lower())
                getattr(c, gate)(*op[2], angle)
        return c


def _clifford_turns(angle):
    turns = angle / (np.pi / 2)
    return round(turns) % 4 if abs(turns - round(turns)) < 1e-9 else None


def from_braket(circuit):
    """Translate a Braket circuit whose rotations carry distinct free parameters."""
    order = {q: i for i, q in enumerate(sorted(circuit.qubits))}
    model, seen = Model(len(order)), {}
    for ins in circuit.instructions:
        if ins.operator.name == "Measure":
            continue
        name = ins.operator.name
        qubits = [order[q] for q in ins.target]
        if getattr(ins, "control", None):
            raise UnsupportedCircuit(f"controlled modifier on {name} is not supported")
        if name in CLIFFORD:
            if name != "I":
                model.cliff(name, *qubits)
            continue
        if name not in ROTATION:
            raise UnsupportedCircuit(
                f"{name} is not supported. Use Clifford gates and Pauli rotations"
            )
        angle, pauli = ins.operator.angle, ROTATION[name]
        if isinstance(angle, (int, float, np.floating)):
            turns = _clifford_turns(float(angle))
            if turns is None:
                raise UnsupportedCircuit(
                    f"{name} has the fixed angle {float(angle):.4g}. A fixed angle that is not a "
                    "multiple of pi/2 correlates the paths, so the estimate would be biased. "
                    "Make it a free parameter to average over it (for example, over the data)"
                )
            for _ in range(turns):
                _quarter_turn(model, pauli, qubits)
            continue
        label = str(angle)
        if label in seen:
            raise UnsupportedCircuit(
                f"the parameter {label} is used by more than one gate. Shared angles correlate "
                "the paths, so the estimate would be biased"
            )
        seen[label] = True
        model.rot(pauli, *qubits, name=label)
    return model


def _quarter_turn(model, pauli, qubits):
    if len(qubits) == 1:
        for g in {"X": ["V"], "Z": ["S"], "Y": ["Z", "H"]}[pauli]:
            model.cliff(g, *qubits)
        return
    a, b = qubits
    before = {"ZZ": [], "XX": ["H"], "YY": ["Vi"]}[pauli]
    after = {"ZZ": [], "XX": ["H"], "YY": ["V"]}[pauli]
    for q in qubits:
        for g in before:
            model.cliff(g, q)
    model.cliff("CNot", a, b).cliff("S", b).cliff("CNot", a, b)
    for q in qubits:
        for g in after:
            model.cliff(g, q)
