"""Turn the estimate into a decision with a price."""

from dataclasses import asdict, dataclass
from math import comb

import numpy as np

from .circuit import Model, from_braket
from .orbit import orbit_size
from .paths import estimate, keep_probability

# On demand prices in US dollars, (per task, per shot). Read on https://aws.amazon.com/braket/pricing/
PRICES_DATE = "2026-12-21"
PRICES = {
    "AQT IBEX-Q1": (0.30, 0.0235),
    "IonQ Forte": (0.30, 0.08),
    "IQM Emerald": (0.30, 0.0016),
    "IQM Garnet": (0.30, 0.00145),
    "Rigetti Cepheus": (0.30, 0.000425),
}
STATEVECTOR_QUBITS = 25  # 2**25 amplitudes take 0.5 GB
MAX_STRINGS = 10**7
RELATIVE_ERROR = 0.01
# Typical gradient component over its shot noise. Adam averages over many steps, so training still
# works well below one. The value comes from the training test in the README.
TARGET_SNR = 0.3


def light_cone(model, observable):
    """Qubits that can influence the measured observable."""
    cone = set(observable)
    for op in reversed(model.ops):
        if cone & set(op[2]):
            cone |= set(op[2])
    return cone


def string_bound(n, weight):
    """Number of Pauli strings on n qubits with at most this weight."""
    return sum(comb(n, k) * 3**k for k in range(weight + 1))


@dataclass
class Report:
    qubits: int
    parameters: int
    two_qubit_gates: int
    light_cone: int
    loss_rms: float
    gradient_rms: float
    gradient_rms_upper: float
    shots_per_circuit: float  # so that a typical gradient component reaches TARGET_SNR
    device: str
    cost_per_step: float
    cost_total: float
    cutoff: int | None
    cutoff_error: float | None
    orbit: int | None  # Pauli strings the observable can reach, None when too many to count
    samples: int
    verdict: str
    reason: str

    def as_dict(self):
        return asdict(self)

    def __str__(self):
        flat = self.verdict in ("flat", "undetermined")
        sign, word = (">", "at least ") if flat else ("", "")
        cut = (
            "none found"
            if self.cutoff is None
            else (f"weight {self.cutoff}, relative squared error {self.cutoff_error:.2g}")
        )
        return "\n".join(
            [
                f"verdict             {self.verdict.upper()}: {self.reason}",
                f"circuit             {self.qubits} qubits, {self.parameters} parameters, "
                f"{self.two_qubit_gates} two qubit gates, light cone of {self.light_cone}",
                f"typical loss        {self.loss_rms:.3g}",
                f"typical gradient    {self.gradient_rms:.3g} "
                f"(below {self.gradient_rms_upper:.3g})",
                f"shots per circuit   {sign}{self.shots_per_circuit:,.0f}",
                f"{self.device:<20}{word}${self.cost_per_step:,.0f} per step, "
                f"${self.cost_total:,.0f} in total",
                f"classical cutoff    {cut}",
                f"reachable strings   {self.orbit or 'not counted, or over 200,000'}",
                f"samples             {self.samples:,}",
            ]
        )


def preflight(
    circuit,
    observable,
    device="IQM Garnet",
    steps=100,
    max_shots=10**4,
    spread=None,
    samples=20000,
    max_samples=2_000_000,
    seed=0,
):
    """Decide whether a circuit is worth a QPU. circuit is a Model or a Braket circuit.

    flat          the shot noise hides the gradient, even with max_shots per circuit
    laptop        one of the classical simulators checked here reproduces the circuit
    candidate     gradients are visible and none of those simulators works
    undetermined  the sampling budget ended before the gradient could be told from zero
    """
    model = circuit if isinstance(circuit, Model) else from_braket(circuit)
    if not model.parameters:
        raise ValueError("the circuit has no free parameters")
    cuts = range(1, min(model.n, 12) + 1)
    e = estimate(
        model,
        observable,
        samples,
        spread,
        cuts,
        seed,
        grad_target=TARGET_SNR**2 / (2 * max_shots),
        max_samples=max_samples,
    )
    keep = keep_probability(spread)
    upper = e.grad_mean + 2 * e.grad_mean_error + 3 * max(1.0, keep / (1 - keep)) / e.samples
    resolved = e.grad_mean > 3 * e.grad_mean_error
    # Parameter shift: two circuits per parameter, variance (1 - <O>^2) / (2 shots).
    noise = TARGET_SNR**2 * (1 - e.second_moment) / 2
    shots = max(1.0, noise / (e.grad_mean if resolved else upper))
    per_task, per_shot = PRICES[device]
    step = 2 * model.parameters * (per_task + max(100.0, shots) * per_shot)

    cone = len(light_cone(model, observable))
    cutoff = error = None
    if e.second_moment > 0:
        for w in cuts:
            high = e.cut_error[w] + 2 * e.cut_standard_error[w] + 3 / e.samples
            if high <= RELATIVE_ERROR * e.second_moment and string_bound(cone, w) <= MAX_STRINGS:
                cutoff, error = w, e.cut_error[w] / e.second_moment
                break
    orbit = None
    if shots > max_shots:
        verdict = "flat"
        reason = f"needs more than {max_shots:,} shots per circuit to see a gradient"
    elif not resolved:
        verdict = "undetermined"
        reason = "no gradient was seen, but the samples do not rule one out"
    elif cone <= STATEVECTOR_QUBITS:
        verdict, reason = "laptop", f"only {cone} qubits matter, a state vector is enough"
    elif cutoff is not None:
        verdict = "laptop"
        reason = f"dropping Pauli strings above weight {cutoff} keeps the answer"
    else:
        orbit = orbit_size(model, observable)
        if orbit is not None:
            verdict = "laptop"
            reason = f"the observable only reaches {orbit:,} Pauli strings, an exact simulation"
        else:
            verdict = "candidate"
            reason = "gradients are visible and the simulators tried here do not reproduce it"
    return Report(
        qubits=model.n,
        parameters=model.parameters,
        two_qubit_gates=model.two_qubit_gates(),
        light_cone=cone,
        loss_rms=float(np.sqrt(e.second_moment)),
        gradient_rms=float(np.sqrt(e.grad_mean)),
        gradient_rms_upper=float(np.sqrt(upper)),
        shots_per_circuit=shots,
        device=device,
        cost_per_step=step,
        cost_total=step * steps,
        cutoff=cutoff,
        cutoff_error=error,
        orbit=orbit,
        samples=e.samples,
        verdict=verdict,
        reason=reason,
    )
