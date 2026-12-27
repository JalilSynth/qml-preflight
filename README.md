# qml-preflight

Three questions to ask before paying for quantum hardware to train a circuit: will the gradient be visible above the shot noise, can a laptop simulate it, and what would it cost? `qml-preflight` answers them from the circuit alone, without simulating any quantum state, so it also works at 100 qubits.

```
$ qml-preflight check examples/ising_30.qasm --observable Z14*Z15

verdict             LAPTOP: the observable only reaches 1,770 Pauli strings, an exact simulation
circuit             30 qubits, 826 parameters, 406 two qubit gates, light cone of 30
typical loss        0.224
typical gradient    0.0547 (below 0.0577)
shots per circuit   14
IQM Garnet          $735 per step, $73,514 in total
classical cutoff    none found
reachable strings   1770
samples             20,000
```

In that example, a training budget of about $73,500 on a QPU would buy something that a laptop computes exactly.

## Does it work?

| Check | Result |
|---|---|
| Average squared gradient against state vectors, 9 circuit families, 4 to 10 qubits | 35 of 36 within two standard errors, the last one at 2.6 |
| Same at 12 qubits, against the usual shortcut of simulating 4, 6 and 8 qubits and extending the trend | closer in 7 of 9 families. Median factor off: 1.03, against 1.60 for the trend |
| Predicted error of a truncated classical simulator, against the measured one | 37 of 40 within two standard errors |
| Training 10 qubit circuits with the recommended shots (45 runs) | 96% to 100% of the progress of training without shot noise |
| Training with ten times fewer shots | 63% to 94% |

![Predicted against exact](results/accuracy.png)

Everything runs on a CPU at no cost. No QPU was used, and no quantum advantage is claimed.

## How it works

Read backwards, a circuit turns the measured observable into a sum of Pauli strings. A Pauli rotation leaves a string alone when they commute, and splits it in two, with weights cos θ and sin θ, when they do not. If the angles are independent and symmetric around zero, the average of cos θ · sin θ is zero, so paths do not interfere on average and squared averages become a random walk on strings:

- **Gradient size.** The average of the squared gradient for *every* parameter comes from the same set of walks.
- **Classical simulability.** The same walks give the exact mean squared error of a simulator that drops the strings above a given weight. This certificate is from [Angrisani et al., 2409.01706](https://arxiv.org/abs/2409.01706).
- **Free fermions and other small cases.** After moving the Clifford gates aside, the tool counts every string that the observable can reach. If they are few, the circuit has an exact classical simulation at any depth.

Then it computes the shots needed with the parameter shift rule and the price on Amazon Braket.

The idea of asking both questions together comes from [Cerezo et al., 2312.09121](https://arxiv.org/abs/2312.09121), who argue that most circuits with provably visible gradients can also be simulated classically. For a recent way to test trainability on the quantum computer itself, see [Xie et al., 2611.18378](https://arxiv.org/abs/2611.18378).

### Verdicts

| | Meaning |
|---|---|
| `flat` | The shot noise hides the gradient, even with the largest number of shots you accept (10,000 per circuit by default) |
| `laptop` | One of these reproduces the circuit: a state vector of the light cone (up to 25 qubits), dropping heavy Pauli strings with 1% error, or following all the reachable strings |
| `candidate` | The gradient is visible and none of those simulators works. **It is not a proof that the circuit is hard to simulate**: tensor networks, for example, are not tried |
| `undetermined` | The sampling budget ended first |

## What it says about known circuits

| Family | 30 qubits | 100 qubits |
|---|---|---|
| Hardware efficient, 2 layers | laptop, light cone of 8 | laptop, light cone of 8 |
| Same, but reading all the qubits at once | flat | flat |
| Hardware efficient, one layer per qubit | candidate, 4,327 shots | not run (flat at 60) |
| Same, starting from small angles (0.1) | laptop, weight 3 is enough | candidate |
| Ising chain, one layer per qubit | laptop, 1,770 strings | laptop, 19,900 strings |
| Matchgates, one layer per qubit | laptop, 1,770 strings | laptop, 19,900 strings |
| Convolutional | candidate, 652 shots | flat |
| Rotations on random pairs, 4 per qubit | candidate, 36 shots | candidate, 330 shots |

These agree with what is known: reading all the qubits hides the gradient even in shallow circuits, and the last two chains are free fermions in disguise, with exactly n(2n − 1) strings. At 100 qubits each check took 20 seconds or less.

"Flat" is a statement about a budget, not about scaling. The gradients of the convolutional circuit shrink slowly, but at 100 qubits they already need more than 10,000 shots.

## Use it

With [uv](https://docs.astral.sh/uv/) installed:

```
uv run --locked qml-preflight check my_circuit.qasm --observable Z0 --device "IonQ Forte" --steps 200
```

The file is OpenQASM 3 with input parameters, which is what `circuit.to_ir("OPENQASM").source` writes in the Braket SDK. From Python:

```python
from braket.circuits import Circuit, FreeParameter
from qml_preflight import preflight

circuit = Circuit().ry(0, FreeParameter("t0")).cnot(0, 1).rx(1, FreeParameter("t1"))
print(preflight(circuit, {1: "Z"}, device="IQM Garnet", steps=100))
```

Add `spread=0.1` (or `--spread 0.1`) to study Gaussian starting angles instead of uniform ones.

### What it refuses

Some circuits would make the estimate biased, so the tool stops and explains why instead of answering:

- A parameter used by more than one gate, as in standard QAOA.
- A rotation with a fixed angle that is not a multiple of π/2, and the T gate. Data encoding angles have to be free parameters, which averages over the data.
- Observables that are a sum of terms. Check the terms one by one.

## Limits

- The averages are over random starting angles. They say how training begins, not how it ends.
- The recommended shots aim for a gradient component of 0.3 times its noise. That number was chosen with 8 qubit circuits and then tested with 10 qubit circuits of the same families.
- The gradient is averaged over all the parameters. The per parameter values are in `estimate(...)`.
- Prices were read on the [Braket pricing page](https://aws.amazon.com/braket/pricing/) as of 2026-12-21 and change. The estimate runs one task per circuit, bills at least 100 shots, and ignores error mitigation, which costs more, and program sets, which cost less.
- Noise of the machine is not included. It makes gradients smaller and simulation easier.

## Rebuild the tables

```
uv run --locked qml-preflight study    # about 15 minutes on 4 CPU cores
uv run --locked pytest
```

The tests compare four independent routes (state vectors, Pauli propagation, the Braket simulator and the walk) on random circuits with every supported gate.

## License

MIT
