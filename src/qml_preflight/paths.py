"""Monte Carlo over Pauli paths: gradient size and simulability without any quantum state.

Read backwards, a circuit turns the measured observable into a sum of Pauli strings. A rotation
leaves a string alone when they commute and splits it in two, with weights cos and sin, when they
do not. When every angle is independent and symmetric around zero, the average of cos times sin is
zero, so different paths never interfere on average and squared averages become a random walk on
strings:

    E[<O>^2]    = P(the walk ends in a string made only of I and Z)
    E[(dO/dk)^2] = the same, restricted to walks that split at gate k (with cos and sin swapped)

The walk needs one bit table per sample, so 100 qubits take seconds. The same samples also give the
exact mean squared error of a simulator that drops every string above a given weight. The error
certificate follows Angrisani et al., arXiv 2409.01706.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Estimate:
    samples: int
    second_moment: float
    second_moment_error: float
    grad_second_moment: np.ndarray  # one value per parameter
    grad_error: np.ndarray  # one standard error per parameter
    grad_mean: float  # average over the parameters
    grad_mean_error: float
    cut_error: dict  # weight cutoff: mean squared error of the truncated simulator
    cut_standard_error: dict


def _clifford(name, q, x, z):
    """Conjugate the strings by the gate. Signs are dropped because only squares matter."""
    a = q[0]
    if name in ("H",):
        x[:, a], z[:, a] = z[:, a].copy(), x[:, a].copy()
    elif name in ("S", "Si"):
        z[:, a] ^= x[:, a]
    elif name in ("V", "Vi"):
        x[:, a] ^= z[:, a]
    elif name in ("X", "Y", "Z", "I"):
        pass
    else:
        b = q[1]
        if name == "CNot":
            x[:, b] ^= x[:, a]
            z[:, a] ^= z[:, b]
        elif name == "CZ":
            z[:, b] ^= x[:, a]
            z[:, a] ^= x[:, b]
        elif name == "CY":
            _clifford("S", (b,), x, z)
            _clifford("CNot", q, x, z)
            _clifford("S", (b,), x, z)
        elif name == "Swap":
            x[:, [a, b]] = x[:, [b, a]]
            z[:, [a, b]] = z[:, [b, a]]
        else:
            raise ValueError(name)


def _anticommutes(pauli, qubits, x, z):
    out = np.zeros(len(x), bool)
    for p, q in zip(pauli, qubits, strict=True):
        if p in "XY":
            out ^= z[:, q]
        if p in "ZY":
            out ^= x[:, q]
    return out


def _walk(model, observable, samples, keep, rng):
    """One batch of walks. Returns which ones end well, their peak weight, splits and moves."""
    x = np.zeros((samples, model.n), bool)
    z = np.zeros((samples, model.n), bool)
    for q, p in observable.items():
        x[:, q] = p in "XY"
        z[:, q] = p in "ZY"
    size = (x | z).sum(1)
    peak = size.copy()
    split = np.zeros((model.parameters, samples), bool)
    moved = np.zeros((model.parameters, samples), bool)
    for op in reversed(model.ops):
        q = list(op[2])
        if op[0] == "cliff":
            if len(q) == 1:
                _clifford(op[1], q, x, z)
                continue
            before = (x[:, q] | z[:, q]).sum(1)
            _clifford(op[1], q, x, z)
        else:
            _, pauli, _, k = op
            before = (x[:, q] | z[:, q]).sum(1)
            anti = _anticommutes(pauli, q, x, z)
            move = anti & (rng.random(samples) >= keep)
            split[k], moved[k] = anti, move
            for p, a in zip(pauli, q, strict=True):
                if p in "XY":
                    x[:, a] ^= move
                if p in "ZY":
                    z[:, a] ^= move
        size += (x[:, q] | z[:, q]).sum(1) - before
        np.maximum(peak, size, out=peak)
    return ~x.any(1), peak, split, moved


def estimate(
    model,
    observable,
    samples=20000,
    spread=None,
    cuts=range(1, 11),
    seed=0,
    grad_target=None,
    max_samples=None,
):
    """Average the squared loss and squared gradients over random angles.

    observable  dict from qubit to "X", "Y" or "Z", for example {0: "Z", 1: "Z"}
    spread      standard deviation of Gaussian angles around zero. None means uniform angles
    grad_target keep sampling, up to max_samples, until the average squared gradient is known to
                20 percent or is known to be below this value
    """
    rng = np.random.default_rng(seed)
    keep = keep_probability(spread)
    # The derivative at a gate swaps cos^2 and sin^2, which these weights correct.
    up, down = keep / (1 - keep), (1 - keep) / keep
    batch = min(samples, max(500, 10**8 // max(1, model.parameters)))
    cuts = list(cuts)
    done = hits = 0
    moves = stays = 0
    total = total_sq = 0.0
    above = np.zeros(len(cuts))
    while True:
        ends, peak, split, moved = _walk(model, observable, batch, keep, rng)
        moved, stayed = moved[:, ends], (split & ~moved)[:, ends]
        moves, stays = moves + moved.sum(1), stays + stayed.sum(1)
        per_walk = (up * moved.sum(0) + down * stayed.sum(0)) / max(1, model.parameters)
        total, total_sq = total + per_walk.sum(), total_sq + (per_walk**2).sum()
        above += [(peak[ends] > w).sum() for w in cuts]
        hits += int(ends.sum())
        done += batch
        mean = total / done
        error = np.sqrt(max(0.0, total_sq / done - mean**2) / done)
        if done < samples:
            continue
        if grad_target is None or done >= (max_samples or samples):
            break
        if error < 0.2 * mean or mean + 2 * error + 3 * max(up, down) / done < grad_target:
            break
    grad = (up * moves + down * stays) / done
    square = (up**2 * moves + down**2 * stays) / done
    p, c = hits / done, above / done
    return Estimate(
        samples=done,
        second_moment=p,
        second_moment_error=float(np.sqrt(p * (1 - p) / done)),
        grad_second_moment=grad,
        grad_error=np.sqrt(np.maximum(square - grad**2, 0) / done),
        grad_mean=float(mean),
        grad_mean_error=float(error),
        cut_error=dict(zip(cuts, c.tolist(), strict=True)),
        cut_standard_error=dict(zip(cuts, np.sqrt(c * (1 - c) / done).tolist(), strict=True)),
    )


def keep_probability(spread):
    """Average of cos^2 over the angles."""
    return 0.5 if spread is None else (1 + np.exp(-2 * spread**2)) / 2
