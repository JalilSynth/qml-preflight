"""The experiments behind the README. `qml-preflight study` rebuilds results/."""

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .exact import loss_and_grad
from .families import every
from .paths import estimate
from .surrogate import propagate
from .verdict import preflight


def draw(rng, spread, shape):
    return rng.uniform(-np.pi, np.pi, shape) if spread is None else rng.normal(0, spread, shape)


def exact_moments(model, observable, spread, repeats, seed, batch=50):
    """Mean squared loss and gradient over random angles, each with its standard error."""
    rng = np.random.default_rng([seed, 1])
    losses, grads = [], []
    for start in range(0, repeats, batch):
        size = min(batch, repeats - start)
        loss, grad = loss_and_grad(model, observable, draw(rng, spread, (size, model.parameters)))
        losses.append(loss**2)
        grads.append((grad**2).mean(1))
    a, b = np.concatenate(losses), np.concatenate(grads)
    return a.mean(), a.std() / np.sqrt(repeats), b.mean(), b.std() / np.sqrt(repeats)


def accuracy(index, n):
    """Estimate against brute force at sizes where brute force is possible."""
    name, model, observable, spread = every(n)[index]
    loss, loss_se, grad, grad_se = exact_moments(
        model, observable, spread, 2000 if n < 10 else 500, seed=n
    )
    start = time.time()
    e = estimate(model, observable, 50000, spread, seed=n)
    return {
        "family": name,
        "n": n,
        "parameters": model.parameters,
        "exact_loss2": loss,
        "exact_loss2_se": loss_se,
        "walk_loss2": e.second_moment,
        "walk_loss2_se": e.second_moment_error,
        "exact_grad2": grad,
        "exact_grad2_se": grad_se,
        "walk_grad2": e.grad_mean,
        "walk_grad2_se": e.grad_mean_error,
        "walk_seconds": time.time() - start,
    }


def cutoffs(index, n, angle_sets=300):
    """Predicted against measured error of the truncated simulator, for each weight cutoff."""
    name, model, observable, spread = every(n)[index]
    e = estimate(model, observable, 50000, spread, range(1, n + 1), seed=5)
    theta = draw(np.random.default_rng([index, 9]), spread, (angle_sets, model.parameters))
    exact = loss_and_grad(model, observable, theta)[0]
    rows = []
    for w in range(1, n + 1):
        out = [propagate(model, observable, t, w) for t in theta]
        gap = (np.array([v for v, _ in out]) - exact) ** 2
        rows.append(
            {
                "family": name,
                "n": n,
                "weight": w,
                "predicted": e.cut_error[w],
                "predicted_se": e.cut_standard_error[w],
                "measured": gap.mean(),
                "measured_se": gap.std() / np.sqrt(angle_sets),
                "strings": max(s for _, s in out),
            }
        )
    return rows


def extrapolation(index, target=12, small=(4, 6, 8)):
    """Common shortcut: simulate small versions and extend the exponential trend."""
    name, model, observable, spread = every(target)[index]
    ys = []
    for n in small:
        _, m, o, s = every(n)[index]
        ys.append(np.log2(exact_moments(m, o, s, 1000, seed=n)[2]))
    slope, base = np.polyfit(small, ys, 1)
    truth = exact_moments(model, observable, spread, 200, seed=target, batch=10)
    e = estimate(model, observable, 50000, spread, seed=3, grad_target=1e-7, max_samples=10**6)
    return {
        "family": name,
        "n": target,
        "exact_grad2": truth[2],
        "exact_grad2_se": truth[3],
        "walk_grad2": e.grad_mean,
        "walk_grad2_se": e.grad_mean_error,
        "trend_grad2": 2 ** (base + slope * target),
    }


def descent(index, n, shots, seed, steps=60, rate=0.1):
    """Minimize the loss with Adam and gradients that carry the shot noise of the shift rule."""
    name, model, observable, spread = every(n)[index]
    rng = np.random.default_rng([index, seed])
    theta = draw(rng, spread, model.parameters)
    m = v = 0.0
    first = None
    for i in range(1, steps + 1):
        loss, grad = loss_and_grad(model, observable, theta)
        first = loss[0] if first is None else first
        g = grad[0]
        if shots:
            g = g + rng.normal(0, np.sqrt(max(0.0, 1 - loss[0] ** 2) / (2 * shots)), len(g))
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        theta = theta - rate * (m / (1 - 0.9**i)) / (np.sqrt(v / (1 - 0.999**i)) + 1e-9)
    last = loss_and_grad(model, observable, theta)[0][0]
    return {"family": name, "n": n, "shots": shots, "seed": seed, "first": first, "last": last}


def validation(index, n, seed):
    """Train with the shots that the report recommends, and with ten times fewer."""
    name, model, observable, spread = every(n)[index]
    shots = int(np.ceil(preflight(model, observable, spread=spread).shots_per_circuit))
    exact = descent(index, n, 0, seed)
    row = {
        "family": name,
        "n": n,
        "seed": seed,
        "shots": shots,
        "first": exact["first"],
        "last_exact": exact["last"],
        "last_recommended": descent(index, n, shots, seed)["last"],
    }
    tenth = shots // 10
    return row | {"last_tenth": descent(index, n, tenth, seed)["last"] if tenth else None}


def large(index, n):
    name, model, observable, spread = every(n)[index]
    start = time.time()
    r = preflight(model, observable, spread=spread)
    return {"family": name} | r.as_dict() | {"seconds": time.time() - start}


def _call(job):
    f, args = job
    out = globals()[f](*args)
    print(f, *args, flush=True)
    return out


def plan(quick=False):
    families = range(len(every(4)))
    if quick:
        return {
            "accuracy": [(i, 4) for i in families],
            "cutoffs": [(5, 4)],
            "extrapolation": [],
            "descent": [(0, 4, 100, 0)],
            "validation": [(0, 4, 5)],
            "large": [(0, 30)],
        }
    return {
        "accuracy": [(i, n) for n in (4, 6, 8, 10) for i in families],
        "cutoffs": [(i, 6) for i in families],
        "extrapolation": [(i,) for i in families],
        "descent": [(i, 8, s, k) for i in families for s in (1, 10, 100, 0) for k in range(5)],
        # The deep circuit at 100 qubits has 20,100 parameters and would take hours.
        "validation": [(i, 10, k) for i in families for k in range(5, 10)],
        "large": [(i, n) for n in (30, 60, 100) for i in families if (i, n) != (1, 100)],
    }


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        out.writeheader()
        for r in rows:
            out.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()})


def study(out="results", quick=False, workers=None, only=None):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = {k: v for k, v in plan(quick).items() if v and (only is None or k in only)}
    with ProcessPoolExecutor(workers or os.cpu_count(), mp_context=get_context("spawn")) as pool:
        futures = {k: [pool.submit(_call, (k, a)) for a in v] for k, v in jobs.items()}
        for k, v in futures.items():
            rows = [f.result() for f in v]
            write_csv(out / f"{k}.csv", [r for x in rows for r in (x if k == "cutoffs" else [x])])
    versions = {"numpy": np.__version__}
    (out / "settings.json").write_text(json.dumps({"quick": quick} | versions, indent=1) + "\n")
