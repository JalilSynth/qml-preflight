"""Command line: check a circuit written in OpenQASM 3, or rebuild the study."""

import argparse
import json
from pathlib import Path


def parse_observable(text):
    """ "Z0*Z1" becomes {0: "Z", 1: "Z"}."""
    out = {}
    for part in text.replace(" ", "").upper().split("*"):
        if len(part) < 2 or part[0] not in "XYZ" or not part[1:].isdigit():
            raise argparse.ArgumentTypeError(f"cannot read {part!r}, use for example Z0*Z1")
        if int(part[1:]) in out:
            raise argparse.ArgumentTypeError(f"qubit {part[1:]} appears twice")
        out[int(part[1:])] = part[0]
    return out


def main(argv=None):
    from .verdict import PRICES

    parser = argparse.ArgumentParser(prog="qml-preflight", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="check one circuit")
    check.add_argument("file", type=Path, help="OpenQASM 3 file with input parameters")
    check.add_argument("--observable", type=parse_observable, required=True, help="like Z0*Z1")
    check.add_argument("--device", choices=sorted(PRICES), default="IQM Garnet")
    check.add_argument("--steps", type=int, default=100, help="training steps to budget")
    check.add_argument("--max-shots", type=int, default=10**4, help="shots per circuit you accept")
    check.add_argument(
        "--spread",
        type=float,
        help="deviation of the starting angles, uniform angles when it is left out",
    )
    check.add_argument("--json", action="store_true")
    study = sub.add_parser("study", help="rebuild the tables and figures of the README")
    study.add_argument("--out", type=Path, default=Path("results"))
    study.add_argument("--quick", action="store_true")
    study.add_argument("--only", nargs="*")
    args = parser.parse_args(argv)
    if args.command == "study":
        from .report import build
        from .study import study as run

        run(args.out, args.quick, only=args.only)
        if not args.quick and not args.only:
            build(args.out)
        return 0
    from braket.circuits import Circuit

    from .circuit import UnsupportedCircuit
    from .verdict import preflight

    try:
        circuit = Circuit.from_ir(args.file.read_text(encoding="utf-8"))
        report = preflight(
            circuit, args.observable, args.device, args.steps, args.max_shots, args.spread
        )
    except UnsupportedCircuit as problem:
        parser.exit(2, f"cannot check this circuit: {problem}\n")
    print(json.dumps(report.as_dict(), indent=1) if args.json else report)
    return 0
