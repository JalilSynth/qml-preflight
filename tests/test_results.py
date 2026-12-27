"""The numbers quoted in the README have to come from the committed tables."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from qml_preflight import report
from qml_preflight.cli import main, parse_observable

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results"
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_summary_and_readme(tmp_path):
    for path in RESULTS.glob("*.csv"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    s = report.summary(tmp_path)
    old = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    assert s["accuracy"]["within_2_errors"] == old["accuracy"]["within_2_errors"]
    a, c = s["accuracy"], s["cutoffs"]
    assert f"{a['within_2_errors']} of {a['cases']} within two standard errors" in README
    assert f"{c['within_2_errors']} of {c['cases']} within two standard errors" in README
    walk = [v["walk"] for v in s["size_12"].values()]
    trend = [v["trend"] for v in s["size_12"].values()]
    better = sum(w < t for w, t in zip(walk, trend, strict=True))
    assert f"closer in {better} of 9 families" in README
    assert f"off: {np.median(walk):.2f}, against {np.median(trend):.2f}" in README
    good = [v["recommended"] for v in s["training"].values()]
    poor = [v["tenth"] for v in s["training"].values() if v["tenth"] is not None]
    assert f"{min(good):.0%} to {max(good):.0%} of the progress" in README
    assert f"{min(poor):.0%} to {max(poor):.0%} |" in README


def test_observable_parser():
    assert parse_observable("z0 * X12") == {0: "Z", 12: "X"}
    for bad in ("Z", "Q1", "Z0*Z0"):
        with pytest.raises(Exception, match="cannot read|twice"):
            parse_observable(bad)


def test_command_line_example(capsys):
    main(["check", str(ROOT / "examples/ising_30.qasm"), "--observable", "Z14*Z15"])
    shown = capsys.readouterr().out
    assert "LAPTOP: the observable only reaches 1,770 Pauli strings" in shown
    for line in shown.strip().splitlines():
        assert line in README


def test_command_line_explains_a_refusal(tmp_path, capsys):
    file = tmp_path / "shared.qasm"
    file.write_text("OPENQASM 3.0;\ninput float a;\nqubit[2] q;\nrx(a) q[0];\nrx(a) q[1];\n")
    with pytest.raises(SystemExit) as stop:
        main(["check", str(file), "--observable", "Z0"])
    assert stop.value.code == 2
    assert "more than one gate" in capsys.readouterr().err


def test_code_comments_have_no_dashes():
    for path in [*ROOT.glob("src/**/*.py"), *ROOT.glob("tests/*.py")]:
        for line in path.read_text(encoding="utf-8").splitlines():
            comment = re.search(r"(?:^|\s)#\s(.*)", line)
            if comment:
                assert not re.search(r"[a-z,] [-\u2013\u2014] |[\u2013\u2014]", comment[1]), line
