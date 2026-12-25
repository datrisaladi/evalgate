import json

import numpy as np
import pytest

from evalgate import cli
from evalgate.stats import clustered_binary_ci, paired_binary_ci


@pytest.mark.parametrize("line", [
    '{"id": 1, "metrics": {"m": 1' + "0" * 400 + "}}",
    '{"id": 1, "metrics": {"m": ' + "1" * 5000 + "}}",
    '{"id": 1, "metrics": {"m": 1e308}}',
    '{"id": 1, "metrics": {"m": NaN}}',
    "[" * 100_000,
])
def test_bad_numbers_and_nesting_exit_3(tmp_path, line):
    path = tmp_path / "r.jsonl"
    path.write_text(line)
    assert cli.main(["compare", str(path), str(path)]) == 3


def test_unexpected_crash_is_not_reported_as_fail(monkeypatch):
    def boom(args):
        raise RuntimeError("boom")
    monkeypatch.setattr(cli, "_compare", boom)
    assert cli.main(["compare", "a", "b"]) == 3


def test_clustered_interval_matches_single_trial_interval():
    d = np.array([-1] * 7 + [1] * 3 + [0] * 40)
    assert clustered_binary_ci(d) == pytest.approx(paired_binary_ci(7, 3, 50))


def test_tied_repeated_binary_trials_do_not_pass_a_tiny_set(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text("\n".join(json.dumps({"id": i, "trial": t, "metrics": {"m": 1}})
                              for i in range(20) for t in range(3)))
    assert cli.main(["compare", str(path), str(path)]) == 2
