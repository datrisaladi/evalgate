import json

import pytest

from evalgate.cli import main
from evalgate.compare import compare
from evalgate.config import Config, MetricConfig, load_config
from evalgate.data import EvalGateError, load_results


def make(path, scores, metric="correct", **extra):
    path.write_text("".join(json.dumps({"id": i, "metrics": {metric: s}, **extra}) + "\n"
                            for i, s in enumerate(scores)), encoding="utf-8")
    return str(path)


@pytest.fixture
def files(tmp_path):
    def build(base, cand, **kw):
        return make(tmp_path / "b.jsonl", base, **kw), make(tmp_path / "c.jsonl", cand, **kw)
    return build


def test_exit_codes(files):
    base = [1] * 400
    assert main(["compare", *files(base, base)]) == 0
    assert main(["compare", *files(base, [0] * 40 + [1] * 360)]) == 1
    pair = files([1] * 30, [0] * 2 + [1] * 28)
    assert main(["compare", *pair]) == 2
    assert main(["compare", *pair, "--allow-inconclusive"]) == 0


def test_usage_error_is_not_confused_with_inconclusive():
    with pytest.raises(SystemExit) as exc:
        main(["compare"])
    assert exc.value.code == 3


def test_mismatched_ids(files, capsys):
    assert main(["compare", *files([1] * 30, [1] * 28)]) == 3
    assert "2 only in baseline ('28', '29')" in capsys.readouterr().err


def test_duplicate_ids_and_trials(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"id":"a","metrics":{"m":1}}\n{"id":"a","metrics":{"m":0}}\n')
    with pytest.raises(EvalGateError, match="line 2: duplicate id 'a'.*trial"):
        load_results(p)
    p.write_text('{"id":"a","trial":0,"metrics":{"m":1}}\n{"id":"a","trial":1,"metrics":{"m":0}}\n')
    assert len(load_results(p)["a"]) == 2


@pytest.mark.parametrize("line,message", [
    ("{oops", "invalid JSON"), ("[1]", "JSON object"), ('{"metrics":{"m":1}}', "'id'"),
    ('{"id":1,"metrics":{}}', "non-empty"), ('{"id":1,"metrics":{"m":"x"}}', "finite number"),
    ('{"id":1,"metrics":{"m":NaN}}', "finite number"), ("", "no results"),
])
def test_bad_rows(tmp_path, line, message):
    p = tmp_path / "x.jsonl"
    p.write_text(line + "\n")
    with pytest.raises(EvalGateError, match=message):
        load_results(p)


def test_lower_is_better_flips_direction(files):
    b, c = files([1.0 + i % 3 for i in range(60)], [2.0 + i % 3 for i in range(60)], metric="latency")
    b, c = load_results(b), load_results(c)
    assert compare(b, c, Config())["verdict"] == "PASS"
    lower = Config(metrics=[MetricConfig("latency", higher_is_better=False)])
    assert compare(b, c, lower)["verdict"] == "FAIL"


def test_trials_are_clustered_not_counted_as_examples(tmp_path):
    def write(name, bad):
        p = tmp_path / name
        p.write_text("".join(json.dumps({"id": i, "trial": t, "metrics": {"m": int(i >= bad)}}) + "\n"
                             for i in range(25) for t in range(20)))
        return load_results(p)
    r = compare(write("b", 0), write("c", 3), Config())
    m = r["metrics"][0]
    assert m["n"] == 25 and "cluster" in m["method"]
    assert m["p_value"] == pytest.approx(0.25)  # 3 clusters, not 60 rows
    assert r["verdict"] == "INCONCLUSIVE"


def test_non_gating_metric_does_not_block(files):
    b, c = files([1] * 100, [0] * 50 + [1] * 50)
    b, c = load_results(b), load_results(c)
    for side in (b, c):
        for rows in side.values():
            rows[0]["metrics"]["ok"] = 0.5
    cfg = Config(metrics=[MetricConfig("ok"), MetricConfig("correct", gate=False)])
    r = compare(b, c, cfg)
    assert r["verdict"] == "PASS" and r["metrics"][1]["verdict"] == "FAIL"


def test_reports_escape_untrusted_names(files, tmp_path):
    b, c = files([1] * 30, [1] * 30, metric="<script>|x", slices={"t": "<img>"})
    out = tmp_path / "out"
    main(["compare", b, c, "--slice", "t", "--html", str(out / "r.html"),
          "--json", str(out / "r.json"), "--markdown", str(out / "r.md")])
    html, md = (out / "r.html").read_text(), (out / "r.md").read_text()
    assert "<script>" not in html + md and "<img>" not in html + md
    assert "&lt;script&gt;\\|x" in md
    data = json.loads((out / "r.json").read_text())
    assert data["slices"][0]["value"] == "<img>"


def test_toml_and_yaml_configs_agree(tmp_path):
    pytest.importorskip("yaml")
    t, y = tmp_path / "c.toml", tmp_path / "c.yaml"
    t.write_text('margin = 0.03\n[[metrics]]\nname = "m"\ngate = true\n')
    y.write_text("margin: 0.03\nmetrics:\n  - name: m\n    gate: true\n")
    assert load_config(t) == load_config(y)


@pytest.mark.parametrize("text,message", [
    ("alhpa = 1", "unknown setting"), ("alpha = 2", "alpha"), ("margin = -1", "margin"),
    ("[[metrics]]\ngate = true", "name"), ("alpha =", "invalid TOML"),
])
def test_bad_config(tmp_path, text, message):
    p = tmp_path / "c.toml"
    p.write_text(text)
    with pytest.raises(EvalGateError, match=message):
        load_config(p)


def test_same_seed_same_result(files):
    b, c = files([i % 7 / 7 for i in range(50)], [i % 5 / 5 for i in range(50)])
    b, c = load_results(b), load_results(c)
    assert compare(b, c, Config(seed=3)) == compare(b, c, Config(seed=3))


def test_power_command(capsys):
    assert main(["power", "--effect", "0.05", "--discordant", "0.2"]) == 0
    assert "paired examples" in capsys.readouterr().out
    assert main(["power", "--effect", "0.3", "--discordant", "0.2"]) == 3
