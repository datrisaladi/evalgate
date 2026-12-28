import pytest

from evalgate.compare import compare
from evalgate.config import Config, MetricConfig
from evalgate.data import EvalGateError
from evalgate.report import to_html, to_markdown


def samples(candidate):
    return {str(i): [{"metrics": {"quality": int((i >= 20) == candidate), "cost": 1},
                      "slices": {"language": "small" if i < 20 else "large"}}]
            for i in range(100)}


def test_improvement_can_hide_a_regression():
    base, cand = samples(False), samples(True)
    cfg = Config(slices=["language"], metrics=[MetricConfig("quality"), MetricConfig("cost", gate=False)])
    assert compare(base, cand, cfg)["verdict"] == "PASS"
    cfg.gate_slices = True
    result = compare(base, cand, cfg)
    assert result["verdict"] == "FAIL"
    assert "language=small" in result["reason"]
    strongest = min((r for r in result["slices"] if r.get("gate")), key=lambda r: r["p_value"])
    assert strongest["p_adjusted"] == pytest.approx(3 * strongest["p_value"], abs=0)
    assert "language=small" in to_html(result) and "language=small" in to_markdown(result)


def test_small_group_cannot_certify_release():
    base, cand = samples(False), samples(True)
    for data in (base, cand):
        data.pop("0")
    cfg = Config(slices=["language"], gate_slices=True, metrics=[MetricConfig("quality")])
    assert compare(cand, base, cfg)["slices"][1]["verdict"] == "INCONCLUSIVE"
    for data in (base, cand):
        data["1"][0]["slices"].clear()
    with pytest.raises(EvalGateError, match="missing gated slice"):
        compare(base, cand, cfg)


@pytest.mark.parametrize("label", ["  ", 1, False, ["small"]])
def test_ambiguous_labels_are_rejected(label):
    data = samples(False)
    data["1"][0]["slices"]["language"] = label
    with pytest.raises(EvalGateError, match="consistent"):
        compare(data, data, Config(slices=["language"], gate_slices=True))
