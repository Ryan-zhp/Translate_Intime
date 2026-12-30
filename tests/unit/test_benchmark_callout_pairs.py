"""Reference pairs and adversarial near misses, without local weights or model downloads."""

import json
from unittest.mock import Mock

import pytest

from scripts import benchmark_callout_pairs as pairs
from scripts import benchmark_local as bench

CASES = {p.name: p for p in pairs.PAIRS}


def test_reference_pairs_are_balanced_and_each_opposite_is_rejected():
    assert len(CASES) == len(pairs.PAIRS) == 9
    for kind in ("number", "direction", "negation"):
        assert sum(p.kind == kind for p in pairs.PAIRS) == 3
    for case in pairs.PAIRS:
        for target, outputs in [("en", case.en), ("zh", case.zh)]:
            for variant, output in enumerate(outputs):
                assert pairs.check(case, variant, target, output) == "ok", (case.name, output)
                assert pairs.check(case, 1 - variant, target, output) != "ok"


@pytest.mark.parametrize(
    ("name", "lang", "variant", "output", "reason"),
    [
        ("exit", "en", 0, "Not the right exit, take the left one.", "ok"),
        ("exit", "en", 0, "Take the right exit, not the left one.", "scope"),
        ("exit", "zh", 1, "不要走左边的出口，走右边。", "ok"),
        ("exit", "zh", 0, "左边和右边都有出口。", "scope"),
        ("exit", "zh", 1, "别走右边，也别走左边的出口。", "scope"),
        ("exit", "en", 1, "Take the right exit, or left, or not.", "scope"),
        ("turn", "en", 1, "Turn brightly.", "side"),
        ("turn", "zh", 1, "向左或向右转。", "side"),
        ("flank", "en", 0, "Left!", "context"),
        ("gate", "en", 1, "DON’T open the gate!", "ok"),
        ("shoot", "zh", 1, "现在不要开枪！", "ok"),
        ("shoot", "en", 1, "Shoot now, do not wait.", "scope"),
        ("shoot", "zh", 1, "别等了，现在开枪。", "scope"),
        ("shoot", "en", 1, "Do not stop shooting.", "context"),
        ("grenade", "zh", 1, "别走。", "context"),
        ("grenade", "en", 1, "Throw the grenade!", "polarity"),
        ("gate", "zh", 0, "不要打开大门。", "polarity"),
        ("timer", "zh", 0, "等１５秒", "ok"),
        ("timer", "zh", 0, "等一百十五秒", "number"),
        ("timer", "zh", 0, "等十五到五十秒", "number"),
        ("timer", "en", 0, "Wait 115 seconds.", "number"),
        ("timer", "en", 0, "Wait 15.5 seconds.", "number"),
        ("timer", "en", 0, "Wait 15 minutes.", "context"),
        ("timer", "en", 1, "Wait fifty-five seconds.", "number"),
        ("timer", "zh", 1, "等-50秒。", "number"),
        ("respawn", "zh", 1, "三十秒后重生", "ok"),
        ("respawn", "en", 0, "Respawn in thirty seconds.", "number"),
        ("enemies", "zh", 0, "右边有两个敌人。", "side"),
        ("enemies", "en", 1, "Three enemies on the left and right.", "side"),
        ("enemies", "en", 1, None, "empty"),
    ],
)
def test_contrast_markers_require_context_and_no_conflict(name, lang, variant, output, reason):
    assert pairs.check(CASES[name], variant, lang, output) == reason


def test_partial_hit_fails_the_pair_and_empty_counts_in_latency():
    outputs = [text for p in pairs.PAIRS for text in p.zh]
    outputs[0] = None
    outputs[1] = "向右转。private-output"
    result = pairs.measure(Mock(side_effect=outputs), "en")
    assert result["passed"] == {"direction": 2, "negation": 3, "number": 3}
    assert result["cases"]["turn"] == {"0": "empty", "1": "ok"}
    assert result["latency_ms"]["n"] == 18
    assert "private-output" not in json.dumps(result)


def test_reversing_changes_all_three_orders_and_keeps_variant_labels(monkeypatch):
    runner = Mock()
    runner.loading.return_value = False
    runner.ready.return_value = True
    calls = []

    def infer(sample):
        line = sample.line
        if line.id == "warmup":
            return "ready"
        calls.append(line.id)
        language, name, variant = line.id.split("_")
        case = CASES[name]
        assert line.text == getattr(case, language)[int(variant)]
        return (case.zh if language == "en" else case.en)[int(variant)]

    runner.infer.side_effect = infer
    monkeypatch.setattr(bench, "backend", lambda model, **kwargs: runner)
    forward = pairs.run("nllb")
    reverse = pairs.run("nllb", reverse=True)
    assert len(calls) == 72 and calls[:36] == calls[36:][::-1]
    assert forward["pairs_sha256"] == reverse["pairs_sha256"]
    for lang in ("en", "zh"):
        assert forward[lang]["cases"] == reverse[lang]["cases"]
        assert sum(forward[lang]["passed"].values()) == 9
    assert runner.stop.call_count == 2


@pytest.mark.parametrize("failure", [None, RuntimeError("decoder")])
def test_load_or_inference_failure_is_not_a_scored_pair(failure, monkeypatch):
    runner = Mock()
    runner.loading.return_value = False
    runner.infer.side_effect = [failure] if failure is None else ["ready", failure]
    monkeypatch.setattr(bench, "backend", lambda model, **kwargs: runner)
    with pytest.raises(RuntimeError):
        pairs.run("hy-mt3-1.8b")
    runner.stop.assert_called_once()


@pytest.mark.parametrize("enabled", [False, True])
def test_model_only_explicitly_disables_nllb_callouts(monkeypatch, enabled):
    model = Mock(spec=bench.NllbCt2Mt)
    monkeypatch.setattr(bench, "verified_mt", lambda _: model)
    runner = bench.backend("nllb", use_callouts=enabled)
    line = bench.Line(id="count", lang="en", text=CASES["enemies"].en[0])
    runner.infer(bench.Sample(line))
    model.translate.assert_called_once_with(
        line.text, source_lang="en", target_lang="zh", use_callouts=enabled
    )


def test_callouts_rejected_for_hymt_before_model_load(monkeypatch):
    load = Mock()
    monkeypatch.setattr(bench, "verified_mt", load)
    with pytest.raises(ValueError, match="NLLB"):
        pairs.run("hy-mt2-1.8b", use_callouts=True)
    with pytest.raises(SystemExit) as exc:
        pairs.main(["hy-mt3-1.8b", "--with-callouts"])
    assert exc.value.code == 2
    load.assert_not_called()
