"""Exercise the offline TTS → ASR screen without model files, audio hardware or network."""

import json
from unittest.mock import Mock

import pytest

from scripts import benchmark_voice_risk as risk


@pytest.fixture
def engines(monkeypatch):
    voice, asr = Mock(), Mock()
    for runner in (voice, asr):
        runner.loading.return_value = False
        runner.ready.return_value = True
    voice.infer.side_effect = lambda s: s.line.text.encode("utf-16-le")

    def recognize(sample):
        voice.stop.assert_called_once()
        assert sample.line.id == "probe" and sample.line.text == "_"
        return sample.pcm.decode("utf-16-le")

    asr.infer.side_effect = recognize
    monkeypatch.setattr(risk, "offline", Mock(enabled=lambda: True))
    monkeypatch.setattr(risk, "logger", Mock())
    monkeypatch.setattr(risk.tts, "verify_files", Mock(return_value="signature"))
    monkeypatch.setattr(risk.tts, "backend", Mock(return_value=voice))
    monkeypatch.setattr(risk.bench, "backend", Mock(return_value=asr))
    return voice, asr


def test_same_pairs_in_both_orders_no_pcm_or_transcripts_exported(engines):
    voice, asr = engines
    forward = risk.run("melo", 1.10)
    cfg = risk.tts.backend.call_args.args[0]
    assert cfg.economy_kokoro_speed == 1.10
    assert cfg.economy_tts_backend == "melo" and cfg.device_preference == "cpu"
    risk.bench.backend.assert_called_once_with("zip-en")
    asr.stop.assert_called_once()
    voice.stop.reset_mock()
    reverse = risk.run("kokoro", 1.30, reverse=True)
    calls = [c.args[0].line for c in voice.infer.call_args_list]
    assert len(calls) == 48 and calls[:24] == calls[24:][::-1]
    assert forward["corpus_sha256"] == reverse["corpus_sha256"]
    assert forward["cases"] == reverse["cases"]
    assert forward["pairs"] == 12 and forward["empty"] == 0
    assert forward["passed"] == {"direction": 3, "number": 3, "negation": 3, "name": 3}
    assert all(line.text not in json.dumps(forward) for line in calls)


@pytest.mark.parametrize("kind", ["direction", "number", "negation", "name"])
def test_substituting_the_other_variant_fails_the_entire_pair(engines, kind):
    _, asr = engines
    case = next(c for c in risk.cases() if (c.pair.kind if c.pair else "name") == kind)
    other = next(c for c in risk.cases() if c.name == case.name and c.variant == 1)
    asr.infer.side_effect = [other.text if c == case else c.text for c in risk.cases()]
    result = risk.run("melo", 0.92)
    assert result["passed"][kind] == 2 and sum(result["passed"].values()) == 11
    assert result["cases"][case.name]["0"] == "other_variant"
    assert result["cases"][case.name]["1"] == "ok"


@pytest.mark.parametrize("bad_pcm", [None, b"", b"x", b"\x00\x00"])
def test_invalid_synthesis_is_not_scored_or_sent_to_asr(engines, bad_pcm):
    voice, _ = engines
    voice.infer.side_effect = [b"ab", bad_pcm]
    with pytest.raises(RuntimeError, match="PCM"):
        risk.run("melo", 1.10)
    voice.stop.assert_called_once()
    risk.bench.backend.assert_not_called()


def test_empty_recognition_flags_pair_and_cli_does_not_print_hypotheses(engines, capsys):
    _, asr = engines
    asr.infer.side_effect = [None] + ["private hypothesis"] * 23
    assert risk.main(["kokoro", "--speed", "1.30", "--reverse"]) == 1
    text = capsys.readouterr().out
    report = json.loads(text)
    assert report["reverse"] and report["empty"] == 1
    assert report["speed"] == 1.3 and "private" not in text
    asr.stop.assert_called_once()


def test_decoder_failure_stops_asr_without_publishing_partial_scores(engines):
    _, asr = engines
    asr.infer.side_effect = RuntimeError("decoder")
    with pytest.raises(RuntimeError, match="decoder"):
        risk.run("kokoro", 0.92)
    asr.stop.assert_called_once()


def test_rejects_online_mode_and_unknown_speed_before_model_load(engines, monkeypatch):
    monkeypatch.setattr(risk.offline, "enabled", lambda: False)
    with pytest.raises(ValueError, match="离线"):
        risk.run("melo", 1.30)
    with pytest.raises(SystemExit, match="2"):
        risk.main(["melo", "--speed", "1.4"])
    risk.tts.verify_files.assert_not_called()


@pytest.fixture
def dual_engines(engines):
    voice, primary = engines
    secondary = Mock()
    secondary.loading.return_value = False
    secondary.ready.return_value = True

    def load(name):
        if name == "zip-en":
            return primary
        assert name == "sensevoice"
        primary.stop.assert_called_once()
        return secondary

    risk.bench.backend.side_effect = load
    secondary.infer.side_effect = primary.infer.side_effect
    return voice, primary, secondary


@pytest.mark.parametrize("reverse", [False, True])
def test_cross_check_reuses_exact_pcm_and_preserves_variant_identity(dual_engines, reverse):
    voice, primary, secondary = dual_engines
    report = risk.run("melo", 1.10, reverse=reverse, cross_check=True)
    assert voice.infer.call_count == 24
    assert primary.infer.call_count == secondary.infer.call_count == 24
    for first, second in zip(
        primary.infer.call_args_list, secondary.infer.call_args_list, strict=True
    ):
        assert first.args[0].pcm is second.args[0].pcm
    assert report["asr"] != report["secondary"]["asr"]
    assert report["cases"] == report["secondary"]["cases"]
    assert report["comparison"] == {
        "both_pass": 24,
        "primary_only": 0,
        "secondary_only": 0,
        "neither_pass": 0,
    }
    assert report["reference_words"] == report["secondary"]["reference_words"] == 90
    assert report["word_edits"] == report["secondary"]["word_edits"] == 0
    secondary.stop.assert_called_once()


def test_cross_check_distinguishes_disagreement_from_joint_failure(dual_engines):
    _, primary, secondary = dual_engines
    original = [c.text for c in risk.cases()]
    first = original.copy()
    second = original.copy()
    first[0] = original[1]
    second[1] = original[0]
    first[2] = None
    second[2] = "private hypothesis"
    primary.infer.side_effect = first
    secondary.infer.side_effect = second
    report = risk.run("kokoro", 1.30, cross_check=True)
    assert report["comparison"] == {
        "both_pass": 21,
        "primary_only": 1,
        "secondary_only": 1,
        "neither_pass": 1,
    }
    assert report["cases"]["turn"]["0"] == "other_variant"
    assert report["secondary"]["cases"]["turn"]["0"] == "ok"
    assert report["word_edits"] == 1 + len(risk.bench.units(original[2], "en"))
    assert report["empty"] == 1 and report["secondary"]["empty"] == 0
    assert "private" not in json.dumps(report)


@pytest.mark.parametrize("empty_primary", [False, True])
def test_cross_check_cli_counts_empties_on_either_side(dual_engines, capsys, empty_primary):
    _, primary, secondary = dual_engines
    muted = primary if empty_primary else secondary
    muted.infer.side_effect = [None] * 24
    assert risk.main(["melo", "--speed", "0.92", "--cross-check"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["empty"] + report["secondary"]["empty"] == 24
    assert report["comparison"]["secondary_only" if empty_primary else "primary_only"] == 24
    assert report["word_edits"] + report["secondary"]["word_edits"] == 90


@pytest.mark.parametrize("failure", ["primary", "secondary", "loading"])
def test_failed_cross_check_does_not_publish_one_recognizer_as_two(dual_engines, capsys, failure):
    _, primary, secondary = dual_engines
    if failure == "loading":
        secondary.ready.return_value = False
    else:
        runner = primary if failure == "primary" else secondary
        runner.infer.side_effect = RuntimeError("decoder")
    with pytest.raises(ValueError if failure == "loading" else RuntimeError):
        risk.main(["kokoro", "--speed", "1.10", "--cross-check"])
    assert not capsys.readouterr().out
    primary.stop.assert_called_once()
    if failure == "primary":
        secondary.start.assert_not_called()
    else:
        secondary.stop.assert_called_once()


@pytest.mark.parametrize("reverse", [False, True])
def test_zh_cli_uses_bilingual_asr_and_character_counts(engines, reverse, capsys):
    voice, primary = engines
    secondary = Mock()
    secondary.ready.return_value = True
    secondary.loading.return_value = False
    secondary.infer.side_effect = primary.infer.side_effect
    risk.bench.backend.side_effect = [primary, secondary]
    args = ["kokoro", "--speed", "1.10", "--lang", "zh", "--cross-check"]
    assert risk.main(args + (["--reverse"] if reverse else [])) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["lang"] == "zh" and report["reverse"] is reverse
    assert [c.args[0] for c in risk.bench.backend.call_args_list] == ["zip-zh-en", "sensevoice"]
    for screen in (report, report["secondary"]):
        assert screen["pairs"] == 15
        assert screen["passed"] == dict.fromkeys(
            ("direction", "number", "negation", "name", "mixed"), 3
        )
        assert screen["reference_chars"] == 164 and screen["char_edits"] == 0
        assert "reference_words" not in screen and "word_edits" not in screen
    assert report["comparison"]["both_pass"] == 30
    for call, first, second in zip(
        voice.infer.call_args_list,
        primary.infer.call_args_list,
        secondary.infer.call_args_list,
        strict=True,
    ):
        assert call.args[0].line.lang == first.args[0].line.lang == second.args[0].line.lang == "zh"
        assert first.args[0].pcm is second.args[0].pcm
        assert call.args[0].line.text not in json.dumps(report, ensure_ascii=False)


@pytest.mark.parametrize("kind", ["direction", "number", "negation", "name", "mixed"])
def test_zh_opposite_variant_is_not_an_acceptable_substitute(kind):
    group = [case for case in risk.cases("zh") if case.kind == kind]
    for case, other in zip(group[::2], group[1::2], strict=True):
        assert case.score(other.text) == other.score(case.text) == "other_variant"


def test_mixed_requires_whole_normalized_phrase_not_just_one_letter(engines):
    _, asr = engines
    batch = risk.cases("zh")
    replacements = {"回防 A 点。": "回防ａ点！", "回防 B 点。": "B", "注意 A Long。": "？！"}
    asr.infer.side_effect = [replacements.get(c.text, c.text) for c in batch]
    report = risk.run("melo", 0.92, lang="zh")
    assert report["cases"]["site"] == {"0": "ok", "1": "phrase"}
    assert report["cases"]["lane"] == {"0": "empty", "1": "ok"}
    assert report["passed"]["mixed"] == 1 and report["empty"] == 1
    assert report["char_edits"] == 10


def test_unknown_risk_language_rejected_before_model_loading(engines):
    with pytest.raises(ValueError, match="中文"):
        risk.run("melo", 0.92, lang="ja")
    risk.tts.verify_files.assert_not_called()
