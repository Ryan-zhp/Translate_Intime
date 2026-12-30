from __future__ import annotations

import wave
from unittest.mock import Mock

import pytest

from scripts import benchmark_local as bench


def test_empty_and_inserted_words_count_in_pooled_error_rate():
    a, b = bench.samples("nllb", None, "en")[:2]
    group = [bench.Sample(x.line, b"\0" * 32000) for x in (a, b)]
    result = bench.measure(group, Mock(side_effect=[None, b.line.text + " again"]), False)
    assert result["errors"] == 5 and result["units"] == 9
    assert result["empty"] == ["en01"] and result["audio_s"] == 2
    assert "outputs" not in result
    changed = bench.measure([bench.Sample(a.line, b"\1" * 32000), group[1]], lambda _: None, False)
    assert changed["sha256"] != result["sha256"]


def test_scoring_keeps_negation_digits_and_wrong_language():
    assert bench.units("DON’T open!", "en") == ["don't", "open"]
    assert bench.units("３，左边。", "zh") == ["3", "左", "边"]
    assert bench.units("左边", "en") == ["左", "边"]
    assert bench.edits(list("不要走"), list("要走")) == 1
    first = bench.samples("nllb", None, "en")[0]
    assert bench.matches(first.line, "别开门！")
    assert not bench.matches(first.line, "开门！")
    result = bench.measure([first], lambda _: "请不要开门", True)
    assert result["hits"] == 1 and result["outputs"] == {"en01": "请不要开门"}


def test_refuse_wrong_mode_or_language_before_loading(tmp_path):
    with pytest.raises(ValueError, match="纯英文"):
        bench.samples("zip-en", tmp_path, "both")
    for model, path in [("x-asr", None), ("nllb", tmp_path)]:
        with pytest.raises(ValueError, match="--audio"):
            bench.samples(model, path, "both")
    with pytest.raises(FileNotFoundError):
        bench.samples("sensevoice", tmp_path, "zh")
    file = tmp_path / "en01.wav"
    with wave.open(str(file), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "NONE"))
        wav.writeframes(b"\x00" * 100)
    with pytest.raises(ValueError, match="16 kHz"):
        bench.read_pcm(file)


def test_no_silent_backend_fallback_or_cold_run(monkeypatch):
    monkeypatch.setattr(bench, "asr_source", lambda _: None)
    with pytest.raises(ValueError, match="未回退"):
        bench.backend("x-asr")
    runner = Mock()
    runner.loading.return_value = False
    runner.ready.return_value = False
    monkeypatch.setattr(bench, "backend", lambda _: runner)
    items = bench.samples("nllb", None, "en")[:2]
    with pytest.raises(ValueError, match="加载失败"):
        bench.run("nllb", items)
    runner.stop.assert_called_once()
    runner.infer.assert_not_called()
    runner.ready.return_value = True
    runner.infer.side_effect = [None, "不要开门", "左边有两个敌人"]
    result = bench.run("nllb", items)
    assert runner.infer.call_count == 3 and result["en"]["hits"] == 2
    assert runner.stop.call_count == 2


def test_preflight_missing_manifest_does_not_start_loader(tmp_path, monkeypatch):
    monkeypatch.setenv("SOUNDFERRY_RESOURCE_DIR", str(tmp_path))
    for model in [*bench.ASR, *bench.MT]:
        with pytest.raises(ValueError, match="未回退"):
            bench.backend(model)
    assert not list(tmp_path.iterdir())


def test_melo_generates_paired_audio_once_without_overwriting(monkeypatch, tmp_path):
    from src.engines.pipeline import sherpa_tts

    voice = Mock(warming_up=False, configured=True)
    voice.synthesize.return_value = bytes(3200)
    monkeypatch.setattr(sherpa_tts, "melo_model_ready", lambda: True)
    monkeypatch.setattr(sherpa_tts, "MeloSherpaTts", lambda: voice)
    audio = tmp_path / "wavs"
    bench.synthesize(audio, "en")
    group = bench.samples("zip-en", audio, "en")
    assert len(group) == 10 and all(s.pcm == bytes(3200) for s in group)
    assert not (audio / "zh01.wav").exists()
    voice.stop.assert_called_once()
    with pytest.raises(FileExistsError):
        bench.synthesize(audio, "en")
    voice.start.assert_called_once()


def test_custom_corpus_cli_routes_chosen_samples_without_changing_builtin(monkeypatch, tmp_path):
    from scripts.make_route_audio import CORPUS

    monkeypatch.setattr(bench, "offline", Mock())
    run = Mock(return_value={"en": {"empty": []}})
    monkeypatch.setattr(bench, "run", run)
    assert bench.main(["nllb", "--corpus", str(CORPUS), "--lang", "en"]) == 0
    assert run.call_args.args[1][0].line.id == "route01"
    assert bench.main(["nllb"]) == 0
    assert run.call_args.args[1][0].line.id == "en01"
    with pytest.raises(SystemExit) as exc:
        bench.main(["make-audio", "--corpus", str(CORPUS), "--audio", str(tmp_path / "voice")])
    assert exc.value.code == 2 and not (tmp_path / "voice").exists()


def test_custom_corpus_rejects_duplicate_audio_cross_language_and_empty_reference(tmp_path):
    corpus = tmp_path / "lines.jsonl"
    en = bench.Line(id="same", lang="en", text="Go", checks=["走"])
    zh = bench.Line(id="same", lang="zh", text="走", checks=["go"])
    for rows in (
        [en, zh],
        [en.model_copy(update={"text": "?!"})],
        [en.model_copy(update={"checks": ["  "]})],
    ):
        corpus.write_text("\n".join(r.model_dump_json() for r in rows), encoding="utf-8")
        with pytest.raises(ValueError):
            bench.lines("en", corpus)


def test_transcripts_are_not_translation_labels(tmp_path):
    corpus = tmp_path / "test.jsonl"
    corpus.write_text(
        "\n".join(
            bench.Line(id=lang, lang=lang, text=text).model_dump_json()
            for lang, text in [
                ("en", "Hello"),
                ("zh", "你好"),
                ("ja", "こんにちは"),
                ("ko", "안녕하세요"),
            ]
        ),
        encoding="utf-8",
    )
    assert [r.lang for r in bench.lines("both", corpus)] == ["en", "zh"]
    assert len(bench.lines("all", corpus)) == 4
    with pytest.raises(ValueError, match="纯转写"):
        bench.samples("nllb", None, "all", corpus)
    row = bench.lines("ko", corpus)[0]
    report = bench.measure([bench.Sample(row, bytes(32000))], lambda _: "안녕", False)
    assert report["metric"] == "CER" and report["errors"] == 3


def test_model_only_bypasses_nllb_shortcuts_without_changing_production(monkeypatch):
    from src.engines.pipeline import nllb_mt

    mt = nllb_mt.NllbCt2Mt(auto_download=False)
    mt._started = mt._ready = True
    infer = Mock(return_value="模型输出")
    monkeypatch.setattr(mt, "_translate_locked", infer)
    monkeypatch.setattr(nllb_mt, "translate_callout", lambda *_: "快捷输出")
    monkeypatch.setattr(bench, "verified_mt", lambda _: mt)
    sample = bench.samples("nllb", None, "en")[0]
    assert mt.translate(sample.line.text, source_lang="en", target_lang="zh") == "快捷输出"
    infer.assert_not_called()
    assert bench.backend("nllb").infer(sample) == "模型输出"
    infer.assert_called_once()


def test_multilingual_contrast_fixture_uses_the_intended_translation_targets(monkeypatch):
    corpus = bench.CORPUS.with_name("local_callout_contrast.jsonl")
    items = bench.samples("hy-mt3-1.8b", None, "all", corpus)
    translator = Mock()
    monkeypatch.setattr(bench, "verified_mt", lambda _: translator)
    runner = bench.backend("hy-mt3-1.8b")
    assert len(items) == 16
    for sample in items:
        runner.infer(sample)
        assert translator.translate.call_args.kwargs == {
            "source_lang": sample.line.lang,
            "target_lang": "en" if sample.line.lang == "zh" else "zh",
        }
