"""Fixed-job replay contracts. No model, hardware or external data required."""

import hashlib
import json
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import benchmark_realtime as rt
from scripts import benchmark_streaming as streaming
from scripts.replay_jobs import JobTrace, TracedEngine, restore_jobs
from src.engines.pipeline.engine import _Job
from src.models.enums import Direction


def job(pcm, *, mid=False, session=7):
    return _Job(Direction.INBOUND, pcm, "en", "zh", False, mid_speech=mid, session=session)


def fixture_channel():
    pcm = b"private!skipdata"
    row = rt.Window(pcm, None, stream_lang="en")
    row.sent_digest = hashlib.sha256(b"private!data\x00\x00").hexdigest()
    trace = JobTrace()
    trace.append(job(b"private!", mid=True), b"")
    trace.append(job(b"data\x00\x00"), b"e!")
    channel = rt.summary([row])
    channel.update(
        sent_sha256=row.sent_digest, job_trace=trace.report(row.sent_digest, [(0, 8), (12, 16)])
    )
    return pcm, json.loads(json.dumps(channel))


def test_trace_reconstructs_gaps_overlap_and_partial_silent_tail_without_logging_pcm():
    pcm, channel = fixture_channel()
    assert "private" not in json.dumps(channel)
    assert restore_jobs(pcm, channel, tail_ms=3000) == [b"private!", b"e!data\x00\x00"]
    with pytest.raises(ValueError, match="原始音频"):
        restore_jobs(pcm[::-1], channel, tail_ms=3000)


@pytest.mark.parametrize(
    "edit", ["session", "hard_cut", "end", "hash", "ranges", "sent", "complete", "negative", "odd"]
)
def test_trace_rejects_inconsistent_boundaries_before_inference(edit):
    pcm, channel = fixture_channel()
    trace = channel["job_trace"]
    a, b = trace["boundaries"]
    if edit == "session":
        b["session"] += 1
    if edit == "hard_cut":
        a["mid_speech"] = False
    if edit == "end":
        a["end_byte"] += 2
    if edit == "hash":
        b["decode_sha256"] = "bad"
    if edit == "ranges":
        trace["sent_ranges"][1][0] = 6
    if edit == "sent":
        channel["sent_sha256"] = "bad"
    if edit == "complete":
        trace["complete"] = False
    if edit == "negative":
        b["overlap_bytes"] = -2
    if edit == "odd":
        b["overlap_bytes"] = 1
    with pytest.raises(ValueError):
        restore_jobs(pcm, channel, tail_ms=3000)


def test_trace_never_counts_retries_as_fresh_audio_or_crosses_lanes(monkeypatch):
    monkeypatch.setattr(rt.EconomyPipelineEngine, "__init__", lambda self: None)
    monkeypatch.setattr(rt.EconomyPipelineEngine, "_process_job", Mock())
    engine = TracedEngine()
    engine._stale_text = Mock(return_value=False)
    engine._deferred_asr_jobs = {}
    engine._asr_audio_tail = dict.fromkeys(Direction, b"")
    j = job(b"ab")
    engine._process_job(j)
    trace = engine.traces[j.direction]
    digest = hashlib.sha256(j.pcm).hexdigest()
    assert trace.report(digest, [])["complete"]
    assert not trace.report(hashlib.sha256(b"abcd").hexdigest(), [])["complete"]
    engine._process_job(j, retry=True)
    assert not trace.report(digest, [])["complete"]
    assert len(trace.boundaries) == 1 and not engine.traces[Direction.OUTBOUND].boundaries


@pytest.mark.parametrize("options", [[], ["--continuous", "--cycles", "2"]])
def test_trace_refuses_multiple_windows_or_cycles(options):
    with pytest.raises(SystemExit) as exc:
        rt.main(["--audio", "unused", "--trace-jobs", *options])
    assert exc.value.code == 2


def test_incremental_decode_uses_one_stream_and_one_flush_per_job():
    recognizer = Mock()
    stream = recognizer.create_stream.return_value
    recognizer.is_ready.side_effect = [True, True, False, False, True, False]
    recognizer.get_result.side_effect = ["hel", Mock(text="hello"), "hello there"]
    pcm = b"\x00\x40" * 641
    text, observations = streaming.decode(recognizer, pcm, incremental=True)
    assert text == "hello there" and observations == [(1280, "hel"), (1282, "hello")]
    recognizer.create_stream.assert_called_once_with()
    stream.input_finished.assert_called_once_with()
    assert recognizer.decode_stream.call_count == 3
    calls = stream.accept_waveform.call_args_list
    assert [len(call.args[1]) for call in calls] == [640, 1, 10560]
    assert np.all(calls[0].args[1] == 0.5) and not calls[-1].args[1].any()


def test_paired_diagnostics_exclude_flush_only_and_retracted_prefixes(monkeypatch):
    def fake_decode(recognizer, pcm, *, incremental):
        if pcm == b"aa":
            return "private", [(1280, "private"), (2560, ""), (3840, "private")]
        return ("stop" if incremental else "start"), [(1280, "")]

    monkeypatch.setattr(streaming, "decode", fake_decode)
    report = streaming.compare(None, [b"aa", b"bb"], "en", ["private", "stop"])
    assert report["different_finals"] == 1
    assert report["first_unit_audio_ms"] == {"n": 1, "p50": 40, "p95": 40}
    assert report["stable_first_unit_audio_ms"] == {"n": 1, "p50": 120, "p95": 120}
    assert report["batch"]["raw_edits"] == 1 and report["incremental"]["raw_edits"] == 0
    assert "private" not in str(report)
    noise = streaming.compare(None, [b"aa"], "en", [])
    assert noise["batch"]["raw_edits"] is None
