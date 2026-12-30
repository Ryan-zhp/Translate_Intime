"""Offline fixtures for the short-command benchmark."""

import io
import wave
from collections import Counter

import numpy as np
import pytest

from scripts import benchmark_commands as commands


def test_disjoint_speakers_are_stable_across_zip_order() -> None:
    names = [
        f"mini_speech_commands/{word}/{speaker:08x}_nohash_{take}.wav"
        for word in commands.WORDS
        for speaker in range(60)
        for take in range(2)
    ]
    names.extend(["__MACOSX/mini_speech_commands/up/._foo.wav", "../go/abc_nohash_0.wav"])
    rows = commands.select(names, 2)
    assert rows == commands.select(reversed(names), 2)
    assert len({name.split("/")[-1].split("_")[0] for _, _, name in rows}) == 48
    assert Counter((split, word) for split, word, _ in rows) == {
        (split, word): 2 for split in ("dev", "holdout", "confirm") for word in commands.WORDS
    }
    with pytest.raises(ValueError, match="distinct speakers"):
        commands.select(names, 3)


def test_command_pcm_rejects_wrong_rate_and_truncation() -> None:
    for rate in (16000, 8000):
        f = io.BytesIO()
        with wave.open(f, "wb") as out:
            out.setparams((1, 2, rate, 0, "NONE", ""))
            out.writeframes(bytes(3200))
        if rate == 16000:
            assert commands.read_pcm(f.getvalue()) == bytes(3200)
            with pytest.raises(ValueError, match="Truncated"):
                commands.read_pcm(f.getvalue()[:-2])
        else:
            with pytest.raises(ValueError, match="16 kHz"):
                commands.read_pcm(f.getvalue())


def test_noise_window_keeps_peak_despite_leading_silence() -> None:
    for index in (0, 6000, 7999):
        noise = np.zeros(8000)
        noise[index] = -1
        window = commands.peak_window(noise, 1000)
        assert window.size == 1000 and window.min() == -1


def test_wrong_archive_rejected_before_starting_asr(tmp_path) -> None:
    path = tmp_path / "wrong.zip"
    path.write_bytes(b"not speech commands")
    with pytest.raises(ValueError, match="SHA-256"):
        commands.run(path, tmp_path)


def test_command_replay_uses_confirm_speakers_and_interleaves_words(tmp_path, monkeypatch):
    import hashlib
    import zipfile

    path = tmp_path / "mini.zip"
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(bytes(3200))
    with zipfile.ZipFile(path, "w") as z:
        for i, word in enumerate(commands.WORDS):
            for j in range(60):
                z.writestr(
                    f"mini_speech_commands/{word}/{i:02x}{j:02x}_nohash_0.wav", buf.getvalue()
                )
        expected = {
            name.split("/")[-1][:-4]
            for split, _, name in commands.select(z.namelist())
            if split == "confirm"
        }
    with pytest.raises(ValueError, match="SHA-256"):
        commands.replay_samples(path)
    monkeypatch.setattr(commands, "ARCHIVE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    samples = commands.replay_samples(path)
    assert [s.line.text for s in samples] == list(commands.WORDS) * 20
    assert {s.line.id for s in samples} == expected
    assert all(s.pcm == bytes(3200) for s in samples)


def test_single_word_timing_requires_unique_match_and_keeps_failures():
    words = ("go", "yes", "up", "no", "stop", "left", "right", "down")
    items = [
        commands.bench.Sample(commands.bench.Line(id="private", lang="en", text=w)) for w in words
    ]
    clips = [{"activity_end_ms": 1000, "sent_ms": 0 if w == "up" else 500} for w in words]
    out = commands.command_report(
        items,
        clips,
        ["Go!", "YES, private phrase", "up", "no", "stop", "stop", "left", "right right", "down"],
        [1300, 1400, 1500, 999, 1800, 1900, 9001, 2000, 9000],
    )
    assert out["totals"] == {
        "standalone": 2,
        "in_phrase": 1,
        "closed": 1,
        "ambiguous": 2,
        "unmatched": 2,
    }
    assert out["standalone_final_delay_ms"] == {"n": 2, "p50": 4150, "p95": 8000}
    assert "private" not in str(out)
    assert out["by_word"]["up"]["closed"] == 1
    assert out["by_word"]["yes"]["in_phrase"] == 1
    ambiguous = commands.command_report([items[0]] * 2, clips[:2], ["go"], [1200])
    assert ambiguous["totals"]["ambiguous"] == 2
    assert ambiguous["standalone_final_delay_ms"]["n"] == 0


def test_command_energy_ignores_gap_closed_and_silent_clips():
    def sample(*values):
        pcm = np.array(values, dtype="<i2").tobytes()
        return commands.bench.Sample(commands.bench.Line(id="private", lang="en", text="up"), pcm)

    # Two disjoint extremes retained, just an edge retained, closed, silent,
    # then exactly half retained. Squaring must not overflow signed PCM16.
    items = [sample(-32768, 1, 32000), sample(1, 30000), sample(42), sample(0), sample(5, 5)]
    report = commands.command_energy(items, [(0, 2), (4, 10), (16, 20), (22, 24)], 2)
    assert report["up"] == {"measured": 3, "below_1pct": 1, "below_50pct": 1, "silent": 1}
    assert "private" not in str(report)


@pytest.mark.parametrize(
    ("ranges", "expected"),
    [
        ([], "closed"),
        ([(6, 8)], "before"),
        ([(0, 2)], "after"),
        ([(0, 2), (6, 8)], "between"),
        ([(2, 6)], "mixed"),
    ],
)
def test_command_loss_regions_use_missing_energy_not_clip_overlap(ranges, expected):
    pcm = np.array(
        [1, -32768, 32767, 1] if expected != "mixed" else [1000, 1, 1, 1000], dtype="<i2"
    ).tobytes()
    item = commands.bench.Sample(commands.bench.Line(id="private", lang="en", text="up"), pcm)
    energy, losses = commands.command_diagnostics([item], ranges, 2)
    assert losses["up"][expected] == 1
    assert sum(losses["up"].values()) == (1 if expected == "closed" else 2)
    if expected != "closed":
        assert losses["up"][f"severe_{expected}"] == energy["up"]["below_1pct"] == 1


def test_command_groups_map_disjoint_ranges_and_clip_gaps_to_gated_jobs():
    def clip(*samples):
        return commands.bench.Sample(
            commands.bench.Line(id="private", lang="en", text="up"),
            np.array(samples, dtype="<i2").tobytes(),
        )

    # First two peaks share one job despite a hole and a forwarded gap. The
    # third clip splits exactly 50/50. Last job has extra synthetic tail bytes.
    items = [clip(-32768, 0, 32767), clip(3), clip(7, 7), clip(0), clip(5)]
    result = commands.command_job_groups(items, [(0, 2), (4, 24)], 2, [12, 16, 26])
    assert result == {
        "unassigned_clips": 2,
        "single_clip_jobs": 1,
        "multi_clip_jobs": 1,
        "clips_in_multi_jobs": 2,
        "max_clips_per_job": 2,
    }
    assert commands.command_job_groups(items, [], 2, [])["unassigned_clips"] == 5


@pytest.mark.parametrize(
    "ranges, ends", [([(0, 4), (2, 6)], [8]), ([(0, 3)], [4]), ([(0, 4)], [2]), ([], [4, 4])]
)
def test_command_groups_reject_inconsistent_stream_boundaries(ranges, ends):
    item = commands.bench.Sample(commands.bench.Line(id="private", lang="en", text="up"), bytes(6))
    with pytest.raises(ValueError):
        commands.command_job_groups([item], ranges, 0, ends)
