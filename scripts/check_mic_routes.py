"""Synthetic mic, actual independent PipeWire outputs. Only run in the private test graph."""

import os
import subprocess
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.audio.application_capture import _graph, _objects, list_applications
from src.audio.diagnostics import test_headphones
from src.core.audio_player import AudioPlayer
from src.core.pipeline import TranslationPipeline
from src.core.quick_setup import Endpoint
from src.models.config import AppConfigModel
from src.models.enums import Direction

OUT = Direction.OUTBOUND
MAIN = "translator_virtual_sink"
EAR = "test_sink"


def tone(frequency: int, seconds: float) -> bytes:
    t = np.arange(round(seconds * 16000)) / 16000
    return (np.sin(2 * np.pi * frequency * t) * 8000).astype("<i2").tobytes()


def record(stack: ExitStack, sink: str, path: Path) -> None:
    output = stack.enter_context(path.open("wb"))
    proc = stack.enter_context(
        subprocess.Popen(
            [
                "parec",
                "--raw",
                "--format=s16le",
                "--rate=16000",
                "--channels=1",
                "--latency-msec=40",
                "--device=" + sink + ".monitor",
            ],
            stdout=output,
        )
    )
    stack.callback(proc.terminate)


def levels(path: Path, offset: int = 0) -> tuple[float, float]:
    data = np.frombuffer(path.read_bytes()[offset:], dtype="<i2")
    assert len(data) >= 16000, len(data)
    frames = data[: len(data) // 1600 * 1600].reshape(-1, 1600)
    peaks = np.max(abs(np.fft.rfft(frames * np.hanning(1600))), axis=0) / 400
    return float(peaks[44]), float(peaks[110])


def main() -> None:
    if not os.environ.get("SOUNDFERRY_TEST_GRAPH"):
        raise RuntimeError("Use bash scripts/check_application_capture.sh --mic")
    subprocess.run(
        [
            "pw-cli",
            "create-node",
            "adapter",
            "{ factory.name=support.null-audio-sink node.name="
            + MAIN
            + " media.class=Audio/Sink object.linger=true audio.position=[ FL FR ] }",
        ],
        check=True,
    )
    time.sleep(0.4)
    devices = {d["index"]: d["name"] for d in AudioPlayer.list_devices()}
    with tempfile.TemporaryDirectory() as folder:
        base = Path(folder)
        cfg = AppConfigModel(
            log_dir=folder,
            transcript_logging_enabled=False,
            output_device=MAIN,
            output_device_name=devices[MAIN],
            play_mic_voice=True,
            mic_mode="direct",
            original_audio="mix",
            aec_enabled=False,
            translation_mode="economy",
            economy_asr_backend="local",
        )
        pipeline = TranslationPipeline(cfg)
        pipeline._output_device = MAIN
        with ExitStack() as stack:
            stack.enter_context(patch("src.core.pipeline.AudioCapture"))
            stack.callback(pipeline.stop)
            for name in (EAR, MAIN):
                record(stack, name, base / name)
            time.sleep(0.3)
            pipeline.start_channel(OUT, play_voice=True)
            feed = pipeline._capture_outbound.on_pcm
            signal = tone(440, 1.6)
            for i in range(40):
                feed(signal[i * 1280 : (i + 1) * 1280])
                time.sleep(0.04)
            assert pipeline._engine is None
            assert not list_applications(), "Direct audio offered as game capture"
            time.sleep(0.4)
            pipeline.silence_mic()
            offsets = {name: (base / name).stat().st_size for name in (MAIN, EAR)}
            for _ in range(30):
                feed(tone(1100, 0.04))
                time.sleep(0.04)
            time.sleep(0.25)
            pipeline.stop_channel(OUT)
            main_raw, ear_raw = levels(base / MAIN)[0], levels(base / EAR)[0]
            main_late = levels(base / MAIN, offsets[MAIN])[1]
            ear_late = levels(base / EAR, offsets[EAR])[1]
            print(
                "direct: main/ear 440 Hz",
                round(main_raw),
                round(ear_raw),
                "after mute 1100 Hz",
                round(main_late),
                round(ear_late),
            )
            assert main_raw > 1000 and ear_raw < 20 and max(main_late, ear_late) < 60
            offsets = {name: (base / name).stat().st_size for name in (MAIN, EAR)}
            test_headphones(Endpoint(EAR, devices[EAR]), threading.Event())
            time.sleep(0.5)
            peaks = []
            for name, offset in offsets.items():
                samples = np.frombuffer((base / name).read_bytes()[offset:], dtype="<i2")
                assert len(samples) >= 8000
                peaks.append(int(np.max(np.abs(samples.astype(np.int32)))))
            print("diagnostic tone: main/ear peak", *peaks)
            assert peaks[0] < 20 and 1000 < peaks[1] < 2200
            pipeline._config = cfg.model_copy(
                update={
                    "mic_mode": "continuous",
                    "monitor_device": EAR,
                    "monitor_device_name": devices[EAR],
                }
            )
            stack.enter_context(patch.object(pipeline, "_ensure_engine"))
            stack.enter_context(patch.object(pipeline, "_make_vad"))
            stack.enter_context(patch.object(pipeline, "_ensure_ducker"))
            pipeline.start_channel(OUT, play_voice=True)
            pipeline._on_engine_audio(OUT, tone(1100, 1))
            time.sleep(1.7)
            assert not list_applications(), "Translation or monitor offered as game capture"
            main_tts, ear_tts = levels(base / MAIN)[1], levels(base / EAR)[1]
            print("translated PCM: main/ear 1100 Hz", round(main_tts), round(ear_tts))
            assert min(main_tts, ear_tts) > 1000
            node = next(
                i for i, o in _objects(_graph(), "Node").items() if o.get("node.name") == EAR
            )
            subprocess.run(["pw-cli", "destroy", str(node)], check=True)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and not pipeline._mic.closed:
                time.sleep(0.05)
            assert pipeline._mic.closed
            print("removed monitor: microphone authorization revoked")


if __name__ == "__main__":
    main()
