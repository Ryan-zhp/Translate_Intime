"""Exercise real Linux callbacks with synthetic PCM, never a desktop source.

Run via `bash scripts/check_application_capture.sh --hold-clock`. The independent
reference is an upper bound on sample time, not a physical ADC measurement.
"""

from __future__ import annotations

import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import correlate

RATE = 16000
MONITOR = "test_sink.monitor"
SOURCE = "sf_input"
ROUTES = ("sf_pw", "sf_pulse", SOURCE)
PHASES_MS = (3, 10, 17, 24, 31, 38)


def _require_private_graph() -> None:
    # Check before importing audio clients, including sounddevice via app code.
    root = Path.home()
    if (
        os.environ.get("SOUNDFERRY_CLOCK_SANDBOX") != "1"
        or os.environ.get("SOUNDFERRY_TEST_GRAPH") != "1"
        or Path("/dev/snd").exists()
        or Path("/run/user").exists()
        or os.environ.get("PULSE_SERVER") != f"unix:{root}/pulse/native"
        or os.environ.get("PIPEWIRE_RUNTIME_DIR") != str(root)
        or os.environ.get("ALSA_CONFIG_PATH") != str(root / "asound.conf")
    ):
        raise RuntimeError("Use bash scripts/check_application_capture.sh --hold-clock")
    graph = json.loads(subprocess.check_output(["pw-dump"], timeout=4))
    names = []
    for obj in graph:
        if obj["type"].endswith(":Device"):
            raise RuntimeError("Unexpected device in test graph")
        if obj["type"].endswith(":Node"):
            names.append(obj["info"]["props"]["node.name"])
    if sorted(names) != ["Dummy-Driver", "Freewheel-Driver", "test_sink"]:
        raise RuntimeError(f"Unexpected test nodes: {names}")
    sources = subprocess.check_output(["pactl", "list", "short", "sources"], timeout=4)
    if [line.split()[1].decode() for line in sources.splitlines()] != [MONITOR]:
        raise RuntimeError("Unexpected source in test graph")


def _check_blocks(
    name: str,
    reference: list[tuple[float, bytes]],
    presses: list[float],
    sent: list[tuple[float, bytes, int]],
) -> None:
    # Match each delivered block's first 10 ms in an independent, low-latency
    # recording. Never classify a missing or ambiguous match as a pass.
    ref = np.frombuffer(b"".join(data for _, data in reference), "<i2").astype(float)
    times = np.repeat([t for t, _ in reference], [len(data) // 2 for _, data in reference])
    first: dict[int, float] = {}
    offsets = []
    for arrival, data, seq in sent:
        x = np.frombuffer(data, "<i2")[: RATE // 100].astype(float)
        lo, hi = np.searchsorted(times, [arrival - 0.7, arrival + 0.15])
        window = ref[lo:hi]
        if len(window) < len(x) or len(x) != RATE // 100 or not 1 <= seq <= len(presses):
            raise RuntimeError(f"{name}: missing reference or invalid block")
        scores = correlate(window, x, mode="valid", method="fft")
        i = int(scores.argmax())
        scale = np.linalg.norm(x) * np.linalg.norm(window[i : i + len(x)])
        if (
            not scale
            or scores[i] / scale < 0.8
            or np.count_nonzero(scores >= 0.95 * scores[i]) != 1
        ):
            raise RuntimeError(f"{name}: weak or ambiguous signal match")
        down = presses[seq - 1]
        offsets.append(float(times[lo + i] - down) * 1000)
        first.setdefault(seq, (arrival - down) * 1000)
    if len(first) != len(presses) or not sent:
        raise RuntimeError(f"{name}: only {len(first)}/{len(presses)} presses delivered PCM")
    print(
        f"{name}: presses={len(first)} blocks={len(sent)} earliest_ref_ms={min(offsets):.2f} "
        f"median_delivery_ms={statistics.median(first.values()):.2f}",
        flush=True,
    )
    if min(offsets) < 0:
        raise RuntimeError(f"{name}: reference already received audio before key-down")


def _probe(name: str, index: int) -> None:
    from src.core.audio_capture import AudioCapture
    from src.core.mic_control import MicControl
    from src.models.enums import Direction

    arm = threading.Event()
    edge = threading.Event()
    stall = 0.0

    class Probe(AudioCapture):
        def _callback(self, *args: Any, **kwargs: Any) -> tuple[bytes | None, int]:
            result = super()._callback(*args, **kwargs)
            if arm.is_set():
                arm.clear()
                edge.set()
                # Test only: delay returning to the driver, never edit timestamps.
                time.sleep(stall)
            return result

    cap = Probe(Direction.OUTBOUND, index)
    cap.expected_device_name = name
    control = cap.mic_control = MicControl("hold")
    errors: list[Exception] = []
    sent: list[tuple[float, bytes, int]] = []
    reference: list[tuple[float, bytes]] = []
    presses: list[float] = []
    cap.on_error = errors.append
    cap.on_held_pcm = lambda data, seq: sent.append((time.monotonic(), data, seq)) if data else None
    fmt = ["--raw", "--format=s16le", f"--rate={RATE}", "--channels=1"]
    with ExitStack() as stack:
        src = stack.enter_context(
            subprocess.Popen(
                ["parec", f"--device={SOURCE}", "--latency-msec=4", *fmt],
                stdout=subprocess.PIPE,
                bufsize=0,
            )
        )

        def read() -> None:
            assert src.stdout is not None
            while data := src.stdout.read(RATE // 500):
                reference.append((time.monotonic(), data))

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        stack.callback(reader.join, 1)
        stack.callback(src.terminate)
        cap.start()
        stack.callback(cap.stop)
        worker = cap._thread
        time.sleep(0.45)
        for stall in (0.0, 0.12, 0.24):
            for phase in PHASES_MS:
                edge.clear()
                arm.set()
                if not edge.wait(1) or errors:
                    raise RuntimeError(f"{name}: callback stalled or failed: {errors}")
                time.sleep(phase / 1000)
                presses.append(time.monotonic())
                control.hold(True)
                time.sleep(0.17 + stall)
                control.hold(False)
                time.sleep(0.05)
        time.sleep(0.15)
    if errors or reader.is_alive() or worker is None or worker.is_alive():
        raise RuntimeError(f"{name}: capture failed or did not stop: {errors}")
    _check_blocks(name, reference, presses, sent)


def _reject(name: str, index: int) -> None:
    from src.audio.hold_input import UNSAFE_INPUT, HoldRouteError
    from src.core.audio_capture import AudioCapture
    from src.core.exceptions import EngineRuntimeError
    from src.core.mic_control import MicControl
    from src.models.enums import Direction

    cap = AudioCapture(Direction.OUTBOUND, index)
    cap.expected_device_name = name
    control = cap.mic_control = MicControl("hold")
    errors: list[Exception] = []
    sent = threading.Event()
    failed = threading.Event()
    cap.on_held_pcm = lambda data, seq: sent.set() if data else None

    def fail(exc: Exception) -> None:
        errors.append(exc)
        failed.set()

    cap.on_error = fail
    control.hold(True)
    worker = None
    try:
        cap.start()
        worker = cap._thread
        failed.wait(2)
    except EngineRuntimeError as exc:
        if name != MONITOR or not isinstance(exc.__cause__, HoldRouteError):
            raise
        errors.append(exc.__cause__)
    finally:
        cap.stop()
    if (
        sent.is_set()
        or len(errors) != 1
        or not isinstance(errors[0], HoldRouteError)
        or str(errors[0]) != UNSAFE_INPUT
        or (worker and worker.is_alive())
        or cap._pyaudio is not None
    ):
        raise RuntimeError(f"{name}: expected monitor rejection and clean stop: {errors}")
    print(f"{name}: rejected, no PCM", flush=True)


def _move_while_held(name: str, index: int, *, stall: bool) -> None:
    """Only in the private graph: move our sole recorder to a marked monitor."""
    from unittest.mock import patch

    from src.audio.hold_input import HoldRouteError
    from src.audio.pipewire_monitor import GraphMonitor
    from src.core.audio_capture import AudioCapture
    from src.core.mic_control import MicControl
    from src.models.enums import Direction

    cap = AudioCapture(Direction.OUTBOUND, index)
    cap.expected_device_name = name
    control = cap.mic_control = MicControl("hold")
    errors: list[Exception] = []
    levels: list[float] = []
    observers: list[GraphMonitor] = []

    class Observer(GraphMonitor):
        def start(self) -> None:
            super().start()
            observers.append(self)

    failed = threading.Event()

    def fail(exc: Exception) -> None:
        errors.append(exc)
        failed.set()

    def received(data: bytes, seq: int) -> None:
        if data:
            levels.append(float(np.std(np.frombuffer(data, "<i2"))))

    cap.on_error = fail
    cap.on_held_pcm = received
    with ExitStack() as stack:
        # The source is bounded by +/-4000. The monitor carries a separate
        # +/-8000 square wave. Neither signal is sent to physical hardware.
        marker = stack.enter_context(tempfile.TemporaryFile())
        marker.write((b"\x40\x1f" * 4 + b"\xc0\xe0" * 4) * RATE)
        marker.seek(0)
        player = stack.enter_context(
            subprocess.Popen(
                [
                    "pacat",
                    "--playback",
                    "--device=test_sink",
                    "--raw",
                    "--format=s16le",
                    f"--rate={RATE}",
                    "--channels=1",
                ],
                stdin=marker,
            )
        )
        stack.callback(player.terminate)
        with patch("src.audio.hold_input.GraphMonitor", Observer):
            cap.start()
        stack.callback(cap.stop)
        worker = cap._thread
        time.sleep(0.3)
        control.hold(True)
        time.sleep(0.2)
        if errors or not levels or min(levels) < 500 or player.poll() is not None:
            raise RuntimeError(f"{name}: no valid signal before move: {errors}")
        outputs = subprocess.check_output(["pactl", "list", "short", "source-outputs"], timeout=2)
        (line,) = outputs.splitlines()
        output_id = line.split()[0]
        sources = subprocess.check_output(["pactl", "list", "short", "sources"], timeout=2)
        (target_id,) = [
            row.split()[0] for row in sources.splitlines() if row.split()[1].decode() == MONITOR
        ]
        (observer,) = observers
        proc = observer._proc
        if proc is None or proc.poll() is not None:
            raise RuntimeError(f"{name}: missing test subscription")
        # Only suspend the pw-dump child created by this capture, never a
        # server. Resume even on a failed move, before waiting for cleanup.
        if stall:
            proc.send_signal(signal.SIGSTOP)
        try:
            if stall:
                # The enclosing sandbox timeout also bounds a child stuck here.
                stopped = os.waitid(os.P_PID, proc.pid, os.WSTOPPED)
                if stopped is None or stopped.si_code != os.CLD_STOPPED:
                    raise RuntimeError(f"{name}: subscription did not pause")
            subprocess.run(
                ["pactl", "move-source-output", output_id.decode(), MONITOR],
                check=True,
                timeout=2,
            )
            # pactl may return before the stream has been relinked. A command
            # alone is not evidence that this test actually changed its source.
            for _ in range(10):
                current = subprocess.check_output(
                    ["pactl", "list", "short", "source-outputs"], timeout=2
                )
                if any(row.split()[:2] == [output_id, target_id] for row in current.splitlines()):
                    break
                time.sleep(0.005)
            else:
                raise RuntimeError(f"{name}: monitor move not observed")
            if stall:
                time.sleep(0.12)
        finally:
            if stall:
                proc.send_signal(signal.SIGCONT)
        if not failed.wait(0.5):
            raise RuntimeError(f"{name}: move did not revoke active press promptly")
    if (
        len(errors) != 1
        or not isinstance(errors[0], HoldRouteError)
        or max(levels) > 4500
        or proc.poll() is None
        or observer._thread.is_alive()
        or worker is None
        or worker.is_alive()
    ):
        raise RuntimeError(f"{name}: unsafe move or incomplete stop: {errors}")
    print(f"{name}: active move revoked (stall={stall}), no marker block", flush=True)


def _disconnect_while_held(name: str, index: int) -> None:
    """Remove only the private source's recording links, then reopen the same capture."""
    from src.audio.hold_input import HoldRouteError
    from src.core.audio_capture import AudioCapture
    from src.core.mic_control import MicControl
    from src.models.enums import Direction

    cap = AudioCapture(Direction.OUTBOUND, index)
    cap.expected_device_name = name
    control = cap.mic_control = MicControl("hold")
    errors: list[Exception] = []
    ready = threading.Event()
    cap.on_error = errors.append
    cap.on_held_pcm = lambda data, seq: ready.set() if data and any(data) else None
    for disconnect in (True, False):
        ready.clear()
        cap.start()
        worker = cap._thread
        try:
            control.hold(True)
            if not ready.wait(1) or errors or worker is None:
                raise RuntimeError(
                    f"{name}: no live input before disconnect or on reopen: {errors}"
                )
            if disconnect:
                graph = json.loads(subprocess.check_output(["pw-dump"], timeout=2))
                nodes = {
                    obj["id"]: obj["info"]["props"]
                    for obj in graph
                    if obj["type"].endswith(":Node")
                }
                (source,) = [i for i, props in nodes.items() if props.get("node.name") == SOURCE]
                (recorder,) = [
                    i
                    for i, props in nodes.items()
                    if props.get("media.class") == "Stream/Input/Audio"
                ]
                links = [
                    obj["id"]
                    for obj in graph
                    if obj["type"].endswith(":Link")
                    and obj["info"]["props"]["link.output.node"] == source
                    and obj["info"]["props"]["link.input.node"] == recorder
                ]
                if not links:
                    raise RuntimeError(f"{name}: no private capture links")
                for link in links:
                    subprocess.run(["pw-cli", "destroy", str(link)], check=True, timeout=2)
                worker.join(timeout=0.7)
                if (
                    worker.is_alive()
                    or len(errors) != 1
                    or not isinstance(errors[0], HoldRouteError)
                ):
                    raise RuntimeError(f"{name}: disconnect not reported promptly: {errors}")
                errors.clear()
        finally:
            control.hold(False)
            started = time.monotonic()
            cap.stop()
        if (
            time.monotonic() - started > 1
            or worker.is_alive()
            or cap._pyaudio is not None
            or errors
        ):
            raise RuntimeError(f"{name}: stopped slowly or incompletely: {errors}")
    print(f"{name}: disconnected, stopped and reopened", flush=True)


def _indices(names: tuple[str, ...]) -> dict[str, int]:
    import pyaudio

    audio = pyaudio.PyAudio()
    try:
        inputs = [audio.get_device_info_by_index(i) for i in range(audio.get_device_count())]
    finally:
        audio.terminate()
    result = {}
    for name in names:
        indices = [d["index"] for d in inputs if d["name"] == name and d["maxInputChannels"]]
        if len(indices) != 1:
            raise RuntimeError(f"Expected one private input named {name}, found {len(indices)}")
        result[name] = int(indices[0])
    return result


def main() -> None:
    _require_private_graph()
    if sys.argv[1:] == ["--reject-monitors"]:
        for name, index in _indices(
            ("sf_loop_pw", "sf_loop_pulse", "Default Source", MONITOR)
        ).items():
            _reject(name, index)
        return

    # Generate a standalone source on private tmpfs, not a sink monitor. No
    # exceptions in the production guard for the test process or node names.
    with tempfile.TemporaryFile() as signal:
        signal.write(
            np.random.default_rng(390).integers(-4000, 4000, RATE * 50, dtype="<i2").tobytes()
        )
        signal.seek(0)
        command = [
            "pw-cat",
            "--playback",
            "--raw",
            f"--rate={RATE}",
            "--format=s16",
            "--channels=1",
            "--target=0",
            "--latency=5ms",
            "-P",
            f"{{ media.class=Audio/Source node.name={SOURCE} node.description={SOURCE} }}",
            "-",
        ]
        with subprocess.Popen(command, stdin=signal) as generator:
            try:
                time.sleep(0.4)
                indices = _indices(ROUTES)
                for name, index in indices.items():
                    _probe(name, index)
                    _disconnect_while_held(name, index)
                # The native Pulse recorder is pinned and refuses this move.
                for name in ("sf_pw", "sf_pulse"):
                    for stall in (False, True):
                        _move_while_held(name, indices[name], stall=stall)
                if generator.poll() is not None:
                    raise RuntimeError("Synthetic source exited early")
            finally:
                generator.terminate()


if __name__ == "__main__":
    main()
