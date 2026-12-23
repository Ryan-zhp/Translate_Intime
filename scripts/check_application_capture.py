"""Linux two-tone regression. Run as python -m scripts.check_application_capture in a private graph."""

import math
import os
import subprocess
import tempfile
import threading
import time
import wave
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from src.audio.application_capture import ApplicationStream, list_applications
from src.core.audio_capture import AudioCapture
from src.models.enums import Direction


def main() -> None:
    if not os.environ.get("SOUNDFERRY_TEST_GRAPH"):
        raise RuntimeError("Use scripts/check_application_capture.sh to start an isolated graph")
    with ExitStack() as stack:
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        players = []
        for frequency in (440, 1100):
            path = folder / f"{frequency}.wav"
            samples = 8000 * np.sin(np.arange(48000 * 20) * (2 * math.pi * frequency / 48000))
            with wave.open(str(path), "wb") as out:
                out.setparams((1, 2, 48000, 0, "NONE", ""))
                out.writeframes(samples.astype("<i2").tobytes())
            player = stack.enter_context(
                subprocess.Popen(
                    [
                        "pw-play",
                        "--target=test_sink",
                        f"--properties={{ application.name=tone{frequency} }}",
                        str(path),
                    ]
                )
            )
            stack.callback(player.terminate)
            players.append(player)
        time.sleep(0.6)
        targets = list_applications()
        assert len(targets) == 2, targets
        for i, frequency in enumerate((440, 1100)):
            target = next(t for t in targets if t.label.startswith(f"tone{frequency} "))
            blocks = []
            lost = threading.Event()
            capture = AudioCapture(Direction.INBOUND, target)
            capture.on_pcm = blocks.append
            capture.on_error = lambda _, event=lost: event.set()
            capture.start()
            try:
                time.sleep(1.7)
                assert all(p.poll() is None for p in players)
                assert len(blocks) >= 30 and all(len(b) == 1280 for b in blocks), len(blocks)
                audio = np.frombuffer(b"".join(blocks[-25:]), dtype="<i2")
                spectrum = abs(np.fft.rfft(audio * np.hanning(len(audio))))
                assert spectrum[frequency] > 1e6
                ratio = 20 * math.log10(max(spectrum[1540 - frequency], 1e-9) / spectrum[frequency])
                print(f"target={frequency} Hz other/target={ratio:.1f} dB blocks={len(blocks)}")
                assert ratio < -40
                if i == 1:
                    players[i].terminate()
                    assert lost.wait(3) and players[0].poll() is None
                    stream = ApplicationStream(target)
                    try:
                        stream.open()
                    except OSError:
                        print(
                            "target exit and stale selection rejected; other source still playing"
                        )
                    else:
                        stream.close()
                        raise AssertionError("reused missing target")
            finally:
                capture.stop()
            assert lost.is_set() == bool(i)


if __name__ == "__main__":
    main()
