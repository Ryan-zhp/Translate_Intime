"""Session identities, source isolation and native helper protocol (no audio hardware)."""

import io
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.audio import application_capture as app
from src.audio.device_guard import resolve_capture_backend
from src.core.audio_capture import AudioCapture
from src.core.exceptions import EngineRuntimeError
from src.models.enums import Direction


def _obj(kind, number, **props):
    return {"id": number, "type": f"PipeWire:Interface:{kind}", "info": {"props": props}}


def _graph():
    return [
        {"id": 0, "info": {"cookie": 777}},
        _obj(
            "Node",
            4,
            **{
                "media.class": "Stream/Output/Audio",
                "object.serial": 42,
                "application.name": "Game",
            },
        ),
        _obj("Node", 5, **{"media.class": "Audio/Sink", "object.serial": 43}),
        _obj("Node", 6, **{"media.class": "Stream/Input/Audio", "node.name": "rec"}),
        _obj(
            "Node", 7, **{"media.class": "Stream/Output/Audio", "object.serial": 44, "client.id": 8}
        ),
        _obj("Client", 8, **{"application.process.id": os.getpid()}),
        _obj("Link", 9, **{"link.input.node": 6, "link.output.node": 4}),
    ]


def test_graph_accepts_only_selected_playback_and_rejects_mixed_link():
    graph = _graph()
    (target,) = app._streams(graph)
    assert target.identifier == 42 and target.label.startswith("Game")
    assert app._linked(graph, target, "rec")
    assert not app._linked(graph[:-1], target, "rec")
    graph.append(_obj("Link", 10, **{"link.input.node": 6, "link.output.node": 5}))
    with pytest.raises(OSError, match="非目标"):
        app._linked(graph, target, "rec")


@pytest.mark.parametrize(("serial", "cookie"), [(41, 777), (42, 778)])
def test_reused_node_or_restarted_server_cannot_start(monkeypatch, serial, cookie):
    monkeypatch.setattr(app, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(app, "_graph", _graph)
    launch = Mock(side_effect=AssertionError("must not start recorder"))
    monkeypatch.setattr(app.subprocess, "Popen", launch)
    with pytest.raises(OSError, match="重新选择"):
        app.ApplicationStream(app.ApplicationTarget("pipewire", serial, cookie, "Game")).open()
    launch.assert_not_called()


def test_application_never_resolves_to_endpoint_or_mic(monkeypatch):
    assert (
        resolve_capture_backend(
            "application",
            configured="speaker.monitor",
            devices=[{"name": "speaker.monitor", "index": 1}],
        )
        is None
    )
    target = app.ApplicationTarget("pipewire", 42, 777, "Game")
    cap = AudioCapture(Direction.INBOUND, target)
    monkeypatch.setattr(app.ApplicationStream, "open", Mock(side_effect=OSError("denied")))
    monkeypatch.setattr(cap, "_start_stream_backend", lambda: pytest.fail("endpoint"))
    monkeypatch.setattr(cap, "_start_pyaudio_backend", lambda: pytest.fail("mic"))
    with pytest.raises(EngineRuntimeError, match="denied"):
        cap.start()
    assert not cap.is_running()
    cap.stop()


def test_windows_probe_requires_build_and_helper(monkeypatch, tmp_path):
    version = SimpleNamespace(build=19045)
    monkeypatch.setattr(
        app,
        "sys",
        SimpleNamespace(
            platform="win32", getwindowsversion=lambda: version, _MEIPASS=str(tmp_path)
        ),
    )
    with pytest.raises(OSError, match="20348"):
        app.list_applications()
    version.build = 22631
    with pytest.raises(OSError, match="SoundFerryCapture.exe"):
        app.list_applications()


@pytest.mark.parametrize(("code", "message"), [(2, "重新选择"), (3, "无权"), (4, "捕获失败")])
def test_helper_failure_reaps_process_and_never_emits_audio(monkeypatch, code, message):
    monkeypatch.setattr(app, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(app, "_helper", lambda: "helper.exe")
    proc = Mock(stdout=io.BytesIO(b""), stdin=io.BytesIO())
    proc.wait.return_value = proc.poll.return_value = code
    launch = Mock(return_value=proc)
    monkeypatch.setattr(app.subprocess, "Popen", launch)
    stream = app.ApplicationStream(app.ApplicationTarget("wasapi", 1234567, 98765, "Game"))
    with pytest.raises(OSError, match=message):
        stream.open()
    assert launch.call_args.args[0] == ["helper.exe", "1234567", "98765"]
    assert proc.stdout.closed and proc.stdin.closed


def test_helper_marker_not_delivered_as_pcm(monkeypatch):
    monkeypatch.setattr(app, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(app, "_helper", lambda: "helper.exe")
    proc = Mock(stdout=io.BytesIO(b"SF01" + b"\x01" * 1280), stdin=io.BytesIO())
    proc.poll.return_value = None
    monkeypatch.setattr(app.subprocess, "Popen", Mock(return_value=proc))
    stream = app.ApplicationStream(app.ApplicationTarget("wasapi", 1234567, 98765, "Game"))
    stream.open()
    assert stream.read(1280) == b"\x01" * 1280
    stream.close()
    proc.terminate.assert_called_once()
    assert proc.stdout.closed
