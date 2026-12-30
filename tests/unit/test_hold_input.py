"""Hold routing with synthetic PipeWire snapshots only; no desktop clients."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.audio import hold_input
from src.audio.hold_input import UNSAFE_INPUT, HoldInputRoute, HoldRouteError


def _obj(kind, index, **props):
    return {
        "id": index,
        "type": f"PipeWire:Interface:{kind}",
        "info": {"state": "active", "props": {"object.serial": index + 100, **props}},
    }


def _recorder(index, client=2):
    return _obj("Node", index, **{"media.class": "Stream/Input/Audio", "client.id": client})


def _link(index, source, target):
    return _obj("Link", index, **{"link.output.node": source, "link.input.node": target})


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setattr(hold_input, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setenv("PIPEWIRE_RUNTIME_DIR", "/private")
    monkeypatch.setenv("PIPEWIRE_REMOTE", "pw-test")
    monkeypatch.setattr(hold_input.Path, "is_socket", lambda p: str(p) == "/private/pw-test")
    objects = [
        {"id": 0, "type": "PipeWire:Interface:Core", "info": {"cookie": 99}},
        _obj("Client", 2, **{"application.process.id": str(os.getpid()), "pipewire.sec.pid": -1}),
        _recorder(3),  # previously open game capture in this process
        _obj("Node", 4, **{"media.class": "Audio/Source", "node.name": "mic"}),
        _recorder(5, client=99),  # unrelated client
    ]
    monkeypatch.setattr(hold_input, "_graph", Mock(return_value=objects))
    monkeypatch.setattr(hold_input, "GraphMonitor", Mock())
    return objects


@pytest.fixture
def opened(graph):
    route = HoldInputRoute.prepare("Default Source", 16)
    graph.extend([_recorder(6), _link(7, 4, 6), _link(8, 4, 6)])
    return route


def test_checks_open_new_press_and_long_hold_but_not_every_block(opened, monkeypatch):
    now = 1.0
    monkeypatch.setattr(hold_input, "time", SimpleNamespace(monotonic=lambda: now))
    opened.verify(0)
    now += 2
    opened.verify(0)
    assert hold_input._graph.call_count == 2
    opened.verify(1)
    now += 0.9
    opened.verify(1)
    assert hold_input._graph.call_count == 3
    now += 0.2
    opened.verify(1)
    opened.verify(2)
    assert hold_input._graph.call_count == 5


def test_can_identify_recorder_by_stream_pid(graph, opened):
    graph[-3]["info"]["props"].update({"client.id": 99, "application.process.id": os.getpid()})
    opened.verify(1)


@pytest.mark.parametrize(
    "prop,value",
    [("media.class", "Audio/Sink"), ("node.virtual", True), ("node.name", "out.monitor")],
)
def test_alias_cannot_hide_replay_source(graph, opened, prop, value):
    graph[3]["info"]["props"][prop] = value
    with pytest.raises(HoldRouteError, match=UNSAFE_INPUT):
        opened.verify(1)


@pytest.mark.parametrize("extra", [_link(9, 8, 4), _link(9, 11, 6), _recorder(9), _recorder(6)])
def test_rejects_upstream_or_ambiguous_input(graph, opened, extra):
    graph.append(extra)
    with pytest.raises(HoldRouteError):
        opened.verify(0)


@pytest.mark.parametrize("index", [3, -3, -1])
def test_reused_numeric_id_cannot_replace_source_recorder_or_link(graph, opened, index):
    opened.verify(1)
    graph[index]["info"]["props"]["object.serial"] += 200
    with pytest.raises(HoldRouteError):
        opened.verify(2)


def test_recheck_rejects_server_restart(graph, opened):
    opened.verify(0)
    graph[0]["info"]["cookie"] += 1
    with pytest.raises(HoldRouteError):
        opened.verify(1)


@pytest.mark.parametrize("missing", [2, 3])
def test_no_link_or_no_new_recorder_is_not_a_valid_route(graph, opened, missing):
    del graph[-missing:]
    with pytest.raises(HoldRouteError):
        opened.verify(0)


def test_expected_graph_failure_is_not_standalone_audio(graph, opened):
    hold_input._graph.side_effect = OSError("pw-dump missing")
    with pytest.raises(HoldRouteError):
        HoldInputRoute.prepare("alias (hw:bad)", 8)
    with pytest.raises(HoldRouteError):
        opened.verify(1)


def test_standalone_direct_alsa_and_non_linux_do_not_require_pipewire(graph, monkeypatch):
    assert HoldInputRoute.prepare("USB Headset (hw:2,0)", 8) is None
    assert HoldInputRoute.prepare("hw:1,0", 8) is None
    monkeypatch.setenv("PIPEWIRE_REMOTE", "absent")
    assert HoldInputRoute.prepare("Default Source", 16) is None
    monkeypatch.setenv("PIPEWIRE_REMOTE", "pw-test")
    monkeypatch.setattr(hold_input.sys, "platform", "win32")
    assert HoldInputRoute.prepare("Microphone", 16) is None
    with pytest.raises(HoldRouteError, match=UNSAFE_INPUT):
        HoldInputRoute.prepare("Stereo Mix", 13)
    hold_input._graph.assert_not_called()


@pytest.mark.parametrize("fault", ["monitor", "disconnected", "added", "replaced", "paused"])
def test_event_revokes_same_press_even_if_next_snapshot_is_clean(opened, graph, fault):
    from copy import deepcopy

    opened.verify(1)
    monitor = hold_input.GraphMonitor.return_value
    notify = hold_input.GraphMonitor.call_args.args[0]
    changed = deepcopy(graph)
    if fault == "disconnected":
        changed.pop()
    elif fault == "added":
        changed.append(_link(9, 3, 6))
    elif fault == "replaced":
        changed[3]["info"]["props"]["object.serial"] = 888
    elif fault == "paused":
        changed[-1]["info"]["state"] = "paused"
    notify(monitor, OSError("lost") if fault == "monitor" else hold_input.Graph(changed))
    notify(monitor, hold_input.Graph(graph))
    with pytest.raises(HoldRouteError):
        opened.verify(1)
    assert hold_input._graph.call_count == 2


def test_unrelated_event_does_not_interrupt_capture(opened, graph):
    opened.verify(0)
    monitor = hold_input.GraphMonitor.return_value
    notify = hold_input.GraphMonitor.call_args.args[0]
    notify(monitor, hold_input.Graph([*graph, _link(9, 4, 3)]))
    opened.verify(1)
    monitor.start.assert_called_once()
    monitor.sync.assert_called_once()
    opened.close()
    monitor.close.assert_called_once()


@pytest.mark.parametrize("step", ["start", "sync"])
def test_monitor_failure_prevents_admission(opened, step):
    monitor = hold_input.GraphMonitor.return_value
    getattr(monitor, step).side_effect = OSError("unavailable")
    if step == "sync":
        opened.verify(0)
    with pytest.raises(HoldRouteError):
        opened.verify(1)


def test_same_press_requires_new_marker_not_new_snapshot(graph, opened):
    monitor = hold_input.GraphMonitor.return_value
    opened.verify(0)
    opened.verify(1)
    snapshots = hold_input._graph.call_count
    monitor.confirm.reset_mock()
    opened.verify(1)
    opened.verify(1)
    opened.verify(0)
    assert monitor.confirm.call_count == 2
    assert hold_input._graph.call_count == snapshots


def test_stalled_marker_latches_failure_inside_same_press(graph, opened):
    monitor = hold_input.GraphMonitor.return_value
    opened.verify(1)
    monitor.confirm.side_effect = OSError("stalled")
    with pytest.raises(HoldRouteError):
        opened.verify(1)
    monitor.confirm.side_effect = None
    with pytest.raises(HoldRouteError):
        opened.verify(1)


def test_route_change_during_confirmation_cannot_release_held_block(graph, opened):
    monitor = hold_input.GraphMonitor.return_value
    opened.verify(1)
    notify = hold_input.GraphMonitor.call_args.args[0]
    monitor.confirm.side_effect = lambda: notify(monitor, hold_input.Graph(graph[:-1]))
    with pytest.raises(HoldRouteError):
        opened.verify(1)


@pytest.mark.parametrize("fault", ["unlink", "reader"])
def test_revoked_route_without_another_callback_stops_the_pump(opened, graph, fault):
    import threading

    from src.core.audio_capture import AudioCapture
    from src.core.mic_control import MicControl
    from src.models.enums import Direction

    cap = AudioCapture(Direction.OUTBOUND, 3)
    cap.mic_control = MicControl("hold")
    cap._running = True
    cap.on_error = Mock()
    cap.on_held_pcm = Mock()
    opened.verify(1)
    monitor = hold_input.GraphMonitor.return_value
    notify = hold_input.GraphMonitor.call_args.args[0]
    worker = cap._thread = threading.Thread(target=cap._pyaudio_pump, args=(cap._raw, opened))
    worker.start()
    try:
        notify(
            monitor, OSError("reader exited") if fault == "reader" else hold_input.Graph(graph[:-1])
        )
        worker.join(timeout=1)
        assert not worker.is_alive() and not cap.is_running()
        cap.on_error.assert_called_once()
        assert isinstance(cap.on_error.call_args.args[0], HoldRouteError)
        cap.on_held_pcm.assert_not_called()
        monitor.close.assert_called_once()
        monitor.confirm.assert_called_once()
        assert hold_input._graph.call_count == 2
    finally:
        cap.stop()
