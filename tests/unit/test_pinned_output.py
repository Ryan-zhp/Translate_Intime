"""PipeWire target identity and startup checks, without a server or sound device."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.audio import pinned_output as po


def graph(*, serial=42, cookie=7, targets=(), duplicate=False):
    def item(kind, index, **props):
        return {"type": f"PipeWire:Interface:{kind}", "id": index, "info": {"props": props}}

    props = {"media.class": "Audio/Sink", "node.name": "selected", "object.serial": serial}
    nodes = [{"id": 0, "info": {"cookie": cookie}}, item("Node", 8, **props)]
    if duplicate:
        nodes.append(item("Node", 9, **props))
    nodes.append(item("Node", 11, **{"node.name": "soundferry-output-test"}))
    for i, target in enumerate(targets):
        nodes.append(item("Link", 20 + i, **{"link.input.node": target, "link.output.node": 11}))
    return nodes


@pytest.fixture
def driver(monkeypatch):
    proc = Mock()
    proc.poll.return_value = None
    proc.stdin.fileno.return_value = 123
    spawn = Mock(return_value=proc)
    send = Mock(side_effect=lambda fd, data: len(data))
    monkeypatch.setattr(po, "os", SimpleNamespace(environ={}, set_blocking=Mock(), write=send))
    monkeypatch.setattr(po, "uuid", SimpleNamespace(uuid4=lambda: SimpleNamespace(hex="test")))
    monkeypatch.setattr(po.subprocess, "Popen", spawn)
    return spawn, send


def test_duplicate_named_sinks_rejected_before_spawn(monkeypatch, driver):
    spawn, send = driver
    monkeypatch.setattr(po, "_graph", lambda: graph(duplicate=True))
    with pytest.raises(OSError, match="唯一"):
        po.PinnedOutput("selected")
    spawn.assert_not_called()
    send.assert_not_called()


@pytest.mark.parametrize(
    "change", [{"serial": 43}, {"cookie": 8}, {"targets": (9,)}, {"targets": (8, 9)}]
)
def test_target_change_or_extra_link_closes_after_silence_only(monkeypatch, driver, change):
    spawn, send = driver
    linked = graph(**({"targets": (8,)} | change))
    monkeypatch.setattr(po, "_graph", Mock(side_effect=[graph(), linked]))
    with pytest.raises(OSError, match="拒绝发送"):
        po.PinnedOutput("selected")
    spawn.assert_called_once()
    assert "--target=42" in spawn.call_args.args[0]
    assert spawn.call_args.kwargs["pipesize"] == 4096
    send.assert_called_once()
    assert bytes(send.call_args.args[1]) == bytes(640 * 4)
    spawn.return_value.terminate.assert_called_once()
    spawn.return_value.stdin.close.assert_called_once()


def test_reconnect_requires_new_verified_stream_and_serial(monkeypatch, driver):
    spawn, send = driver
    old = spawn.return_value
    new = Mock()
    new.poll.return_value = None
    spawn.side_effect = [old, new]
    snapshots = [graph(), graph(targets=(8,)), graph(serial=51), graph(serial=51, targets=(8,))]
    monkeypatch.setattr(po, "_graph", Mock(side_effect=snapshots))
    first = po.PinnedOutput("selected")
    old.poll.return_value = 1
    assert not first.active
    first.close()
    spawn.assert_called_once()
    second = po.PinnedOutput("selected")
    try:
        assert "--target=51" in spawn.call_args.args[0]
        assert send.call_count == 2
        assert all(not any(c.args[1]) for c in send.call_args_list)
        second.write(np.ones(10, dtype=np.float32))
        assert send.call_args.args[0] == new.stdin.fileno.return_value
    finally:
        second.close()
