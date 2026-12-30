"""Private marker ABI and lifetime without loading libpipewire or connecting."""

import os
from unittest.mock import Mock

import pytest

from src.audio import pipewire_checkpoint as checkpoint
from src.audio.pipewire_routes import Graph
from tests.unit.test_pipewire_routes import graph, item


@pytest.fixture
def lib(monkeypatch):
    native = Mock()
    native.pw_thread_loop_new.return_value = 10
    native.pw_thread_loop_get_loop.return_value = 11
    native.pw_context_new.return_value = 12
    native.pw_context_connect.return_value = 13
    native.pw_thread_loop_start.return_value = 0
    native.pw_core_update_properties.return_value = 1
    monkeypatch.setattr(checkpoint, "_library", lambda: native)
    return native


@pytest.mark.parametrize(
    "failure, result, cleanup",
    [
        ("pw_thread_loop_new", None, []),
        ("pw_thread_loop_get_loop", None, ["pw_thread_loop_destroy"]),
        ("pw_context_new", None, ["pw_thread_loop_destroy"]),
        ("pw_context_connect", None, ["pw_context_destroy", "pw_thread_loop_destroy"]),
        (
            "pw_thread_loop_start",
            -1,
            ["pw_core_disconnect", "pw_context_destroy", "pw_thread_loop_destroy"],
        ),
    ],
)
def test_failed_marker_setup_releases_only_owned_resources(lib, failure, result, cleanup):
    getattr(lib, failure).return_value = result
    with pytest.raises(OSError):
        checkpoint.ClientMarker()
    calls = [call[0] for call in lib.mock_calls]
    assert calls[calls.index(failure) + 1 :] == [*cleanup, "pw_deinit"]


def test_publish_uses_one_client_and_unique_properties(lib):
    marker = checkpoint.ClientMarker()
    seen = []

    def update(core, arg):
        assert core == 13
        props = arg._obj
        assert props.n_items == 1 and props.flags == 0
        assert props.items[0].key == b"soundferry.checkpoint"
        seen.append(props.items[0].value.decode())
        return 1

    lib.pw_core_update_properties.side_effect = update
    tokens = [marker.publish() for _ in range(4)]
    assert seen == tokens and len(set(tokens)) == 4
    lib.pw_context_connect.assert_called_once_with(12, None, 0)
    marker.close()
    marker.close()
    assert [call[0] for call in lib.mock_calls[-5:]] == [
        "pw_thread_loop_stop",
        "pw_core_disconnect",
        "pw_context_destroy",
        "pw_thread_loop_destroy",
        "pw_deinit",
    ]
    with pytest.raises(OSError):
        marker.publish()


@pytest.mark.parametrize("result", [-1, 0])
def test_marker_rejects_failed_or_unchanged_update_and_unlocks(lib, result):
    marker = checkpoint.ClientMarker()
    lib.pw_core_update_properties.return_value = result
    with pytest.raises(OSError):
        marker.publish()
    lib.pw_thread_loop_unlock.assert_called_once_with(10)
    marker.close()


def test_marker_requires_local_owner_unique_token_and_stable_serial(lib):
    marker = checkpoint.ClientMarker()
    token = marker.publish()

    def peer(index, pid):
        return item("Client", index, **{"soundferry.checkpoint": token, "pipewire.sec.pid": pid})

    own = peer(8, os.getpid())
    other = peer(9, os.getpid())
    assert not marker.observed(Graph([*graph(), own]), "old")
    with pytest.raises(OSError):
        marker.observed(Graph([*graph(), peer(8, -1)]), token)
    with pytest.raises(ValueError):
        marker.observed(Graph([*graph(), own, other]), token)
    assert marker.observed(Graph([*graph(), own]), token)
    with pytest.raises(OSError):
        marker.observed(Graph([*graph(), other]), token)
    marker.close()
