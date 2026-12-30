"""PipeWire event replay and process lifecycle without a real audio server."""

import io
import json
import os
import subprocess
import threading
from unittest.mock import Mock

import pytest

from src.audio import pipewire_monitor as events
from src.audio.pipewire_routes import DisconnectedError, Graph
from src.core.output_routing import RouteConflictError
from tests.unit.test_pipewire_routes import bound, graph, item, link


def encoded(rows):
    return (json.dumps(rows, indent=2) + "\n").encode()


def client(index, pid):
    return item("Client", index, **{"application.name": "pw-dump", "pipewire.sec.pid": pid})


def test_multiple_pretty_printed_batches_nested_arrays_and_eof():
    first = [{"id": 1, "info": {"params": [[1, 2], [3, 4]]}}]
    frames = events._batches(io.BytesIO(encoded(first) + encoded(graph())))
    assert next(frames) == first and next(frames) == graph()
    with pytest.raises(RouteConflictError, match="ended"):
        next(frames)


@pytest.mark.parametrize("data", [b"[\n", b"not json\n]\n", b"[\n]\n", b"[\n42\n]\n", b"x" * 65])
def test_bad_or_unbounded_event_is_not_a_valid_graph(data, monkeypatch):
    monkeypatch.setattr(events, "_MAX_BATCH", 64)
    with pytest.raises(ValueError):
        next(events._batches(io.BytesIO(data)))


@pytest.mark.parametrize("source,target", [(3, 7), (1, 7), (7, 1)])
def test_short_link_and_removal_in_same_batch_are_both_observable(source, target):
    registry = events._Registry()
    (initial,) = registry.update(graph())
    assert initial.bind(bound()) == bound()
    unsafe, restored = registry.update([link(source, target, 8), {"id": 8, "info": None}])
    with pytest.raises(RouteConflictError):
        unsafe.bind(bound())
    assert restored.bind(bound()) == initial.bind(bound())


def test_partial_state_update_and_unrelated_reuse():
    registry = events._Registry()
    (initial,) = registry.update(graph())
    change = {"id": 6, "type": "PipeWire:Interface:Link", "info": {"state": "paused"}}
    (paused,) = registry.update([change])
    with pytest.raises(DisconnectedError):
        paused.bind(bound())
    change["info"]["state"] = "active"
    (active,) = registry.update([change])
    (other,) = registry.update([{"id": 7, "info": None}, client(7, 99)])
    assert active.bind(bound()) == other.bind(bound()) == initial.bind(bound())
    assert 7 in other.clients and 7 not in other.nodes


@pytest.mark.parametrize(
    "row",
    [
        {"id": 0, "info": None},
        {"id": 999, "info": None},
        {"id": True, "info": None},
        {"id": 6, "type": "PipeWire:Interface:Link", "info": None},
        {"id": 6, "type": "PipeWire:Interface:Node"},
        {"id": 6},
    ],
)
def test_incoherent_registry_event_fails_closed(row):
    registry = events._Registry()
    list(registry.update(graph()))
    with pytest.raises(RouteConflictError):
        list(registry.update([row]))


def test_registry_is_bounded_and_rejects_duplicate_bootstrap(monkeypatch):
    with pytest.raises(RouteConflictError, match="identity"):
        list(events._Registry().update(graph() + [graph()[0]]))
    monkeypatch.setattr(events, "_MAX_OBJECTS", 7)
    with pytest.raises(RouteConflictError, match="oversized"):
        list(events._Registry().update(graph()))


@pytest.fixture
def reader(monkeypatch):
    read, write = os.pipe()
    with os.fdopen(read, "rb") as stream, os.fdopen(write, "wb", buffering=0) as source:
        proc = Mock(pid=222, stdout=stream)
        proc.terminate.side_effect = source.close
        proc.kill.side_effect = source.close
        monkeypatch.setattr(events.subprocess, "Popen", Mock(return_value=proc))
        failures = []
        lost = threading.Event()

        def notify(monitor, event):
            if isinstance(event, Exception):
                failures.append(event)
                lost.set()

        monitor = events.GraphMonitor(notify)
        try:
            yield monitor, proc, source, failures, lost
        finally:
            monitor.close()
            assert stream.closed and not monitor._thread.is_alive()


def test_checkpoint_requires_matching_client_not_just_any_graph(reader):
    monitor, proc, source, failures, _ = reader
    initial = [*graph(), client(8, proc.pid)]
    source.write(encoded(initial))
    monitor.start()
    with pytest.raises(RouteConflictError, match="checkpoint"):
        monitor.sync(Graph(initial))
    snapshot = Graph([*initial, client(9, 223)])
    source.write(encoded([client(10, 224)]))
    with pytest.raises(RouteConflictError, match="stalled"):
        monitor.sync(snapshot)
    source.write(encoded([client(9, 223)]) + encoded([{"id": 9, "info": None}]))
    monitor.sync(snapshot)
    assert not failures


@pytest.mark.parametrize("failure", ["eof", "invalid", "cookie"])
def test_lost_subscription_reports_once_and_cannot_clear_checkpoint(reader, failure):
    monitor, proc, source, failures, lost = reader
    initial = [*graph(), client(8, proc.pid)]
    source.write(encoded(initial))
    monitor.start()
    if failure == "eof":
        source.close()
    elif failure == "invalid":
        source.write(b"[\ncorrupt\n]\n")
    else:
        source.write(encoded([{**initial[0], "info": {"cookie": 55}}]))
    assert lost.wait(2) and len(failures) == 1
    with pytest.raises(RouteConflictError, match="unavailable"):
        monitor.sync(Graph([*initial, client(9, 223)]))


def test_close_kills_and_reaps_unresponsive_process_without_reporting_loss(reader):
    monitor, proc, source, failures, _ = reader
    proc.terminate.side_effect = None
    proc.wait.side_effect = [subprocess.TimeoutExpired("pw-dump", 0.5), -9]
    source.write(encoded(graph()))
    monitor.start()
    monitor.close()
    proc.kill.assert_called_once_with()
    assert proc.wait.call_count == 2 and not failures and not monitor._thread.is_alive()


def test_confirmation_not_satisfied_by_previous_token_or_unrelated_client(reader, monkeypatch):
    monitor, _, source, _, _ = reader
    source.write(encoded(graph()))
    monitor.start()
    marker = Mock()
    monkeypatch.setattr(events, "ClientMarker", Mock(return_value=marker))
    marker.observed.side_effect = lambda view, token: token in view.clients

    def publish():
        source.write(encoded([client(8, 501)]))
        return 8

    marker.publish.side_effect = publish
    monitor.confirm()
    marker.publish.side_effect = lambda: (source.write(encoded([client(9, 502)])), 10)[1]
    with pytest.raises(RouteConflictError, match="stalled"):
        monitor.confirm()
    monitor.close()
    marker.close.assert_called_once()
    with pytest.raises(RouteConflictError, match="unavailable"):
        monitor.confirm()


def test_confirmation_requires_complete_batch_even_if_marker_arrives_first(reader, monkeypatch):
    monitor, _, source, _, lost = reader
    source.write(encoded(graph()))
    monitor.start()
    marker = Mock()
    monkeypatch.setattr(events, "ClientMarker", Mock(return_value=marker))
    marker.observed.side_effect = lambda view, token: token in view.clients

    def publish():
        # The first link produces an intermediate Graph containing the marker,
        # but a subsequent malformed change invalidates this same batch.
        source.write(encoded([client(8, 501), link(3, 1, 9), {"id": 999, "info": None}]))
        return 8

    marker.publish.side_effect = publish
    with pytest.raises(RouteConflictError, match="unavailable"):
        monitor.confirm()
    assert lost.wait(1)
