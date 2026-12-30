"""Synthetic pw-dump objects; never contact the user's audio server."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from src.audio.pipewire_routes import Connection, DisconnectedError, Graph, PipeWireLab
from src.core.output_routing import RouteConflictError


def item(kind, index, **props):
    return {
        "id": index,
        "type": "PipeWire:Interface:" + kind,
        "info": {"props": {"object.serial": index + 100, **props}, "state": "active"},
    }


def link(a, b, index=6):
    return item(
        "Link",
        index,
        **{
            "link.output.node": a,
            "link.input.node": b,
            "link.output.port": 4,
            "link.input.port": 5,
        },
    )


def graph(capture=False):
    helper = (
        {
            "media.class": "Stream/Input/Audio",
            "client.api": "pipewire-pulse",
            "application.process.id": 77,
            "node.name": "parec",
        }
        if capture
        else {"media.class": "Stream/Output/Audio", "node.name": "soundferry-output-t"}
    )
    source, target = (1, 3) if capture else (3, 1)
    return [
        {"id": 0, "type": "PipeWire:Interface:Core", "info": {"cookie": 9}},
        item(
            "Node",
            1,
            **{
                "media.class": "Audio/Sink",
                "node.name": "sink",
                "factory.name": "support.null-audio-sink",
            },
        ),
        item(
            "Client",
            2,
            **{"application.process.id": 77, "pipewire.sec.pid": 999 if capture else 77},
        ),
        item("Node", 3, **{"client.id": 2, **helper}),
        item(
            "Port",
            4,
            **{
                "node.id": source,
                "port.direction": "out",
                "audio.channel": "MONO",
                "port.monitor": capture,
            },
        ),
        item("Port", 5, **{"node.id": target, "port.direction": "in", "audio.channel": "MONO"}),
        link(source, target),
        item("Node", 7, **{"node.name": "other", "media.class": "Audio/Sink"}),
    ]


def bound(capture=False):
    g = Graph(graph(capture))
    _, port = g.endpoint("loopback", "sink.monitor") if capture else g.endpoint("cable", "sink")
    return g.bind(Connection(port, 77))


@pytest.mark.parametrize("capture", [False, True])
def test_binding_rechecks_helpers_and_ports_but_ignores_unrelated_links(capture):
    actual = bound(capture)
    assert actual.generation == (103, 102, 104, 105, 106)
    rows = graph(capture) + [item("Node", 8, **{"node.name": "elsewhere"}), link(7, 8, 9)]
    assert Graph(rows).bind(actual) == actual


def test_monitor_and_sink_cannot_be_declared_independent():
    g = Graph(graph())
    assert (
        g.endpoint("headphones", "sink")[1].paths == g.endpoint("loopback", "sink.monitor")[1].paths
    )
    with pytest.raises(RouteConflictError):
        g.endpoint("loopback", "sink")
    with pytest.raises(RouteConflictError):
        g.endpoint("microphone", "sink")


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("index", range(1, 7))
def test_same_name_same_id_replacement_is_not_the_original_connection(capture, index):
    rows = graph(capture)
    rows[index]["info"]["props"]["object.serial"] = 888
    with pytest.raises(RouteConflictError):
        Graph(rows).bind(bound(capture))


@pytest.mark.parametrize(
    ("capture", "index", "key", "value"),
    [
        (True, 4, "port.monitor", False),
        (True, 3, "client.api", "unknown"),
        (True, 3, "application.process.id", 90),
        (False, 2, "pipewire.sec.pid", 90),
        (False, 3, "node.name", "other"),
        (False, 3, "application.process.id", 90),
        (False, 1, "factory.name", "bridge"),
        (False, 1, "media.class", "Audio/Source"),
        (False, 4, "node.id", 1),
        (False, 4, "audio.channel", "FL"),
        (False, 5, "port.direction", "out"),
        (False, 6, "link.input.port", 999),
        (True, 6, "link.output.node", 7),
        (False, 6, "link.input.node", 7),
        (True, 6, "link.input.node", True),
        (False, 6, "link.input.node", 555),
    ],
)
def test_unverified_endpoint_or_link_fails_closed(capture, index, key, value):
    rows = graph(capture)
    rows[index]["info"]["props"][key] = value
    with pytest.raises(RouteConflictError):
        Graph(rows).bind(bound(capture))


@pytest.mark.parametrize(
    ("capture", "a", "b"),
    [
        (False, 3, 7),
        (False, 1, 7),
        (False, 7, 1),
        (True, 7, 3),
        (True, 3, 7),
        (True, 7, 1),
        (True, 1, 7),
    ],
)
def test_fanout_monitor_extra_input_and_feedback_are_rejected(capture, a, b):
    with pytest.raises(RouteConflictError) as caught:
        Graph([*graph(capture), link(a, b, 8)]).bind(bound(capture))
    assert not isinstance(caught.value, DisconnectedError)


def test_direct_game_audio_is_allowed_but_not_a_relay_or_mirror():
    rows = graph(True)
    rows[7]["info"]["props"]["media.class"] = "Stream/Output/Audio"
    rows.extend([link(7, 1, 8), item("Node", 9)])
    assert Graph(rows).bind(bound(True)) == bound(True)
    for extra in [link(9, 7, 10), link(7, 9, 10)]:
        with pytest.raises(RouteConflictError):
            Graph([*rows, extra]).bind(bound(True))


@pytest.mark.parametrize(
    "change",
    ["duplicate", "missing", "cookie", "ambiguous", "helper", "incomplete", "reused_serial"],
)
def test_ambiguous_or_incomplete_graph_is_not_proof(change):
    rows = graph()
    if change == "duplicate":
        rows.append(rows[1])
    elif change == "missing":
        rows.pop(0)
    elif change == "cookie":
        rows[0]["info"]["cookie"] = 19
    elif change == "ambiguous":
        rows[7]["info"]["props"]["node.name"] = "sink"
    elif change == "helper":
        rows.append(
            item(
                "Node",
                9,
                **{
                    "client.id": 2,
                    "node.name": "soundferry-output-copy",
                    "media.class": "Stream/Output/Audio",
                },
            )
        )
    elif change == "incomplete":
        rows[6].pop("info")
    else:
        rows[7]["info"]["props"]["object.serial"] = 101
    with pytest.raises(RouteConflictError):
        Graph(rows).bind(bound())


def test_startup_tolerates_only_a_not_yet_linked_helper(monkeypatch):
    lab = PipeWireLab({"cable": "sink"})
    rows = graph()
    rows.pop(6)
    pending = Graph(rows)
    with pytest.raises(DisconnectedError):
        pending.bind(bound())
    assert Graph(graph()).bind(replace(bound(), generation=())) == bound()
    read = Mock(side_effect=[pending, Graph(graph()), Graph(graph() + [link(3, 7, 8)])])
    monkeypatch.setattr(lab, "graph", read)
    assert lab.bind((Connection(bound().port, 77),)) == (bound(),)
    with pytest.raises(RouteConflictError, match="mirrored"):
        lab.bind((bound(),))
    assert read.call_count == 3


def receiver_graph():
    edge = link(1, 9, 12)
    edge["info"]["props"].update({"link.output.port": 10, "link.input.port": 11})
    return [
        *graph(),
        item("Client", 8, **{"application.process.id": 88, "pipewire.sec.pid": 88}),
        item(
            "Node",
            9,
            **{
                "client.id": 8,
                "media.class": "Stream/Input/Audio",
                "target.object": "sink",
                "stream.capture.sink": True,
                "node.dont-fallback": True,
                "node.dont-reconnect": True,
            },
        ),
        item(
            "Port",
            10,
            **{
                "node.id": 1,
                "port.direction": "out",
                "audio.channel": "MONO",
                "port.monitor": True,
            },
        ),
        item("Port", 11, **{"node.id": 9, "port.direction": "in", "audio.channel": "MONO"}),
        edge,
    ]


def with_receiver():
    request = bound()
    return replace(request, receiver=Graph(receiver_graph()).receiver(request.port, 88))


def test_lab_pins_receiver_before_output_and_keeps_it_on_recheck(monkeypatch):
    rows = receiver_graph()
    before = Graph([o for o in rows if o["id"] not in {2, 3, 4, 5, 6}])
    request = Connection(bound().port, 77)
    receiver = before.receiver(request.port, 88)
    assert receiver.generation == (109, 108, 110, 111, 112)
    lab = PipeWireLab({"cable": "sink"}, receiver=receiver)
    current = Graph(rows)
    monkeypatch.setattr(lab, "graph", lambda: current)
    (actual,) = lab.bind((request,))
    assert actual == with_receiver() and lab.bind((actual,)) == (actual,)
    assert current.bind(actual) == actual
    with pytest.raises(RouteConflictError, match="unexpected monitor"):
        current.bind(request)
    with pytest.raises(RouteConflictError, match="selection"):
        lab.bind((bound(),))  # cannot silently adopt a newly attached receiver
    with pytest.raises(RouteConflictError, match="selection"):
        PipeWireLab({}).bind((actual,))
    with pytest.raises(RouteConflictError, match="overlaps"):
        lab.bind((request, Connection(bound(True).port, 88)))


@pytest.mark.parametrize("index", [8, 9, 10, 11, 12])
def test_same_pid_replaced_receiver_generation_is_not_accepted(index):
    rows = receiver_graph()
    rows[index]["info"]["props"]["object.serial"] += 1000
    with pytest.raises(RouteConflictError, match="receiver changed"):
        Graph(rows).bind(with_receiver())


@pytest.mark.parametrize(
    "index,key,value",
    [
        (8, "application.process.id", 99),
        (8, "pipewire.sec.pid", 99),
        (8, "pipewire.sec.pid", None),
        (9, "application.process.id", 99),
        (9, "client.id", 2),
        (9, "media.class", "Stream/Output/Audio"),
        (9, "node.dont-reconnect", False),
        (9, "node.dont-fallback", False),
        (9, "target.object", "elsewhere"),
        (9, "stream.capture.sink", False),
        (10, "port.monitor", False),
        (10, "node.id", True),
        (10, "port.direction", "in"),
        (11, "audio.channel", "FL"),
        (11, "node.id", 7),
        (12, "link.input.port", 5),
        (12, "link.output.port", 4),
    ],
)
def test_receiver_cannot_be_inferred_from_name_or_pid_alone(index, key, value):
    rows = receiver_graph()
    rows[index]["info"]["props"][key] = value
    with pytest.raises(RouteConflictError) as exc:
        Graph(rows).bind(with_receiver())
    assert not isinstance(exc.value, DisconnectedError)


@pytest.mark.parametrize(
    "extra",
    [
        link(9, 7, 13),
        link(7, 9, 13),
        link(1, 7, 13),
        link(7, 1, 13),
        link(1, 9, 13),
        item("Client", 13, **{"pipewire.sec.pid": 88}),
        item("Node", 13, **{"client.id": 8}),
    ],
)
def test_receiver_is_not_a_blanket_monitor_permission(extra):
    with pytest.raises(RouteConflictError) as exc:
        Graph([*receiver_graph(), extra]).bind(with_receiver())
    assert not isinstance(exc.value, DisconnectedError)


def test_receiver_rejects_other_role_cable_generation_and_invalid_pid():
    current = Graph(receiver_graph())
    cable = bound().port
    for port in (replace(cable, role="headphones"), replace(cable, identity="old")):
        with pytest.raises(RouteConflictError):
            current.receiver(port, 88)
    for pid in (0, 77, True, 88.0):
        with pytest.raises(RouteConflictError):
            current.receiver(cable, pid)
    with pytest.raises(RouteConflictError):
        current.bind(replace(with_receiver(), port=current.endpoint("headphones", "sink")[1]))


def test_receiver_loss_is_local_only_if_there_is_no_conflict():
    rows = receiver_graph()
    rows[12]["info"]["state"] = "paused"
    with pytest.raises(DisconnectedError):
        Graph(rows).bind(with_receiver())
    rows.pop()
    with pytest.raises(DisconnectedError):
        Graph(rows).bind(with_receiver())
    with pytest.raises(RouteConflictError, match="feeder"):
        Graph([*rows, link(7, 1, 13)]).bind(with_receiver())
