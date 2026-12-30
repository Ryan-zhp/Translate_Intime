"""No Qt, audio drivers, model loading, or real processes in route decisions."""

from dataclasses import FrozenInstanceError, replace
from itertools import combinations, product

import pytest

from src.audio.application_capture import ApplicationTarget
from src.core.output_routing import (
    ApplicationProof,
    Port,
    RouteConflictError,
    RoutingSnapshot,
    SplitPlan,
    SplitSelection,
    plan_outputs,
)
from src.models.config import AppConfigModel
from src.models.enums import Direction

MIC, GAME = Direction.OUTBOUND, Direction.INBOUND
BOTH = frozenset({MIC, GAME})
M = Port(0, "USB", "microphone", "mic:1", frozenset({"mic"}))
L = Port("game.monitor", "Game", "loopback", "monitor:2", frozenset({"game"}))
C = Port(8, "CABLE Input", "cable", "cable:3", frozenset({"line"}))
H = Port("desk", "USB", "headphones", "headphones:4", frozenset({"ears"}))
CHOICES = SplitSelection(M, C, H, L, None)
SCAN = RoutingSnapshot(
    (M, L), (C, H), None, other_audio_idle=True, session_tagged_audio=True, offline_active=True
)
APP = ApplicationTarget("pipewire", 410, 19, "Game")
PROOF = ApplicationProof(APP, frozenset({30}), frozenset({10, 11}))


def config(**changes):
    fields = {
        "translation_mode": "economy",
        "economy_asr_backend": "local",
        "economy_mt_backend": "nllb",
        "economy_tts_backend": "melo",
        "capture_backend": "loopback",
        "input_device": M.key,
        "input_device_name": M.name,
        "output_device": C.key,
        "output_device_name": C.name,
        "loopback_device": L.key,
        "loopback_device_name": L.name,
        "play_game_voice": True,
        "play_mic_voice": True,
    }
    return AppConfigModel(**(fields | changes))


def plan(active=BOTH, *, selected=CHOICES, scan=SCAN, current=None, **changes):
    return plan_outputs(
        config(**changes), active, selection=selected, snapshot=scan, current=current
    )


def test_shared_delegates_without_migrating_the_config_or_inventing_a_split():
    cfg = AppConfigModel.model_validate({"output_device": 8, "monitor_device": 4})
    original = cfg.model_dump()
    assert plan_outputs(cfg, BOTH, selection="shared", snapshot=None) == "shared"
    assert cfg.model_dump() == original
    assert "game_output_device" not in original and "voice_routing" not in original
    with pytest.raises(RouteConflictError):
        plan(current="shared")
    with pytest.raises(RouteConflictError):
        plan(selected="shared", current=plan())


@pytest.mark.parametrize("active", [BOTH, frozenset({MIC}), frozenset({GAME})])
@pytest.mark.parametrize("mic_voice,game_voice", list(product((False, True), repeat=2)))
def test_only_active_enabled_outputs_are_required(active, mic_voice, game_voice):
    cable = C if MIC in active and mic_voice else None
    phones = H if GAME in active and game_voice else None
    outputs = tuple(p for p in (cable, phones) if p)
    selected = replace(CHOICES, headphones=phones, cable=cable)
    scan = replace(SCAN, outputs=outputs, session_tagged_audio=bool(outputs))
    result = plan(
        active, selected=selected, scan=scan, play_mic_voice=mic_voice, play_game_voice=game_voice
    )
    assert result.output_for(MIC) == cable
    assert result.output_for(GAME) == phones
    assert result.game_source == (L if GAME in active else None)
    assert result.microphone == (M if MIC in active else None)


def test_no_voice_does_not_require_tts_or_output_devices():
    assert plan(
        play_mic_voice=False,
        play_game_voice=False,
        economy_tts_backend="edge",
        output_device=None,
        output_device_name="",
        selected=replace(CHOICES, cable=None, headphones=None),
        scan=replace(SCAN, outputs=(), session_tagged_audio=False),
    ) == SplitPlan(M, "continuous", L, None, None)


@pytest.mark.parametrize("first", [MIC, GAME])
@pytest.mark.parametrize("mode", ["hold", "continuous"])
def test_start_order_is_irrelevant_and_previous_plan_is_immutable(first, mode):
    first_plan = plan(frozenset({first}), mic_mode=mode)
    combined = plan(current=first_plan, mic_mode=mode)
    assert combined == plan(mic_mode=mode) == SplitPlan(M, mode, L, C, H)
    assert first_plan.output_for(GAME if first == MIC else MIC) is None
    with pytest.raises(FrozenInstanceError):
        combined.cable = H
    with pytest.raises(RouteConflictError):
        combined.output_for("outbound")


def test_cannot_replace_or_remove_a_running_route_when_adding_the_other_side():
    mic, game = plan(frozenset({MIC})), plan(frozenset({GAME}))
    new = replace(H, identity="new")
    with pytest.raises(RouteConflictError, match="active game"):
        plan(
            current=game,
            selected=replace(CHOICES, headphones=new),
            scan=replace(SCAN, outputs=(C, new)),
        )
    with pytest.raises(RouteConflictError, match="active game"):
        plan(current=game, play_game_voice=False)
    with pytest.raises(RouteConflictError, match="active microphone"):
        plan(current=mic, mic_mode="hold")
    with pytest.raises(RouteConflictError, match="active microphone"):
        plan(frozenset({GAME}), current=mic)
    with pytest.raises(RouteConflictError, match="active microphone"):
        plan(current=mic, play_mic_voice=False)


@pytest.mark.parametrize(
    "changes",
    [
        {"enable_mic": False},
        {"enable_game": False},
        {"mic_mode": "direct"},
        {"monitor_device": 0},
        {"capture_backend": "auto"},
        {"translation_mode": "volc"},
        {"economy_asr_backend": "dashscope"},
        {"economy_mt_backend": "llm"},
        {"economy_mt_backend": "auto"},
        {"economy_tts_backend": "edge"},
        {"economy_tts_backend": "auto"},
        {"target_language": "ja"},
        {"source_language": "ko"},
        {"output_device": "8"},
        {"input_device": None},
        {"loopback_device_name": "different"},
        {"output_device_name": ""},
    ],
)
def test_incompatible_setting_is_never_silently_downgraded(changes):
    with pytest.raises(RouteConflictError):
        plan(**changes)


def test_windows_live_captions_cannot_bypass_selected_capture(monkeypatch):
    # AppConfigModel migrates this setting to local ASR on non-Windows hosts.
    monkeypatch.setattr("src.models.config._is_windows", lambda: True)
    with pytest.raises(RouteConflictError, match="local engine"):
        plan(economy_asr_backend="live_captions")


def test_language_check_only_applies_to_spoken_target():
    assert plan(target_language="ja", play_mic_voice=False).headphones == H
    assert plan(source_language="ko", play_game_voice=False).cable == C


@pytest.mark.parametrize(
    "inputs",
    [
        {"active": frozenset()},
        {"active": frozenset({"inbound"})},
        {"selected": None},
        {"scan": None},
        {"scan": replace(SCAN, other_audio_idle=False)},
        {"scan": replace(SCAN, session_tagged_audio=False)},
        {"selected": replace(CHOICES, headphones=None)},
        {"selected": replace(CHOICES, microphone=None)},
        {"selected": replace(CHOICES, loopback=None)},
        {"selected": replace(CHOICES, cable=None)},
        {"scan": replace(SCAN, inputs=(L,))},
        {"scan": replace(SCAN, outputs=(C, C, H))},
        {"scan": replace(SCAN, outputs=(C, H, replace(H, identity="duplicate", name="other")))},
        {"scan": replace(SCAN, outputs=(C, replace(H, identity="recreated")))},
        {"scan": replace(SCAN, outputs=(C, replace(H, key="same-label")))},
        {"scan": replace(SCAN, outputs=(C, replace(H, paths=frozenset({"moved"}))))},
        {"scan": replace(SCAN, inputs=(replace(M, key=1), L))},
        {"scan": replace(SCAN, inputs=(M, L, H), outputs=(C,))},
    ],
)
def test_missing_ambiguous_replaced_and_unverified_devices_fail_closed(inputs):
    with pytest.raises(RouteConflictError):
        plan(**inputs)


@pytest.mark.parametrize(
    "changes",
    [
        {"key": ""},
        {"key": -1},
        {"key": False},
        {"identity": " "},
        {"name": ""},
        {"role": None},
        {"role": "cable"},
        {"paths": frozenset()},
        {"paths": {"ears"}},
        {"paths": frozenset({" "})},
        {"paths": frozenset({"ear", "mirror"})},
    ],
)
def test_even_a_matching_selected_output_needs_a_single_proven_local_path(changes):
    port = replace(H, **changes)
    with pytest.raises(RouteConflictError):
        plan(selected=replace(CHOICES, headphones=port), scan=replace(SCAN, outputs=(C, port)))


def test_a_label_is_not_an_identity_but_a_unique_confirmed_endpoint_can_disambiguate_it():
    twin = replace(H, key="other", identity="other", paths=frozenset({"other"}))
    assert plan(scan=replace(SCAN, outputs=(twin, C, H))).headphones == H
    with pytest.raises(RouteConflictError):
        plan(scan=replace(SCAN, outputs=(twin, C)))


@pytest.mark.parametrize("axis", ["identity", "paths"])
def test_all_six_port_pairs_reject_endpoint_aliases_and_feedback(axis):
    for i, j in combinations(range(4), 2):
        ports = [M, L, C, H]
        ports[j] = replace(ports[j], **{axis: getattr(ports[i], axis)})
        m, loop, c, h = ports
        with pytest.raises(RouteConflictError, match="endpoint alias|feedback"):
            plan(
                selected=SplitSelection(m, c, h, loop, None),
                scan=replace(SCAN, inputs=(m, loop), outputs=(c, h)),
            )


@pytest.mark.parametrize("first", [MIC, GAME])
def test_even_caption_only_game_cannot_capture_the_active_cable(first):
    loop = replace(L, paths=C.paths)
    options = {
        "selected": replace(CHOICES, loopback=loop),
        "scan": replace(SCAN, inputs=(M, loop)),
        "play_game_voice": False,
    }
    current = plan(frozenset({first}), **options)
    with pytest.raises(RouteConflictError, match="feedback"):
        plan(current=current, **options)


def app_plan(target=APP, proof=PROOF, **kwargs):
    return plan(
        selected=replace(CHOICES, application=target),
        scan=replace(SCAN, application=proof),
        capture_backend="application",
        **kwargs,
    )


def test_app_is_bound_by_generation_not_label_and_never_falls_back_to_loopback():
    assert app_plan(proof=replace(PROOF, target=replace(APP, label="renamed"))).game_source == APP
    with pytest.raises(RouteConflictError):
        app_plan(proof=None)
    with pytest.raises(RouteConflictError):
        app_plan(target=None)
    with pytest.raises(RouteConflictError):
        app_plan(target=replace(APP, generation=20))
    with pytest.raises(RouteConflictError):
        plan(selected=replace(CHOICES, application=APP))


@pytest.mark.parametrize("pids", [(), (0,), (10,), (11,), (30, 11)])
def test_app_must_not_include_our_process_or_output_helpers(pids):
    with pytest.raises(RouteConflictError):
        app_plan(proof=replace(PROOF, captured_pids=frozenset(pids)))


def test_wasapi_requires_current_root_and_excludes_own_process_from_captured_tree():
    target = ApplicationTarget("wasapi", 30, 100, "Game")
    proof = replace(PROOF, target=target, captured_pids=frozenset({30, 31}))
    assert app_plan(target, proof).game_source == target
    with pytest.raises(RouteConflictError):
        app_plan(target, replace(proof, own_pids=frozenset()))
    with pytest.raises(RouteConflictError):
        app_plan(target, replace(proof, captured_pids=frozenset({31})))
    with pytest.raises(RouteConflictError):
        app_plan(target, replace(proof, captured_pids=frozenset({30, 11})))


def test_runtime_offline_evidence_is_not_the_next_start_setting():
    assert (
        plan(offline_on_start=False, economy_mt_backend="hymt", economy_tts_backend="kokoro").cable
        == C
    )
    with pytest.raises(RouteConflictError):
        plan(offline_on_start=True, scan=replace(SCAN, offline_active=False))


def test_fresh_recheck_cannot_replace_a_confirmed_application_by_its_restarted_process():
    current = app_plan(active=frozenset({GAME}))
    restarted = replace(APP, generation=APP.generation + 1)
    with pytest.raises(RouteConflictError, match="active game"):
        app_plan(restarted, replace(PROOF, target=restarted), current=current)


def test_unknown_or_invalid_application_generation_cannot_be_confirmed():
    for generation in (0, -1, True):
        target = replace(APP, generation=generation)
        with pytest.raises(RouteConflictError):
            app_plan(target, replace(PROOF, target=target))
