"""Pure preflight for the proposed split route. Never enumerates or opens devices.

The caller must supply independent evidence from selection and from a fresh scan.
A successful plan is not permission to write: actual links and session tokens
still have to be checked when opening and using streams.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from src.models.enums import Direction

if TYPE_CHECKING:
    from src.audio.application_capture import ApplicationTarget
    from src.models.config import AppConfigModel

Role = Literal["microphone", "loopback", "headphones", "cable"]


class RouteConflictError(ValueError):
    """Reject the entire request; never retry it as shared or on the default sink."""


@dataclass(frozen=True, slots=True)
class Port:
    """Backend proof, not a UI label. Identity includes the endpoint generation.

    Paths name canonical signal routes across APIs, including monitor/cable
    pairs, not sound cards. Empty means unknown; multiple means fan-out/mixing.
    """

    key: int | str
    name: str
    role: Role | None
    identity: str
    paths: frozenset[str]


@dataclass(frozen=True, slots=True)
class SplitSelection:
    """Session-only choices. Missing evidence is never inferred from a name."""

    microphone: Port | None
    cable: Port | None
    headphones: Port | None
    loopback: Port | None
    application: ApplicationTarget | None


@dataclass(frozen=True, slots=True)
class ApplicationProof:
    target: ApplicationTarget
    # Include all captured processes (WASAPI subtree) and all our output helpers.
    captured_pids: frozenset[int]
    own_pids: frozenset[int]


@dataclass(frozen=True, slots=True)
class RoutingSnapshot:
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    application: ApplicationProof | None
    other_audio_idle: bool
    session_tagged_audio: bool
    offline_active: bool  # Runtime policy; offline_on_start is only a preference.


@dataclass(frozen=True, slots=True)
class SplitPlan:
    microphone: Port | None
    mic_mode: str | None
    game_source: Port | ApplicationTarget | None
    cable: Port | None
    headphones: Port | None

    def output_for(self, direction: Direction) -> Port | None:
        if direction is Direction.OUTBOUND:
            return self.cable
        if direction is Direction.INBOUND:
            return self.headphones
        raise RouteConflictError("unknown direction")


def _resolve(
    ports: tuple[Port, ...],
    selected: Port | None,
    role: Role,
    saved: tuple[int | str | None, str] | None = None,
) -> Port:
    if selected is None:
        raise RouteConflictError(f"{role}: explicit selection required")
    key = selected.key
    if (type(key) is int and key >= 0) or (isinstance(key, str) and key.strip()):
        matches = [p for p in ports if type(p.key) is type(key) and p.key == key]
    else:
        raise RouteConflictError(f"{role}: invalid selector")
    if saved is not None and (type(saved[0]) is not type(key) or saved != (key, selected.name)):
        raise RouteConflictError(f"{role}: saved selection changed")
    if len(matches) != 1 or matches[0] != selected:
        raise RouteConflictError(f"{role}: missing, ambiguous or changed endpoint")
    if selected.role != role or not selected.name.strip() or not selected.identity.strip():
        raise RouteConflictError(f"{role}: unverified endpoint")
    if (
        not isinstance(selected.paths, frozenset)
        or len(selected.paths) != 1
        or not all(path.strip() for path in selected.paths)
    ):
        raise RouteConflictError(f"{role}: unknown or non-exclusive path")
    return selected


def _application(
    target: ApplicationTarget | None, proof: ApplicationProof | None
) -> ApplicationTarget:
    if target is None or proof is None or target != proof.target:
        raise RouteConflictError("application missing or changed")
    captured, own = proof.captured_pids, proof.own_pids
    if (
        not captured
        or not own
        or not captured.isdisjoint(own)
        or any(type(pid) is not int or pid <= 0 for pid in captured | own)
        or type(target.identifier) is not int
        or type(target.generation) is not int
        or target.identifier <= 0
        or target.generation <= 0
        or target.backend not in ("wasapi", "pipewire")
        or (target.backend == "wasapi" and target.identifier not in captured)
    ):
        raise RouteConflictError("application ownership unknown or includes our audio")
    return target


def plan_outputs(
    config: AppConfigModel,
    active: frozenset[Direction],
    *,
    selection: SplitSelection | Literal["shared"],
    snapshot: RoutingSnapshot | None,
    current: SplitPlan | Literal["shared"] | None = None,
) -> SplitPlan | Literal["shared"]:
    """Plan all directions after a start, including those already running.

    ``shared`` delegates to existing validation, not a validated split plan.
    Switching modes, changing or dropping an active route requires a stop first.
    """
    if selection == "shared":
        if isinstance(current, SplitPlan):
            raise RouteConflictError("stop before switching routes")
        return "shared"
    if current == "shared" or not isinstance(selection, SplitSelection) or snapshot is None:
        raise RouteConflictError("explicit split selection and fresh snapshot required")
    if not active or any(not isinstance(d, Direction) for d in active):
        raise RouteConflictError("invalid active directions")
    mic = Direction.OUTBOUND in active
    game = Direction.INBOUND in active
    if (mic and not config.enable_mic) or (game and not config.enable_game):
        raise RouteConflictError("channel disabled")
    if config.mic_mode not in ("hold", "continuous") or config.monitor_device is not None:
        raise RouteConflictError("direct audio and monitoring are incompatible")
    if snapshot.other_audio_idle is not True:
        raise RouteConflictError("another audio operation is active")
    mic_voice = mic and config.play_mic_voice
    game_voice = game and config.play_game_voice
    voice = mic_voice or game_voice
    # Outside offline mode even a local TTS preference can fall back to Edge.
    if (
        snapshot.offline_active is not True
        or config.translation_mode != "economy"
        or config.economy_asr_backend != "local"
        or config.economy_mt_backend not in ("nllb", "hymt")
        or (voice and config.economy_tts_backend not in ("melo", "kokoro"))
        or (voice and snapshot.session_tagged_audio is not True)
    ):
        raise RouteConflictError("local engine with attributable audio required")

    if (mic_voice and config.target_language not in ("zh", "en")) or (
        game_voice and config.source_language not in ("zh", "en")
    ):
        raise RouteConflictError("unsupported speech language")

    microphone = cable = headphones = loopback = None
    application = None
    if mic:
        microphone = _resolve(
            snapshot.inputs,
            selection.microphone,
            "microphone",
            (config.input_device, config.input_device_name),
        )
        if mic_voice:
            cable = _resolve(
                snapshot.outputs,
                selection.cable,
                "cable",
                (config.output_device, config.output_device_name),
            )
    if game:
        if config.capture_backend == "application":
            application = _application(selection.application, snapshot.application)
        elif config.capture_backend == "loopback" and selection.application is None:
            loopback = _resolve(
                snapshot.inputs,
                selection.loopback,
                "loopback",
                (config.loopback_device, config.loopback_device_name),
            )
        else:
            raise RouteConflictError("explicit game capture required")
        if game_voice:
            headphones = _resolve(snapshot.outputs, selection.headphones, "headphones")

    ports = [p for p in (microphone, loopback, cable, headphones) if p is not None]
    if len({p.identity for p in ports}) != len(ports):
        raise RouteConflictError("endpoint alias")
    if len({p.paths for p in ports}) != len(ports):
        raise RouteConflictError("shared signal path or feedback")
    plan = SplitPlan(
        microphone, config.mic_mode if mic else None, application or loopback, cable, headphones
    )
    if isinstance(current, SplitPlan):
        if current.microphone is not None and (
            current.microphone != microphone
            or current.mic_mode != plan.mic_mode
            or current.cable != cable
        ):
            raise RouteConflictError("active microphone route changed")
        if current.game_source is not None and (
            current.game_source != plan.game_source or current.headphones != headphones
        ):
            raise RouteConflictError("active game route changed")
    return plan
