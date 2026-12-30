"""Enumerate user-selectable audio endpoints from the active audio backend."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from typing import Any

from src.audio.portaudio import AudioUnavailableError, sounddevice

_PREFERRED_HOSTAPI_ORDER = (
    "Windows WASAPI",
    "Windows DirectSound",
    "MME",
    "Windows WDM-KS",
)


def rescan_portaudio() -> bool:
    """Re-initialise PortAudio so hot-plugged devices appear.

    PortAudio snapshots devices at init, and re-initialising invalidates every
    open stream, so callers must only do this while nothing is capturing/playing.
    """
    try:
        sounddevice(rescan=True)
    except AudioUnavailableError:
        return False
    return True


def _hostapi_rank(name: str) -> int:
    name = name or ""
    try:
        return _PREFERRED_HOSTAPI_ORDER.index(name)
    except ValueError:
        return len(_PREFERRED_HOSTAPI_ORDER)


def _hostapi_name(api_idx: int) -> str:
    if api_idx < 0:
        return ""
    try:
        return sounddevice().query_hostapis(api_idx).get("name", "") or ""
    except Exception:
        return ""


# ALSA plugin PCMs that PortAudio lists on Linux but are not independent user
# endpoints.  These are useful implementation nodes, not choices a user should
# have to understand or select in a normal device combo box.
_ALSA_PSEUDO_OUTPUT = re.compile(
    r"^(lavrate|samplerate|speexrate|upmix|vdownmix|surround\d+|iec958|spdif|hdmi|dmix|a52|"
    r"dsnoop|front|rear|center_lfe|side|null|jack|oss|sysdefault|default|pulse|pipewire|"
    r"default sink)$",
    re.IGNORECASE,
)


def _pactl_list(kind: str) -> str | None:
    """Return ``pactl list <kind>`` output, or ``None`` if pactl is unavailable.

    ``None`` is intentionally different from an empty string: an installed and
    reachable PipeWire/PulseAudio server with zero endpoints is authoritative,
    and must not cause a second, stale ALSA list to leak into the UI.
    """
    try:
        completed = subprocess.run(
            ["pactl", "list", kind],
            capture_output=True,
            text=True,
            timeout=3,
            env={**os.environ, "LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed is None or getattr(completed, "returncode", 0) not in (0, None):
        return None
    return completed.stdout or ""


def _parse_pactl_blocks(output: str, prefix: str) -> list[dict[str, str]]:
    blocks: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith(prefix + " #"):
            if current is not None:
                blocks.append(current)
            current = {"index": stripped.removeprefix(prefix + " #").strip()}
            continue
        if current is None or not stripped:
            continue
        key, separator, value = stripped.partition(":")
        if separator and key in {"Name", "Description", "Monitor of Sink", "State"}:
            current[key] = value.strip()
    if current is not None:
        blocks.append(current)
    return blocks


def _pulse_sources() -> list[dict[str, str]] | None:
    output = _pactl_list("sources")
    if output is None:
        return None
    result: list[dict[str, str]] = []
    for source in _parse_pactl_blocks(output, "Source"):
        name = source.get("Name", "").strip()
        if not name:
            continue
        description = source.get("Description", "").strip() or name
        monitor = bool(source.get("Monitor of Sink")) or name.endswith(".monitor")
        result.append(
            {
                "name": name,
                "description": description,
                "index": source.get("index", ""),
                "monitor": "true" if monitor else "false",
                "state": source.get("State", ""),
            }
        )
    return result


def _pulse_sinks() -> list[dict[str, str]] | None:
    output = _pactl_list("sinks")
    if output is None:
        return None
    result: list[dict[str, str]] = []
    for sink in _parse_pactl_blocks(output, "Sink"):
        name = sink.get("Name", "").strip()
        # PipeWire's auto_null is a silent emergency sink created when no real
        # output route is available. It is not a usable playback device. Keep
        # intentional named virtual sinks (including SoundFerry's) available.
        if not name or name == "auto_null":
            continue
        result.append(
            {
                "name": name,
                "description": sink.get("Description", "").strip() or name,
                "index": sink.get("index", ""),
                "state": sink.get("State", ""),
            }
        )
    return result


def list_pulse_sinks() -> list[dict[str, str]]:
    """List current usable PipeWire/PulseAudio sinks with stable string IDs."""
    sinks = _pulse_sinks()
    return [] if sinks is None else [sink for sink in sinks if sink["name"] != "auto_null"]


def list_pulse_sources(*, include_monitors: bool = True) -> list[dict[str, str]]:
    """List current PipeWire/PulseAudio sources.

    Monitor sources are needed for system/game capture, but are not microphones.
    Callers building the microphone selector should pass ``include_monitors=False``.
    """
    sources = _pulse_sources()
    if sources is None:
        return []
    if include_monitors:
        return sources
    return [source for source in sources if source["monitor"] != "true"]


def _pulse_record(endpoint: dict[str, str], *, direction: str) -> dict[str, Any]:
    name = endpoint["name"]
    return {
        "index": name,
        "name": endpoint.get("description") or name,
        "description": endpoint.get("description") or name,
        "channels": 2,
        "sample_rate": 48000,
        "hostapi": "PipeWire/PulseAudio",
        "backend": "pipewire-pulse",
        "direction": direction,
        "is_monitor": endpoint.get("monitor") == "true",
        "available": True,
    }


def _filtered_fallback_outputs(alsa: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only plausible direct ALSA hardware endpoints when pactl is absent."""
    result: list[dict[str, Any]] = []
    for device in alsa:
        name = str(device.get("name", "")).strip()
        lowered = name.lower()
        if _ALSA_PSEUDO_OUTPUT.match(name) or lowered.startswith(("hw:", "plughw:")):
            continue
        result.append(device)
    return result


def _linux_output_devices(alsa: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prefer the active audio server; use conservative ALSA fallback only if absent."""
    pulse_sinks = _pulse_sinks()
    if pulse_sinks is None:
        # Keep the fallback available for stripped-down systems where no audio
        # server can be queried at all. An empty/rejected Pulse list is still
        # authoritative and must not resurrect stale ALSA nodes.
        return _filtered_fallback_outputs(alsa)
    sinks = [sink for sink in pulse_sinks if sink["name"] != "auto_null"]
    # PipeWire/PulseAudio is the source of truth. Do not append PortAudio's
    # parallel ALSA graph: those entries are often stale, duplicated, or locked.
    return [_pulse_record(sink, direction="output") for sink in sinks]


def _portaudio_devices(channel_key: str) -> list[dict[str, Any]]:
    """Prefer one Windows API only for unambiguous, exact display-name matches."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for idx, device in enumerate(sounddevice().query_devices()):
        channels = int(device.get(channel_key, 0))
        if channels <= 0:
            continue
        name = device.get("name") or ""
        groups.setdefault(name, []).append(
            {
                "index": idx,
                "name": name,
                "channels": channels,
                "sample_rate": int(device.get("default_samplerate", 44100)),
                "hostapi": _hostapi_name(int(device.get("hostapi", -1))),
            }
        )

    result = []
    for name, variants in groups.items():
        apis = {item["hostapi"] for item in variants}
        # Two endpoints on the same API can have identical display names. We
        # cannot associate their other API variants without a stable endpoint ID.
        if name and len(apis) == len(variants) and apis.issubset(_PREFERRED_HOSTAPI_ORDER):
            result.append(min(variants, key=lambda d: _hostapi_rank(d["hostapi"])))
        else:
            result.extend(variants)
    return sorted(result, key=lambda d: d["name"].lower())


def list_output_devices() -> list[dict[str, Any]]:
    """List output devices using stable PipeWire/PulseAudio IDs on Linux."""
    try:
        devices = _portaudio_devices("max_output_channels")
    except AudioUnavailableError:
        if not sys.platform.startswith("linux"):
            raise
        devices = []
    return _linux_output_devices(devices) if sys.platform.startswith("linux") else devices


def list_input_devices() -> list[dict[str, Any]]:
    """List microphones; PipeWire monitor sources are deliberately excluded."""
    try:
        devices = _portaudio_devices("max_input_channels")
    except AudioUnavailableError:
        if not sys.platform.startswith("linux"):
            raise
        # Pulse/PipeWire capture is independent of PortAudio and can still be
        # opened with ``parec`` below, so do not discard valid Linux mics just
        # because the optional ALSA probe failed.
        devices = []
    if not sys.platform.startswith("linux"):
        return devices
    # A reachable Pulse/PipeWire server with no sinks is not a usable source of
    # truth (and commonly means pactl is unavailable in a minimal test/runtime
    # image), so retain the conservative PortAudio fallback in that case.
    if _pulse_sinks() is None:
        return _filtered_fallback_inputs(devices)
    sources = list_pulse_sources(include_monitors=True)
    if not sources:
        return []
    return [
        _pulse_record(source, direction="input")
        for source in sources
        if source["monitor"] != "true"
    ]


def _filtered_fallback_inputs(devices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for device in devices:
        name = str(device.get("name", "")).strip()
        lowered = name.lower()
        if (
            not name
            or "(hw:" in lowered
            or "(plughw:" in lowered
            or _ALSA_PSEUDO_OUTPUT.match(name)
            or any(token in lowered for token in (".monitor", "loopback", "dsnoop", "dmix"))
        ):
            continue
        result.append(device)
    return result
