"""Enumerate audio devices without treating partial display names as identities."""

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


# ALSA plugin PCMs that PortAudio lists on Linux but are not playback targets.
_ALSA_PSEUDO_OUTPUT = re.compile(
    r"^(lavrate|samplerate|speexrate|upmix|vdownmix|surround\d+|iec958|spdif|hdmi|dmix|a52|"
    r"dsnoop|front|rear|center_lfe|side|null|jack|oss|sysdefault|default|pulse|pipewire|"
    r"default sink)$",
    re.IGNORECASE,
)


def list_pulse_sinks() -> list[dict[str, str]]:
    """PulseAudio / PipeWire sinks as ``{"name", "description"}`` (empty without pactl)."""
    try:
        out = subprocess.run(
            ["pactl", "list", "sinks"],
            capture_output=True,
            text=True,
            timeout=3,
            env={**os.environ, "LC_ALL": "C"},
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    sinks: list[dict[str, str]] = []
    for line in out.splitlines():
        key, _, value = line.strip().partition(":")
        if key == "Name":
            sinks.append({"name": value.strip(), "description": value.strip()})
        elif key == "Description" and sinks:
            sinks[-1]["description"] = value.strip() or sinks[-1]["name"]
    return sinks


def _linux_output_devices(alsa: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace ALSA pseudo devices with named sinks; sink names route via pulse_env."""
    sinks = list_pulse_sinks()
    kept = [d for d in alsa if not _ALSA_PSEUDO_OUTPUT.match(str(d["name"]).strip())]
    if not sinks:
        return kept
    # Raw hw: devices bypass the sound server and fail while it holds the card;
    # PortAudio's own PulseAudio entries duplicate the sinks with unstable indices.
    sink_names = {sink["name"] for sink in sinks}
    kept = [d for d in kept if "(hw:" not in str(d["name"]) and str(d["name"]) not in sink_names]
    kept.extend(
        {
            "index": sink["name"],
            "name": sink["description"],
            "channels": 2,
            "sample_rate": 48000,
            "hostapi": "PipeWire/PulseAudio",
        }
        for sink in sinks
    )
    return kept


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
    """List output indices and named Linux sinks with their original display names."""
    try:
        devices = _portaudio_devices("max_output_channels")
    except AudioUnavailableError:
        if not sys.platform.startswith("linux"):
            raise
        devices = []
    return _linux_output_devices(devices) if sys.platform.startswith("linux") else devices


def list_input_devices() -> list[dict[str, Any]]:
    """List capture devices using the same identity rules as playback."""
    return _portaudio_devices("max_input_channels")
