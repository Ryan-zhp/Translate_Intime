from __future__ import annotations

from dataclasses import dataclass

import pytest

from src.gui.setting_bindings import SettingBinding, read_fields, write_fields


@dataclass
class _Config:
    volume: int = 10
    mode: str = "balanced"
    untouched: str = "keep"


def test_read_and_write_fields_round_trip() -> None:
    state = {"volume": 3, "mode": "quality"}
    bindings = (
        SettingBinding(
            "volume", lambda: state["volume"], lambda value: state.__setitem__("volume", value)
        ),
        SettingBinding(
            "mode", lambda: state["mode"], lambda value: state.__setitem__("mode", value)
        ),
    )

    assert read_fields(bindings) == state

    write_fields(bindings, _Config(volume=8, mode="speed"))
    assert state == {"volume": 8, "mode": "speed"}


def test_duplicate_bindings_are_rejected_on_read_and_write() -> None:
    bindings = (
        SettingBinding("volume", lambda: 1, lambda _value: None),
        SettingBinding("volume", lambda: 2, lambda _value: None),
    )

    with pytest.raises(ValueError, match="重复绑定"):
        read_fields(bindings)
    with pytest.raises(ValueError, match="重复绑定"):
        write_fields(bindings, _Config())


def test_unbound_config_values_are_not_touched_by_mapping() -> None:
    config = _Config()
    state = {"volume": 99}
    bindings = (SettingBinding("volume", lambda: state["volume"], lambda _value: None),)

    values = read_fields(bindings)
    assert values == {"volume": 99}
    assert config.untouched == "keep"
