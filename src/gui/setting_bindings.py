"""Small, explicit bridges between configuration fields and Qt controls.

A binding deliberately owns only value conversion.  Runtime effects, validation,
and persistence remain in the settings registry and ``MainWindow`` commit path.
This keeps the editor mapping declarative without turning the settings page into
an implicit form generator.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SettingBinding:
    """Read/write mapping for one ``AppConfigModel`` field.

    ``read`` and ``write`` are intentionally callbacks instead of widget-specific
    reflection.  Device selection and custom editors can therefore preserve their
    existing semantics while still participating in one mapping table.
    """

    field: str
    read: Callable[[], Any]
    write: Callable[[Any], None]


def _unique_bindings(bindings: Iterable[SettingBinding]) -> list[SettingBinding]:
    items = list(bindings)
    fields = [binding.field for binding in items]
    if len(fields) != len(set(fields)):
        duplicates = sorted({field for field in fields if fields.count(field) > 1})
        raise ValueError(f"设置字段重复绑定: {', '.join(duplicates)}")
    return items


def read_fields(bindings: Iterable[SettingBinding]) -> dict[str, Any]:
    """Read all bound fields, rejecting duplicate field registrations."""

    return {binding.field: binding.read() for binding in _unique_bindings(bindings)}


def write_fields(bindings: Iterable[SettingBinding], config: Any) -> None:
    """Write the matching config values into all bound controls."""

    for binding in _unique_bindings(bindings):
        binding.write(getattr(config, binding.field))
