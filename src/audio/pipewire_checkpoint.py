"""One private PipeWire client for ordering recorder checks, not an audio stream."""

from __future__ import annotations

import ctypes as ct
import os
import uuid
from contextlib import ExitStack

from src.audio.pipewire_routes import Graph

_KEY = "soundferry.checkpoint"


# Public spa_dict ABI. All PipeWire handles themselves stay opaque. The client
# updates only its own property, never session metadata or another client's node.
class _Item(ct.Structure):
    _fields_ = [("key", ct.c_char_p), ("value", ct.c_char_p)]


class _Dict(ct.Structure):
    _fields_ = [("flags", ct.c_uint32), ("n_items", ct.c_uint32), ("items", ct.POINTER(_Item))]


def _library() -> ct.CDLL:
    lib = ct.CDLL("libpipewire-0.3.so.0")
    ptr = ct.c_void_p
    for name, result, args in (
        ("pw_init", None, [ptr, ptr]),
        ("pw_deinit", None, []),
        ("pw_thread_loop_new", ptr, [ct.c_char_p, ptr]),
        ("pw_thread_loop_get_loop", ptr, [ptr]),
        ("pw_thread_loop_start", ct.c_int, [ptr]),
        ("pw_thread_loop_stop", None, [ptr]),
        ("pw_thread_loop_lock", None, [ptr]),
        ("pw_thread_loop_unlock", None, [ptr]),
        ("pw_thread_loop_destroy", None, [ptr]),
        ("pw_context_new", ptr, [ptr, ptr, ct.c_size_t]),
        ("pw_context_destroy", None, [ptr]),
        ("pw_context_connect", ptr, [ptr, ptr, ct.c_size_t]),
        ("pw_core_disconnect", ct.c_int, [ptr]),
        ("pw_core_update_properties", ct.c_int, [ptr, ct.POINTER(_Dict)]),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib


class ClientMarker:
    """Single capture worker owns the client and has at most one outstanding token."""

    def __init__(self) -> None:
        lib = self._lib = _library()
        self._serial: int | None = None
        with ExitStack() as cleanup:
            lib.pw_init(None, None)
            cleanup.callback(lib.pw_deinit)
            loop = self._loop = lib.pw_thread_loop_new(b"sf-checkpoint", None)
            if not loop:
                raise OSError("PipeWire loop unavailable")
            cleanup.callback(lib.pw_thread_loop_destroy, loop)
            inner = lib.pw_thread_loop_get_loop(loop)
            if not inner or not (context := lib.pw_context_new(inner, None, 0)):
                raise OSError("PipeWire context unavailable")
            cleanup.callback(lib.pw_context_destroy, context)
            self._core = lib.pw_context_connect(context, None, 0)
            if not self._core:
                raise OSError("PipeWire client unavailable")
            cleanup.callback(lib.pw_core_disconnect, self._core)
            if lib.pw_thread_loop_start(loop) < 0:
                raise OSError("PipeWire loop failed to start")
            cleanup.callback(lib.pw_thread_loop_stop, loop)
            self._cleanup = cleanup.pop_all()

    def publish(self) -> str:
        if not self._core:
            raise OSError("PipeWire client closed")
        token = "sf-" + uuid.uuid4().hex
        props = _Dict(0, 1, ct.pointer(_Item(_KEY.encode(), token.encode())))
        self._lib.pw_thread_loop_lock(self._loop)
        try:
            if self._lib.pw_core_update_properties(self._core, ct.byref(props)) != 1:
                raise OSError("PipeWire client update failed")
        finally:
            self._lib.pw_thread_loop_unlock(self._loop)
        return token

    def observed(self, graph: Graph, token: str) -> bool:
        matches = [p for p in graph.clients.values() if p.get(_KEY) == token]
        if not matches:
            return False
        (client,) = matches
        serial = client["object.serial"]
        if client.get("pipewire.sec.pid") != os.getpid() or self._serial not in (None, serial):
            raise OSError("PipeWire checkpoint owner changed")
        self._serial = serial
        return True

    def close(self) -> None:
        self._core = None
        self._cleanup.close()
