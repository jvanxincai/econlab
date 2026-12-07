"""Network kill-switch for generated analysis scripts.

Injected as ``sitecustomize`` so it is installed before user code runs. Generated
code must read local data and nothing else: a script that tries to pip-install or
fetch a URL is almost always a sign the model is hallucinating a data source.
"""

from __future__ import annotations

import socket

_LOOPBACK = {"127.0.0.1", "::1", "localhost", "0.0.0.0", ""}


class NetworkDisabled(RuntimeError):
    pass


def install() -> None:
    if getattr(socket, "_econlab_guarded", False):
        return
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def _check(address) -> None:
        host = address[0] if isinstance(address, tuple) and address else ""
        if isinstance(host, bytes):
            host = host.decode("utf-8", "ignore")
        if str(host) not in _LOOPBACK:
            raise NetworkDisabled(
                f"network access disabled in the analysis sandbox (tried {host!r}). "
                "Only local files may be read."
            )

    def connect(self, address):  # type: ignore[override]
        _check(address)
        return original_connect(self, address)

    def connect_ex(self, address):  # type: ignore[override]
        _check(address)
        return original_connect_ex(self, address)

    socket.socket.connect = connect  # type: ignore[assignment]
    socket.socket.connect_ex = connect_ex  # type: ignore[assignment]
    socket._econlab_guarded = True  # type: ignore[attr-defined]


def sitecustomize_path() -> str:
    """Directory to prepend to PYTHONPATH so this module loads automatically."""
    from pathlib import Path

    return str(Path(__file__).resolve().parent / "_sitecustomize")
