"""Socket and HTTP-server helpers shared by tests (see tests/AGENTS.md, "Real sockets")."""

from __future__ import annotations

import socket
import sys
import threading
from collections.abc import Generator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import cast

import pytest

IS_LINUX = cast(str, sys.platform).startswith("linux")

LINUX_ONLY = pytest.mark.skipif(
    not IS_LINUX, reason="checks Linux-only behavior the relay relies on (/proc, prctl)"
)


@contextmanager
def refused_port() -> Generator[int]:
    """A localhost port where connections are refused, for the duration of the block.

    On Linux a bound socket that never `listen()`s reserves the port and makes
    connects fail at once. BSD/macOS silently drops SYNs to such a socket, so
    connects time out instead; there the port is released right away (a tiny
    race, harmless on a dev machine).
    """
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port: int = sock.getsockname()[1]
    if not IS_LINUX:
        sock.close()
    try:
        yield port
    finally:
        sock.close()


def start_http_server(handler: type[BaseHTTPRequestHandler]) -> ThreadingHTTPServer:
    """A `ThreadingHTTPServer` on 127.0.0.1:<free port>, served from a daemon thread.

    Stop it with `stop_http_server`. Polls every 10 ms: the default 0.5 s makes
    every `shutdown()` take up to half a second.
    """
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    return httpd


def stop_http_server(httpd: ThreadingHTTPServer) -> None:
    httpd.shutdown()
    httpd.server_close()


@contextmanager
def serve_http(handler: type[BaseHTTPRequestHandler]) -> Generator[ThreadingHTTPServer]:
    httpd = start_http_server(handler)
    try:
        yield httpd
    finally:
        stop_http_server(httpd)


def server_url(httpd: ThreadingHTTPServer) -> str:
    return f"http://127.0.0.1:{httpd.server_address[1]}"
