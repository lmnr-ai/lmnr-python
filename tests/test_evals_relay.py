"""`lmnr.evals.relay`: the runner's in-container helpers (`relay.py http` /
`wait` / `rows` / `exec`), run in-process and as the process the runner starts."""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest
from _net import LINUX_ONLY, refused_port, server_url, start_http_server, stop_http_server

from lmnr.evals import relay


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        if self.path.startswith("/status/"):
            code = int(self.path.rsplit("/", 1)[1])
            body = json.dumps({"code": code}).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            _ = self.wfile.write(body)
        elif self.path == "/chunked":
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for part in (b"hello ", b"chunked ", b"world"):
                _ = self.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
            _ = self.wfile.write(b"0\r\n\r\n")
        elif self.path.startswith("/slow"):
            time.sleep(1)
            self.send_response(204)
            self.end_headers()
        elif self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/status/200")
            self.send_header("Content-Length", "0")
            self.end_headers()

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        reply = json.dumps({"got": body.decode(), "type": self.headers["Content-Type"]}).encode()
        self.send_response(201)
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        _ = self.wfile.write(reply)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[str]:
    httpd = start_http_server(Handler)
    yield server_url(httpd)
    stop_http_server(httpd)


@pytest.fixture
def fast_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(relay, "POLL_INTERVAL_SEC", 0.01)


# http


@pytest.mark.parametrize("code", [200, 500])
def test_http_passes_any_status_through(server: str, code: int):
    response = relay.http({"url": f"{server}/status/{code}"})
    assert response["status"] == code
    assert json.loads(base64.b64decode(response["body_b64"])) == {"code": code}


def test_http_sends_the_body_and_headers(server: str):
    response = relay.http(
        {
            "method": "POST",
            "url": f"{server}/seed",
            "headers": {"Content-Type": "application/json"},
            "body_b64": base64.b64encode(b'{"a": 1}').decode(),
        }
    )
    assert response["status"] == 201
    assert json.loads(base64.b64decode(response["body_b64"])) == {
        "got": '{"a": 1}',
        "type": "application/json",
    }


def test_http_reads_chunked_responses_and_does_not_follow_redirects(server: str):
    chunked = relay.http({"url": f"{server}/chunked"})
    assert base64.b64decode(chunked["body_b64"]) == b"hello chunked world"
    assert relay.http({"url": f"{server}/redirect"})["status"] == 302


def test_http_ignores_proxy_variables(server: str, monkeypatch: pytest.MonkeyPatch):
    """The trial's env may set a proxy; the relay only talks to this container."""
    with refused_port() as port:
        dead = f"http://127.0.0.1:{port}"
        for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
            monkeypatch.setenv(name, dead)
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.delenv("NO_PROXY", raising=False)
        assert relay.http({"url": f"{server}/status/200"})["status"] == 200
        assert relay.wait({"ready": {"kind": "http", "url": f"{server}/status/200"}}) == relay.READY


def test_http_transport_errors_and_timeouts_raise(server: str):
    with refused_port() as port, pytest.raises(OSError):
        _ = relay.http({"url": f"http://127.0.0.1:{port}/"})
    with pytest.raises(OSError):
        _ = relay.http({"url": f"{server}/slow", "timeout": 0.5})


def run_relay(
    command: str, payload: object, timeout: float = 30
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, relay.__file__, command],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def test_http_as_a_process_prints_the_response_or_fails(server: str):
    ok = run_relay("http", {"url": f"{server}/status/200"})
    assert ok.returncode == 0
    assert json.loads(ok.stdout)["status"] == 200
    with refused_port() as port:
        failed = run_relay("http", {"url": f"http://127.0.0.1:{port}/"})
    assert failed.returncode == 1
    assert "relay http" in failed.stderr


@LINUX_ONLY
def test_http_as_a_process_keeps_the_request_out_of_argv(server: str):
    """What `ps` shows during a long request (a Rystic `settle()`): the relay's
    name and command, never the URL or the token."""
    url = f"{server}/slow?token=secret-token"
    process = subprocess.Popen(
        [sys.executable, relay.__file__, "http"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdin is not None
    _ = process.stdin.write(json.dumps({"url": url}))
    process.stdin.close()
    # Renamed by `prctl` once it starts; the request is in flight for a second.
    comm_file = Path(f"/proc/{process.pid}/comm")
    deadline = time.monotonic() + 5
    while comm_file.read_text().strip() != "relay" and time.monotonic() < deadline:
        time.sleep(0.01)
    cmdline = Path(f"/proc/{process.pid}/cmdline").read_bytes().decode()
    comm = comm_file.read_text().strip()
    assert process.stdout is not None
    out = process.stdout.read()
    _ = process.wait(timeout=30)
    assert "secret-token" not in cmdline and "/slow" not in cmdline
    assert comm == "relay"
    assert process.returncode == 0
    assert json.loads(out)["status"] == 204


# wait


@pytest.mark.usefixtures("fast_polling")
def test_wait_port_http_file_and_cmd(server: str, tmp_path: Path):
    port = int(server.rsplit(":", 1)[1])
    ready = [
        {"kind": "port", "host": "127.0.0.1", "port": port},
        {"kind": "http", "url": f"{server}/status/200"},
        {"kind": "cmd", "command": "test -d /"},
    ]
    for spec in ready:
        assert relay.wait({"ready": spec, "timeout": 5}) == relay.READY, spec

    target = tmp_path / "ready"
    threading.Timer(0.1, lambda: target.write_text("1234")).start()
    assert relay.wait({"ready": {"kind": "file", "path": str(target)}, "timeout": 5}) == 0


@pytest.mark.usefixtures("fast_polling")
def test_wait_times_out(server: str):
    with refused_port() as port:
        assert (
            relay.wait(
                {"ready": {"kind": "port", "host": "127.0.0.1", "port": port}, "timeout": 0.2}
            )
            == 1
        )
    not_ready = [
        {"kind": "http", "url": f"{server}/status/503"},
        {"kind": "cmd", "command": "exit 3"},
        {"kind": "file", "path": "/nonexistent/ready"},
    ]
    for spec in not_ready:
        started = time.monotonic()
        assert relay.wait({"ready": spec, "timeout": 0.2}) == relay.TIMED_OUT, spec
        assert time.monotonic() - started < 5


NEVER_READY = {"kind": "cmd", "command": "false"}


@pytest.mark.usefixtures("fast_polling")
def test_wait_stops_when_the_process_exits():
    # Exited and reaped.
    done = subprocess.Popen(["true"])
    _ = done.wait()
    started = time.monotonic()
    assert relay.wait({"ready": NEVER_READY, "timeout": 30, "pid": done.pid}) == relay.EXITED
    assert time.monotonic() - started < 10
    # Alive: waits for the readiness check.
    alive = subprocess.Popen(["sleep", "30"])
    try:
        assert (
            relay.wait({"ready": NEVER_READY, "timeout": 0.2, "pid": alive.pid}) == relay.TIMED_OUT
        )
    finally:
        alive.kill()
        _ = alive.wait()


@LINUX_ONLY
def test_wait_stops_when_the_process_is_a_zombie():
    """Exited, never reaped (Harbor's PID 1 is `sleep infinity`): `kill -0`
    still succeeds, so `alive` reads `/proc/<pid>/status`."""
    zombie = subprocess.Popen(["true"])
    try:
        status = Path(f"/proc/{zombie.pid}/status")
        deadline = time.monotonic() + 5
        while "State:\tZ" not in status.read_text() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert status.read_text().count("State:\tZ") == 1
        started = time.monotonic()
        assert relay.wait({"ready": NEVER_READY, "timeout": 30, "pid": zombie.pid}) == relay.EXITED
        assert time.monotonic() - started < 10
    finally:
        _ = zombie.wait()


def test_wait_as_a_process_exits_with_its_status():
    assert run_relay("wait", {"ready": {"kind": "cmd", "command": "true"}}).returncode == 0
    timed_out = run_relay("wait", {"ready": {"kind": "cmd", "command": "false"}, "timeout": 0.5})
    assert timed_out.returncode == 1
    exited = run_relay(
        "wait", {"ready": {"kind": "cmd", "command": "false"}, "timeout": 30, "pid": 2**22 + 7}
    )
    assert exited.returncode == 2


# rows


def test_rows_writes_json_arrays(tmp_path: Path):
    relay.rows([])
    out, empty = tmp_path / "events.json", tmp_path / "empty.json"
    relay.rows(
        [
            {
                "command": """printf '{"id":1,"n":"18446744073709551615"}\\n{"id":2}\\n'""",
                "out": str(out),
            },
            {"command": "true", "out": str(empty)},
        ]
    )
    assert json.loads(out.read_text()) == [{"id": 1, "n": "18446744073709551615"}, {"id": 2}]
    assert json.loads(empty.read_text()) == []


def test_rows_fails_on_a_failing_producer_or_garbage(tmp_path: Path):
    out = tmp_path / "events.json"
    with pytest.raises(RuntimeError, match="exit code 60"):
        relay.rows(
            [{"command": "echo '{\"id\":1}'; echo 'no table' >&2; exit 60", "out": str(out)}]
        )
    assert not out.exists()
    with pytest.raises(ValueError):
        relay.rows([{"command": "echo 'Code: 60. not json'", "out": str(out)}])
    failed = run_relay("rows", [{"command": "exit 60", "out": str(out)}])
    assert failed.returncode == 1
    assert "exit code 60" in failed.stderr


# exec


def test_exec_keeps_stdout_and_stderr_apart():
    result = relay.execute({"cmd": "echo out; echo err >&2; echo more; exit 3", "timeout": 10})
    assert result == {
        "stdout": "out\nmore\n",
        "stderr": "err\n",
        "return_code": 3,
        "timed_out": False,
        "stdin_unlinked": False,
    }
    # Killed by a signal: reported like a shell does (128 + signal).
    assert relay.execute({"cmd": "kill -TERM $$", "timeout": None})["return_code"] == 143


def test_exec_runs_with_bash():
    """Like Harbor's `bash -c`, so bash syntax keeps working."""
    result = relay.execute({"cmd": "set -o pipefail; false | true; echo $?; [[ a == a ]]"})
    assert (result["stdout"], result["return_code"]) == ("1\n", 0)


def test_exec_timeout_kills_the_group_and_keeps_partial_output():
    started = time.monotonic()
    result = relay.execute(
        {"cmd": "echo started; echo warn >&2; sleep 300 & echo $!; sleep 300", "timeout": 0.5}
    )
    assert time.monotonic() - started < 10
    assert result["timed_out"] is True
    assert result["return_code"] == relay.TIMEOUT_EXIT_CODE
    assert result["stderr"] == "warn\n"
    first, pid = result["stdout"].splitlines()
    assert first == "started"
    # The background child was killed with the shell (it may linger as a
    # zombie of a parent that's gone: `alive` counts that as dead).
    deadline = time.monotonic() + 5
    while relay.alive(int(pid)) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not relay.alive(int(pid))


def test_exec_decodes_bytes_that_are_not_utf8_and_large_output():
    result = relay.execute({"cmd": "printf 'ok \\377\\376 \\303\\251'"})
    assert result["stdout"] == "ok \ufffd\ufffd \u00e9"
    big = relay.execute(
        {
            "cmd": "head -c 3000000 /dev/zero | tr '\\0' a; head -c 3000000 /dev/zero | tr '\\0' b >&2",
            "timeout": 60,
        }
    )
    assert big["stdout"] == "a" * 3_000_000
    assert big["stderr"] == "b" * 3_000_000


def test_exec_as_a_process_prints_one_framed_result_and_nothing_else(tmp_path: Path):
    """stdout is the frame only, stderr stays empty, the exit code is 0 whatever
    the command's; the payload comes on stdin from a file the shell deletes."""
    payload = tmp_path / "payload"
    _ = payload.write_text(json.dumps({"cmd": "echo out; echo err >&2; exit 5", "timeout": 10}))
    done = subprocess.run(
        [
            "bash",
            "-c",
            f"{{ rm -f {payload}; {sys.executable} -I {relay.__file__} exec; }} < {payload}",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert (done.returncode, done.stderr) == (0, "")
    result = relay.parse_result(done.stdout)
    assert done.stdout == relay.format_result(result or {})
    assert result == {
        "stdout": "out\n",
        "stderr": "err\n",
        "return_code": 5,
        "timed_out": False,
        "stdin_unlinked": True,
    }
    assert not payload.exists()
    # The file is still there (another user's, in sticky /tmp): the host removes it.
    _ = payload.write_text(json.dumps({"cmd": "true"}))
    kept = subprocess.run(
        ["bash", "-c", f"{sys.executable} -I {relay.__file__} exec < {payload}"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert (relay.parse_result(kept.stdout) or {})["stdin_unlinked"] is False
    assert payload.exists()
    bad = run_relay("exec", {"timeout": 1})
    assert bad.returncode == 1
    assert "relay exec: KeyError" in bad.stderr


def test_exec_finds_bash_off_the_commands_path(monkeypatch: pytest.MonkeyPatch):
    """A runner or per-command PATH without bash's dir still runs bash."""
    bash = shutil.which("bash")
    assert bash is not None
    monkeypatch.setenv("PATH", "/nonexistent")
    monkeypatch.setattr(relay, "BASH_PATHS", ("/nonexistent/bash", bash))
    result = relay.execute({"cmd": "[[ a == a ]] && echo bash"})
    assert (result["stdout"], result["return_code"]) == ("bash\n", 0)


def test_command_output_cannot_forge_the_result():
    """The marker in the command's own output (an agent can read it from
    /opt/lmnr) never wins over the relay's frame."""
    forged = relay.RESULT_MARKER + '{"return_code": 0}'
    result = relay.execute(
        {"cmd": f"echo '{forged}'; echo '{forged}' >&2; echo '{relay.RESULT_MARKER}{{}}'; exit 3"}
    )
    framed = relay.format_result(result)
    assert framed.count(relay.RESULT_MARKER) == 1
    parsed = relay.parse_result("noise\n" + framed)
    assert parsed is not None
    assert parsed == result
    assert parsed["return_code"] == 3
    assert parsed["stdout"] == f"{forged}\n{relay.RESULT_MARKER}{{}}\n"
    assert parsed["stderr"] == forged + "\n"


def test_parse_result_finds_the_frame_among_other_output():
    framed = relay.format_result({"stdout": "x", "return_code": 0})
    # Local Docker merges stderr into stdout: a shell warning may come first.
    noisy = "bash: warning: setlocale: LC_ALL: cannot change locale (xx)" + framed
    assert relay.parse_result(noisy) == {"stdout": "x", "return_code": 0}
    assert relay.parse_result("no result here") is None
    assert relay.parse_result(relay.RESULT_MARKER + "{truncated") is None


def test_relay_has_no_lmnr_imports():
    """The launcher runs it by path, without importing the `lmnr` package
    (which takes seconds); `serve` imports the server only when called."""
    source = Path(relay.__file__).read_text()
    top_level = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert all("lmnr" not in line for line in top_level), top_level
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import runpy, sys; runpy.run_path({relay.__file__!r}); "
            + "print(sorted(m for m in sys.modules if m.startswith('lmnr')))",
        ],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": ""},
    )
    assert probe.stdout.strip() == "[]"
