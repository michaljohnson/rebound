"""The operator gives the robot a task from the page: one run at a time, the text as one argument, Stop = Ctrl-C."""

import json
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from rebound.ui.operator_ui import Tasks, serve

# Stand-in for `main.py --task`: prints its task argument, then trace-like lines; ends on Ctrl-C with code 130.
FAKE = (
    "import sys, time, signal\n"
    "signal.signal(signal.SIGINT, lambda *a: sys.exit(130))\n"
    "print('=== Task: ' + sys.argv[-1] + ' ===', flush=True)\n"
    "print('12:00:00 [PLANNER]   -> approach({\"object_name\": \"blue container\"})', flush=True)\n"
    "time.sleep(float(sys.argv[-2]))\n"
    "print('12:00:05 [PLANNER]   <- approach : True (9 calls) At the blue container', flush=True)\n"
)


def _req(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="GET" if body is None else "POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _ui(tasks):
    server = serve("127.0.0.1", 0, tasks=tasks)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _wait(base, done, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        status = _req(f"{base}/task")[1]
        if done(status):
            return status
        time.sleep(0.05)
    raise AssertionError(f"timed out, last status {status}")


@pytest.fixture
def fake(tmp_path):
    script = tmp_path / "fake_main.py"
    script.write_text(FAKE)
    return script


def test_no_task_cmd_means_no_task_box():
    server, base = _ui(None)
    try:
        assert _req(f"{base}/task") == (200, {"enabled": False})
        assert _req(f"{base}/task", {"text": "drive"})[0] == 404
    finally:
        server.shutdown()


def test_task_runs_with_the_text_as_one_argument_and_is_logged(fake, tmp_path):
    tasks = Tasks(f"{sys.executable} {fake} 0", str(tmp_path / "logs"))
    server, base = _ui(tasks)
    try:
        text = "drive to the blue container; rm -rf /"  # no shell: this is one argument, not a command
        assert _req(f"{base}/task", {"text": text})[0] == 200
        status = _wait(base, lambda s: not s["running"] and s["exit_code"] is not None)
        assert status["exit_code"] == 0 and status["text"] == text
        assert status["lines"][0] == f"=== Task: {text} ==="
        assert status["total"] == 3
        assert _req(f"{base}/task?since=2")[1]["lines"] == [status["lines"][2]]
        log = open(status["log"]).read()
        assert log.startswith(f"task: {text}\n") and log.endswith("exit code: 0\n")
    finally:
        server.shutdown()


def test_one_task_at_a_time_and_stop_is_ctrl_c(fake):
    tasks = Tasks(f"{sys.executable} {fake} 30")
    server, base = _ui(tasks)
    try:
        assert _req(f"{base}/task", {"text": "first"})[0] == 200
        _wait(base, lambda s: s["total"] >= 2)  # running and past the signal handler
        code, body = _req(f"{base}/task", {"text": "second"})
        assert code == 409 and "already running" in body["error"]
        assert _req(f"{base}/task/stop", {})[1] == {"stopped": True, "error": None}
        status = _wait(base, lambda s: not s["running"])
        assert status["exit_code"] == 130 and status["text"] == "first" and status["stopped"] is True
        assert _req(f"{base}/task/stop", {})[1] == {"stopped": False, "error": "no task running"}
    finally:
        server.shutdown()


def test_empty_task_refused(fake):
    server, base = _ui(Tasks(f"{sys.executable} {fake} 0"))
    try:
        assert _req(f"{base}/task", {"text": "   "}) == (409, {"error": "empty task"})
        assert _req(f"{base}/task")[1]["running"] is False
    finally:
        server.shutdown()


def test_bad_since_is_read_as_zero(fake):
    server, base = _ui(Tasks(f"{sys.executable} {fake} 0"))
    try:
        assert _req(f"{base}/task?since=abc")[0] == 200
    finally:
        server.shutdown()


def test_stop_command_used_when_given(fake, tmp_path):
    # Stand-in for "docker exec <container> kill -INT <pid>": the stop command signals the task itself.
    pidfile = tmp_path / "pid"
    task = tmp_path / "task.py"
    task.write_text(f"import os, pathlib\npathlib.Path({str(pidfile)!r}).write_text(str(os.getpid()))\n" + FAKE)
    stop = tmp_path / "stop.py"
    stop.write_text(f"import os, pathlib, signal\nos.kill(int(pathlib.Path({str(pidfile)!r}).read_text()), signal.SIGINT)\n")
    tasks = Tasks(f"{sys.executable} {task} 30", stop_cmd=f"{sys.executable} {stop}")
    server, base = _ui(tasks)
    try:
        assert _req(f"{base}/task", {"text": "drive"})[0] == 200
        _wait(base, lambda s: s["total"] >= 2)
        assert _req(f"{base}/task/stop", {})[1] == {"stopped": True, "error": None}
        assert _wait(base, lambda s: not s["running"])["exit_code"] == 130
    finally:
        server.shutdown()


def _raw(base, path, data=b"{}", headers=None):
    req = urllib.request.Request(f"{base}{path}", data=data, method="POST", headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_other_sites_cannot_start_or_stop(fake):
    # A page from another site in the operator's browser: a "simple" cross-origin POST needs no preflight.
    server, base = _ui(Tasks(f"{sys.executable} {fake} 0"))
    try:
        port = server.server_address[1]
        task = json.dumps({"text": "drive"}).encode()
        assert _raw(base, "/task", task, {"Content-Type": "text/plain"}) == 415
        assert _raw(base, "/task", task, {"Content-Type": "application/json", "Origin": "https://example.org"}) == 403
        assert _raw(base, "/task/stop", b"{}", {"Content-Type": "application/json", "Origin": "https://example.org"}) == 403
        assert _raw(base, "/questions/1/answer", b"{}", {"Content-Type": "text/plain"}) == 415
        # DNS rebinding: another name resolving to this machine
        assert _raw(base, "/task", task, {"Content-Type": "application/json", "Host": f"evil.example:{port}"}) == 403
        assert _req(f"{base}/task")[1]["run"] == 0  # nothing started
        # the page itself: same origin
        assert _raw(base, "/task", task, {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"}) == 200
    finally:
        server.shutdown()


def test_each_run_has_its_own_id_and_output(fake):
    server, base = _ui(Tasks(f"{sys.executable} {fake} 0"))
    try:
        for n, text in enumerate(["first", "second"], 1):
            assert _req(f"{base}/task", {"text": text})[0] == 200
            status = _wait(base, lambda s: not s["running"] and s["exit_code"] is not None)
            assert status["run"] == n and status["stopped"] is False
            assert status["lines"][0] == f"=== Task: {text} ===" and status["total"] == 3
    finally:
        server.shutdown()


def test_stop_command_failing_is_reported(fake, tmp_path):
    tasks = Tasks(f"{sys.executable} {fake} 30", stop_cmd=f"{sys.executable} -c \"import sys; sys.exit('no pid file')\"")
    server, base = _ui(tasks)
    try:
        assert _req(f"{base}/task", {"text": "drive"})[0] == 200
        _wait(base, lambda s: s["total"] >= 2)
        body = _req(f"{base}/task/stop", {})[1]
        assert body["stopped"] is False and "no pid file" in body["error"]
        assert _req(f"{base}/task")[1]["stopped"] is False  # a failed stop does not mark the run stopped
        tasks.stop_argv = None  # clean up: Ctrl-C directly
        assert _req(f"{base}/task/stop", {})[1]["stopped"] is True
        _wait(base, lambda s: not s["running"])
    finally:
        server.shutdown()
