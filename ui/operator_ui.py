#!/usr/bin/env python3
"""Operator UI: one place where any MCP server can ask the operator a question.

    python3 ui/operator_ui.py [--port 8095] [--frames-cmd CMD --frames-script FILE] [--tts-url URL --stt-url URL]

MCP clients forward a server's elicitation request with POST /ask and wait for
the answer; the browser page lists the open questions as forms built from the
server's flat schema and posts the answer back. Next to them it shows the
robot's cameras: --frames-cmd is a shell command printing "<camera> <base64
jpeg>" lines (--frames-script is sent to it as the first stdin line); it runs
only while a page is open. With --tts-url/--stt-url (speech servers with the
OpenAI-style API, e.g. Qwen3-TTS and Nemotron ASR) the page reads each question
out and takes spoken answers; the UI forwards those calls, so the browser needs
no access of its own. Standard library only.

    POST /ask                     {server, message, schema, timeout} -> {action, content}
    GET  /questions               open questions
    POST /questions/<id>/answer   {action: accept|decline|cancel, content}
    GET  /cameras                 camera names with frames
    GET  /stream/<camera>         MJPEG stream
    GET  /voice                   {tts, stt}: which speech services are configured
    POST /voice/tts               {text} -> audio/wav
    POST /voice/stt               audio/wav -> {text}
    GET  /                        the page
"""
import argparse
import base64
import io
import itertools
import json
import subprocess
import urllib.request
import uuid
import wave
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ACTIONS = ("accept", "decline", "cancel")
MAX_AUDIO = 10 * 1024 * 1024  # bytes; a 6 s answer is ~200 KB, a read-out ~1 MB
PAGE = (Path(__file__).parent / "operator_ui.html").read_text()


class Broker:
    """Open questions and their answers; /ask blocks on an Event until answered or timed out."""

    def __init__(self):
        self.lock = threading.Lock()
        self.open: dict[str, dict] = {}
        self.ids = itertools.count(1)

    def ask(self, server: str, message: str, schema: dict, timeout: float) -> dict:
        q = {"id": str(next(self.ids)), "server": server, "message": message, "schema": schema,
             "asked_at": time.time(), "timeout": timeout}
        done = threading.Event()
        with self.lock:
            self.open[q["id"]] = {"q": q, "done": done, "answer": None}
        answered = done.wait(timeout)
        with self.lock:
            entry = self.open.pop(q["id"])
        return entry["answer"] if answered else {"action": "cancel", "content": None}

    def questions(self) -> list[dict]:
        with self.lock:
            return [e["q"] for e in self.open.values()]

    def answer(self, qid: str, action: str, content: dict | None) -> bool:
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}")
        with self.lock:
            entry = self.open.get(qid)
            if entry is None or entry["done"].is_set():
                return False
            entry["answer"] = {"action": action, "content": content if action == "accept" else None}
            entry["done"].set()
            return True


class Frames:
    """Latest JPEG per camera from --frames-cmd, started on demand and stopped when no page has asked for a while."""

    def __init__(self, cmd: str, script: str | None = None, idle_s: float = 15.0):
        self.cmd, self.script, self.idle_s = cmd, script, idle_s
        self.cond = threading.Condition()
        self.latest: dict[str, bytes] = {}
        self.proc = None
        self.seen = 0.0
        threading.Thread(target=self._stop_when_idle, daemon=True).start()

    def touch(self):
        with self.cond:
            self.seen = time.monotonic()
            if self.proc is None or self.proc.poll() is not None:
                self.latest.clear()  # frames of an ended process are old
                proc = None
                try:
                    proc = subprocess.Popen(self.cmd, shell=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                    if self.script:
                        proc.stdin.write(base64.b64encode(Path(self.script).read_bytes()) + b"\n")
                        proc.stdin.flush()
                except OSError as e:  # no cameras rather than a failed page request
                    print(f"frames command failed: {e!r}", flush=True)
                    if proc:
                        proc.kill()
                    self.proc = None
                    return
                self.proc = proc
                threading.Thread(target=self._read, args=(proc,), daemon=True).start()

    def _read(self, proc):
        for line in proc.stdout:
            name, _, data = line.strip().partition(b" ")
            try:
                jpg = base64.b64decode(data)
            except ValueError:
                continue
            with self.cond:
                self.latest[name.decode()] = jpg
                self.cond.notify_all()
        proc.wait()

    def _stop_when_idle(self):
        while True:
            time.sleep(2)
            with self.cond:
                if self.proc and self.proc.poll() is None and time.monotonic() - self.seen > self.idle_s:
                    self.proc.stdin.close()  # the frame script ends on stdin EOF
                    self.proc = None
                    self.latest.clear()

    def cameras(self) -> list[str]:
        self.touch()
        with self.cond:
            return sorted(self.latest)

    def frames(self, camera: str):
        last = None
        while True:
            self.touch()
            with self.cond:
                self.cond.wait(timeout=2)
                jpg = self.latest.get(camera)
            if jpg is not None and jpg is not last:
                last = jpg
                yield jpg


class Voice:
    """Forwards the page's speech calls to the TTS and STT servers."""

    def __init__(self, tts_url: str | None, stt_url: str | None, timeout: float = 30.0):
        self.tts_url, self.stt_url, self.timeout = tts_url, stt_url, timeout

    def tts(self, text: str) -> bytes:
        """WAV of ``text``: the server streams raw 16-bit mono PCM; its rate is in a header."""
        req = urllib.request.Request(f"{self.tts_url}/v1/audio/speech/pcm-stream", method="POST",
                                     headers={"Content-Type": "application/json"},
                                     data=json.dumps({"input": text, "voice": "Ryan", "language": "English",
                                                      "instruct": "Speak clearly, calm and friendly."}).encode())
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            rate = int(r.headers.get("x-tts-sample-rate", 24000))
            pcm = r.read(MAX_AUDIO)
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(pcm)
        return out.getvalue()

    def stt(self, wav: bytes) -> str:
        boundary = uuid.uuid4().hex
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"answer.wav\"\r\n"
                f"Content-Type: audio/wav\r\n\r\n").encode() + wav + (
                f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\njson"
                f"\r\n--{boundary}--\r\n").encode()
        req = urllib.request.Request(f"{self.stt_url}/v1/audio/transcriptions", data=body, method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read(65536)).get("text", "")


def make_handler(broker: Broker, frames: Frames | None, voice: Voice | None = None):
    page = PAGE.encode()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if self.path == "/questions":
                self._send(200, broker.questions())
            elif self.path == "/voice":
                self._send(200, {"tts": bool(voice and voice.tts_url), "stt": bool(voice and voice.stt_url)})
            elif self.path == "/cameras":
                self._send(200, frames.cameras() if frames else [])
            elif self.path.startswith("/stream/") and frames:
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    for jpg in frames.frames(self.path.split("/")[2]):
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self._send(200, page, "text/html; charset=utf-8")

        def do_POST(self):
            if self.path in ("/voice/tts", "/voice/stt"):
                return self._voice()
            try:
                body = self._body()
                if self.path == "/ask":
                    self._send(200, broker.ask(str(body.get("server", "?")), str(body["message"]),
                                               body.get("schema") or {}, float(body.get("timeout", 120))))
                elif self.path.startswith("/questions/") and self.path.endswith("/answer"):
                    qid = self.path.split("/")[2]
                    ok = broker.answer(qid, body.get("action", ""), body.get("content"))
                    self._send(200 if ok else 404, {"ok": ok})
                else:
                    self._send(404, {"error": "unknown path"})
            except (KeyError, ValueError, json.JSONDecodeError) as e:
                self._send(400, {"error": str(e)})

        def _voice(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_AUDIO:
                return self._send(413, {"error": f"more than {MAX_AUDIO} bytes"})
            data = self.rfile.read(n)
            try:
                if self.path == "/voice/tts" and voice and voice.tts_url:
                    self._send(200, voice.tts(str(json.loads(data)["text"])), "audio/wav")
                elif self.path == "/voice/stt" and voice and voice.stt_url:
                    self._send(200, {"text": voice.stt(data)})
                else:
                    self._send(404, {"error": "no speech service configured"})
            except (KeyError, ValueError) as e:
                self._send(400, {"error": str(e)})
            except OSError as e:  # speech server down or tunnel missing: the page falls back to clicks
                self._send(502, {"error": f"speech service not reachable: {e}"})

        def log_message(self, *args):
            pass

    return Handler


def serve(host: str, port: int, frames: Frames | None = None, voice: Voice | None = None) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(Broker(), frames, voice))
    server.daemon_threads = True
    return server


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--frames-cmd", help='shell command printing "<camera> <base64 jpeg>" lines; none: no cameras')
    p.add_argument("--frames-script", help="file sent to --frames-cmd as its first stdin line (base64)")
    p.add_argument("--tts-url", help="text-to-speech server (POST /v1/audio/speech/pcm-stream); none: no read-out")
    p.add_argument("--stt-url", help="speech-to-text server (POST /v1/audio/transcriptions); none: no microphone")
    a = p.parse_args()
    frames = Frames(a.frames_cmd, a.frames_script) if a.frames_cmd else None
    voice = Voice(a.tts_url, a.stt_url) if (a.tts_url or a.stt_url) else None
    print(f"operator UI on http://{a.host}:{a.port}  (Ctrl-C to stop)")
    serve(a.host, a.port, frames, voice).serve_forever()


if __name__ == "__main__":
    main()
