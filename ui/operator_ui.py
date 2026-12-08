#!/usr/bin/env python3
"""Operator UI: one place where any MCP server can ask the operator a question.

    python3 ui/operator_ui.py [--port 8095] [--camera-url http://127.0.0.1:8090/stream]

MCP clients forward a server's elicitation request with POST /ask and wait for
the answer; the browser page lists the open questions as forms built from the
server's flat schema and posts the answer back. Standard library only.

    POST /ask                     {server, message, schema, timeout} -> {action, content}
    GET  /questions               open questions
    POST /questions/<id>/answer   {action: accept|decline|cancel, content}
    GET  /                        the page
"""
import argparse
import itertools
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ACTIONS = ("accept", "decline", "cancel")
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


def make_handler(broker: Broker, camera_url: str):
    page = PAGE.replace("__CAMERA_URL__", camera_url).encode()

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
            else:
                self._send(200, page, "text/html; charset=utf-8")

        def do_POST(self):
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

        def log_message(self, *args):
            pass

    return Handler


def serve(host: str, port: int, camera_url: str) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(Broker(), camera_url))
    server.daemon_threads = True
    return server


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--camera-url", default="http://127.0.0.1:8090/stream",
                   help="live image shown next to the questions (robot_view.py on the laptop); empty for none")
    a = p.parse_args()
    print(f"operator UI on http://{a.host}:{a.port}  (Ctrl-C to stop)")
    serve(a.host, a.port, a.camera_url).serve_forever()


if __name__ == "__main__":
    main()
