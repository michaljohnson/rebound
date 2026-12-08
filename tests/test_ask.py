"""Asking the operator: an MCP server elicits, the client callback forwards to the operator UI."""

import asyncio
import json
import threading
import time
import urllib.request

import pytest
from mcp.server.fastmcp import Context, FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from pydantic import BaseModel

from rebound.clients.ask import elicitation_callback
from rebound.ui.operator_ui import Broker, serve


class Which(BaseModel):
    box: str


def asking_server() -> FastMCP:
    mcp = FastMCP("test")

    @mcp.tool()
    async def pick_box(ctx: Context) -> str:
        r = await ctx.elicit("Two brown boxes. Which one?", Which)
        return f"{r.action}:{r.data.box}" if r.action == "accept" else r.action

    return mcp


@pytest.fixture
def ui():
    server = serve("127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read())


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def operator(url, action, content=None, delay=0.0):
    """A browser stand-in: waits for the first open question and answers it."""
    def run():
        for _ in range(200):
            qs = _get(f"{url}/questions")
            if qs:
                time.sleep(delay)
                _post(f"{url}/questions/{qs[0]['id']}/answer", {"action": action, "content": content})
                return
            time.sleep(0.02)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


async def call(url, timeout=5.0):
    asked = []
    async with create_connected_server_and_client_session(
            asking_server(), elicitation_callback=elicitation_callback("perception", asked, url, timeout)) as s:
        out = await s.call_tool("pick_box", {})
    return out.content[0].text, asked


def test_accept_reaches_the_server(ui):
    operator(ui, "accept", {"box": "left"})
    text, asked = asyncio.run(call(ui))
    assert text == "accept:left"
    (q,) = asked
    assert (q["server"], q["action"], q["content"]) == ("perception", "accept", {"box": "left"})
    assert q["message"] == "Two brown boxes. Which one?"


def test_decline(ui):
    operator(ui, "decline")
    text, asked = asyncio.run(call(ui))
    assert text == "decline" and asked[0]["action"] == "decline" and asked[0]["content"] is None


def test_nobody_answers_cancels(ui):
    text, asked = asyncio.run(call(ui, timeout=0.3))
    assert text == "cancel" and asked[0]["action"] == "cancel"
    assert _get(f"{ui}/questions") == []  # the question is gone from the page


def test_no_ui_declines_and_server_goes_on():
    text, asked = asyncio.run(call("http://127.0.0.1:9", timeout=1.0))  # port 9: nothing listens
    assert text == "decline" and "error" in asked[0]


def test_question_shows_server_message_and_schema(ui):
    seen = {}

    def watch():
        for _ in range(200):
            qs = _get(f"{ui}/questions")
            if qs:
                seen.update(qs[0])
                _post(f"{ui}/questions/{qs[0]['id']}/answer", {"action": "cancel"})
                return
            time.sleep(0.02)

    threading.Thread(target=watch, daemon=True).start()
    asyncio.run(call(ui))
    assert seen["server"] == "perception" and seen["message"].startswith("Two brown boxes")
    assert "box" in seen["schema"]["properties"]


def test_answer_twice_or_unknown_is_refused(ui):
    b = Broker()
    out = {}
    t = threading.Thread(target=lambda: out.update(b.ask("s", "q?", {}, 5)))
    t.start()
    while not b.questions():
        time.sleep(0.01)
    qid = b.questions()[0]["id"]
    assert b.answer(qid, "accept", {"x": 1})
    assert not b.answer(qid, "accept", {"x": 2})
    t.join()
    assert out == {"action": "accept", "content": {"x": 1}}
    assert not b.answer("nope", "accept", {})
    with pytest.raises(ValueError):
        b.answer("1", "maybe", None)


def test_bad_action_over_http_is_400(ui):
    assert _post(f"{ui}/questions/1/answer", {"action": "maybe"})[0] == 400


def test_page_served():
    server = serve("127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            assert "Robot asks" in r.read().decode()
        assert _get(f"{base}/cameras") == []  # no --frames-cmd: no cameras
    finally:
        server.shutdown()


def test_frames_from_command_and_stream(tmp_path):
    import base64
    from rebound.ui.operator_ui import Frames

    # Stand-in for the robot side: the script comes as the first stdin line, frames go out per camera.
    script = tmp_path / "cams.py"
    script.write_text(
        "import base64, sys, time\n"
        "for i in range(200):\n"
        "    for cam in ('arm', 'front'):\n"
        "        print(cam, base64.b64encode(b'\\xff\\xd8' + cam.encode() + str(i).encode()).decode(), flush=True)\n"
        "    time.sleep(0.05)\n")
    cmd = 'python3 -c "import sys, base64; exec(base64.b64decode(sys.stdin.readline()))"'
    frames = Frames(cmd, str(script), idle_s=60)
    server = serve("127.0.0.1", 0, frames)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        for _ in range(100):
            if _get(f"{base}/cameras") == ["arm", "front"]:
                break
            time.sleep(0.05)
        assert _get(f"{base}/cameras") == ["arm", "front"]
        with urllib.request.urlopen(f"{base}/stream/front", timeout=5) as r:
            assert "multipart/x-mixed-replace" in r.headers["Content-Type"]
            chunk = r.read(400)
        assert b"--frame" in chunk and b"image/jpeg" in chunk and b"front" in chunk
    finally:
        server.shutdown()
        frames.proc and frames.proc.kill()


def test_frames_command_failing_gives_no_cameras(tmp_path):
    from rebound.ui.operator_ui import Frames

    frames = Frames("exit 3", str(tmp_path / "missing.py"), idle_s=60)  # script file missing, process ends at once
    assert frames.cameras() == [] and frames.proc is None


def _fake_speech_server():
    """TTS: 0.1 s of PCM at 16 kHz with its rate header; STT: answers with the size of the uploaded WAV."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/v1/audio/speech/pcm-stream":
                assert json.loads(data)["input"]
                self.send_response(200)
                self.send_header("x-tts-sample-rate", "16000")
                self.end_headers()
                self.wfile.write(b"\x00\x00" * 1600)
            else:
                assert b'name="file"' in data and b"RIFF" in data
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"text": "the left one"}).encode())

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_voice_forwards_tts_and_stt():
    import io
    import wave

    from rebound.ui.operator_ui import Voice

    speech, url = _fake_speech_server()
    server = serve("127.0.0.1", 0, None, Voice(url, url))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert _get(f"{base}/voice") == {"tts": True, "stt": True}
        req = urllib.request.Request(f"{base}/voice/tts", data=json.dumps({"text": "Which box?"}).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.headers["Content-Type"] == "audio/wav"
            wav = r.read()
        with wave.open(io.BytesIO(wav)) as w:
            assert (w.getframerate(), w.getnframes()) == (16000, 1600)
        req = urllib.request.Request(f"{base}/voice/stt", data=wav, method="POST", headers={"Content-Type": "audio/wav"})
        with urllib.request.urlopen(req, timeout=5) as r:
            assert json.loads(r.read()) == {"text": "the left one"}
    finally:
        server.shutdown()
        speech.shutdown()


def test_voice_off_or_down():
    from rebound.ui.operator_ui import Voice

    server = serve("127.0.0.1", 0)  # no speech configured
    threading.Thread(target=server.serve_forever, daemon=True).start()
    down = serve("127.0.0.1", 0, None, Voice("http://127.0.0.1:9", "http://127.0.0.1:9", timeout=2))
    threading.Thread(target=down.serve_forever, daemon=True).start()
    try:
        assert _get(f"http://127.0.0.1:{server.server_address[1]}/voice") == {"tts": False, "stt": False}
        assert _post(f"http://127.0.0.1:{server.server_address[1]}/voice/tts", {"text": "x"})[0] == 404
        assert _post(f"http://127.0.0.1:{down.server_address[1]}/voice/tts", {"text": "x"})[0] == 502
    finally:
        server.shutdown()
        down.shutdown()
