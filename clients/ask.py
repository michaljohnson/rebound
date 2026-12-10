"""Ask the operator: MCP elicitation from any server, answered in the operator UI.

A server that is in doubt sends an elicitation request during a tool call; the
client callback here forwards it to the operator UI (ui/operator_ui.py) and
waits for the answer. Every question is logged and kept in ``asked``: an
answered question is an operator intervention. Without a reachable UI the
answer is "decline", so the server goes on as it would without asking.
"""

import asyncio
import json
import logging
import os
import time
import urllib.request

from mcp import types

logger = logging.getLogger(__name__)

OPERATOR_UI_URL = os.environ.get("OPERATOR_UI_URL", "http://127.0.0.1:8095")
ASK_TIMEOUT_S = float(os.environ.get("ASK_TIMEOUT_S", "120"))


def _post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def elicitation_callback(server: str, asked: list, url: str | None = None, timeout: float | None = None):
    url = url or OPERATOR_UI_URL
    timeout = ASK_TIMEOUT_S if timeout is None else timeout

    async def callback(context, params) -> types.ElicitResult:
        t0 = time.monotonic()
        schema = getattr(params, "requestedSchema", None)
        error = None
        if schema is None:  # URL mode: nothing to put in a form
            reply = {"action": "decline", "content": None}
        else:
            logger.info(f"{server} asks: {params.message}")
            body = {"server": server, "message": params.message, "schema": schema, "timeout": timeout}
            try:
                reply = await asyncio.to_thread(_post, f"{url}/ask", body, timeout + 10)
            except Exception as e:
                error = repr(e)
                reply = {"action": "decline", "content": None}
        record = {"server": server, "message": params.message, "action": reply["action"],
                  "content": reply.get("content"), "seconds": round(time.monotonic() - t0, 1)}
        if error:
            record["error"] = error
            logger.warning(f"operator UI not reachable at {url} ({error}): declined")
        else:
            logger.info(f"-> {reply['action']} {json.dumps(reply.get('content'))} ({record['seconds']} s)")
        asked.append(record)
        return types.ElicitResult(action=reply["action"], content=reply.get("content"))

    return callback
