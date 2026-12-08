"""The recovery agent: steps in when a skill fails, before the planner hears of it.

It gets the failed result, may call a few whitelisted tools (tools.py) to
change the robot's situation, and then re-runs the skill once or gives up.
The result it returns is either the re-run's own result or the original
failure, both with a ``recovery`` field. It never reports success itself,
and an error inside the recovery returns the original failure.

MAX_SECONDS is a soft limit: no new tool starts after it. A tool already
running is not cut off, because cancelling the call would not stop the
motion on the robot; each motion is small (tools.py limits).
"""

import json
import logging
import time
from pathlib import Path
from typing import Awaitable, Callable

from rebound.clients.llm import (
    DEFAULT_MODEL,
    assistant_message,
    call_llm,
    get_text_content,
    get_tool_calls,
    tool_result_message,
)
from rebound.clients.mcp import MCPClient
from rebound.recovery import robots
from rebound.recovery.tools import Toolbox

logger = logging.getLogger(__name__)

_PROMPT = Path(__file__).parent / "prompt.md"
MAX_TOOL_CALLS = 4
MAX_SECONDS = 90.0
MAX_STEPS_SHOWN = 40
_END = ("rerun_skill", "give_up")


def _usage(response) -> tuple[int, int]:
    u = getattr(response, "usage", None)
    return (getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0) if u else (0, 0)


def _brief(content) -> str:
    """Tool result as one short log line (images left out)."""
    if isinstance(content, list):
        content = " ".join(b.get("text", "") if b.get("type") == "text" else "[image]" for b in content)
    return " ".join(str(content).split())[:200]


async def recover(
    mcp: MCPClient,
    skill: str,
    args: dict,
    result: dict,
    rerun: Callable[[], Awaitable[dict]],
    model: str | None = None,
    max_tool_calls: int = MAX_TOOL_CALLS,
    max_seconds: float = MAX_SECONDS,
    robot=None,
    memory=None,
) -> dict:
    """Try to recover a failed skill. Returns the result the planner should see."""
    try:
        box = Toolbox(robot or robots.robot(mcp), skill, result.get("failure"), memory)
    except Exception as e:  # e.g. an unknown REBOUND_ROBOT: the planner gets the first failure
        logger.warning(f"recovery not started: {e!r}")
        return dict(result, recovery={"tried": False, "error": repr(e)})
    if box.allowed is None:
        return result

    t0 = time.perf_counter()
    model = model or DEFAULT_MODEL
    logger.info(f"=== RECOVERY {skill} [{result.get('failure')}] model={model} ===")
    state = {"trace": [], "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "diagnosis": "", "final": None}
    error = None
    try:
        past = await memory.recall_fixes(skill, result.get("failure") or "") if memory is not None else None
        state["past_fixes"] = past["attempts"] if past else 0
        await _loop(box, skill, args, result, rerun, model, max_tool_calls, max_seconds, t0, state, past)
    except Exception as e:  # recovery must never crash the task: the planner gets the first failure
        error = repr(e)
        logger.warning(f"recovery error: {error}")

    final = state["final"]
    recovery = {
        "tried": True,
        "model": model,
        "first_failure": result.get("failure"),
        "first_reason": result.get("reason"),
        "tools": [f"{t['tool']}({json.dumps(t['args'])})" for t in state["trace"]],
        "diagnosis": state["diagnosis"],
        "rerun": "none" if final is None else ("success" if final.get("success") else "failure"),
        "tool_calls": state["calls"],
        "llm_prompt_tokens": state["prompt_tokens"],
        "llm_completion_tokens": state["completion_tokens"],
        "seconds": round(time.perf_counter() - t0, 1),
    }
    if error:
        recovery["error"] = error
    if memory is not None:
        recovery["past_fixes_shown"] = state.get("past_fixes", 0)
        if not error:  # a crashed attempt says nothing about which fix works
            await memory.remember_fix(skill, result.get("failure") or "", recovery)
    logger.info(f"=== RECOVERY done: rerun={recovery['rerun']} ({state['calls']} calls, "
                f"{recovery['seconds']} s) {state['diagnosis']}")

    out = dict(final if final is not None else result)
    out["tool_calls_used"] = _int(result.get("tool_calls_used")) + state["calls"] + (
        _int(final.get("tool_calls_used")) if final is not None else 0)
    out["recovery"] = recovery
    return out


async def _loop(box, skill, args, result, rerun, model, max_tool_calls, max_seconds, t0, state, past=None) -> None:
    case = {k: result.get(k) for k in ("failure", "reason")}
    case["steps"] = (result.get("steps") or [])[-MAX_STEPS_SHOWN:]
    messages = [
        {"role": "system", "content": _PROMPT.read_text(encoding="utf-8") + box.robot.description},
        {"role": "user", "content": f"Failed skill: {skill}({json.dumps(args)})\n{json.dumps(case, indent=1)}"},
    ]
    if past:
        messages[1]["content"] += ("\nPast recoveries of this failure (memory; per tool sequence, how often a "
                                   f"re-run then worked):\n{json.dumps(past, indent=1)}")
    schemas = box.schemas()

    # Each tool call costs one LLM turn at most, plus one for the closing call.
    for _ in range(max_tool_calls + 2):
        response = call_llm(messages=messages, tools=schemas, model=model)
        p, c = _usage(response)
        state["prompt_tokens"] += p
        state["completion_tokens"] += c
        messages.append(assistant_message(response))
        calls = get_tool_calls(response)
        if not calls:
            state["diagnosis"] = get_text_content(response).strip() or "no tool call"
            return

        # Robot tools first, so every requested call is answered; then the closing call, if any.
        for call_id, name, targs in calls:
            if name in _END:
                continue
            messages.append(tool_result_message(call_id, await _tool(box, name, targs, max_tool_calls,
                                                                     max_seconds, t0, state)))
        end = next(((n, a) for _, n, a in calls if n in _END and n in box.allowed), None)
        if end is None:
            for call_id, name, _ in calls:
                if name in _END:  # a closing call that is not allowed here (rerun after place)
                    messages.append(tool_result_message(call_id, f"'{name}' is not allowed for this failure."))
            continue
        name, targs = end
        if name == "give_up":
            state["diagnosis"] = str(targs.get("diagnosis", ""))
        else:
            state["diagnosis"] = get_text_content(response).strip()
            logger.info(f"rerun {skill}({json.dumps(args)})")
            state["final"] = await rerun()
        return
    state["diagnosis"] = state["diagnosis"] or "turn limit reached"


async def _tool(box, name, targs, max_tool_calls, max_seconds, t0, state):
    if name not in box.allowed:
        return f"'{name}' is not allowed for this failure."
    if state["calls"] >= max_tool_calls or time.perf_counter() - t0 > max_seconds:
        return "Budget spent: call rerun_skill or give_up now."
    state["calls"] += 1
    try:
        content = await box.run(name, targs)
    except Exception as e:  # a tool error is information for the agent, not a crash
        content = f"error: {e!r}"
    state["trace"].append({"tool": name, "args": targs, "result": _brief(content)})
    logger.info(f"{name}({json.dumps(targs)}) -> {_brief(content)}")
    return content


def _int(v) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0
