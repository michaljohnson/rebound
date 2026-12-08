"""Planner agent for the skill-based architecture.

The planner is a (typically small, open-weights) LLM that receives a
natural-language task instruction and decides which deterministic skill
to invoke next: ``approach``, ``pick``, or ``place``. It does NOT see
the underlying MCP tool surface; its decision space is the three skills
and their parameters.

Each skill is a regular Python function in ``rebound/skills/`` that
internally calls MCP tools through the shared ``MCPClient``. The planner
treats skills as black-box LLM tools (via the LiteLLM tool-use protocol),
receiving a structured success/failure result back from each call.

This separation is the design point of the architecture: the
deterministic skill layer absorbs the per-step reasoning load, allowing
the planner to use a smaller open-weights model than a tool-using
agent that sees the raw MCP surface would require.
"""

import json
import logging
import os
from pathlib import Path

from rebound.clients.llm import (
    assistant_message,
    call_llm,
    get_text_content,
    get_tool_calls,
    is_done,
    tool_result_message,
    wants_tool_use,
)
from rebound.clients.mcp import MCPClient
from rebound.recovery import robots
from rebound.recovery.agent import recover
from rebound.recovery.memory import Memory
from rebound.skills import approach as approach_skill
from rebound.skills import pick as pick_skill
from rebound.skills import place as place_skill

logger = logging.getLogger(__name__)

_PROMPT_FILE = Path(__file__).parent / "planner.md"


def _resolve_default_model() -> str:
    """Return PLANNER_MODEL or LLM_MODEL from the environment.

    Raises ``RuntimeError`` if neither is set. Resolved lazily (at
    ``run_planner`` call time, not module import time) so importing
    this module for unit tests or REPL exploration does not require
    a configured ``.env``.
    """
    model = os.environ.get("PLANNER_MODEL") or os.environ.get("LLM_MODEL")
    if not model:
        raise RuntimeError(
            "no LLM model configured: set LLM_MODEL (or PLANNER_MODEL) "
            "in rebound/.env. See rebound/.env.example for the "
            "supported options."
        )
    return model

# === Skill tool schemas (LiteLLM / OpenAI format) ===
# These are what the planner LLM sees. The names and arguments are the
# only public surface of the architecture; everything else (MCP calls,
# motion planning, perception) lives inside the skill implementations.

PLANNER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "approach",
            "description": (
                "Drive the robot base up to the named object wherever it stands in the room "
                "(it searches by turning on the spot if the object is not in view). "
                "Returns success when the object is at working distance for next_action."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "object_name": {
                        "type": "string",
                        "description": "Object or surface to drive up to (e.g. 'green cube', 'blue container').",
                    },
                    "next_action": {
                        "type": "string",
                        "enum": ["pick", "surface_place", "container_place", "floor_place"],
                        "description": "What the planner intends to do immediately after this call. Controls the approach standoff distance.",
                    },
                },
                "required": ["object_name", "next_action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pick",
            "description": (
                "Grasp the named object from the surface or floor in front of the robot. "
                "Assumes the robot is already positioned within working distance "
                "(call approach first). Returns success only when /gripper/status confirms attachment."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "object_name": {
                        "type": "string",
                        "description": "Object to grasp (e.g. 'red coke can', 'wooden cube').",
                    },
                },
                "required": ["object_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "place",
            "description": (
                "Release the held object at the named target per the selected mode. "
                "Three modes:\n"
                "  container: drop INTO a deep target (bin / basket).\n"
                "  surface:   drop ON an elevated flat target (table / shelf / rack).\n"
                "  floor:     drop NEXT TO a reference object on the floor "
                "(target_location is the REFERENCE object, e.g. the other shoe).\n"
                "Assumes the robot is already holding an object and positioned near "
                "the target. Returns success when /gripper/status confirms release "
                "(and, for container mode, when the arm-cam verify sees the object "
                "at the drop pose)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_location": {
                        "type": "string",
                        "description": (
                            "Reference object to segment for the drop pose. "
                            "container mode: the container (e.g. 'trash bin'). "
                            "surface mode: the surface (e.g. 'wooden coffee table'). "
                            "floor mode: a REFERENCE object on the floor "
                            "(e.g. 'white shoe' — the held object is dropped next to it)."
                        ),
                    },
                    "object_name": {
                        "type": "string",
                        "description": (
                            "Name of the held object (the object IN the gripper). "
                            "Required for the post-release arm-cam verify segmentation."
                        ),
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["container", "surface", "floor"],
                        "description": (
                            "Placement mode. Choose from task context: 'container' "
                            "for drops INTO a bin/basket; 'surface' for ON a table/shelf; "
                            "'floor' for NEXT TO a reference object on the floor."
                        ),
                    },
                    "object_height_m": {
                        "type": "number",
                        "description": (
                            "Height of the held object in metres, from the PRIOR "
                            "pick call's `held_object_height_m` result field. "
                            "Required by surface and floor modes for wrist-z math. "
                            "Container mode ignores it (pass 0.0 if unknown)."
                        ),
                    },
                    "pads_above_bottom_m": {
                        "type": "number",
                        "description": (
                            "From the PRIOR pick call's `pads_above_bottom_m` result "
                            "field. Optional; lets surface mode set the object down "
                            "gently instead of dropping it."
                        ),
                    },
                },
                "required": ["target_location", "object_name", "mode", "object_height_m"],
            },
        },
    },
]


# === Skill dispatch ===

async def _dispatch_skill(mcp: MCPClient, name: str, args: dict) -> dict:
    """Route a planner skill call to the corresponding Python implementation."""
    if name == "approach":
        return await approach_skill.run(
            mcp=mcp,
            object_name=args["object_name"],
            next_action=args["next_action"],
        )
    if name == "pick":
        return await pick_skill.run(
            mcp=mcp,
            object_name=args["object_name"],
        )
    if name == "place":
        return await place_skill.run(
            mcp=mcp,
            target_location=args["target_location"],
            object_name=args["object_name"],
            mode=args["mode"],
            object_height_m=float(args["object_height_m"]),
            pads_above_bottom_m=(
                float(args["pads_above_bottom_m"]) if args.get("pads_above_bottom_m") is not None else None
            ),
        )
    return {"success": False, "reason": f"unknown skill: {name}"}


# === Planner loop ===

def _load_system_prompt() -> str:
    return _PROMPT_FILE.read_text(encoding="utf-8")


async def run_planner(
    mcp: MCPClient,
    task: str,
    model: str | None = None,
    max_turns: int = 50,
    result_detail: str = "reason",
    recovery: bool = False,
    recovery_model: str | None = None,
    memory: bool = False,
) -> dict:
    """Run the planner LLM on a natural-language task.

    Returns:
        ``{"summary": str, "turns_used": int, "skill_tool_calls_total": int,
        "success": bool}``

        ``result_detail``: what of a failed skill result the LLM sees,
        "reason" (the result without its ``steps``) or "steps" (all of it).

        ``skill_tool_calls_total`` sums the MCP tool calls each skill
        made internally. Parallels ``subagent_tool_calls_total`` in the
        multi-agent orchestrator so the thesis comparison matrix can
        compare like-with-like across architectures.

        ``recovery``: on a failed skill, let the recovery agent try first
        (recovery/agent.py). Off = the baseline skill-based architecture.
        ``memory``: with recovery, use the memory MCP server (recovery/memory.py).
    """
    model = model or _resolve_default_model()
    messages = [
        {"role": "system", "content": _load_system_prompt()},
        {"role": "user", "content": task},
    ]
    skill_tool_calls_total = 0
    llm_prompt_tokens = 0
    llm_completion_tokens = 0
    recovery_tokens = 0
    mem = None
    if memory:
        if not (recovery and mcp.has_server("memory")):
            raise RuntimeError("memory needs recovery on and memory-mcp-server in .mcp.json")
        mem = Memory(mcp, robots.robot(mcp))

    for turn in range(max_turns):
        logger.info(f"=== PLANNER decision {turn + 1}/{max_turns} ===")
        response = call_llm(messages=messages, tools=PLANNER_TOOLS, model=model)
        _usage = getattr(response, "usage", None)
        if _usage is not None:
            llm_prompt_tokens += getattr(_usage, "prompt_tokens", 0) or 0
            llm_completion_tokens += getattr(_usage, "completion_tokens", 0) or 0

        messages.append(assistant_message(response))

        if is_done(response):
            text = get_text_content(response)
            return {
                "summary": text,
                "turns_used": turn + 1,
                "skill_tool_calls_total": skill_tool_calls_total,
                "llm_prompt_tokens": llm_prompt_tokens,
                "llm_completion_tokens": llm_completion_tokens,
                "llm_total_tokens": llm_prompt_tokens + llm_completion_tokens,
                "recovery_tokens": recovery_tokens,
                "success": True,
            }

        if not wants_tool_use(response):
            continue

        for tool_call_id, name, args in get_tool_calls(response):
            logger.info(f"-> {name}({json.dumps(args)})")
            result = await _dispatch_skill(mcp, name, args)
            if recovery and not result.get("success"):
                result = await recover(
                    mcp, name, args, result,
                    rerun=lambda n=name, a=args: _dispatch_skill(mcp, n, a),
                    model=recovery_model or model,
                    memory=mem,
                )
                rec = result.get("recovery") or {}
                llm_prompt_tokens += rec.get("llm_prompt_tokens", 0)
                llm_completion_tokens += rec.get("llm_completion_tokens", 0)
                recovery_tokens += rec.get("llm_prompt_tokens", 0) + rec.get("llm_completion_tokens", 0)
            if mem is not None and name == "approach" and result.get("success") and args.get("object_name"):
                await mem.remember_approach(args["object_name"], result)
            success = result.get("success")
            reason = result.get("reason", "")
            calls = result.get("tool_calls_used", "?")
            try:
                skill_tool_calls_total += int(calls)
            except (TypeError, ValueError):
                pass
            if success:
                logger.info(f"<- {name} : True ({calls} calls) {reason}")
            else:
                logger.warning(
                    f"<- {name} : False [{result.get('failure')}] ({calls} calls) {reason}"
                )
            if result_detail != "steps":
                result = {k: v for k, v in result.items() if k != "steps"}
            messages.append(tool_result_message(tool_call_id, json.dumps(result)))

    return {
        "summary": "max planner turns exceeded",
        "turns_used": max_turns,
        "skill_tool_calls_total": skill_tool_calls_total,
        "llm_prompt_tokens": llm_prompt_tokens,
        "llm_completion_tokens": llm_completion_tokens,
        "llm_total_tokens": llm_prompt_tokens + llm_completion_tokens,
        "recovery_tokens": recovery_tokens,
        "success": False,
    }
