"""The recovery agent's memory, through the memory MCP server.

Two uses, no skill changes:
- where things are: after a successful approach, the object's position (in the
  frame of the robot's pose) is stored; the agent's recall_object tool returns it as a turn and a
  distance from where the robot stands now.
- what fixed what: the agent sees past recoveries of the same failure at its
  start, and its own attempt is stored at its end.

Memory is a hint: any error here is logged and ignored, never raised.
"""

import json
import logging
import math

from rebound.clients.mcp import MCPClient

logger = logging.getLogger(__name__)


def _json(raw):
    return json.loads(raw) if isinstance(raw, str) else raw


class Memory:
    def __init__(self, mcp: MCPClient, robot):
        self.mcp = mcp
        self.robot = robot

    async def _call(self, tool: str, args: dict):
        try:
            return _json(await self.mcp.call_tool_prefixed(f"memory__{tool}", args))
        except Exception as e:
            logger.warning(f"memory {tool} failed: {e!r}")
            return None

    async def remember_approach(self, object_name: str, result: dict) -> None:
        """Store where a successful approach found the object (its near face, in odom)."""
        try:
            x, y, yaw = await self.robot.where()
            d, b = float(result["near_face_m"]), math.radians(float(result["bearing_deg"]))
        except Exception as e:
            logger.warning(f"memory: no position to store for '{object_name}': {e!r}")
            return
        await self._call("remember_object", {"name": object_name, "x": round(x + d * math.cos(yaw + b), 3),
                                             "y": round(y + d * math.sin(yaw + b), 3), "frame": self._frame(),
                                             "source": "approach"})

    async def recall_object(self, name: str) -> str:
        """The agent's tool: last sightings, each with the turn and distance from the robot's pose now."""
        found = await self._call("recall_object", {"name": name})
        if not found:
            return json.dumps({"query": name, "found": False, "error": "memory unavailable"} if found is None
                              else found)
        try:
            x, y, yaw = await self.robot.where()
            for m in found.get("matches", []):
                if m.get("frame") != self._frame():  # a position in another frame gives no turn
                    m["note"] = f"stored in frame {m.get('frame')!r}, robot pose in {self._frame()!r}: no turn computed"
                    continue
                off = math.atan2(m["y"] - y, m["x"] - x) - yaw
                m["turn_deg"] = round(math.degrees(math.atan2(math.sin(off), math.cos(off))), 1)
                m["distance_m"] = round(math.hypot(m["x"] - x, m["y"] - y), 2)
        except Exception as e:
            found["note"] = f"no robot pose, turn not computed ({e!r})"
        return json.dumps(found)

    def _frame(self) -> str:
        return getattr(self.robot, "frame", "odom")

    async def recall_fixes(self, skill: str, failure: str) -> dict | None:
        found = await self._call("recall_fixes", {"skill": skill, "failure": failure})
        return found if found and found.get("attempts") else None

    async def remember_fix(self, skill: str, failure: str, recovery: dict) -> None:
        await self._call("remember_fix", {"skill": skill, "failure": failure, "tools": recovery.get("tools", []),
                                          "outcome": recovery.get("rerun", "none"),
                                          "diagnosis": recovery.get("diagnosis", "")[:300]})
