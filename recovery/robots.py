"""What the recovery agent's abstract tools mean on one robot.

The agent and its limits (tools.py) know only look, segment, pose, spin,
backup, clear_costmaps and arm_look. A robot class maps them to its own MCP
tools. A new robot (or a whole-body controller) adds a class here; a method
left as None is a tool the agent does not get on that robot.
"""

import json
import math
import os
from pathlib import Path

from rebound.clients.mcp import MCPClient
from rebound.utils import move_arm_to_look_forward


class Summit:
    """Summit XL with a UR5 and a Robotiq gripper: Nav2, MoveIt and SAM3 behind MCP."""

    description = (Path(__file__).parent / "robot_summit.md").read_text(encoding="utf-8")
    cameras = ("front", "arm")
    backup_speed = 0.1

    def __init__(self, mcp: MCPClient):
        self.mcp = mcp

    async def look(self, camera: str):
        return await self.mcp.call_tool_prefixed_raw("perception__look", {"camera": camera})

    async def segment(self, prompt: str, camera: str) -> str:
        return await self.mcp.call_tool_prefixed("perception__segment_objects", {"prompt": prompt, "camera": camera})

    async def pose(self) -> str:
        return await self.mcp.call_tool_prefixed("nav2__get_robot_pose", {})

    frame = "map"  # nav2's get_robot_pose frame; updated from each reply

    async def where(self) -> tuple[float, float, float]:
        """x, y, yaw of the base in ``self.frame`` (for memory positions)."""
        p = json.loads(await self.pose())
        self.frame = p.get("frame_id") or self.frame
        return float(p["position"]["x"]), float(p["position"]["y"]), float(p["orientation"]["yaw"])

    async def spin(self, radians: float) -> str:
        return await self.mcp.call_tool_prefixed("nav2__spin_robot", {"angle": radians})

    async def backup(self, metres: float) -> str:
        return await self.mcp.call_tool_prefixed("nav2__backup_robot", {"distance": metres, "speed": self.backup_speed})

    async def clear_costmaps(self) -> str:
        return await self.mcp.call_tool_prefixed("nav2__clear_costmaps", {"costmap_type": "all"})

    async def arm_look(self) -> str:
        return json.dumps(await move_arm_to_look_forward(self.mcp))


ROBOTS = {"summit": Summit}


def robot(mcp: MCPClient):
    """The robot named by REBOUND_ROBOT (default summit)."""
    name = os.environ.get("REBOUND_ROBOT", "summit")
    if name not in ROBOTS:
        raise ValueError(f"REBOUND_ROBOT={name!r}: one of {sorted(ROBOTS)}")
    return ROBOTS[name](mcp)


def round_down(x: float, digits: int = 4) -> float:
    """Round toward zero, so a clamped value never ends above its limit."""
    f = 10 ** digits
    return math.trunc(x * f) / f
