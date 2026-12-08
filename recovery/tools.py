"""Tools the recovery agent may call, which ones per failure, and their limits.

The tools are abstract; robots.py maps them to one robot's MCP tools. The
limits are enforced here, not in the prompt, and they hold per recovery
episode: all spins together at most MAX_SPIN_TOTAL_DEG, all backups together
at most MAX_BACKUP_TOTAL_M. The gripper is never touched.
"""

import math

from rebound.recovery.robots import round_down

MAX_SPIN_DEG = 45.0          # one spin
MAX_SPIN_TOTAL_DEG = 90.0    # all spins of one recovery
MAX_BACKUP_TOTAL_M = 0.3     # all backups of one recovery


def _fn(name: str, description: str, properties: dict | None = None, required: list | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []}}}


def _camera(cameras: tuple[str, ...]) -> dict:
    return {"type": "string", "enum": list(cameras), "description": "Which camera (see the robot description)."}


def _schemas(cameras: tuple[str, ...]) -> dict:
    cam = _camera(cameras)
    return {
        "look": _fn("look", "Get the current image of one camera.", {"camera": cam}, ["camera"]),
        "segment": _fn("segment", "Segment an object by a text prompt. Returns whether it was found and its "
                       "point cloud, if any.", {"prompt": {"type": "string"}, "camera": cam}, ["prompt", "camera"]),
        "pose": _fn("pose", "The robot base's pose (x, y, yaw) in the odometry frame."),
        "spin": _fn("spin", f"Turn the base in place. Positive = left (counterclockwise). At most "
                    f"{MAX_SPIN_DEG:.0f} deg per call and {MAX_SPIN_TOTAL_DEG:.0f} deg in total.",
                    {"degrees": {"type": "number"}}, ["degrees"]),
        "backup": _fn("backup", f"Drive the base straight backwards, at most {MAX_BACKUP_TOTAL_M} m in total.",
                      {"distance_m": {"type": "number"}}, ["distance_m"]),
        "clear_costmaps": _fn("clear_costmaps", "Clear the navigation costmaps (a stale obstacle can make "
                              "navigation refuse a spin or a drive)."),
        "arm_look": _fn("arm_look", "Move the arm to its look pose (see the robot description)."),
        "recall_object": _fn("recall_object", "Where an object was seen before in this or an earlier run, with the "
                             "turn (deg, positive = left) and distance from where the robot stands now. A hint: "
                             "objects get moved and odometry drifts.", {"name": {"type": "string"}}, ["name"]),
        "rerun_skill": _fn("rerun_skill", "Run the failed skill once more with the same arguments. Allowed once. "
                           "Its result is the final result."),
        "give_up": _fn("give_up", "Stop without a re-run and report what you found.",
                       {"diagnosis": {"type": "string"}}, ["diagnosis"]),
    }


_SEE = {"look", "segment", "pose"}
_BASE = {"spin", "backup", "clear_costmaps"}

# (skill, failure) -> tools besides rerun_skill / give_up. Missing pairs are not
# recovered: hardware faults (arm, gripper, scene), bad arguments, and the pick
# and place failures the planner's recovery table already handles.
WHITELIST = {
    ("approach", "lost"): _SEE | _BASE | {"arm_look"},
    ("approach", "not_found"): _SEE | _BASE | {"arm_look"},
    ("approach", "not_facing"): _SEE | _BASE,
    ("approach", "turn_failed"): _SEE | _BASE,
    ("approach", "drive_failed"): _SEE | _BASE,
    ("approach", "nav_failed"): _SEE | _BASE,
    ("approach", "not_at_standoff"): _SEE | _BASE,
    ("approach", "perception_error"): _SEE | {"arm_look"},
    ("pick", "not_found"): _SEE | {"arm_look"},
    ("pick", "perception_error"): _SEE | {"arm_look"},
    # Place fails these before it opens the gripper: the object is still held.
    ("place", "target_not_found"): _SEE | {"arm_look"},
    ("place", "perception_error"): _SEE | {"arm_look"},
    ("place", "verify_failed"): _SEE | {"arm_look"},
}

# With memory on, the agent may also ask where the object was seen before.
RECALL = {("approach", "lost"), ("approach", "not_found"), ("approach", "not_facing"), ("pick", "not_found"),
          ("place", "target_not_found")}

# A failed place has already opened the gripper: running it again would place nothing.
NO_RERUN = {("place", "verify_failed")}


class Toolbox:
    """The tools of one recovery episode on one robot, with the episode's motion totals."""

    def __init__(self, robot, skill: str, failure: str | None, memory=None):
        self.robot = robot
        self.memory = memory
        tools = WHITELIST.get((skill, failure or ""))
        if tools is None:
            self.allowed = None
            return
        # A robot without a tool (method None or missing) does not offer it.
        tools = {t for t in tools if callable(getattr(robot, t, None))}
        if memory is not None and (skill, failure) in RECALL:
            tools.add("recall_object")
        self.allowed = tools | {"give_up"} | (set() if (skill, failure) in NO_RERUN else {"rerun_skill"})
        self.spun_deg = 0.0
        self.backed_m = 0.0

    def schemas(self) -> list[dict]:
        all_ = _schemas(tuple(getattr(self.robot, "cameras", ("front",))))
        return [all_[n] for n in all_ if n in self.allowed]

    async def run(self, name: str, args: dict):
        """Run one robot tool. Returns text, or content blocks with an image for look."""
        r = self.robot
        if name == "look":
            return await r.look(str(args.get("camera", r.cameras[0])))
        if name == "segment":
            return await r.segment(str(args["prompt"]), str(args.get("camera", r.cameras[0])))
        if name == "pose":
            return await r.pose()
        if name == "spin":
            asked = float(args["degrees"])
            left = MAX_SPIN_TOTAL_DEG - self.spun_deg
            deg = math.copysign(min(abs(asked), MAX_SPIN_DEG, left), asked) if math.isfinite(asked) else 0.0
            if abs(deg) < 1e-6:
                return f"Not spun: the spin budget of {MAX_SPIN_TOTAL_DEG:.0f} deg is used up."
            self.spun_deg += abs(deg)
            return _clamped(await r.spin(round_down(math.radians(deg))), asked, deg, "deg")
        if name == "backup":
            asked = abs(float(args["distance_m"]))
            dist = round_down(min(asked, MAX_BACKUP_TOTAL_M - self.backed_m), 3) if math.isfinite(asked) else 0.0
            if dist <= 0:
                return f"Not moved: the backup budget of {MAX_BACKUP_TOTAL_M} m is used up."
            self.backed_m += dist
            return _clamped(await r.backup(dist), asked, dist, "m")
        if name == "clear_costmaps":
            return await r.clear_costmaps()
        if name == "arm_look":
            return await r.arm_look()
        if name == "recall_object":
            return await self.memory.recall_object(str(args["name"]))
        raise ValueError(f"unknown tool {name}")


def _clamped(reply, asked: float, done: float, unit: str):
    if abs(asked - done) < 1e-6:
        return reply
    return f"(clamped from {asked:g} to {done:g} {unit}) {reply}"
