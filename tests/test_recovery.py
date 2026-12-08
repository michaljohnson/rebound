"""Tests for the recovery agent with a scripted LLM and a fake robot."""

import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from rebound import planner
from rebound.recovery import agent, robots
from rebound.recovery import tools as rtools

LOST = {"success": False, "failure": "lost", "reason": "front cloud missing after the turn",
        "tool_calls_used": 7, "steps": ["turned 30 deg", "segment front: SUCCESS, cloud missing"]}
DONE = {"success": True, "reason": "at standoff", "tool_calls_used": 5}
IMAGE = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}]


class FakeRobot:
    description = "A test robot."
    cameras = ("front", "arm")

    def __init__(self):
        self.calls = []

    def _log(self, *call):
        self.calls.append(call)
        return json.dumps({"ok": True})

    async def look(self, camera):
        self.calls.append(("look", camera))
        return IMAGE

    async def segment(self, prompt, camera):
        return self._log("segment", prompt, camera)

    async def pose(self):
        return self._log("pose")

    async def spin(self, radians):
        return self._log("spin", radians)

    async def backup(self, metres):
        return self._log("backup", metres)

    async def clear_costmaps(self):
        return self._log("clear_costmaps")

    async def arm_look(self):
        return self._log("arm_look")


class FakeMCP:
    def __init__(self):
        self.calls = []

    async def call_tool_prefixed(self, name, args):
        self.calls.append((name, args))
        return json.dumps({"ok": True})

    async def call_tool_prefixed_raw(self, name, args):
        self.calls.append((name, args))
        return IMAGE


def reply(*calls, text=""):
    """One LLM response with the given (name, args) tool calls."""
    tcs = [SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
           for i, (n, a) in enumerate(calls)]
    msg = SimpleNamespace(content=text, tool_calls=tcs or None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls" if tcs else "stop")],
                           usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10))


def script(monkeypatch, *replies):
    seen = []
    queue = list(replies)

    def fake_llm(messages, tools=None, model=None, **kw):
        seen.append({"tools": {t["function"]["name"] for t in tools or []}, "messages": list(messages)})
        nxt = queue.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    monkeypatch.setattr(agent, "call_llm", fake_llm)
    return seen


def run(robot, skill, result, rerun_result=DONE, **kw):
    reruns = []

    async def rerun():
        reruns.append(1)
        if isinstance(rerun_result, Exception):
            raise rerun_result
        return dict(rerun_result)

    out = asyncio.run(agent.recover(None, skill, {"object_name": "green cube"}, result, rerun, robot=robot, **kw))
    return out, reruns


def test_unrecoverable_failure_is_passed_through(monkeypatch):
    seen = script(monkeypatch)
    failed = {"success": False, "failure": "arm_failed", "reason": "protective stop"}
    out, reruns = run(FakeRobot(), "pick", failed)
    assert out is failed and not seen and not reruns


def test_look_spin_rerun_success(monkeypatch):
    script(monkeypatch, reply(("look", {"camera": "front"})), reply(("spin", {"degrees": 90})),
           reply(("rerun_skill", {}), text="object is left of the view"))
    robot = FakeRobot()
    out, reruns = run(robot, "approach", LOST)
    assert out["success"] is True and reruns == [1]
    assert robot.calls[1] == ("spin", rtools.round_down(math.radians(45)))
    rec = out["recovery"]
    assert rec["rerun"] == "success" and rec["first_failure"] == "lost" and rec["tool_calls"] == 2
    assert rec["model"]  # which model recovered is part of the result
    assert out["tool_calls_used"] == 7 + 2 + 5
    assert rec["llm_prompt_tokens"] == 300


def test_image_reaches_the_llm(monkeypatch):
    seen = script(monkeypatch, reply(("look", {"camera": "arm"})), reply(("give_up", {"diagnosis": "x"})))
    run(FakeRobot(), "approach", LOST)
    tool_msg = seen[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["content"] == IMAGE


def test_failed_rerun_is_reported_as_failure(monkeypatch):
    script(monkeypatch, reply(("rerun_skill", {})))
    out, _ = run(FakeRobot(), "approach", LOST, rerun_result=LOST)
    assert out["success"] is False and out["recovery"]["rerun"] == "failure"


def test_budget_stops_tool_calls(monkeypatch):
    seg = ("segment", {"prompt": "green cube", "camera": "front"})
    script(monkeypatch, *[reply(seg) for _ in range(5)], reply(("give_up", {"diagnosis": "not visible"})))
    robot = FakeRobot()
    out, reruns = run(robot, "approach", LOST, max_tool_calls=4)
    assert len(robot.calls) == 4 and not reruns
    assert out["success"] is False and out["failure"] == "lost"
    assert out["recovery"]["rerun"] == "none" and out["recovery"]["diagnosis"] == "not visible"


def test_time_limit_stops_tool_calls(monkeypatch):
    seg = ("segment", {"prompt": "green cube", "camera": "front"})
    script(monkeypatch, reply(seg), reply(("give_up", {"diagnosis": "x"})))
    robot = FakeRobot()
    run(robot, "approach", LOST, max_seconds=-1)
    assert robot.calls == []


def test_turn_limit_ends_recovery(monkeypatch):
    seg = ("segment", {"prompt": "green cube", "camera": "front"})
    script(monkeypatch, *[reply(seg) for _ in range(6)])
    out, reruns = run(FakeRobot(), "approach", LOST, max_tool_calls=4)
    assert not reruns and out["recovery"]["diagnosis"] == "turn limit reached"


def test_spin_total_is_limited(monkeypatch):
    spin = ("spin", {"degrees": -45})
    script(monkeypatch, *[reply(spin) for _ in range(3)], reply(("give_up", {"diagnosis": "x"})))
    robot = FakeRobot()
    run(robot, "approach", LOST)
    spun = [c[1] for c in robot.calls if c[0] == "spin"]
    assert len(spun) == 2 and sum(abs(s) for s in spun) <= math.radians(rtools.MAX_SPIN_TOTAL_DEG)


def test_backup_total_is_limited(monkeypatch):
    script(monkeypatch, reply(("backup", {"distance_m": -2.0})), reply(("backup", {"distance_m": 0.1})),
           reply(("give_up", {"diagnosis": "x"})))
    robot = FakeRobot()
    run(robot, "approach", {"success": False, "failure": "drive_failed", "reason": "nav2 refused"})
    assert robot.calls == [("backup", rtools.MAX_BACKUP_TOTAL_M)]


def test_several_calls_in_one_reply_all_answered(monkeypatch):
    seen = script(monkeypatch, reply(("look", {"camera": "front"}), ("pose", {})),
                  reply(("give_up", {"diagnosis": "x"})))
    robot = FakeRobot()
    run(robot, "approach", LOST)
    answered = [m["tool_call_id"] for m in seen[1]["messages"] if isinstance(m, dict) and m.get("role") == "tool"]
    assert answered == ["c0", "c1"] and len(robot.calls) == 2


def test_closing_call_runs_after_sibling_tools(monkeypatch):
    script(monkeypatch, reply(("rerun_skill", {}), ("clear_costmaps", {})))
    robot = FakeRobot()
    out, reruns = run(robot, "approach", {"success": False, "failure": "drive_failed", "reason": "refused"})
    assert robot.calls == [("clear_costmaps",)] and reruns == [1] and out["success"] is True


def test_place_verify_failed_cannot_rerun(monkeypatch):
    seen = script(monkeypatch, reply(("rerun_skill", {})), reply(("give_up", {"diagnosis": "cube beside box"})))
    failed = {"success": False, "failure": "verify_failed", "reason": "cube not in container"}
    out, reruns = run(FakeRobot(), "place", failed)
    assert not reruns and "rerun_skill" not in seen[0]["tools"]
    assert out["success"] is False and out["recovery"]["rerun"] == "none"


def test_tool_outside_whitelist_is_refused(monkeypatch):
    script(monkeypatch, reply(("backup", {"distance_m": 0.3})), reply(("give_up", {"diagnosis": "x"})))
    robot = FakeRobot()
    run(robot, "pick", {"success": False, "failure": "not_found", "reason": "not seen"})
    assert robot.calls == []


def test_robot_without_a_tool_does_not_offer_it(monkeypatch):
    seen = script(monkeypatch, reply(("give_up", {"diagnosis": "x"})))
    robot = FakeRobot()
    robot.clear_costmaps = None
    run(robot, "approach", {"success": False, "failure": "drive_failed", "reason": "refused"})
    assert "clear_costmaps" not in seen[0]["tools"] and "spin" in seen[0]["tools"]


def test_llm_error_returns_first_failure(monkeypatch):
    script(monkeypatch, RuntimeError("API down"))
    out, reruns = run(FakeRobot(), "approach", LOST)
    assert out["success"] is False and out["failure"] == "lost" and "API down" in out["recovery"]["error"]


def test_rerun_error_returns_first_failure(monkeypatch):
    script(monkeypatch, reply(("rerun_skill", {})))
    out, _ = run(FakeRobot(), "approach", LOST, rerun_result=RuntimeError("MCP gone"))
    assert out["success"] is False and out["failure"] == "lost" and "MCP gone" in out["recovery"]["error"]


def test_tool_error_is_shown_to_the_agent(monkeypatch):
    seen = script(monkeypatch, reply(("pose", {})), reply(("give_up", {"diagnosis": "x"})))
    robot = FakeRobot()

    async def broken():
        raise RuntimeError("tf timeout")

    robot.pose = broken
    run(robot, "approach", LOST)
    assert "tf timeout" in seen[1]["messages"][-1]["content"]


def test_unknown_robot_returns_first_failure(monkeypatch):
    monkeypatch.setenv("REBOUND_ROBOT", "no_such_robot")

    async def rerun():
        raise AssertionError("must not rerun")

    out = asyncio.run(agent.recover(None, "approach", {}, LOST, rerun))
    assert out["failure"] == "lost" and out["recovery"]["tried"] is False and "no_such_robot" in out["recovery"]["error"]


def test_whitelist_matches_failure_codes_the_skills_emit():
    """A whitelist key no skill returns is a recovery that never triggers (a real bug once)."""
    skills_dir = Path(agent.__file__).parent.parent / "skills"
    for skill, failure in rtools.WHITELIST:
        source = (skills_dir / f"{skill}.py").read_text(encoding="utf-8")
        assert f'"{failure}"' in source, f"{skill} never returns {failure!r}"


def test_text_reply_ends_without_rerun(monkeypatch):
    script(monkeypatch, reply(text="I cannot help here."))
    out, reruns = run(FakeRobot(), "approach", LOST)
    assert not reruns and out["recovery"]["diagnosis"] == "I cannot help here."


def test_agent_sees_robot_reason_and_steps(monkeypatch):
    seen = script(monkeypatch, reply(("give_up", {"diagnosis": "x"})))
    run(FakeRobot(), "approach", LOST)
    system, user = seen[0]["messages"][0]["content"], seen[0]["messages"][1]["content"]
    assert system.endswith("A test robot.")
    assert "front cloud missing" in user and "turned 30 deg" in user and "approach" in user


def test_summit_maps_tools_to_its_mcp_servers():
    mcp = FakeMCP()
    summit = robots.Summit(mcp)

    async def go():
        await summit.look("arm")
        await summit.spin(0.5)
        await summit.backup(0.2)
        await summit.clear_costmaps()

    asyncio.run(go())
    assert [c[0] for c in mcp.calls] == ["perception__look", "nav2__spin_robot", "nav2__backup_robot",
                                         "nav2__clear_costmaps"]
    assert mcp.calls[1][1] == {"angle": 0.5}
    assert "Summit XL" in summit.description


def test_round_down_never_exceeds():
    assert rtools.round_down(math.radians(45)) <= math.radians(45)
    assert rtools.round_down(-math.radians(45)) >= -math.radians(45)


def _planner_replies():
    approach_call = SimpleNamespace(id="p0", function=SimpleNamespace(
        name="approach", arguments=json.dumps({"object_name": "green cube", "next_action": "pick"})))
    return [SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[approach_call]),
                                                     finish_reason="tool_calls")], usage=None),
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None),
                                                     finish_reason="stop")], usage=None)]


def _patch_planner(monkeypatch, replies):
    monkeypatch.setattr(planner, "call_llm", lambda **kw: replies.pop(0))

    async def failed(mcp, name, args):
        return dict(LOST)

    recovered = []

    async def fake_recover(mcp, name, args, result, rerun, model=None, memory=None):
        recovered.append(name)
        return dict(result, recovery={"llm_prompt_tokens": 50, "llm_completion_tokens": 5})

    monkeypatch.setattr(planner, "_dispatch_skill", failed)
    monkeypatch.setattr(planner, "recover", fake_recover)
    return recovered


@pytest.mark.parametrize("recovery, expected", [(False, 0), (True, 1)])
def test_planner_calls_recovery_only_when_on(monkeypatch, recovery, expected):
    recovered = _patch_planner(monkeypatch, _planner_replies())
    out = asyncio.run(planner.run_planner(FakeMCP(), "task", model="m", recovery=recovery))
    assert len(recovered) == expected
    assert out["recovery_tokens"] == 55 * expected


def test_planner_turn_limit_keeps_recovery_tokens(monkeypatch):
    _patch_planner(monkeypatch, _planner_replies()[:1])
    out = asyncio.run(planner.run_planner(FakeMCP(), "task", model="m", max_turns=1, recovery=True))
    assert out["success"] is False and out["recovery_tokens"] == 55


# --- memory ---

from rebound.recovery.memory import Memory  # noqa: E402


class MemMCP:
    """Fake MCP with a memory server: canned answers, every call recorded."""

    def __init__(self, objects=None, fixes=None, broken=False):
        self.calls = []
        self.objects = objects or {"query": "cube", "found": True, "matches": [
            {"name": "green cube", "x": 1.0, "y": 1.0, "z": 0.0, "frame": "odom", "age_s": 60.0}]}
        self.fixes = fixes or {"attempts": 0}
        self.broken = broken

    def has_server(self, short):
        return short == "memory"

    async def call_tool_prefixed(self, name, args):
        self.calls.append((name, args))
        if self.broken:
            raise RuntimeError("memory server down")
        if name == "memory__recall_object":
            return json.dumps(self.objects)
        if name == "memory__recall_fixes":
            return json.dumps(self.fixes)
        return json.dumps({"stored": True})


class PosedRobot(FakeRobot):
    async def where(self):
        return 0.0, 0.0, 0.0  # at the origin, facing +x


def run_mem(memory, skill, result, *replies, monkeypatch, rerun_result=DONE):
    seen = script(monkeypatch, *replies)

    async def rerun():
        return dict(rerun_result)

    out = asyncio.run(agent.recover(None, skill, {"object_name": "green cube"}, result, rerun,
                                    robot=memory.robot, memory=memory))
    return out, seen


def test_recall_object_only_with_memory(monkeypatch):
    seen = script(monkeypatch, reply(("give_up", {"diagnosis": "x"})))
    run(FakeRobot(), "approach", {"success": False, "failure": "not_found", "reason": "16 looks"})
    assert "recall_object" not in seen[0]["tools"]


def test_recall_object_gives_turn_and_distance(monkeypatch):
    mem = Memory(MemMCP(), PosedRobot())
    failed = {"success": False, "failure": "not_found", "reason": "16 looks"}
    out, seen = run_mem(mem, "approach", failed, reply(("recall_object", {"name": "green cube"})),
                        reply(("give_up", {"diagnosis": "x"})), monkeypatch=monkeypatch)
    assert "recall_object" in seen[0]["tools"]
    answer = json.loads(seen[1]["messages"][-1]["content"])
    m = answer["matches"][0]
    assert m["turn_deg"] == 45.0 and m["distance_m"] == round(math.sqrt(2), 2)


def test_past_fixes_shown_and_attempt_stored(monkeypatch):
    fixes = {"attempts": 2, "by_tools": [{"tools": ["clear_costmaps", "backup"], "tried": 2, "rerun_success": 2}]}
    mcp = MemMCP(fixes=fixes)
    mem = Memory(mcp, PosedRobot())
    failed = {"success": False, "failure": "drive_failed", "reason": "refused"}
    out, seen = run_mem(mem, "approach", failed, reply(("clear_costmaps", {})), reply(("rerun_skill", {})),
                        monkeypatch=monkeypatch)
    assert "clear_costmaps" in seen[0]["messages"][1]["content"] and "Past recoveries" in seen[0]["messages"][1]["content"]
    stored = [a for n, a in mcp.calls if n == "memory__remember_fix"]
    assert stored == [{"skill": "approach", "failure": "drive_failed", "tools": ["clear_costmaps({})"],
                       "outcome": "success", "diagnosis": ""}]
    assert out["recovery"]["past_fixes_shown"] == 2


def test_broken_memory_does_not_break_recovery(monkeypatch):
    mem = Memory(MemMCP(broken=True), PosedRobot())
    failed = {"success": False, "failure": "not_found", "reason": "16 looks"}
    out, seen = run_mem(mem, "approach", failed, reply(("recall_object", {"name": "green cube"})),
                        reply(("rerun_skill", {})), monkeypatch=monkeypatch)
    assert out["success"] is True and "error" not in out["recovery"]
    assert "memory unavailable" in seen[1]["messages"][-1]["content"]


def test_remember_approach_stores_odom_position():
    mcp = MemMCP()

    class Turned(FakeRobot):
        async def where(self):
            return 1.0, 2.0, math.pi / 2  # facing +y

    asyncio.run(Memory(mcp, Turned()).remember_approach("green cube", {"near_face_m": 0.5, "bearing_deg": 0.0}))
    (name, args), = mcp.calls
    assert name == "memory__remember_object" and (args["x"], args["y"]) == (1.0, 2.5) and args["frame"] == "odom"


def test_planner_memory_needs_the_server(monkeypatch):
    class NoMem(MemMCP):
        def has_server(self, short):
            return False

    with pytest.raises(RuntimeError, match="memory"):
        asyncio.run(planner.run_planner(NoMem(), "task", model="m", recovery=True, memory=True))


def test_planner_remembers_after_successful_approach(monkeypatch):
    replies = _planner_replies()
    monkeypatch.setattr(planner, "call_llm", lambda **kw: replies.pop(0))

    async def ok(mcp, name, args):
        return {"success": True, "reason": "at standoff", "tool_calls_used": 3, "near_face_m": 0.5, "bearing_deg": 0.0}

    monkeypatch.setattr(planner, "_dispatch_skill", ok)
    monkeypatch.setattr(planner.robots, "robot", lambda mcp: PosedRobot())
    mcp = MemMCP()
    asyncio.run(planner.run_planner(mcp, "task", model="m", recovery=True, memory=True))
    assert [n for n, _ in mcp.calls] == ["memory__remember_object"]


def test_recall_in_other_frame_gets_no_turn(monkeypatch):
    objects = {"query": "cube", "found": True, "matches": [
        {"name": "green cube", "x": 1.0, "y": 1.0, "z": 0.0, "frame": "map", "age_s": 5.0}]}
    mem = Memory(MemMCP(objects=objects), PosedRobot())
    failed = {"success": False, "failure": "not_found", "reason": "16 looks"}
    _, seen = run_mem(mem, "approach", failed, reply(("recall_object", {"name": "cube"})),
                      reply(("give_up", {"diagnosis": "x"})), monkeypatch=monkeypatch)
    m = json.loads(seen[1]["messages"][-1]["content"])["matches"][0]
    assert "turn_deg" not in m and "robot pose in 'odom'" in m["note"]


def test_recall_without_pose_still_answers(monkeypatch):
    class NoPose(FakeRobot):
        async def where(self):
            raise RuntimeError("tf down")

    mem = Memory(MemMCP(), NoPose())
    failed = {"success": False, "failure": "not_found", "reason": "16 looks"}
    _, seen = run_mem(mem, "approach", failed, reply(("recall_object", {"name": "cube"})),
                      reply(("give_up", {"diagnosis": "x"})), monkeypatch=monkeypatch)
    answer = json.loads(seen[1]["messages"][-1]["content"])
    assert answer["found"] and "no robot pose" in answer["note"]


def test_crashed_recovery_not_stored_as_fix(monkeypatch):
    mcp = MemMCP()
    mem = Memory(mcp, PosedRobot())
    failed = {"success": False, "failure": "drive_failed", "reason": "refused"}
    out, _ = run_mem(mem, "approach", failed, RuntimeError("API down"), monkeypatch=monkeypatch)
    assert "error" in out["recovery"] and not [n for n, _ in mcp.calls if n == "memory__remember_fix"]


def test_summit_frame_comes_from_the_pose():
    class PoseMCP(FakeMCP):
        async def call_tool_prefixed(self, name, args):
            return json.dumps({"position": {"x": 1.0, "y": 2.0}, "orientation": {"yaw": 0.5}, "frame_id": "map"})

    summit = robots.Summit(PoseMCP())
    assert asyncio.run(summit.where()) == (1.0, 2.0, 0.5) and summit.frame == "map"


def test_memory_stores_and_compares_in_the_robot_frame(monkeypatch):
    class MapRobot(PosedRobot):
        frame = "map"

    mcp = MemMCP(objects={"query": "cube", "found": True, "matches": [
        {"name": "green cube", "x": 1.0, "y": 0.0, "z": 0.0, "frame": "map", "age_s": 5.0}]})
    mem = Memory(mcp, MapRobot())
    asyncio.run(mem.remember_approach("green cube", {"near_face_m": 1.0, "bearing_deg": 0.0}))
    assert mcp.calls[-1][1]["frame"] == "map"
    answer = json.loads(asyncio.run(mem.recall_object("cube")))
    assert answer["matches"][0]["turn_deg"] == 0.0
