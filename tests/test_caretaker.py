"""Caretaker: restarts silent trackers, rebuilds stuck ones, asks for serials."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calib  # noqa: E402
import utk_bridge as ub  # noqa: E402
from test_calib import axis_angle  # noqa: E402


class FakeComms:
    def __init__(self):
        self.pair_state = [0x8, 0x8, 0, 0, 0]
        self.tracker_initialized = [True, True, False, False, False]
        self.init_time = [90.0, 90.0, 0.0, 0.0, 0.0]
        self.tracker_serial = ["SN-A", None, None, None, None]
        self.map_id = [None] * 5


class FakeGroup:
    def __init__(self):
        self.comms = FakeComms()
        self.tracker_map_state = [3] * 5


class Silent:
    def say(self, *a, **k):
        pass


def test_caretaker(monkeypatch):
    monkeypatch.setattr(ub, "save_config", lambda cfg: None)
    src = ub.TrackerSource()
    src.group = FakeGroup()
    cfg = {"stuck_seconds": 60, "auto_rebuild_map": True}
    care = ub.Caretaker(src, cfg, Silent())
    sent = []
    src.send_ack = lambda slot, ack, delay=0.0: sent.append((slot, ack))
    # slot 0 streams but has no position while being turned around; slot 1 is silent
    for k in range(0, 80):
        now = 100.0 + k
        src.slot_last_pose[0] = now
        q = calib.matrix_to_quat_wxyz(axis_angle([0, 1, 0], 0.03 * k))
        src.latest["SN-A"] = ub.PoseSample("SN-A", 0, 3, np.zeros(3), q, now)
        monkeypatch.setattr(ub.time, "time", lambda now=now: now)
        care.tick(now)
    acks_1 = [a for s, a in sent if s == 1]
    acks_0 = [a for s, a in sent if s == 0]
    print("slot0:", acks_0, "slot1:", acks_1)
    assert 1 <= acks_1.count("ADS") <= 20  # serial asked (a few times) for the slot that has none
    assert "APR" not in acks_1 + acks_0  # the remote restart leaves real trackers silent
    assert "P64:3" in acks_0  # stuck tracker: map reset
    # switched off for 5 minutes, then back on without position yet: not "stuck"
    sent.clear()
    for k in range(0, 20):
        now = 500.0 + k
        src.slot_last_pose[0] = now
        q = calib.matrix_to_quat_wxyz(axis_angle([0, 1, 0], 5.0 * k))
        src.latest["SN-A"] = ub.PoseSample("SN-A", 0, 3, np.zeros(3), q, now)
        monkeypatch.setattr(ub.time, "time", lambda now=now: now)
        care.tick(now)
    assert "P64:3" not in [a for s, a in sent]


def test_trackers_really_turn_off_after_steamvr():
    """The app stays until the power-off command has been sent."""
    from types import SimpleNamespace

    sent, stopped = [], []
    e = ub.Engine.__new__(ub.Engine)
    e.link = SimpleNamespace(vr=None)
    e.cfg = {"power_off_minutes": 10}
    e.linger_since, e.power_off_at = 1000.0, None
    e.source = SimpleNamespace(snapshot=lambda: {"a": SimpleNamespace(slot=1, t=clock[0])},
                               send_ack=lambda slot, ack, delay=0.0: sent.append((clock[0] + delay, ack)))
    e._any_tracker_on = lambda now: True
    e.stop = lambda why="": stopped.append(clock[0])
    clock = [1000.0]
    while not stopped and clock[0] < 2000:
        clock[0] += 0.5
        e._linger(clock[0])
    assert stopped and len(sent) == 2 and stopped[0] > max(t for t, _ in sent) + 1


def test_a_silent_tracker_is_set_up_again(monkeypatch):
    src = ub.TrackerSource()
    src.group = FakeGroup()
    comms, told, said = src.group.comms, [], []
    comms.init_tracker = lambda slot: (told.append((slot, comms.now)), comms.init_time.__setitem__(slot, comms.now))
    comms.send_ack_to = lambda *a: None
    monkeypatch.setattr(ub, "log", said.append)
    care = ub.Caretaker(src, {"last_slots": {"1": ["SN-B", 0]}, "names": {"SN-B": "Spare tracker"}}, Silent())
    for k in range(0, 100):
        comms.now = now = 100.0 + k
        monkeypatch.setattr(ub.time, "time", lambda now=now: now)
        src.slot_last_pose[0] = now
        if k > 90:
            src.slot_last_pose[1] = now  # it answers at last
        care.tick(now)
        src._send_due_commands(src.group)
    assert {s for s, _ in told} == {1} and 4 <= len(told) <= 5
    assert said == ["Spare tracker is connected but silent. Turn it off and on again."]
    assert 1 not in care.set_up


def test_only_one_that_says_it_has_no_room_starts_a_new_one(monkeypatch):
    src, new = ub.TrackerSource(), []
    monkeypatch.setattr(ub, "log", lambda t: None)
    care = ub.Caretaker(src, {}, Silent())
    state = ["MAP_NOT_CHECKED"]
    src.map_state = lambda i: state[0]
    comms = __import__("types").SimpleNamespace(host_slots={0}, new_room=new.append, one_room=False)
    src.do = lambda f: f(comms)
    for k in range(120):
        if k == 60:
            state[0] = "MAP_NOTEXIST"
        now = 1000.0 + k
        src.latest["SN-A"] = ub.PoseSample("SN-A", 0, 3, np.zeros(3), np.array([1.0, 0, 0, 0]), now)
        care._no_room(now, comms)
        assert not new or k > 74
    assert new == [0]


def test_one_that_joined_later_is_remembered(monkeypatch):
    from types import SimpleNamespace as NS
    src = ub.TrackerSource()
    state = {"s": "MAP_REUSE_OK"}
    monkeypatch.setattr(src, "serial", lambda i: {0: "A", 2: "C"}.get(i))
    monkeypatch.setattr(src, "map_state", lambda i: state["s"])
    care = ub.Caretaker(src, {}, Silent())
    got = []
    care.landed = lambda *a: got.append(a)
    c = NS(fetching={2: 100.0}, has_room={"A"}, current_host_id=0)
    care._fetched(105.0, c)
    assert not got  # still what it said before
    state["s"] = "MAP_NOT_CHECKED"
    care._fetched(110.0, c)
    state["s"] = "MAP_REUSE_OK"
    care._fetched(120.0, c)
    care._fetched(121.0, c)
    assert got == [("C", "A", ["A", "C"])] and not c.fetching


def test_a_lost_tracker_is_said_in_the_real_engine(monkeypatch):
    """Once the message itself broke, so nobody heard that a tracker was lost."""
    said, logged = [], []
    monkeypatch.setattr(ub, "log", lambda text: logged.append(text))
    e = ub.Engine(ub.argparse.Namespace(), send=False)
    monkeypatch.setitem(e.announce.cfg, "names", {"SN-A": "Left tracker"})
    e.announce.voice = type("V", (), {"say": lambda self, text, **k: said.append(text)})()
    q = np.array([1.0, 0, 0, 0])
    see = lambda status, now: {"SN-A": ub.PoseSample("SN-A", 0, status, np.zeros(3), q, now)}
    for turned, words in ((None, "Left tracker lost tracking."), (1013.0, "Left tracker lost tracking in a very fast turn.")):
        monkeypatch.setattr(e.source, "comms", lambda turned=turned: type("C", (), {"fast": {0: turned} if turned else {}})())
        start = 1000.0 if turned is None else 1010.0
        e.announce.tick(see(2, start), start)
        for i in range(1, 9):
            e.announce.tick(see(4, start + 2 + i), start + 2 + i)
        assert logged[-1] == words and said[-1] == "Left tracker lost tracking."
