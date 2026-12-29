"""Room sweep: all trackers learn the room, are told to save it, and the result is honest."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sweep  # noqa: E402


def walk(monkeypatch, lazy=(), saves=("L", "S"), limit=600, turned=None):
    fast = {}
    clock, told, kept, said = [1000.0], [], [], []
    monkeypatch.setattr(sweep.time, "time", lambda: clock[0])
    state = {"L": "MAP_REBUILT", "S": "MAP_REBUILT"}
    slots = {"L": 0, "S": 1}
    snap = {}
    src = NS(snapshot=lambda: dict(snap), map_state=lambda i: state["LS"[i]], comms=lambda: NS(fast=fast))

    def tell(i):
        told.append((clock[0], "LS"[i]))
        if "LS"[i] in saves:
            state["LS"[i]] = "MAP_SAVE_OK"

    s = sweep.Sweep(src, lambda k: {"L": "Left tracker", "S": "Spare tracker"}[k], tell, lambda t: None,
                    NS(say=lambda t, **k: said.append(t)), kept.append)
    while s.active and clock[0] < 1000 + limit:
        clock[0] += 0.05
        t = clock[0] - 1000
        if turned and abs(t - turned) < 0.03:
            fast[0] = clock[0]
        for k in "LS":
            a = 0.0 if k in lazy else t * 0.2
            snap[k] = NS(slot=slots[k], t=clock[0], status=0x12, quat_wxyz=np.array([np.cos(a / 2), 0, np.sin(a / 2), 0]),
                         position=np.array([1.3 * np.cos(t * 0.1), 1.0, 1.3 * np.sin(t * 0.1)]))
        s.tick(None, clock[0])
    return s, told, kept, said, clock[0] - 1000


def test_everyone_learns_and_saves(monkeypatch):
    s, told, kept, said, took = walk(monkeypatch)
    assert s.phase == "done" and sorted(kept) == ["L", "S"] and len(told) == 2 and 90 < took < 150
    assert s.message == "Left tracker knows the room. Spare tracker knows the room."


def test_one_that_does_not_save_is_said_so(monkeypatch):
    s, told, kept, said, took = walk(monkeypatch, saves=("L",))
    assert kept == ["L"] and "Spare tracker didn't save the room." in s.message
    assert [k for _, k in told].count("S") == 2  # asked twice


def test_not_finished_before_all_looked_around(monkeypatch):
    s, told, kept, said, took = walk(monkeypatch, lazy=("S",), limit=400)
    assert s.phase == "moving" and s.progress < 0.2 and not told and "Spare tracker 10%" in s.info(0)["message"]


def test_saved_but_still_looking_is_not_called_unsaved(monkeypatch):
    monkeypatch.setattr(sweep, "KEPT", ("MAP_REUSE_OK",))  # as real trackers do it: MAP_EXIST first, recognised later
    monkeypatch.setattr(sweep, "WRITTEN", ("MAP_REUSE_OK", "MAP_SAVE_OK", "MAP_EXIST"))
    s, told, kept, said, took = walk(monkeypatch)
    assert s.phase == "done" and sorted(kept) == ["L", "S"] and len(told) == 2 and "didn't" not in s.message
    assert any("lie down" in t for t in said) and any("stop for a moment" in t for t in said)


import pytest  # noqa: E402


@pytest.mark.parametrize("how, back", [(lambda t: 0.25 * t * t, 4), (lambda t: 1.2 * t, 4), (lambda t: 1.2 * t, 2)])
def test_a_tracker_that_flies_off_leaves_no_trail(monkeypatch, how, back):
    clock = [1000.0]
    monkeypatch.setattr(sweep.time, "time", lambda: clock[0])
    snap = {}
    s = sweep.Sweep(NS(snapshot=lambda: snap, map_state=lambda i: "MAP_REBUILT"), str, lambda i: None, lambda t: None, None, lambda k: None)
    for n in range(int(50 / 0.05)):
        clock[0] += 0.05
        t = n * 0.05
        x, status = 0.6 * np.sin(t * 0.3), 2
        if 25 < t <= 40:  # slowly at first, then faster and faster
            x = 0.6 * np.sin(25 * 0.3) + how(t - 25)
        if t > 40:
            x, status = 0.0, back if t < 42 else 2
        snap["L"] = NS(slot=0, t=clock[0], status=status, quat_wxyz=np.array([1.0, 0, 0, 0]), position=np.array([x, 1.0, 0.2]))
        s.tick(None, clock[0])
    assert max(c[0] for c in s.got["L"]["spots"]) <= 3 and s.got["L"]["spots"]


def test_a_hopeless_one_starts_again(monkeypatch):
    clock, fresh = [1000.0], []
    monkeypatch.setattr(sweep.time, "time", lambda: clock[0])
    snap = {}
    s = sweep.Sweep(NS(snapshot=lambda: snap, map_state=lambda i: "MAP_REBUILT"), str, lambda i: None, lambda t: None, None,
                    lambda k: None, fresh.append)
    for n in range(int(60 / 0.05)):
        clock[0] += 0.05
        snap["L"] = NS(slot=0, t=clock[0], status=4, quat_wxyz=np.array([1.0, 0, 0, 0]), position=np.zeros(3))
        s.tick(None, clock[0])
    assert fresh == ["L"]


def test_one_that_still_makes_its_map_is_left_alone(monkeypatch):
    clock, fresh = [1000.0], []
    monkeypatch.setattr(sweep.time, "time", lambda: clock[0])
    snap = {}
    s = sweep.Sweep(NS(snapshot=lambda: snap, map_state=lambda i: "MAP_REBUILD_WAIT_FOR_STATIC"), str, lambda i: None,
                    lambda t: None, None, lambda k: None, fresh.append)
    for n in range(int(90 / 0.05)):
        clock[0] += 0.05
        found = clock[0] > 1030
        snap["L"] = NS(slot=0, t=clock[0], status=2 if found else 3, quat_wxyz=np.array([1.0, 0, 0, 0]), position=np.zeros(3))
        s.tick(None, clock[0])
        if clock[0] < 1030:
            assert s.phase == "waiting"
    assert not fresh and s.phase == "moving"


@pytest.mark.parametrize("other", ["lies there", "goes off"])
def test_one_at_a_time(monkeypatch, other):
    clock, kept = [1000.0], []
    monkeypatch.setattr(sweep.time, "time", lambda: clock[0])
    state = ["MAP_REBUILT", "MAP_REBUILT"]
    snap = {}
    s = sweep.Sweep(NS(snapshot=lambda: dict(snap), map_state=lambda i: state[i]), str,
                    lambda i: state.__setitem__(i, "MAP_SAVE_OK"), lambda t: None, None, kept.append)
    while s.active and clock[0] < 1400:
        clock[0] += 0.05
        t = clock[0] - 1000
        a = t * 0.2
        snap["L"] = NS(slot=0, t=clock[0], status=2, quat_wxyz=np.array([np.cos(a / 2), 0, np.sin(a / 2), 0]),
                       position=np.array([1.3 * np.cos(t * 0.1), 1.0, 1.3 * np.sin(t * 0.1)]))
        if other == "lies there" or t < 12:
            snap["S"] = NS(slot=1, t=clock[0], status=18, quat_wxyz=np.array([1.0, 0, 0, 0]), position=np.array([0.1, 0.8, 0.1]))
        s.tick(None, clock[0])
    assert s.phase == "done" and "L" in kept and clock[0] < 1200


def test_asks_to_go_slower_when_a_tracker_says_so(monkeypatch):
    assert "Keep turning it slowly." not in walk(monkeypatch)[3]
    assert walk(monkeypatch, turned=40.0)[3].count("Keep turning it slowly.") == 1


def bed(monkeypatch, lost=(), jump=None, ceiling=True, turn=0.25, limit=1500):
    """One tracker carried for all: walk, then the bed. lost: (from, to) seconds after the bed step began."""
    clock, said, logs = [1000.0], [], []
    monkeypatch.setattr(sweep.time, "time", lambda: clock[0])
    state, snap = ["MAP_REBUILT"], {}
    s = sweep.Sweep(NS(snapshot=lambda: dict(snap), map_state=lambda i: state[0], comms=lambda: NS(fast={})), lambda k: "Left tracker",
                    lambda i: state.__setitem__(0, "MAP_SAVE_OK"), logs.append, NS(say=lambda t, **k: said.append(t)), lambda k: None, only="L")
    while s.active and clock[0] < 1000 + limit:
        clock[0] += 0.05
        t = clock[0] - 1000
        since = clock[0] - s.resting if s.resting else -1.0
        a = t * (0.2 if s.resting is None else turn)
        q = np.array([np.cos(a / 2), 0, np.sin(a / 2), 0])
        if s.resting and s.part == 1 and ceiling and (t % 20) > 12:  # pointed up: about the tracker's own x
            u, v = np.cos(0.6), np.sin(0.6)
            q = np.array([q[0] * u, q[0] * v, q[2] * u, -q[2] * v])
        p = np.array([1.3 * np.cos(t * 0.1), 1.0, 1.3 * np.sin(t * 0.1)]) if s.resting is None else np.array([1.0, 0.7, 1.0])
        if jump and abs(since - jump) < 0.03:
            p = p + 3.0
        away = any(x < since < y for x, y in lost)
        snap["L"] = NS(slot=0, t=clock[0], status=4 if away else 2, quat_wxyz=q, position=p)
        s.tick(None, clock[0])
        s.info(clock[0])
    return s, said, logs, clock[0] - 1000


def test_the_bed_has_two_parts_and_the_walk_is_kept(monkeypatch):
    s, said, logs, took = bed(monkeypatch)
    low, lying = [said.index(x[0]) for x in s.BED]
    assert s.phase == "done" and low < lying and not s.short and s.redone == 0 and took < 300, (took, said)
    assert "not fully" not in s.message
    assert sum(p[4] for p in s.path) > 90 * 3 and not s.path[0][4]  # 4 a second
    assert all(y[0] - x[0] < 0.4 for x, y in zip(s.path, s.path[1:]))


def test_lost_in_bed_starts_that_part_again(monkeypatch):
    s, said, logs, took = bed(monkeypatch, lost=[(20, 26), (70, 75)])
    assert s.phase == "done" and s.redone == 2 and not s.short
    assert said.count(s.BED[0][0]) == 2 and said.count(s.BED[1][0]) == 2 and sum("lost its place" in x for x in said) == 2
    assert not any("lost tracking" in x for x in said)  # not told twice
    quick, _, _, usual = bed(monkeypatch)
    assert took > usual + 20


def test_a_jump_in_bed_counts_as_lost(monkeypatch):
    s, said, logs, took = bed(monkeypatch, jump=15)
    assert s.phase == "done" and s.redone >= 1


def test_a_short_loss_does_not(monkeypatch):
    assert bed(monkeypatch, lost=[(20, 21)])[0].redone == 0


def test_a_bed_that_was_not_looked_around_is_said_so(monkeypatch):
    s, said, logs, took = bed(monkeypatch, turn=0.0)
    assert s.phase == "done" and s.short and "not fully seen" in s.message and "Turn it further around, slowly." in said
    s, said, logs, took = bed(monkeypatch, ceiling=False)
    assert s.short and "Point it at the ceiling too." in said


def test_always_lost_in_bed_ends_all_the_same(monkeypatch):
    s, said, logs, took = bed(monkeypatch, lost=[(5 + 20 * i, 15 + 20 * i) for i in range(60)])
    assert not s.active and s.short and took < 900
