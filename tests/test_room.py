"""Room memory: ride on the controller through the room once, then take the
tracker off. Two maps that differ in scale AND are bent (as real ones are)."""

import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calib  # noqa: E402
import utk_bridge as ub  # noqa: E402
from roommap import RoomMap  # noqa: E402
from test_calib import axis_angle  # noqa: E402

K = "FA0000000001"
EYES = np.array([0.0, 1.6, 0.0])


def bent(p):
    """Real place -> where SteamVR says it is: 6% bigger and up to ~8 cm bent."""
    return 1.06 * p + 0.05 * np.array([np.sin(1.3 * p[2]), 0.3 * np.sin(p[0]), np.sin(1.1 * p[0] + 0.5)])


def test_walk_the_room_then_take_it_off(monkeypatch):
    monkeypatch.setattr(ub, "log", lambda *a: print(*a))
    monkeypatch.setattr(ub, "mark_dirty", lambda: None)
    rng = np.random.default_rng(3)
    r_m, t_m = axis_angle([0, 1, 0], 0.7), np.array([0.4, -0.2, 1.0])
    r_x, x = axis_angle([0, 0, 1], 1.5), np.array([0.02, -0.04, 0.05])
    start = np.array([0.0, 1.2, -0.4])
    rot = r_m.T
    cal = calib.Calibration(rotation=rot, translation=bent(start) - rot @ (r_m @ start + t_m), x_rotation=r_x,
                            x_offset=x, device="right", latency_ms=0.0)
    cfg = {"osc_host": "127.0.0.1", "osc_port": 9, "vmt_device_type": 7, "vmt_first_index": 20,
           "motion_filter": False, "trackers": {K: 20}, "roles": {},
           "per_tracker_calibration": {K: cal.to_dict()}}
    out = []
    snd = ub.VmtSender(cfg)
    snd.client = SimpleNamespace(send_message=lambda path, a: out.append(np.array(a[3:6])))
    hist = ub.TrackHistory()
    auto = SimpleNamespace(dev_hist={"right": deque(), "left": deque(), "hmd": deque()})
    cont = ub.ContinuousCalibrator(cfg, auto, hist)
    snd.room_for = cont.room_for
    clock = [1000.0]
    monkeypatch.setattr(ub.time, "time", lambda: clock[0])

    def body(t):  # around the edge of a 3 x 3 m room, in and out
        a = 0.12 * t
        return (1.3 + 0.35 * np.sin(0.31 * t)) * np.array([np.sin(a), 0, np.cos(a)])

    def step(on_controller):
        clock[0] += 1 / 90
        t = clock[0] - 1000.0
        here = body(t)
        r = axis_angle([0, 1, 0], 0.5 * np.sin(1.1 * t)) @ axis_angle([1, 0, 0], 0.3 * np.sin(0.8 * t))
        p = here + np.array([0.2, 1.2, -0.4]) + 0.15 * np.array([np.sin(0.9 * t), np.sin(1.3 * t), np.cos(0.7 * t)])
        s = ub.PoseSample(K, 0, 2, r_m @ p + t_m + rng.normal(0, 0.002, 3), calib.matrix_to_quat_wxyz(r_m @ r), clock[0])
        hist.add(s)
        step.n += 1
        if step.n % 4 == 0:
            auto.dev_hist["hmd"].append((clock[0], np.eye(3), bent(here + EYES)))
            pc = bent(p) + r @ x
            auto.dev_hist["right"].append((clock[0], r @ r_x, pc if on_controller else bent(here + [0.3, 1.0, -0.3])))
            for d in auto.dev_hist.values():
                while d and d[0][0] < clock[0] - 5:
                    d.popleft()
            cont.tick(clock[0])
        snd.send(s)
        return float(np.linalg.norm(out[-1] - bent(p))) * 1000.0
    step.n = 0

    on = [step(True) for _ in range(90 * 110)]
    room = cont.rooms[K]
    frozen = ub.effective_calibration(cfg, K)
    off = [step(False) for _ in range(90 * 55)]
    cont.cfg["room_memory"] = False
    cfg["per_tracker_calibration"][K] = frozen
    without = [step(False) for _ in range(90 * 55)]
    print(f"on the controller {np.median(on[900:]):.0f} mm; off it, with room memory {np.median(off[270:]):.0f} mm "
          f"(95%: {np.percentile(off[270:], 95):.0f}), without {np.median(without[270:]):.0f} mm "
          f"(95%: {np.percentile(without[270:], 95):.0f}); {len(room.cells)} spots")
    assert np.median(off[270:]) < 20 and np.percentile(off[270:], 95) < 45
    assert np.median(without[270:]) > 60
    again = RoomMap(__import__("json").loads(__import__("json").dumps(room.to_dict())))  # survives saving
    q = r_m @ np.array([0.5, 1.2, 0.8]) + t_m
    assert np.allclose(again.at(q)[2], room.at(q)[2], atol=2e-3)


def test_new_tracker_map_is_noticed():
    room = RoomMap()
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1.5, 1.5, (60, 3))
    for p in pts:
        room.add(p, p + 0.1, np.eye(3), 1)
    assert room.ready()
    said = [room.add(p, p + [2.0, 0, 0], np.eye(3), 2) for p in pts[:12]]
    assert "reset" in said and len(room.cells) <= 3


def test_room_comes_back_after_a_restart():
    """The headset counts from another starting point: a few spots bring all of them back."""
    rng = np.random.default_rng(1)
    pts = rng.uniform([-1.5, 0.8, -1.5], [1.5, 1.6, 1.5], (300, 3))
    room = RoomMap()
    for p in pts:
        room.add(p, bent(p), np.eye(3), 1)
    for yaw, shift in ((2.0, [0.7, 0.05, -0.4]), (0.08, [0.13, 0.0, 0.1])):
        room = RoomMap(room.to_dict())
        g, said = axis_angle([0, 1, 0], yaw), []
        for i in range(60):  # one corner, about a square metre
            p = np.array([1.0, 1.2, 1.0]) + rng.uniform(-0.45, 0.45, 3)
            said.append(room.add(p, g @ bent(p) + shift, g @ axis_angle([1, 0, 0], rng.normal(0, 0.02)), 1))
        assert "recovered" in said, said
        room = RoomMap(room.to_dict())  # saved and loaded half-way
        room.add(p, g @ bent(p) + shift, g, 1)
        assert room.ready()
        off = []
        for p in pts:
            r, s, t = room.at(p)
            off.append(np.linalg.norm(s * (r @ p) + t - (g @ bent(p) + shift)) * 1000)
        print(np.median(off), np.max(off))
        assert np.median(off) < 25 and np.percentile(off, 95) < 60
        for p in pts:  # walking everywhere settles it into one memory again
            room.add(p, g @ bent(p) + shift, g, 1)
        assert room.old is None
        back = RoomMap()
        for p in pts:
            back.add(p, bent(p), np.eye(3), 1)
        room = back
