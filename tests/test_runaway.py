"""A tracker that flies away is held next to the player; one lying on a table is not."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calib  # noqa: E402
import utk_bridge as ub  # noqa: E402


def make(monkeypatch):
    k = "FA0000000001"
    cal = calib.Calibration(device="right", latency_ms=0.0).to_dict()
    cfg = {"osc_host": "127.0.0.1", "osc_port": 9, "vmt_device_type": 7, "vmt_first_index": 20,
           "motion_filter": False, "trackers": {k: 20}, "roles": {}, "per_tracker_calibration": {k: cal}}
    snd = ub.VmtSender(cfg)
    out = []
    snd.client = SimpleNamespace(send_message=lambda path, a: out.append(np.array(a[3:6])))
    clock = [100.0]
    monkeypatch.setattr(ub.time, "time", lambda: clock[0])

    def step(pos, head):
        clock[0] += 0.01
        snd.head = (clock[0], np.array(head, dtype=float))
        snd.send(ub.PoseSample(k, 0, 2, np.array(pos, dtype=float), np.array([1.0, 0, 0, 0]), clock[0]))
        return out[-1]
    step.clock = clock
    return snd, step


def test_flying_away_is_held_and_released(monkeypatch):
    snd, step = make(monkeypatch)
    for _ in range(50):
        step([0.3, 1.2, -0.3], [0, 1.6, 0])
    for i in range(600):  # flies off at 1.5 m/s
        got = step([0.3 + 0.015 * i, 1.2, -0.3], [0, 1.6, 0])
        assert np.linalg.norm(got - [0, 1.6, 0]) < 1.75
    assert snd.runaway
    assert np.linalg.norm(step([9, 1.2, 0], [1, 1.6, 0]) - [1, 1.6, 0]) < 1.4  # moves along with you
    for _ in range(80):  # it glides back
        got = step([0.3, 1.2, -0.3], [0, 1.6, 0])
    assert np.linalg.norm(got - [0.3, 1.2, -0.3]) < 0.005
    assert not snd.runaway


def test_lying_on_a_table_stays_there(monkeypatch):
    snd, step = make(monkeypatch)
    for i in range(400):  # you walk 4 m away from it
        got = step([0.3, 0.8, -0.3], [-0.01 * i, 1.6, 0])
    assert np.allclose(got, [0.3, 0.8, -0.3]) and not snd.runaway


def test_drifting_off_just_after_it_was_lost_is_stopped_early(monkeypatch):
    snd, step = make(monkeypatch)
    for _ in range(300):
        step([0.3, 1.2, -0.3], [0, 1.6, 0])
    k = "FA0000000001"
    for _ in range(50):
        snd.send(ub.PoseSample(k, 0, 4, np.array([0.3, 1.2, -0.3]), np.array([1.0, 0, 0, 0]), ub.time.time()))
        step.clock[0] += 0.01
    x, v, far = -0.2, 0.2, 0.0
    for _ in range(250):  # found again elsewhere, and off it goes, faster and faster
        v += 0.012
        x -= v * 0.01
        far = max(far, np.linalg.norm(step([x, 1.2, 0.0], [0, 1.6, 0]) - [0, 1.6, 0]))
    assert snd.runaway and far < 1.0


def test_fast_play_is_never_held(monkeypatch):
    snd, step = make(monkeypatch)
    for i in range(1500):  # 0.9 m to and fro, up to 3.5 m/s
        got = step([0.45 * np.sin(i * 0.078), 1.2, -0.4], [0, 1.6, 0])
        assert not snd.runaway
    assert np.linalg.norm(got - [0.45 * np.sin(1499 * 0.078), 1.2, -0.4]) < 0.01


def test_fast_move_right_after_its_cover_was_seen_is_not_held(monkeypatch):
    """The hand moves while the headset sees its cover, then goes on fast out of sight: no leap, nothing to hold."""
    snd, step = make(monkeypatch)
    k = "FA0000000001"
    snd.covered = {k: (np.eye(3), np.zeros(3), 1.0, 100.0)}
    for i in range(100):  # out of sight for a moment
        step([0.3, 1.2, -0.3], [0, 1.6, 0])
    x = 0.3
    for i in range(100):  # seen all the time, over to the other side
        x -= 0.006
        snd.covered[k] = (np.eye(3), np.zeros(3), 1.0, step.clock[0])
        step([x, 1.2, -0.3], [0, 1.6, 0])
    for i in range(200):  # out of sight, and then fast
        x += 0.012 if 40 < i < 100 else 0.0
        got = step([x, 1.2, -0.3], [0, 1.6, 0])
        assert not snd.runaway
    assert np.linalg.norm(got - [x, 1.2, -0.3]) < 0.02


def test_a_held_hand_goes_to_its_cover_as_soon_as_a_camera_sees_it(monkeypatch):
    """Its tracker is still lost, and it is held next to you. A camera sees the cover: that is where the hand is."""
    snd, step = make(monkeypatch)
    k = "FA0000000001"
    snd.covered = {k: (np.eye(3), np.zeros(3), 1.0, 100.0)}
    snd.cfg["per_tracker_calibration"][k]["device"] = "marker7"
    for i in range(300):
        step([0.3, 1.2, -0.3], [0, 1.6, 0])
    for i in range(300):  # flies off
        step([0.3 + 0.02 * i, 1.2, -0.3], [0, 1.6, 0])
    assert snd.runaway
    real, way = np.array([-0.35, 1.4, -0.35]), []
    by = snd.follow[k] = ub.fusion.Follow()
    for i in range(60):  # (still flying)
        if i % 4 == 0:
            by.see(step.clock[0], real)
            snd.covered[k] = (np.eye(3), np.zeros(3), 1.0, step.clock[0])
        way.append(step([6.3 + 0.02 * i, 1.2, -0.3], [0, 1.6, 0]))
    assert not snd.runaway and np.linalg.norm(way[-1] - real) < 0.01, way[-1]
    assert np.linalg.norm(np.diff(way, axis=0), axis=1).max() < 0.12  # it glides over
    for i in range(100):  # out of sight again, and it is still flying: next to you again, not metres away
        got = step([7.5 + 0.02 * i, 1.2, -0.3], [0, 1.6, 0])
    assert np.linalg.norm(got - [0, 1.6, 0]) < 1.3
