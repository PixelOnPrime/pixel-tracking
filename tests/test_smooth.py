"""No stutter: even steps between the poses, nothing frozen when a pose is lost, soft corrections,
and hands that go along when the headset finds its place again."""
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calib  # noqa: E402
import fusion  # noqa: E402
import utk_bridge as ub  # noqa: E402

K = "FA0000000001"


class Hand:
    """Poses at 125 a second in, what the headset shows at 72 a second out."""

    def __init__(self, monkeypatch, between=True):
        self.t, self.now, self.shown, self.seen = 100.0, [100.0], None, []
        monkeypatch.setattr(ub.time, "time", lambda: self.now[0])
        cal = calib.Calibration(device="marker7", latency_ms=0.0).to_dict()
        self.snd = ub.VmtSender({"osc_host": "127.0.0.1", "osc_port": 9, "vmt_device_type": 7, "vmt_first_index": 20, "trackers": {K: 20},
                                 "roles": {}, "per_tracker_calibration": {K: cal}, "smoothing": "medium"})
        self.snd.client = SimpleNamespace(send_message=lambda path, a: setattr(self, "shown", np.array(a[3:6])))
        self.live = (np.eye(3), np.zeros(3), 1.0, 99.0)
        self.snd.covered = {K: self.live}
        self.between = between

    def run(self, seconds, path, speed, missing=lambda t: False, status=2):
        start, frame, pose, fill = self.t, self.t, self.t, self.t
        while self.t < start + seconds:
            self.t = min(frame, pose, fill)
            self.now[0] = self.t
            if self.t == pose:
                pose += 0.008
                if not missing(self.t - start):
                    s = ub.PoseSample(K, 0, status, np.array(path(self.t), float), np.array([1.0, 0, 0, 0]), self.t)
                    s.motion = (np.array(speed(self.t), float), np.zeros(4))
                    self.snd.head = (self.t, np.array([0, 1.6, 0.0]))
                    self.snd.send(s)
            elif self.t == fill:
                fill += 0.0018
                if self.between:
                    self.snd.between()
            if self.t == frame:
                frame += 1 / 72
                self.seen.append((self.t, self.shown))
        return np.array([p for _, p in self.seen if p is not None])


def swing(t):
    return [0.3 * np.sin(4 * t), 1.2, -0.4]


def swing_speed(t):
    return [1.2 * np.cos(4 * t), 0, 0]


def test_every_picture_gets_an_even_step(monkeypatch):
    jolt = {}
    for between in (False, True):
        p = Hand(monkeypatch, between).run(4, swing, swing_speed)[80:]
        jolt[between] = np.percentile(np.linalg.norm(np.diff(p, 2, axis=0), axis=1), 95) * 1000
    assert jolt[True] < 4.0 < 8 < jolt[False], jolt  # (the swing itself makes 0.9 of them)


def test_a_lost_pose_or_a_short_freeze_is_not_seen(monkeypatch):
    h = Hand(monkeypatch)
    p = h.run(4, swing, swing_speed, missing=lambda t: 0 < (t % 0.5) < 0.045)[80:]
    x = np.array([swing(t) for t, s in h.seen if s is not None])[80:]
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    fast = np.linalg.norm(np.diff(x, axis=0), axis=1) > 0.008
    assert step[fast].min() > 0.003  # never stands still while the hand moves
    assert np.percentile(np.linalg.norm(p - x, axis=1), 95) < 0.045


def test_somewhere_else_at_once_becomes_a_soft_way_there(monkeypatch):
    h, still = Hand(monkeypatch), lambda t: [0, 0, 0]
    h.run(1, lambda t: [0, 1.2, -0.4], still)
    h.seen.clear()
    h.snd.covered[K] = (np.eye(3), np.array([0.3, 0, 0]), 1.0, h.t)
    p = h.run(0.6, lambda t: [0, 1.2, -0.4], still)
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    assert step.max() < 0.07 and abs(p[-1][0] - 0.3) < 0.003 and abs(p[22][0] - 0.3) < 0.03, (step.max(), p[22], p[-1])


def test_without_its_speed_nothing_is_guessed(monkeypatch):
    h = Hand(monkeypatch)
    h.snd.cfg["motion_filter"] = False
    p = h.run(2, swing, swing_speed)
    x = np.array([swing(t) for t, s in h.seen if s is not None])
    assert np.max(np.linalg.norm(p - x, axis=1)[5:]) < 0.012


def test_hands_go_along_when_the_headset_finds_its_place(monkeypatch):
    h, still = Hand(monkeypatch), lambda t: [0, 0, 0]
    h.run(1, lambda t: [0, 1.2, -0.4], still)
    c = fusion.Covers({}, ["marker7"], str, lambda *a: None, lambda: None)
    f = c.fused[K] = fusion.Fused(scale=1.0)
    f.set(np.eye(3), np.zeros(3))
    c.out[K] = (f.rot, f.pos, 1.0, h.t)
    h.snd.covered, c.whole_since = c.out, lambda k: 0.0
    h.run(0.2, lambda t: [0, 1.2, -0.4], still)
    a = ub.AutoCalibrator.__new__(ub.AutoCalibrator)
    a.covers, a.leapt, a._trackers_at, said = c, lambda d: h.snd.head_leapt(d, c), lambda t: {}, []
    monkeypatch.setattr(ub, "log", said.append)
    head = np.array([0.0, 1.6, 0.0])
    a.head_hist = ub.deque([(h.t, np.eye(3), head)])

    def look(x):
        t = a.head_hist[-1][0] + 0.012
        a._head_leap(t, np.eye(3), np.array(x, float))
        a.head_hist.append((t, np.eye(3), np.array(x, float)))

    for i in range(20):  # a quick step to the side is no leap
        look(head + [0.02 * i, 0, 0])
    assert np.allclose(f.pos, 0) and not said
    h.seen.clear()
    look(head + [0.38 + 0.3, 0, 0.1])
    look(head + [0.38 + 0.36, 0, 0.12])
    for i in range(20):
        look(head + [0.38 + 0.36, 0, 0.12])
    p = h.run(0.2, lambda t: [0, 1.2, -0.4], still)
    assert np.allclose(p, np.array([0.36, 1.2, -0.28]), atol=0.002), p[:3]  # at once, and it stays
    assert len(said) == 1 and "found its place" in said[0]


def test_after_the_headset_was_lost_the_old_place_fits_again():
    c = fusion.Covers({}, ["marker7"], str, lambda *a: None, lambda: None)
    f = c.fused[K] = fusion.Fused(scale=1.0)
    c.whole_since = lambda k: 0.0
    raw, good = {K: np.array([0.1, 1.0, -0.3])}, np.array([0.5, 0, 0.2])
    f.set(np.eye(3), good + [0.6, 0, 0])
    c.home[K] = (np.eye(3), good, 50.0)
    c.head_leapt(np.array([-0.52, 0, 0.03]))
    assert c.back_home(60.0, raw) == [K] and np.allclose(f.pos, good)
    f.set(np.eye(3), good + [0.6, 0, 0])  # but not when the tracker lost its own place meanwhile
    c.home[K], c.whole_since = (np.eye(3), good, 50.0), lambda k: 55.0
    c.head_leapt(np.array([-0.52, 0, 0.03]))
    assert c.back_home(60.0, raw) == [] and np.linalg.norm(f.pos - good) > 0.05


def test_the_dongle_is_asked_one_question_at_a_time(monkeypatch):
    hid = types.ModuleType("hid")
    hid.device = object
    monkeypatch.setitem(sys.modules, "hid", hid)
    try:
        from pyvut import tracker_core as tc
    except ImportError:  # (the rest of the package isn't here)
        import pytest

        pytest.skip("no pyvut")
    d = tc.DongleHID.__new__(tc.DongleHID)
    d.tick_periodic, d.questions, d.current_host_id, asked = 0, [], 1, []
    d.pair_if_alone = d.parse_tracker_incoming = lambda *a: None
    d.is_client_connected = lambda i: i in (1, 4)
    d.ack_lambda_ask_status = lambda i, key: asked.append((n, i, key))
    d.device_hid1 = SimpleNamespace(read=lambda size: bytes([tc.DRESP_TRACKER_INCOMING] + [0] * 63))
    for n in range(2002):
        d.do_loop()
    when = [a[0] for a in asked]
    assert len(asked) == 10 and len({a[1:] for a in asked}) == 10 and min(np.diff(when)) >= 25, asked
