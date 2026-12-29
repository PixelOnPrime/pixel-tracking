"""Lining up quickly: one look puts both trackers right after the headset lost
its place, and a cover known from last time needs only a glance."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fusion  # noqa: E402
import utk_bridge as ub  # noqa: E402

ROT, POS = fusion.MOUNT_ROT, fusion.MOUNT_POS
MAPS = {"AAA": (fusion.turn(np.array([0, 0.7, 0.0])), np.array([1, 0.5, 0.0])),
        "BBB": (fusion.turn(np.array([0, -1.9, 0.0])), np.array([-0.4, 0.9, 1.1]))}
COVER = {"AAA": "marker6", "BBB": "marker7"}


class Room:
    def __init__(self):
        self.said, self.t, self.world = [], 1000.0, (np.eye(3), np.zeros(3))
        cfg = {"per_tracker_calibration": {k: {"device": c} for k, c in COVER.items()}}
        self.c = fusion.Covers(cfg, COVER.values(), str, self.said.append, lambda: None)
        self.whole = {"AAA": 0.0, "BBB": 0.0}
        self.c.whole_since = lambda k: self.whole[k]

    def own(self, k):
        s = self.t + (0 if k == "AAA" else 3)
        return np.array([0.1 * np.sin(s), 0.05 * np.cos(2 * s), 0.1 * np.cos(s)]), fusion.turn(np.array([0.2 * np.sin(s), 0.6 * np.sin(1.3 * s), 0]))

    def true(self, k):
        p, r = self.own(k)
        a, b = MAPS[k]
        w, o = self.world
        return w @ (fusion.SCALE * (a @ p) + b) + o, w @ a @ r

    def look(self, keys, n):
        for _ in range(n):
            self.t += 0.05
            now = {k: (*self.own(k), True) for k in COVER}
            for k in keys:
                p, r = self.true(k)
                self.c.sight(COVER[k], self.t, r @ ROT, p + r @ POS, now)

    def off(self, k):
        rot, pos, scale, _ = self.c.out[k]
        return float(np.linalg.norm(scale * (rot @ self.own(k)[0]) + pos - self.true(k)[0]))


def ready():
    w = Room()
    w.look(COVER, 40)
    assert max(w.off(k) for k in COVER) < 0.01
    w.t += 20
    w.world = (fusion.turn(np.array([0, 0.5, 0.0])), np.array([0.8, 0.1, -0.7]))
    return w


def test_a_glance_is_enough_for_a_known_cover():
    w = Room()
    w.look(["AAA"], 7)
    assert "AAA" in w.c.on and w.off("AAA") < 0.02


def test_one_look_puts_both_right():
    w = ready()
    assert w.off("BBB") > 0.5
    w.look(["AAA"], 8)
    assert w.off("AAA") < 0.02 and w.off("BBB") < 0.03, w.said


def test_the_other_stays_when_it_was_the_tracker_that_got_lost():
    w = ready()
    w.whole["AAA"] = w.t - 5
    before = w.c.out["BBB"]
    w.look(["AAA"], 8)
    assert w.off("AAA") < 0.02 and w.c.out["BBB"] is before


def test_the_other_stays_when_it_was_already_put_right():
    w = ready()
    w.look(["BBB"], 8)  # looked at first: this moves the first one along ...
    assert w.off("BBB") < 0.02 and w.off("AAA") < 0.03
    w.look(["AAA"], 8)  # ... and nothing is moved twice
    assert max(w.off(k) for k in COVER) < 0.03


def test_when_a_tracker_lost_its_own_place():
    h = ub.TrackHistory()
    q = np.array([1.0, 0, 0, 0])

    def pose(t, x, status=2):
        h.add(ub.PoseSample("A", 0, status, np.array([x, 0, 0.0]), q, t))

    for i in range(100):
        pose(10 + i / 100, i * 0.005)
    assert h.whole_since("A") == 10
    pose(11.0, 0.9)  # a leap
    assert h.whole_since("A") == 11.0
    pose(11.01, 0.9, status=3)
    assert h.whole_since("A") == 11.01
    pose(12.0, 0.9)  # and back after a gap
    assert h.whole_since("A") == 12.0
    assert h.whole_since("never seen") > 1e12
