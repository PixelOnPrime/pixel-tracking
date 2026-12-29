"""No controller at all: a tracker with a marker on it, seen by the headset
now and then, calibrates itself and stays lined up while walking away."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utk_bridge as ub
import test_continuous as tc
from test_continuous import EYES, HAND, Mount, R_F, axis_angle, device_error_mm, head, steam, wave


class World:
    def __init__(self, seed=1):
        self.rng = np.random.default_rng(seed)
        self.cfg = {"per_tracker_calibration": {}, "roles": {}}
        self.m = Mount(40.0, [0.5, -0.2, 1.0], axis_angle([0, 0, 1], 90.0), [0.0, -0.04, 0.06])
        self.t = 5000.0
        self.queue = []
        vr = SimpleNamespace(find_controller=lambda n: 0 if n == "hmd" else 1 / 0,
                             poses=lambda idx: {0: self.hmd} if 0 in idx else {})
        src = SimpleNamespace(snapshot=lambda: {})
        self.auto = ub.AutoCalibrator(src, self.cfg, SimpleNamespace(get=lambda n: vr, close=lambda: None))
        self.auto.markers = SimpleNamespace(take=self.take)
        self.cont = ub.ContinuousCalibrator(self.cfg, self.auto, self.auto.history)
        self.auto.cont = self.cont

    def take(self):
        q, self.queue = self.queue, []
        return q

    def run(self, seconds, where, visible=lambda t: True):
        for i in range(int(seconds * 100)):
            self.t += 0.01
            t, c = self.t, where(self.t)
            rh, ph = head(t, c + EYES)
            self.hmd = (R_F @ rh, steam(ph))
            r, p = self.at = wave(t, c + EYES + HAND)
            p_map, q_map = self.m.tracker_raw(r, p)
            self.auto.history.add(ub.PoseSample("T", 0, 2, p_map + self.rng.normal(0, .001, 3), q_map, t + 0.03))
            if i % 4 == 0 and visible(t):  # what the cameras see, 40 ms late, 2-5 mm and 2 deg wrong
                rm, pm = self.m.device_steam(r, p)
                rel_r, rel_p = self.hmd[0].T @ rm, self.hmd[0].T @ (pm - self.hmd[1])
                rel_p = rel_p * (1 + self.rng.normal(0, .006)) + self.rng.normal(0, .001, 3)
                jitter = ub.calib.quat_wxyz_to_matrix(np.r_[1, self.rng.normal(0, np.radians(1), 3)])
                self.queue.append((t, SimpleNamespace(id=1, err_px=.2, cams=2, corners=None, sure=self.rng.random() > .15, rot=rel_r @ jitter, pos=rel_p)))
            if i % 5 == 0:
                self.auto.tick(t)
                self.cont.tick(t)

    def error(self):
        return device_error_mm(self.cfg, "T", self.m, *self.at)


def test_marker_alone_calibrates_and_follows():
    w = World()
    w.run(16, lambda t: np.zeros(3))
    assert w.cfg["per_tracker_calibration"]["T"]["device"] == "marker1"
    near = w.error()
    assert near < 12, near
    t0 = w.t
    # walk 2 m away, the marker only seen for 2 s out of every 5
    w.run(12, lambda t: np.array([min(2.0, 0.35 * (t - t0)), 0, 0]), lambda t: t % 5 < 2.0)
    worst = []
    for _ in range(20):
        w.run(.5, lambda t: np.array([2.0, 0, 0]), lambda t: t % 5 < 2.0)
        worst.append(w.error())
    print(near, np.median(worst), max(worst))
    assert max(worst) < 20, worst


def test_recording_holds_the_numbers(tmp_path):
    import json

    import record

    w = World()
    w.auto.recorder = record.Recorder(tmp_path)
    w.run(3, lambda t: np.zeros(3))
    w.auto.recorder.f.flush()
    rows = [json.loads(x) for x in open(tmp_path / "qr_record.jsonl")]
    assert "started" in rows[0] and not w.auto.recorder.broken
    assert sum(len(r.get("qr", ())) for r in rows) > 60 and all("hmd" in r["dev"] for r in rows[2:])


if __name__ == "__main__":
    test_marker_alone_calibrates_and_follows()
