"""Auto-calibration: a tracker held rigidly against the right controller gets
calibrated by itself; a tracker that is not attached to anything never does."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calib  # noqa: E402
import utk_bridge as ub  # noqa: E402
from test_calib import axis_angle, random_rotation  # noqa: E402


class FakeVR:
    def __init__(self, world):
        self.world = world

    def find_controller(self, name):
        return {"right": 1, "left": 2, "hmd": 0}[name]

    def poses(self, indices):
        out = {}
        for i in indices:
            p = self.world.device_pose(i)
            if p is not None:
                out[i] = p
        return out

    def quit_requested(self):
        return False

    def close(self):
        pass


class FakeSource:
    def __init__(self, world):
        self.world = world

    def snapshot(self):
        return self.world.trackers()


class World:
    """Right controller waves around; tracker A is taped to it, tracker B lies on a desk
    and tracker C is on a body part that moves on its own."""

    def __init__(self, rng):
        self.t = 0.0
        self.r_t, self.t_t = axis_angle([0, 1, 0], 0.7), np.array([0.3, -0.1, 1.2])  # map -> SteamVR
        self.r_x, self.p_x = random_rotation(rng), np.array([0.02, -0.03, 0.04])     # tracker -> controller
        self.rng = rng

    def _ctrl(self):
        s = self.t * 0.9
        r = (axis_angle([1, 0, 0], 1.1 * np.sin(3 * s)) @ axis_angle([0, 1, 0], 1.4 * np.sin(2 * s + 1))
             @ axis_angle([0, 0, 1], 0.9 * np.sin(5 * s + 2)))
        p = np.array([0.4 * np.sin(s), 1.2 + 0.2 * np.sin(2 * s), 0.3 * np.cos(3 * s)])
        return r, p

    def device_pose(self, idx):
        if idx == 1:
            r_b, p_b = self._ctrl()
            r_a = self.r_t @ r_b @ self.r_x
            p_a = self.r_t @ (p_b + r_b @ self.p_x) + self.t_t
            return r_a, p_a + self.rng.normal(size=3) * 0.001
        if idx == 0:
            return np.eye(3), np.array([0.0, 1.7, 0.0])  # headset standing still
        return None

    def trackers(self):
        r_b, p_b = self._ctrl()
        q = calib.matrix_to_quat_wxyz(r_b)
        s = self.t
        r_c = axis_angle([0, 1, 0], 0.8 * np.sin(1.3 * s)) @ axis_angle([1, 0, 0], 0.6 * np.sin(0.7 * s))
        p_c = np.array([0.3 * np.cos(0.5 * s), 0.9, 0.4 * np.sin(0.8 * s)])
        return {
            "A#1": ub.PoseSample("A#1", 1, 2, p_b.copy(), q, self.t),
            "B#2": ub.PoseSample("B#2", 2, 2, np.array([0.5, 0.8, 0.1]), np.array([1.0, 0, 0, 0]), self.t),
            "C#3": ub.PoseSample("C#3", 3, 2, p_c, calib.matrix_to_quat_wxyz(r_c), self.t),
        }


def test_autocal(monkeypatch):
    monkeypatch.setattr(ub, "save_config", lambda cfg: None)
    rng = np.random.default_rng(3)
    world = World(rng)
    cfg = {"calibration": None, "per_tracker_calibration": {}}
    link = ub.VRLink(cfg, make_vr=lambda: FakeVR(world), register_autostart=False)
    auto = ub.AutoCalibrator(FakeSource(world), cfg, link)
    for k in range(int(12 * 50)):  # 12 s at the 50 Hz loop rate
        world.t = k / 50.0
        auto.tick(now=world.t)
    per = cfg["per_tracker_calibration"]
    assert "A#1" in per, per.keys()
    assert "B#2" not in per and "C#3" not in per, per.keys()
    cal = calib.Calibration.from_dict(per["A#1"])
    # the calibrated tracker must land where the controller says it is
    r_b, p_b = world._ctrl()
    pos, _ = cal.apply(p_b, calib.matrix_to_quat_wxyz(r_b))
    truth = world.r_t @ p_b + world.t_t
    err_mm = np.linalg.norm(pos - truth) * 1000
    print(f"auto: {cal.pos_error_mm:.2f} mm fit, {err_mm:.2f} mm true error")
    assert err_mm < 10


def test_manual_job(monkeypatch):
    """The button calibration (CalibrationJob) finishes on its own and saves."""
    monkeypatch.setattr(ub, "save_config", lambda cfg: None)
    world = World(np.random.default_rng(5))
    cfg = {"calibration": None, "per_tracker_calibration": {}}
    vr = FakeVR(world)
    vr.pose = lambda idx: vr.poses([idx]).get(idx)
    job = ub.CalibrationJob(FakeSource(world), cfg, "right", seconds=10, countdown=2)
    k = 0
    while job.active and k < 50 * 20:
        world.t = k / 50.0
        monkeypatch.setattr(ub.time, "time", lambda t=world.t: t)
        job.tick(vr, world.t)
        k += 1
    print(job.phase, job.message)
    assert job.phase == "done"
    assert "A#1" in cfg["per_tracker_calibration"]


def test_autocal_latency(monkeypatch):
    """Tracker poses arriving 40 ms late: calibration finds the delay and stays accurate."""
    monkeypatch.setattr(ub, "save_config", lambda cfg: None)
    world = World(np.random.default_rng(9))
    lag = 0.04
    cfg = {"calibration": None, "per_tracker_calibration": {}}
    link = ub.VRLink(cfg, make_vr=lambda: FakeVR(world), register_autostart=False)
    hist = ub.TrackHistory()

    class LateSource:
        latest = {}

        def snapshot(self):
            return dict(self.latest)

    src = LateSource()
    auto = ub.AutoCalibrator(src, cfg, link, history=hist)
    for k in range(int(14 * 125)):
        now = k / 125.0
        world.t = now - lag  # what the tracker reports now happened 40 ms ago
        s = world.trackers()["A#1"]
        s = ub.PoseSample("A#1", 1, 2, s.position, s.quat_wxyz, now)
        src.latest = {"A#1": s}
        hist.add(s)
        world.t = now  # SteamVR's controller pose is current
        auto.tick(now=now)
    d = cfg["per_tracker_calibration"].get("A#1")
    assert d is not None
    print(f"\n  measured latency {d['latency_ms']} ms, fit {d['pos_error_mm']} mm")
    assert abs(d["latency_ms"] - 40) <= 10
    assert d["pos_error_mm"] < 5


def test_manual_job_latency(monkeypatch):
    """Button calibration with tracker poses arriving 50 ms late."""
    monkeypatch.setattr(ub, "save_config", lambda cfg: None)
    world = World(np.random.default_rng(4))
    lag = 0.05
    cfg = {"calibration": None, "per_tracker_calibration": {}}
    hist = ub.TrackHistory()

    class LateSource:
        latest = {}

        def snapshot(self):
            return dict(self.latest)

    src = LateSource()
    vr = FakeVR(world)
    vr.pose = lambda idx: vr.poses([idx]).get(idx)
    job = ub.CalibrationJob(src, cfg, "right", seconds=10, countdown=1, history=hist)
    k = 0
    while job.active and k < 125 * 20:
        now = k / 125.0
        world.t = now - lag
        s = world.trackers()["A#1"]
        s = ub.PoseSample("A#1", 1, 2, s.position, s.quat_wxyz, now)
        src.latest = {"A#1": s}
        hist.add(s)
        world.t = now
        job.tick(vr, now)
        k += 1
    d = cfg["per_tracker_calibration"].get("A#1")
    print(f"\n  {job.phase}: latency {d and d['latency_ms']} ms, fit {d and d['pos_error_mm']} mm")
    assert job.phase == "done" and abs(d["latency_ms"] - 50) <= 10 and d["pos_error_mm"] < 5


def test_drift_watchdog(monkeypatch):
    """The tracker's map slowly slides 3 cm against SteamVR: the saved calibration
    is noticed to be off and replaced, without the user doing anything special."""
    monkeypatch.setattr(ub, "save_config", lambda cfg: None)
    world = World(np.random.default_rng(21))
    cfg = {"calibration": None, "per_tracker_calibration": {}}
    link = ub.VRLink(cfg, make_vr=lambda: FakeVR(world), register_autostart=False)
    auto = ub.AutoCalibrator(FakeSource(world), cfg, link)
    for k in range(int(12 * 50)):
        world.t = k / 50.0
        auto.tick(now=world.t)
    first = dict(cfg["per_tracker_calibration"]["A#1"])
    world.t_t = world.t_t + np.array([0.03, 0.0, 0.0])  # drift
    for k in range(int(12 * 50), int(30 * 50)):
        world.t = k / 50.0
        auto.tick(now=world.t)
    now_cal = cfg["per_tracker_calibration"]["A#1"]
    shift = np.linalg.norm(np.array(now_cal["translation"]) - np.array(first["translation"])) * 1000
    print(f"\n  calibration moved {shift:.0f} mm to follow the drift")
    assert 20 < shift < 40
