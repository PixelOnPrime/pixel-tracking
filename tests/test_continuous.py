"""Continuous calibration.

The headset's room and each tracker's room map differ a little in scale and
direction, so a calibration made in one spot is off a few cm two metres
away. These tests build exactly that world and check that continuous
calibration brings the trackers back in line where the player is now:

1. a tracker strapped to a controller (corrected against the controller),
2. a tracker standing in for a controller (no controller pose to compare
   with), corrected through a tracker on the headset,
3. a tracker whose room map was rebuilt lines itself up again.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calib  # noqa: E402
import utk_bridge as ub  # noqa: E402
import test_calib  # noqa: E402

ub.log = lambda *a, **k: None
ub.mark_dirty = lambda: None

def axis_angle(axis, degrees):
    return test_calib.axis_angle(axis, np.radians(degrees))


SCALE = 1.03  # SteamVR metres per real metre (headset's map is 3% too big)
R_F = axis_angle([0, 1, 0], 1.2)  # and turned 1.2 degrees
T_F = np.array([0.2, 0.0, -0.1])


def steam(p):
    return SCALE * (R_F @ p) + T_F


class Mount:
    """A tracker in its own room map, rigidly fixed to a device."""

    def __init__(self, map_rot_deg, map_t, r_x, x_off):
        self.r_m = axis_angle([0, 1, 0], map_rot_deg) @ axis_angle([1, 0, 0], 3.0)
        self.t_m = np.array(map_t, dtype=float)
        self.r_x = r_x
        self.x = np.array(x_off, dtype=float)

    def tracker_raw(self, r_t, p_t):
        return self.r_m @ p_t + self.t_m, calib.matrix_to_quat_wxyz(self.r_m @ r_t)

    def device_real(self, r_t, p_t):
        return r_t @ self.r_x, p_t + r_t @ self.x

    def device_steam(self, r_t, p_t):
        r_c, p_c = self.device_real(r_t, p_t)
        return R_F @ r_c, steam(p_c)

    def local_calibration(self, r_t, p_t, device):
        """What a good one-spot calibration gives (scale 1, exact where it was made)."""
        rot = R_F @ self.r_m.T
        _, p_c = self.device_real(r_t, p_t)
        p_map, _ = self.tracker_raw(r_t, p_t)
        t = steam(p_c) - rot @ p_map - rot @ (self.r_m @ r_t) @ self.x
        cal = calib.Calibration(rotation=rot, translation=t, x_rotation=self.r_x, x_offset=self.x.copy(),
                                device=device, latency_ms=0.0, pos_error_mm=5.0, rot_error_deg=1.0)
        return cal.to_dict()


def device_error_mm(cfg, key, mount, r_t, p_t):
    cal = calib.Calibration.from_dict(ub.effective_calibration(cfg, key))
    p_map, q_map = mount.tracker_raw(r_t, p_t)
    got, _ = cal.apply_device(p_map, q_map)
    _, want = mount.device_steam(r_t, p_t)
    return float(np.linalg.norm(got - want)) * 1000.0


class Sim:
    def __init__(self, cfg):
        self.cfg = cfg
        self.history = ub.TrackHistory()
        self.auto = SimpleNamespace(dev_hist={"right": __import__("collections").deque(),
                                              "left": __import__("collections").deque(),
                                              "hmd": __import__("collections").deque()})
        self.cont = ub.ContinuousCalibrator(cfg, self.auto, self.history)
        self.t = 1000.0

    def run(self, seconds, pose_fn):
        """pose_fn(t) -> {key: (mount, r_t, p_t), "hmd": (r, p) real, "right": device key}"""
        steps = int(seconds * 90)
        for i in range(steps):
            self.t += 1.0 / 90.0
            w = pose_fn(self.t)
            for key, (mount, r_t, p_t) in w["trackers"].items():
                p_map, q_map = mount.tracker_raw(r_t, p_t)
                self.history.add(ub.PoseSample(key, 0, 2, p_map, q_map, self.t))
            if i % 4 == 0:  # SteamVR devices at ~22 Hz, like the sampler
                r_h, p_h = w["hmd"]
                self.auto.dev_hist["hmd"].append((self.t, R_F @ r_h, steam(p_h)))
                for dev, (mount, r_t, p_t) in w.get("devices", {}).items():
                    r, p = mount.device_steam(r_t, p_t)
                    self.auto.dev_hist[dev].append((self.t, r, p))
                self.cont.tick(self.t)


def wave(t, centre, amp=0.12):
    """A hand waving around `centre` (turning and moving)."""
    r = axis_angle([0, 1, 0], 30 * np.sin(1.3 * t)) @ axis_angle([1, 0, 0], 20 * np.sin(0.9 * t))
    p = centre + amp * np.array([np.sin(1.1 * t), 0.5 * np.sin(1.7 * t), np.cos(0.8 * t)])
    return r, p


def head(t, centre):
    r = axis_angle([0, 1, 0], 25 * np.sin(0.7 * t)) @ axis_angle([1, 0, 0], 10 * np.sin(0.5 * t))
    return r, centre + np.array([0.03 * np.sin(0.6 * t), 0.0, 0.03 * np.cos(0.4 * t)])


A = np.array([0.0, 0.0, 0.0])
B = np.array([2.0, 0.0, 0.0])  # two metres away from where it was calibrated
HAND = np.array([0.25, -0.35, -0.45])  # right hand: in front of and below the eyes
EYES = np.array([0.0, 1.6, 0.0])


def test_tracker_on_controller_follows():
    m = Mount(40.0, [0.5, -0.2, 1.0], axis_angle([0, 0, 1], 90.0), [0.0, -0.04, 0.06])
    r0, p0 = wave(0.0, A + EYES + HAND)
    cfg = {"roles": {"T": "hand:right"}, "per_tracker_calibration": {"T": m.local_calibration(r0, p0, "right")}}
    sim = Sim(cfg)

    def at(centre):
        def f(t):
            r, p = wave(t, centre + EYES + HAND)
            return {"trackers": {"T": (m, r, p)}, "devices": {"right": (m, r, p)},
                    "hmd": (np.eye(3), centre + EYES)}
        return f

    r, p = wave(0.3, B + EYES + HAND)
    before = device_error_mm(cfg, "T", m, r, p)
    sim.run(8.0, at(B))
    r, p = wave(sim.t + 0.1, B + EYES + HAND)
    after = device_error_mm(cfg, "T", m, r, p)
    print(f"tracker on controller, 2 m away: {before:.1f} mm -> {after:.1f} mm")
    assert before > 40.0
    assert after < 7.0
    assert sim.cont.following("T", sim.t)["device"] == "right"


def test_controller_out_of_view_is_ignored():
    """Behind the head the controller only guesses, so nothing is learned."""
    m = Mount(40.0, [0.5, -0.2, 1.0], np.eye(3), [0.0, -0.04, 0.06])
    r0, p0 = wave(0.0, A + EYES + HAND)
    cfg = {"roles": {"T": "hand:right"}, "per_tracker_calibration": {"T": m.local_calibration(r0, p0, "right")}}
    sim = Sim(cfg)
    behind = np.array([0.2, -0.2, 0.5])  # +z is behind (headset looks along -z)

    def f(t):
        r, p = wave(t, B + EYES + behind)
        return {"trackers": {"T": (m, r, p)}, "devices": {"right": (m, r, p)}, "hmd": (np.eye(3), B + EYES)}

    sim.run(6.0, f)
    assert sim.cont.following("T", sim.t) is None


def test_hand_trackers_follow_the_headset_tracker():
    hand = Mount(-70.0, [1.5, 0.3, -0.4], axis_angle([1, 0, 0], 90.0), [0.0, 0.03, 0.05])
    hmd_m = Mount(15.0, [-0.6, 0.1, 0.9], axis_angle([0, 1, 0], 180.0), [0.0, -0.08, 0.1])
    rh0, ph0 = head(0.0, A + EYES)
    r0, p0 = wave(0.0, A + EYES + HAND)
    rt_h0 = rh0 @ hmd_m.r_x.T  # headset tracker pose so that the HMD is where it is
    pt_h0 = ph0 - rt_h0 @ hmd_m.x
    cfg = {
        "roles": {"T": "hand:right", "H": "headset"},
        "hand_use": {"T": "controller"},  # it stands in for the controller: no controller pose to use
        "per_tracker_calibration": {"T": hand.local_calibration(r0, p0, "right"),
                                    "H": hmd_m.local_calibration(rt_h0, pt_h0, "hmd")},
    }
    sim = Sim(cfg)

    def at(centre):
        def f(t):
            r_h, p_h = head(t, centre + EYES)
            rt_h = r_h @ hmd_m.r_x.T
            r, p = wave(t, centre + EYES + HAND)
            return {"trackers": {"T": (hand, r, p), "H": (hmd_m, rt_h, p_h - rt_h @ hmd_m.x)},
                    "hmd": (r_h, p_h)}
        return f

    sim.run(8.0, at(A))  # starting where everything was calibrated: gets tied to the headset tracker
    assert ub.anchor_ok(cfg, cfg["per_tracker_calibration"]["T"])
    r, p = wave(0.2, B + EYES + HAND)
    own = calib.Calibration.from_dict(cfg["per_tracker_calibration"]["T"])
    pm, qm = hand.tracker_raw(r, p)
    before = float(np.linalg.norm(own.apply_device(pm, qm)[0] - hand.device_steam(r, p)[1])) * 1000.0
    sim.run(8.0, at(B))
    r, p = wave(sim.t + 0.1, B + EYES + HAND)
    after = device_error_mm(cfg, "T", hand, r, p)
    print(f"hand tracker through the headset tracker, 2 m away: {before:.1f} mm -> {after:.1f} mm")
    assert before > 40.0
    assert after < 0.4 * before
    assert sim.cont.following("T", sim.t) is None  # its own controller isn't used
    assert sim.cont.following("H", sim.t)["device"] == "hmd"


def test_rebuilt_map_lines_up_again():
    m = Mount(40.0, [0.5, -0.2, 1.0], np.eye(3), [0.0, -0.04, 0.06])
    r0, p0 = wave(0.0, A + EYES + HAND)
    cfg = {"roles": {"T": "hand:right"}, "per_tracker_calibration": {"T": m.local_calibration(r0, p0, "right")}}
    m.r_m = axis_angle([0, 1, 0], 130.0) @ m.r_m  # the tracker threw its map away and made a new one
    m.t_m = m.t_m + np.array([1.0, 0.0, -2.0])
    sim = Sim(cfg)

    def f(t):
        r, p = wave(t, A + EYES + HAND, amp=0.2)
        return {"trackers": {"T": (m, r, p)}, "devices": {"right": (m, r, p)}, "hmd": (np.eye(3), A + EYES)}

    r, p = wave(0.3, A + EYES + HAND)
    before = device_error_mm(cfg, "T", m, r, p)
    sim.run(6.0, f)
    r, p = wave(sim.t + 0.1, A + EYES + HAND)
    after = device_error_mm(cfg, "T", m, r, p)
    print(f"rebuilt map: {before:.0f} mm -> {after:.1f} mm")
    assert before > 500.0
    assert after < 10.0  # what is left: 3% scale over the 20 cm the hand moves


def test_loose_tracker_is_left_alone():
    """A tracker not fixed to the controller (moving on its own) is never 'corrected'."""
    m = Mount(40.0, [0.5, -0.2, 1.0], np.eye(3), [0.0, -0.04, 0.06])
    r0, p0 = wave(0.0, A + EYES + HAND)
    cal = m.local_calibration(r0, p0, "right")
    cfg = {"roles": {"T": "hand:right"}, "per_tracker_calibration": {"T": cal}}
    sim = Sim(cfg)

    def f(t):
        r, p = wave(t, A + EYES + HAND)
        r2, p2 = wave(1.7 * t + 3.0, A + EYES + HAND + np.array([-0.4, 0.0, 0.0]))  # other hand
        return {"trackers": {"T": (m, r, p)}, "devices": {"right": (m, r2, p2)}, "hmd": (np.eye(3), A + EYES)}

    sim.run(6.0, f)
    assert cfg["per_tracker_calibration"]["T"] is cal


def test_corrections_reach_steamvr():
    """The whole path: every pose is sent, and the sent position ends up on the
    controller two metres away (1.4.0 crashed here on every correction)."""
    m = Mount(40.0, [0.5, -0.2, 1.0], axis_angle([0, 0, 1], 90.0), [0.0, -0.04, 0.06])
    r0, p0 = wave(0.0, A + EYES + HAND)
    cfg = {"osc_host": "127.0.0.1", "osc_port": 9, "vmt_device_type": 7, "vmt_first_index": 20,
           "motion_filter": False, "trackers": {"FA0000000001": 20}, "roles": {},
           "per_tracker_calibration": {"FA0000000001": m.local_calibration(r0, p0, "right")}}
    sender = ub.VmtSender(cfg)
    out = []
    sender.client = SimpleNamespace(send_message=lambda path, a: out.append(a))
    sim = Sim(cfg)
    clock = ub.time.time
    ub.time.time = lambda: sim.t
    try:
        errs = []
        for _ in range(8 * 45):
            def f(t):
                r, p = wave(t, B + EYES + HAND)
                return {"trackers": {"FA0000000001": (m, r, p)}, "devices": {"right": (m, r, p)},
                        "hmd": (np.eye(3), B + EYES)}
            sim.run(1.01 / 45, f)
            r, p = wave(sim.t, B + EYES + HAND)
            raw, q = m.tracker_raw(r, p)
            sender.send(ub.PoseSample("FA0000000001", 0, 2, raw, q, sim.t))
            errs.append(float(np.linalg.norm(np.array(out[-1][3:6]) - steam(p))) * 1000.0)
    finally:
        ub.time.time = clock
    print(f"sent to SteamVR: {errs[0]:.0f} mm off -> {errs[-1]:.1f} mm")
    assert len(out) == 8 * 45
    assert errs[0] > 40.0 and errs[-1] < 6.0


def test_walking_with_a_real_trackers_noise():
    """Noise like the real tracker's (4 deg, 8 mm) and maps 7% apart in scale:
    stays on the controller while walking 2 m, and after stopping dead still."""
    global SCALE
    old, SCALE = SCALE, 1.07
    try:
        m = Mount(40.0, [0.5, -0.2, 1.0], axis_angle([0, 0, 1], 90.0), [0.02, -0.04, 0.05])
        r0, p0 = wave(0.0, A + EYES + HAND)
        cfg = {"roles": {}, "per_tracker_calibration": {"T": m.local_calibration(r0, p0, "right")}}
        frozen = calib.Calibration.from_dict(dict(cfg["per_tracker_calibration"]["T"]))
        sim = Sim(cfg)
        rng = np.random.default_rng(1)
        clean = m.tracker_raw

        class Noisy:
            device_steam = staticmethod(m.device_steam)

            @staticmethod
            def tracker_raw(r, p):
                pr, _ = clean(r, p)
                w = 2.3 * np.array([np.sin(5 * sim.t), np.cos(3.7 * sim.t), np.sin(4.3 * sim.t + 1)])
                n = axis_angle([1, 0, 0], w[0]) @ axis_angle([0, 1, 0], w[1]) @ axis_angle([0, 0, 1], w[2])
                return pr + rng.normal(0, 0.004, 3), calib.matrix_to_quat_wxyz(m.r_m @ r @ n)

        t0 = sim.t
        def pose(t):
            u = t - t0
            walked = np.clip((u - 3.0) / 2.5, 0, 1) * 2.0
            still = u > 6.5
            r, p = wave(6.5 + t0 if still else t, A + EYES + HAND, amp=0.06)
            return r, p + np.array([walked, 0, 0]), A + EYES + np.array([walked, 0, 0])
        def f(t):
            r, p, h = pose(t)
            return {"trackers": {"T": (Noisy, r, p)}, "devices": {"right": (m, r, p)}, "hmd": (np.eye(3), h)}
        walk = []
        for k in range(11 * 5):
            sim.run(0.2, f)
            r, p, _ = pose(sim.t)
            walk.append(device_error_mm(cfg, "T", m, r, p))
        raw, q = clean(r, p)
        without = float(np.linalg.norm(frozen.apply_device(raw, q)[0] - m.device_steam(r, p)[1])) * 1000.0
        print(f"noisy walk: without {without:.0f} mm; walking worst {max(walk[15:30]):.0f} mm, after stopping {walk[-1]:.0f} mm")
        assert without > 100.0
        assert max(walk[15:30]) < 60.0 and walk[-1] < 15.0
    finally:
        SCALE = old


def test_no_lining_up_while_the_tracker_slides_away():
    """The tracker's own position runs away at 1 m/s: its calibration stays as it was."""
    m = Mount(40.0, [0.5, -0.2, 1.0], np.eye(3), [0.0, -0.04, 0.06])
    r0, p0 = wave(0.0, A + EYES + HAND)
    cfg = {"roles": {}, "per_tracker_calibration": {"T": m.local_calibration(r0, p0, "right")}}
    sim = Sim(cfg)
    t0 = sim.t

    def f(t):
        r, p = wave(t, A + EYES + HAND)
        return {"trackers": {"T": (m, r, p)}, "devices": {"right": (m, r, p)}, "hmd": (np.eye(3), A + EYES)}

    sim.run(3.0, f)
    clean = m.tracker_raw

    class Sliding:
        device_steam = staticmethod(m.device_steam)

        @staticmethod
        def tracker_raw(r, p):
            pr, q = clean(r, p)
            return pr + np.array([max(0.0, sim.t - t0 - 3.0), 0, 0]), q

    def g(t):
        r, p = wave(t, A + EYES + HAND)
        return {"trackers": {"T": (Sliding, r, p)}, "devices": {"right": (m, r, p)}, "hmd": (np.eye(3), A + EYES)}

    sim.run(8.0, g)
    r, p = wave(0.3, A + EYES + HAND)
    err = device_error_mm(cfg, "T", m, r, p)
    print(f"after 8 m of sliding the calibration is {err:.0f} mm off")
    assert err < 350.0
