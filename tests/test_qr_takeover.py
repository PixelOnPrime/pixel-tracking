"""A tracker flies off or loses its position while the headset sees its QR code."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calib
import utk_bridge as ub
from test_calib import axis_angle

K = "FA0000000001"


def test_qr_code_holds_a_lost_tracker(monkeypatch):
    monkeypatch.setattr(ub, "mark_dirty", lambda: None)
    clock = [1000.0]
    monkeypatch.setattr(ub.time, "time", lambda: clock[0])
    x_r, x_o = axis_angle([0, 0, 1], 0.8), np.array([0.01, 0.02, 0.03])
    cal = calib.Calibration(rotation=np.eye(3), translation=np.zeros(3), x_rotation=x_r, x_offset=x_o,
                            device="marker4", latency_ms=0.0)
    cfg = {"osc_host": "127.0.0.1", "osc_port": 9, "vmt_device_type": 7, "vmt_first_index": 20, "trackers": {K: 20},
           "motion_filter": False, "roles": {}, "per_tracker_calibration": {K: cal.to_dict()}}
    snd, out = ub.VmtSender(cfg), []
    snd.client = SimpleNamespace(send_message=lambda path, a: out.append(np.array(a[3:6])))
    pose = {}
    snd.qr_pose = pose.get
    rng = np.random.default_rng(0)

    def run(seconds, wrong, status, visible):
        off = []
        for _ in range(int(seconds * 100)):
            clock[0] += 0.01
            t = clock[0]
            true = np.array([0.3 * np.sin(t), 1.2, -0.4 + 0.1 * np.cos(1.3 * t)])
            r = axis_angle([0, 1, 0], 0.4 * np.sin(0.9 * t))
            if visible and int(t * 100) % 4 == 0:
                pose["marker4"] = (t - 0.05, r @ x_r, true + r @ x_o + rng.normal(0, 0.002, 3))
            snd.head = (t, np.array([0, 1.6, 0.0]))
            snd.send(ub.PoseSample(K, 0, status, true + wrong(t), calib.matrix_to_quat_wxyz(r), t))
            off.append(np.linalg.norm(out[-1] - true) * 1000)
        return np.array(off)

    good = 2
    assert ub.has_position(good) and not ub.has_position(4)
    fine = run(3, lambda t: np.zeros(3), good, True)
    assert fine.max() < 1 and K not in snd.by_qr  # a good tracker is left alone
    t0 = clock[0]
    flying = run(6, lambda t: np.array([0.8 * (t - t0), 0, 0]), good, True)
    assert flying[150:].max() < 40, flying[150:].max()
    lost = run(3, lambda t: np.array([5.0, 0, 0]), 4, True)
    assert lost[60:].max() < 40
    back = run(2, lambda t: np.zeros(3), good, True)
    assert back[80:].max() < 1
    print(flying[150:].max(), lost[60:].max())


def test_new_tracker_does_not_jump_onto_another_ones_cover(monkeypatch):
    """A lost tracker without a calibration sat on top of the good one."""
    monkeypatch.setattr(ub, "mark_dirty", lambda: None)
    cal = calib.Calibration(rotation=np.eye(3), translation=np.zeros(3), x_rotation=np.eye(3), x_offset=np.zeros(3),
                            device="marker4", latency_ms=0.0).to_dict()
    clock = [1000.0]
    monkeypatch.setattr(ub.time, "time", lambda: clock[0])
    cfg = {"osc_host": "127.0.0.1", "osc_port": 9, "vmt_device_type": 7, "vmt_first_index": 20,
           "trackers": {"GOOD": 20, "NEW": 21}, "motion_filter": False, "roles": {},
           "calibration": cal, "per_tracker_calibration": {"GOOD": cal}}
    snd, out = ub.VmtSender(cfg), []
    snd.client = SimpleNamespace(send_message=lambda path, a: out.append(np.array(a[3:6])))
    cover = np.array([0.4, 1.2, -0.3])
    snd.qr_pose = lambda dev: (clock[0] - 0.05, np.eye(3), cover)
    for _ in range(200):
        clock[0] += 0.01
        snd.head = (clock[0], np.array([0, 1.6, 0.0]))
        snd.send(ub.PoseSample("NEW", 1, 20, np.array([-0.09, 1.0, 0.0]), np.array([1.0, 0, 0, 0]), clock[0]))
    assert np.linalg.norm(out[-1] - cover) > 0.3
    assert "NEW" not in snd.by_qr

