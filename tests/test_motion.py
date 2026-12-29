"""Motion filter: less jitter when still, less lag when moving."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calib  # noqa: E402
import motion  # noqa: E402
from test_calib import axis_angle  # noqa: E402

LAG = 0.035   # tracker data arrives 35 ms late
NOISE = 0.002  # 2 mm jitter


def true_pos(t):
    # 3 s still, then waving the hand around (~1 m/s), then still again
    if t < 3 or t > 9:
        return np.array([0.2, 1.1, 0.3])
    s = t - 3
    return np.array([0.2 + 0.25 * np.sin(2.2 * s), 1.1 + 0.15 * np.sin(3.1 * s), 0.3 + 0.2 * np.sin(1.7 * s)]) \
        - np.array([0, 0, 0])


def true_rot(t):
    s = max(0.0, min(t, 9.0) - 3)
    return axis_angle([0, 1, 0], 0.8 * np.sin(1.9 * s)) @ axis_angle([1, 0, 0], 0.5 * np.sin(2.7 * s))


def run(filt, rng):
    still_err, move_err, rot_err = [], [], []
    for k in range(int(12 * 125)):
        t = k / 125.0
        measured = true_pos(t - LAG) + rng.normal(size=3) * NOISE
        q = calib.matrix_to_quat_wxyz(true_rot(t - LAG))
        if filt is None:
            p, qo = measured, q
        else:
            p, qo = filt.update(measured, q, t)
        err = np.linalg.norm(p - true_pos(t)) * 1000
        r = calib.quat_wxyz_to_matrix(qo) @ true_rot(t).T
        if 1 < t < 3 or t > 10:
            still_err.append(err)
        elif 4 < t < 9:
            move_err.append(err)
            rot_err.append(np.degrees(np.linalg.norm(calib.rotvec_from_matrix(r))))
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))  # noqa: E731
    return rms(still_err), rms(move_err), rms(rot_err)


def test_filter():
    raw = run(None, np.random.default_rng(1))
    fil = run(motion.PoseFilter(smooth=True, lead_s=LAG), np.random.default_rng(1))
    print(f"\n  still jitter: raw {raw[0]:.1f} mm -> {fil[0]:.1f} mm")
    print(f"  moving error: raw {raw[1]:.1f} mm -> {fil[1]:.1f} mm   rotation {raw[2]:.1f} -> {fil[2]:.1f} deg")
    assert fil[0] < 0.6 * raw[0]   # clearly steadier when still
    assert fil[1] < 0.6 * raw[1]   # clearly less behind when moving
    assert fil[2] < 0.7 * raw[2]


def test_glitch_and_relocation():
    """One-frame teleports are ignored; a jump that sticks (relocalised) is followed."""
    f = motion.PoseFilter(smooth=True, lead_s=0.0)
    q = np.array([1.0, 0, 0, 0])
    base = np.array([0.0, 1.0, 0.0])
    out = []
    for k in range(200):
        t = k / 125
        p = base.copy()
        if k == 100:
            p = base + [0.6, 0, 0]  # glitch for one frame
        if k >= 150:
            p = base + [0.3, 0, 0]  # real move (relocalised) that stays
        out.append(f.update(p, q, t)[0])
    assert np.linalg.norm(out[100] - base) < 0.01  # glitch ignored
    assert np.linalg.norm(out[199] - (base + [0.3, 0, 0])) < 0.01  # followed the real jump
