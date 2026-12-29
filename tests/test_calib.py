"""Synthetic check: can the solver recover a known setup, including unknown
quaternion axis order and mirrored positions, from noisy samples?"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calib  # noqa: E402


def random_rotation(rng):
    q = rng.normal(size=4)
    return calib.quat_wxyz_to_matrix(q / np.linalg.norm(q))


def axis_angle(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * k @ k


def make_case(rng, mirror: bool, mq_true: np.ndarray, n=900, pos_noise=0.001, rot_noise_deg=0.3):
    r_t, t = random_rotation(rng), rng.normal(size=3)
    r_x, p_x = random_rotation(rng), rng.normal(size=3) * 0.05  # ~5 cm offset
    ctrl_r, ctrl_p, raw_q, raw_p, true_tracker_p = [], [], [], [], []
    mz = np.diag([1.0, 1.0, -1.0])
    for k in range(n):
        s = k / n * 2 * np.pi
        # smooth wobbly motion around all axes + figure-eight translation
        r_b = (
            axis_angle([1, 0, 0], 1.2 * np.sin(3 * s))
            @ axis_angle([0, 1, 0], 1.5 * np.sin(2 * s + 1))
            @ axis_angle([0, 0, 1], 1.0 * np.sin(5 * s + 2))
        )
        p_b = np.array([0.4 * np.sin(s), 1.2 + 0.2 * np.sin(2 * s), 0.3 * np.cos(3 * s)])
        # controller = T * B * X
        r_a = r_t @ r_b @ r_x
        p_a = r_t @ (p_b + r_b @ p_x) + t
        noise_r = axis_angle(rng.normal(size=3), np.radians(rot_noise_deg) * abs(rng.normal()))
        ctrl_r.append(noise_r @ r_a)
        ctrl_p.append(p_a + rng.normal(size=3) * pos_noise)
        true_tracker_p.append((r_t @ p_b + t, r_t @ r_b))
        # what the firmware reports
        q = calib.matrix_to_quat_wxyz(r_b)
        if mirror:
            p_raw = mz @ p_b
            v = -(mz @ q[1:])  # rotation in a mirrored frame
        else:
            p_raw = p_b
            v = q[1:]
        v_raw = mq_true.T @ v  # firmware scrambles axes; solver must undo
        raw_q.append(np.concatenate([[q[0]], v_raw]))
        raw_p.append(p_raw)
    return ctrl_r, ctrl_p, raw_q, raw_p, true_tracker_p


def check(mirror, mq_true, seed):
    rng = np.random.default_rng(seed)
    ctrl_r, ctrl_p, raw_q, raw_p, true_p = make_case(rng, mirror, mq_true)
    cal = calib.solve(ctrl_r, ctrl_p, raw_q, raw_p)
    errs, rot_errs = [], []
    for p, q, (tp, tr) in zip(raw_p, raw_q, true_p):
        pos, qxyzw = cal.apply(p, q)
        errs.append(np.linalg.norm(pos - tp))
        r = calib.quat_wxyz_to_matrix([qxyzw[3], qxyzw[0], qxyzw[1], qxyzw[2]])
        rot_errs.append(np.degrees(np.linalg.norm(calib.rotvec_from_matrix(r @ tr.T))))
    worst = max(errs) * 1000
    assert max(rot_errs) < 1.0, max(rot_errs)
    print(
        f"mirror={mirror!s:5} seed={seed}  fit={cal.pos_error_mm:5.2f} mm "
        f"{cal.rot_error_deg:4.2f} deg  worst tracker error={worst:5.2f} mm"
    )
    assert worst < 10, worst
    assert cal.pos_error_mm < 5


def test_all():
    perms = calib.signed_permutations()
    rng = np.random.default_rng(42)
    for seed in range(6):
        mq = perms[rng.integers(len(perms))]
        check(mirror=bool(seed % 2), mq_true=mq, seed=seed)
    # the identity case explicitly
    check(False, np.eye(3), 99)


def test_degenerate_motion_rejected():
    rng = np.random.default_rng(1)
    n = 300
    ctrl_r = [axis_angle([0, 1, 0], 2 * np.pi * k / n) for k in range(n)]
    ctrl_p = [np.zeros(3) for _ in range(n)]
    raw_q = [calib.matrix_to_quat_wxyz(r) for r in ctrl_r]
    raw_p = [np.zeros(3) for _ in range(n)]
    try:
        calib.solve(ctrl_r, ctrl_p, raw_q, raw_p)
    except calib.CalibrationError as exc:
        print("degenerate motion rejected:", exc)
        return
    raise AssertionError("single-axis motion should be rejected")


if __name__ == "__main__":
    import time

    t0 = time.time()
    test_all()
    test_degenerate_motion_rejected()
    print(f"all good in {time.time() - t0:.1f}s")


def test_scale_drift():
    """Tracker map 3% smaller than SteamVR: a fit without scale is fine near the
    calibration spot but drifts far away; the scaled fit stays put."""
    rng = np.random.default_rng(7)
    s_true = 1.03
    r_t, t = random_rotation(rng), rng.normal(size=3)
    r_x, p_x = random_rotation(rng), np.array([0.03, -0.02, 0.05])
    ctrl_r, ctrl_p, q_b, p_bs = [], [], [], []
    n = 600
    for k in range(n):
        s = k / n * 2 * np.pi
        r_b = (axis_angle([1, 0, 0], 1.1 * np.sin(3 * s)) @ axis_angle([0, 1, 0], 1.4 * np.sin(2 * s + 1))
               @ axis_angle([0, 0, 1], 0.9 * np.sin(5 * s + 2)))
        # walk ~2 m while waving
        p_b = np.array([1.0 * np.sin(s), 1.2 + 0.2 * np.sin(2 * s), 0.8 * np.cos(s)])
        ctrl_r.append(r_t @ r_b @ r_x)
        ctrl_p.append(s_true * (r_t @ p_b) + r_t @ r_b @ p_x + t + rng.normal(size=3) * 0.001)
        q_b.append(calib.matrix_to_quat_wxyz(r_b))
        p_bs.append(p_b)
    far = np.array([3.0, 1.0, 3.0])  # 4 m from the middle of the room
    truth = s_true * (r_t @ far) + t
    fixed = calib.solve(ctrl_r, ctrl_p, q_b, p_bs, estimate_scale=False)
    scaled = calib.solve(ctrl_r, ctrl_p, q_b, p_bs)
    e_fixed = np.linalg.norm(fixed.apply(far, [1, 0, 0, 0])[0] - truth) * 1000
    e_scaled = np.linalg.norm(scaled.apply(far, [1, 0, 0, 0])[0] - truth) * 1000
    print(f"scale {scaled.scale:.4f}: far-away error {e_fixed:.0f} mm without scale, {e_scaled:.1f} mm with")
    assert abs(scaled.scale - s_true) < 0.002
    assert e_scaled < 10 < e_fixed


def test_device_pose():
    """A tracker strapped to a controller can stand in for the controller."""
    rng = np.random.default_rng(11)
    r_t, t = random_rotation(rng), rng.normal(size=3)
    r_x, p_x = random_rotation(rng), np.array([0.04, -0.03, 0.06])
    ctrl_r, ctrl_p, q_b, p_bs = [], [], [], []
    for k in range(500):
        s = k / 500 * 2 * np.pi
        r_b = (axis_angle([1, 0, 0], 1.1 * np.sin(3 * s)) @ axis_angle([0, 1, 0], 1.4 * np.sin(2 * s + 1))
               @ axis_angle([0, 0, 1], 0.9 * np.sin(5 * s + 2)))
        p_b = np.array([0.5 * np.sin(s), 1.2 + 0.2 * np.sin(2 * s), 0.4 * np.cos(s)])
        ctrl_r.append(r_t @ r_b @ r_x)
        ctrl_p.append(r_t @ p_b + r_t @ r_b @ p_x + t)
        q_b.append(calib.matrix_to_quat_wxyz(r_b))
        p_bs.append(p_b)
    cal = calib.solve(ctrl_r, ctrl_p, q_b, p_bs)
    cal = calib.Calibration.from_dict(cal.to_dict())  # survives saving
    k = 123
    pos, q = cal.apply_device(p_bs[k], q_b[k])
    w = q[3]
    r = calib.quat_wxyz_to_matrix(np.array([w, q[0], q[1], q[2]]))
    pos_err = np.linalg.norm(pos - ctrl_p[k]) * 1000
    rot_err = np.degrees(np.linalg.norm(calib.rotvec_from_matrix(r @ ctrl_r[k].T)))
    print(f"controller from tracker: {pos_err:.2f} mm, {rot_err:.2f} deg")
    assert pos_err < 2 and rot_err < 0.5
