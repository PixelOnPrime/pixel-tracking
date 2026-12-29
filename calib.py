"""Math for lining up the trackers' own map with SteamVR's space.

How it works (the same idea OpenVR Space Calibrator uses):
you hold one tracker firmly against a SteamVR controller and move them
together. For every sample i we know

    A_i = controller pose in SteamVR space
    B_i = tracker pose in the tracker map

and because they are stuck together, A_i = T * B_i * X, where
T  = map -> SteamVR transform (what we want), and
X  = fixed offset between tracker and controller (unknown, solved too).

1. Rotation: relative motions satisfy A_i A_j^-1 = T (B_i B_j^-1) T^-1, so the
   rotation axes of the controller's motions are the tracker's axes rotated by
   R_T. We solve R_T with Kabsch on rotation vectors.
2. Translation: p_Ai - R_T p_Bi = R_T R_Bi p_X + t is linear in (p_X, t).

The tracker firmware's axis/quaternion conventions are not documented, so
the solver also tries every signed axis permutation for the quaternion and
both handednesses for positions, and keeps whichever fits the data best.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np


# ---------------------------------------------------------------- quaternions
def quat_wxyz_to_matrix(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y)],
            [s * (x * y + w * z), 1 - s * (x * x + z * z), s * (y * z - w * x)],
            [s * (x * z - w * y), s * (y * z + w * x), 1 - s * (x * x + y * y)],
        ]
    )


def matrix_to_quat_wxyz(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def rotvec_from_matrix(m: np.ndarray) -> np.ndarray:
    """Axis * angle (radians) of a rotation matrix."""
    cos_a = np.clip((np.trace(m) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos_a)
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-9:  # ~180 degrees, axis ill-defined: caller skips these
        return np.zeros(3)
    return axis / norm * angle


def quats_to_matrices(q: np.ndarray) -> np.ndarray:
    """Vectorised quat_wxyz_to_matrix for an (N, 4) array."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    m = np.empty((len(q), 3, 3))
    m[:, 0, 0] = 1 - 2 * (y * y + z * z)
    m[:, 0, 1] = 2 * (x * y - w * z)
    m[:, 0, 2] = 2 * (x * z + w * y)
    m[:, 1, 0] = 2 * (x * y + w * z)
    m[:, 1, 1] = 1 - 2 * (x * x + z * z)
    m[:, 1, 2] = 2 * (y * z - w * x)
    m[:, 2, 0] = 2 * (x * z - w * y)
    m[:, 2, 1] = 2 * (y * z + w * x)
    m[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def rotvecs_from_matrices(m: np.ndarray) -> np.ndarray:
    """Vectorised rotvec_from_matrix for an (N, 3, 3) array."""
    cos_a = np.clip((np.trace(m, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos_a)
    axis = np.stack([m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], axis=1)
    norm = np.linalg.norm(axis, axis=1, keepdims=True)
    out = np.where(norm > 1e-9, axis / np.maximum(norm, 1e-12), 0.0) * angle[:, None]
    return out


def kabsch(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Proper rotation R minimising sum ||dst_i - R src_i||^2."""
    h = src.T @ dst
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def signed_permutations() -> List[np.ndarray]:
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            for row, col in enumerate(perm):
                m[row, col] = signs[row]
            mats.append(m)
    return mats  # 48 matrices


POSITION_FRAMES = [np.eye(3), np.diag([1.0, 1.0, -1.0])]  # as-is, mirrored


# ------------------------------------------------------------------- results
@dataclass
class Calibration:
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))  # R_T
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))  # t
    pos_frame: np.ndarray = field(default_factory=lambda: np.eye(3))  # M_p
    quat_frame: np.ndarray = field(default_factory=lambda: np.eye(3))  # M_q
    pos_error_mm: float = float("nan")
    rot_error_deg: float = float("nan")
    samples: int = 0
    scale: float = 1.0  # tracker-map metres -> SteamVR metres (fixes drift far from the calibration spot)
    extent_m: float = 0.0  # how far the tracker moved while calibrating (bigger = steadier far away)
    map_id: Optional[int] = None  # tracker's room-map id when calibrated (None = unknown)
    # where the device it was calibrated against (controller / headset) sits,
    # seen from the tracker: lets a tracker strapped to a controller stand in for it
    x_rotation: np.ndarray = field(default_factory=lambda: np.eye(3))  # R_X
    x_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))  # p_X (metres, tracker frame)
    device: str = ""  # "right", "left" or "hmd" (empty = unknown)
    latency_ms: Optional[float] = None  # how late the tracker's poses arrive (measured)

    # -- applying it
    def apply(self, pos: Sequence[float], quat_wxyz: Sequence[float]):
        """Tracker-map pose -> SteamVR pose. Returns (xyz, quat xyzw)."""
        p = self.scale * (self.rotation @ (self.pos_frame @ np.asarray(pos, dtype=float))) + self.translation
        q = np.asarray(quat_wxyz, dtype=float)
        q = np.concatenate([[q[0]], self.quat_frame @ q[1:]])
        r = self.rotation @ quat_wxyz_to_matrix(q)
        w, x, y, z = matrix_to_quat_wxyz(r)
        return p, np.array([x, y, z, w])

    def apply_device(self, pos: Sequence[float], quat_wxyz: Sequence[float]):
        """Tracker-map pose -> pose of the device it was calibrated against
        (e.g. the controller it is strapped to). Returns (xyz, quat xyzw)."""
        q = np.asarray(quat_wxyz, dtype=float)
        q = np.concatenate([[q[0]], self.quat_frame @ q[1:]])
        r_b = quat_wxyz_to_matrix(q)
        p = (self.scale * (self.rotation @ (self.pos_frame @ np.asarray(pos, dtype=float)))
             + self.rotation @ r_b @ self.x_offset + self.translation)
        r = self.rotation @ r_b @ self.x_rotation
        w, x, y, z = matrix_to_quat_wxyz(r)
        return p, np.array([x, y, z, w])

    # -- saving / loading
    def to_dict(self) -> dict:
        return {
            "rotation": self.rotation.tolist(),
            "translation": self.translation.tolist(),
            "pos_frame": self.pos_frame.tolist(),
            "quat_frame": self.quat_frame.tolist(),
            "pos_error_mm": round(float(self.pos_error_mm), 2),
            "rot_error_deg": round(float(self.rot_error_deg), 2),
            "samples": int(self.samples),
            "scale": round(float(self.scale), 6),
            "extent_m": round(float(self.extent_m), 3),
            "map_id": self.map_id,
            "x_rotation": self.x_rotation.tolist(),
            "x_offset": self.x_offset.tolist(),
            "device": self.device,
            "latency_ms": None if self.latency_ms is None else round(float(self.latency_ms), 1),
        }

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> Optional["Calibration"]:
        if not d:
            return None
        return cls(
            rotation=np.array(d["rotation"], dtype=float),
            translation=np.array(d["translation"], dtype=float),
            pos_frame=np.array(d.get("pos_frame", np.eye(3).tolist()), dtype=float),
            quat_frame=np.array(d.get("quat_frame", np.eye(3).tolist()), dtype=float),
            pos_error_mm=float(d.get("pos_error_mm", float("nan"))),
            rot_error_deg=float(d.get("rot_error_deg", float("nan"))),
            samples=int(d.get("samples", 0)),
            scale=float(d.get("scale", 1.0)),
            extent_m=float(d.get("extent_m", 0.0)),
            map_id=d.get("map_id"),
            x_rotation=np.array(d.get("x_rotation", np.eye(3).tolist()), dtype=float),
            x_offset=np.array(d.get("x_offset", [0.0, 0.0, 0.0]), dtype=float),
            device=str(d.get("device", "")),
            latency_ms=d.get("latency_ms"),
        )


class CalibrationError(Exception):
    pass


# -------------------------------------------------------------------- solver
def _motion_pairs(n: int, max_pairs: int = 4000, rng=None):
    rng = rng or np.random.default_rng(0)
    if n < 2:
        return np.zeros((0, 2), dtype=int)
    i = rng.integers(0, n, size=max_pairs * 3)
    j = rng.integers(0, n, size=max_pairs * 3)
    keep = i != j
    return np.stack([i[keep], j[keep]], axis=1)[: max_pairs * 3]


def solve(
    ctrl_rot: Sequence[np.ndarray],
    ctrl_pos: Sequence[np.ndarray],
    trk_quat_wxyz: Sequence[np.ndarray],
    trk_pos: Sequence[np.ndarray],
    min_angle_deg: float = 15.0,
    max_angle_deg: float = 150.0,
    quat_frames: Optional[Sequence[np.ndarray]] = None,
    pos_frames: Optional[Sequence[np.ndarray]] = None,
    max_pairs: int = 4000,
    estimate_scale: bool = True,
    min_scale_extent_m: float = 0.8,
    max_scale_error: float = 0.08,
) -> Calibration:
    """Find the tracker-map -> SteamVR transform from poses of a tracker held
    rigidly against a SteamVR device. quat_frames / pos_frames limit the search
    to known axis conventions (they are the same for every tracker), which makes
    it much faster; by default every convention is tried."""
    ra = np.asarray(ctrl_rot, dtype=float)
    pa = np.asarray(ctrl_pos, dtype=float)
    qb = np.asarray(trk_quat_wxyz, dtype=float)
    pb = np.asarray(trk_pos, dtype=float)
    n = len(ra)
    if n < 50:
        raise CalibrationError(f"Only {n} good samples; need at least 50. Move longer.")

    extent = float(np.linalg.norm(pb.max(axis=0) - pb.min(axis=0)))
    pairs = _motion_pairs(n, max_pairs=max_pairs)
    # Controller-side relative rotations, independent of tracker conventions.
    rv_a_all = rotvecs_from_matrices(ra[pairs[:, 0]] @ np.transpose(ra[pairs[:, 1]], (0, 2, 1)))
    ang = np.linalg.norm(rv_a_all, axis=1)
    sel = (ang > np.radians(min_angle_deg)) & (ang < np.radians(max_angle_deg))
    pairs, rv_a = pairs[sel], rv_a_all[sel]
    if len(pairs) < 30:
        raise CalibrationError("Not enough rotation. Twist and turn the controller+tracker more.")

    # Is the rotation varied enough to pin down all three axes?
    sv = np.linalg.svd(rv_a / np.linalg.norm(rv_a, axis=1, keepdims=True), compute_uv=False)
    if sv[-1] / sv[0] < 0.15:
        raise CalibrationError(
            "Rotation was mostly around one axis. Rotate in all directions "
            "(tilt forward/back, roll left/right, turn left/right)."
        )

    best = None
    for mq in (quat_frames if quat_frames is not None else signed_permutations()):
        qv = qb.copy()
        qv[:, 1:] = qb[:, 1:] @ mq.T
        rb = quats_to_matrices(qv)
        rv_b = rotvecs_from_matrices(rb[pairs[:, 0]] @ np.transpose(rb[pairs[:, 1]], (0, 2, 1)))
        r_t = kabsch(rv_b, rv_a)
        rot_res = np.sqrt(np.mean(np.sum((rv_a - rv_b @ r_t.T) ** 2, axis=1)))

        for mp in (pos_frames if pos_frames is not None else POSITION_FRAMES):
            pbm = pb @ mp.T
            # Solve  R_T R_Bi p_X + t = p_Ai - R_T p_Bi  for p_X, t
            lhs = np.zeros((n, 3, 6))
            lhs[:, :, 0:3] = r_t[None] @ rb
            lhs[:, :, 3:6] = np.eye(3)[None]
            lhs = lhs.reshape(3 * n, 6)
            rhs = (pa - pbm @ r_t.T).reshape(3 * n)
            sol, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
            pos_res = np.sqrt(np.mean((lhs @ sol - rhs).reshape(-1, 3) ** 2) * 3)
            t_sol, scale, p_x = sol[3:6], 1.0, sol[0:3]
            if estimate_scale and extent >= min_scale_extent_m:
                # Same, with a scale factor on the tracker-map positions:
                #   s R_T p_Bi + R_T R_Bi p_X + t = p_Ai
                lhs_s = np.zeros((n, 3, 7))
                lhs_s[:, :, 0] = pbm @ r_t.T
                lhs_s[:, :, 1:4] = r_t[None] @ rb
                lhs_s[:, :, 4:7] = np.eye(3)[None]
                lhs_s = lhs_s.reshape(3 * n, 7)
                rhs_s = pa.reshape(3 * n)
                sol_s, *_ = np.linalg.lstsq(lhs_s, rhs_s, rcond=None)
                if abs(sol_s[0] - 1.0) <= max_scale_error:
                    res_s = np.sqrt(np.mean((lhs_s @ sol_s - rhs_s).reshape(-1, 3) ** 2) * 3)
                    if res_s < pos_res:
                        pos_res, t_sol, scale, p_x = res_s, sol_s[4:7], float(sol_s[0]), sol_s[1:4]
            score = pos_res + 0.05 * rot_res  # metres + small rotation weight
            if best is None or score < best[0]:
                best = (score, r_t, t_sol, mp, mq, pos_res, rot_res, scale, p_x, rb)

    _, r_t, t, mp, mq, pos_res, rot_res, scale, p_x, rb = best
    # R_X: average of (R_T R_Bi)^T R_Ai, projected back to a rotation
    m = np.einsum("nji,njk->ik", r_t[None] @ rb, ra)
    u, _, vt = np.linalg.svd(m)
    r_x = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    return Calibration(
        rotation=r_t,
        translation=t,
        pos_frame=mp,
        quat_frame=mq,
        pos_error_mm=pos_res * 1000.0,
        rot_error_deg=float(np.degrees(rot_res)),
        samples=n,
        scale=scale,
        extent_m=extent,
        x_rotation=r_x,
        x_offset=np.asarray(p_x, dtype=float),
    )
