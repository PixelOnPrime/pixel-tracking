"""Smoother, snappier tracker motion.

The trackers jitter a little when held still, and their poses reach
SteamVR late (radio + processing). VMT gives SteamVR no velocity, so SteamVR
can't predict them like it predicts controllers. This filter:
  * removes jitter when the tracker is (almost) still, but follows fast moves
    straight away (One Euro filter: the cutoff rises with speed);
  * predicts the pose a little ahead in time (velocity x lead time) so a hand
    or controller doesn't trail behind.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

import calib


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuro:
    """One Euro filter for a vector (Casiez et al. 2012)."""

    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.6, d_cutoff: float = 2.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x: Optional[np.ndarray] = None
        self.dx: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.x = self.dx = None

    def __call__(self, x: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        if self.x is None or dt <= 0:
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return self.x, self.dx
        dx_raw = (x - self.x) / dt
        self.dx = self.dx + _alpha(self.d_cutoff, dt) * (dx_raw - self.dx)
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx))
        self.x = self.x + _alpha(cutoff, dt) * (x - self.x)
        return self.x, self.dx


class Steady:
    """A tracker also reports its own speed (from its motion sensor and cameras
    together). A position that leaps while the speed says otherwise is the
    tracker changing its mind about the room, not your hand: the leap is taken
    out, and the QR cover corrects whatever is really wrong."""

    LEAP_M = 0.008
    LATE_S = 0.02  # poses arrive a little unevenly
    GAP_S = 0.1

    def __init__(self):
        self.shift = np.zeros(3)
        self.last: Optional[tuple] = None  # time, position as sent, speed
        self.leaps = 0

    def __call__(self, s) -> None:
        v = s.motion[0] if s.motion is not None else None
        if (s.status & 15) != 2 or v is None or not np.isfinite(v).all():
            self.last = None
            if (s.status & 15) == 2:
                s.motion = None
            else:
                s.position = s.position + self.shift  # (stays where it was)
            return
        raw, v = np.array(s.position, float), np.array(v, float)
        if self.last is not None and 0 < s.t - self.last[0] < self.GAP_S:
            dt = s.t - self.last[0]
            leap = raw - self.last[1] - 0.5 * (v + self.last[2]) * dt
            if float(np.linalg.norm(leap)) > self.LEAP_M + self.LATE_S * float(np.linalg.norm(v)):
                self.shift = self.shift - leap
                self.leaps += 1
        elif self.last is None:
            self.shift = np.zeros(3)  # it was lost: a fresh start
        self.last = (s.t, raw, v)
        s.position = raw + self.shift


class PoseFilter:
    """Per-tracker filter: smooth, then predict `lead_s` seconds ahead."""

    MAX_LEAD_M = 0.12  # never predict a hand further than this
    MAX_LEAD_RAD = 0.6
    RESET_GAP_S = 0.25  # after a pause (or lost tracking) start fresh
    RESET_JUMP_M = 0.5

    # prediction fades in with speed, so a still tracker doesn't shake from it
    STILL_SPEED, MOVING_SPEED = 0.08, 0.30  # m/s
    STILL_TURN, MOVING_TURN = 0.4, 1.5  # rad/s

    # One Euro settings per smoothing level: (min cutoff Hz, speed coefficient)
    LEVELS = {"low": (2.0, 80.0), "medium": (1.0, 60.0), "high": (0.5, 40.0)}
    # a single-frame teleport is a glitch: ignore up to this many in a row
    GLITCH_M = 0.25
    MAX_GLITCH_FRAMES = 4

    def __init__(self, smooth: bool = True, lead_s: float = 0.03,
                 min_cutoff: float = 1.0, beta: float = 60.0):
        self.smooth = smooth
        self.lead_s = lead_s
        self.pos = OneEuro(min_cutoff, beta)
        self.rot = OneEuro(min_cutoff, beta * 0.15)  # on quaternion components
        self.ang_vel = np.zeros(3)
        self.prev_q: Optional[np.ndarray] = None
        self.t: Optional[float] = None
        self.glitches = 0
        self.ignored = 0  # glitches ignored so far (for the log/tests)

    def set_level(self, level: str) -> None:
        min_cutoff, beta = self.LEVELS.get(level, self.LEVELS["medium"])
        self.pos.min_cutoff, self.pos.beta = min_cutoff, beta
        self.rot.min_cutoff, self.rot.beta = min_cutoff, beta * 0.15

    def reset(self) -> None:
        self.pos.reset()
        self.rot.reset()
        self.ang_vel = np.zeros(3)
        self.prev_q = None
        self.t = None
        self.glitches = 0

    def update(self, pos, quat_wxyz, t: float, speed=None) -> Tuple[np.ndarray, np.ndarray]:
        pos = np.asarray(pos, dtype=float)
        q = np.asarray(quat_wxyz, dtype=float)
        q = q / (np.linalg.norm(q) or 1.0)
        if self.t is not None:
            dt = t - self.t
            jump = float(np.linalg.norm(pos - self.pos.x)) if self.pos.x is not None else 0.0
            if dt <= self.RESET_GAP_S and jump > self.GLITCH_M and self.glitches < self.MAX_GLITCH_FRAMES:
                # sudden teleport: keep the last pose unless it sticks (then it is real)
                self.glitches += 1
                self.ignored += 1
                pos = self.pos.x
            elif dt > self.RESET_GAP_S or jump > self.RESET_JUMP_M:
                self.reset()
            else:
                self.glitches = 0
        dt = 0.0 if self.t is None else max(t - self.t, 1e-4)
        self.t = t

        # keep quaternion sign continuous so averaging works
        if self.rot.x is not None and float(np.dot(q, self.rot.x)) < 0:
            q = -q

        if self.smooth:
            p_f, v = self.pos(pos, dt)
            q_f, _ = self.rot(q, dt)
            q_f = q_f / (np.linalg.norm(q_f) or 1.0)
        else:
            p_f, v = self.pos(pos, dt)
            p_f = pos
            self.rot(q, dt)
            q_f = q

        # angular velocity from successive (smoothed) orientations
        if self.prev_q is not None and dt > 0:
            r = calib.quat_wxyz_to_matrix(q_f) @ calib.quat_wxyz_to_matrix(self.prev_q).T
            w = calib.rotvec_from_matrix(r) / dt
            a = _alpha(4.0, dt)
            self.ang_vel = self.ang_vel + a * (w - self.ang_vel)
        self.prev_q = q_f

        if self.lead_s <= 0:
            return p_f, q_f
        still, moving = self.STILL_SPEED, self.MOVING_SPEED
        if speed is not None:  # the tracker's own speed: no delay and no guessing
            v, still, moving = np.asarray(speed, float), 0.02, 0.10
        speed = float(np.linalg.norm(v))
        gain = min(1.0, max(0.0, (speed - still) / (moving - still)))
        step = v * self.lead_s * gain
        n = float(np.linalg.norm(step))
        if n > self.MAX_LEAD_M:
            step *= self.MAX_LEAD_M / n
        turn = float(np.linalg.norm(self.ang_vel))
        gain_r = min(1.0, max(0.0, (turn - self.STILL_TURN) / (self.MOVING_TURN - self.STILL_TURN)))
        rv = self.ang_vel * self.lead_s * gain_r
        a = float(np.linalg.norm(rv))
        if a > self.MAX_LEAD_RAD:
            rv *= self.MAX_LEAD_RAD / a
        q_pred = calib.matrix_to_quat_wxyz(_rotvec_to_matrix(rv) @ calib.quat_wxyz_to_matrix(q_f))
        return p_f + step, q_pred


def _rotvec_to_matrix(rv: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(rv))
    if theta < 1e-9:
        return np.eye(3)
    k = rv / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * kx + (1 - math.cos(theta)) * kx @ kx
