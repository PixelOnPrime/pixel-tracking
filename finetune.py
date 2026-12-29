"""Fine tuning: measures how each QR cover really sits on its tracker.

The app starts from the drawing of the cover. A stuck-on cover is always a
little off from that, and that error follows the hand everywhere. While the
tracker is turned slowly in front of the headset, the headset sees where the
cover goes and the tracker says where it goes itself: only one way of sitting
fits both. The result is used only if two halves of the turning agree on it."""

from __future__ import annotations

import time
from typing import Callable, List, Optional, Tuple

import numpy as np

from fusion import MOUNT_POS, MOUNT_ROT, SCALE, tidy, turn, turn_of

LEVER = 0.25  # metres: how much a wrong angle counts against a wrong place
ROUGH = 0.006


def _cross(v: np.ndarray) -> np.ndarray:
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    out[..., 1, 0], out[..., 2, 0], out[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    return out


def solve_mount(pieces: List[tuple], rot: np.ndarray, pos: np.ndarray, fixed: bool = False):
    """One mount for all pieces; every piece (a few seconds) gets its own line-up
    of tracker and room and its own steady slide, because the tracker wanders. A
    piece: cover rotations, cover places, tracker rotations, tracker places, times.
    -> (rotation, place, distances left in metres)"""
    lined = []
    for rc, c, rt, p, _ in pieces:
        r = tidy(np.einsum("nij,kj,nlk->nil", rc, rot, rt).sum(axis=0))
        lined.append([r, np.median(c - (rc @ rot.T) @ pos - SCALE * p @ r.T, axis=0), np.zeros(3)])
    left = []
    for _ in range(15):
        a, g, back, left = np.zeros((6, 6)), np.zeros(6), [], []
        for (rc, c, rt, p, when), (r, t, slide) in zip(pieces, lined):
            n = len(c)
            rw, q, one = rc @ rot.T, SCALE * p @ r.T, np.broadcast_to(np.eye(3), (n, 3, 3))
            u = (when - when.mean())[:, None]
            e = c - rw @ pos - q - t - u * slide
            d = np.einsum("nij,nkj->nik", rw, r @ rt)
            w = np.stack([d[:, 2, 1] - d[:, 1, 2], d[:, 0, 2] - d[:, 2, 0], d[:, 1, 0] - d[:, 0, 1]], 1) / 2
            j = np.concatenate([np.concatenate([-rw @ _cross(pos), -rw], 2),
                                np.concatenate([-rw, 0 * rw], 2) * LEVER], 1).reshape(-1, 6)
            k = np.concatenate([np.concatenate([_cross(q), -one, -one * u[:, :, None]], 2),
                                np.concatenate([-one, 0 * one, 0 * one], 2) * LEVER], 1).reshape(-1, 9)
            both = np.concatenate([e, LEVER * w], 1)
            trust = np.repeat(1 / np.sqrt(1 + (np.linalg.norm(both, axis=1) / ROUGH) ** 2), 6)
            kw = k * trust[:, None]
            h, x, hg = np.linalg.inv(kw.T @ k + 1e-6 * np.eye(9)), kw.T @ j, kw.T @ both.ravel()
            a += (j * trust[:, None]).T @ j - x.T @ h @ x
            g += (j * trust[:, None]).T @ both.ravel() - x.T @ h @ hg
            back.append((h, x, hg))
            left.append(e)
        step = np.zeros(6) if fixed else -np.linalg.solve(a + 1e-6 * np.eye(6), g)
        rot, pos = turn(step[:3]) @ rot, pos + step[3:]
        moved = float(np.abs(step).max())
        for one_, (h, x, hg) in zip(lined, back):
            y = -h @ (hg + x @ step)
            one_[0], one_[1] = tidy(turn(y[:3]) @ one_[0]), one_[1] + y[3:6]
            one_[2] = one_[2] + y[6:]
            moved = max(moved, float(np.abs(y).max()))
        if moved < 1e-6:
            break
    return rot, pos, np.linalg.norm(np.concatenate(left), axis=1)


class FineTuning:
    """The guided routine, one tracker after the other."""

    with_tracking = True  # the covers go on correcting while it runs

    NEED_S, NEED_TURN = 24.0, 14.0  # seconds of turning, and degrees (usual size) about every axis
    WAIT_S, LONGEST_S = 25.0, 90.0
    PIECE_S, PIECE_MIN, PIECE_TURN = 5.0, 40, 12.0
    FITS_M = 0.005  # both halves this close to the drawing: nothing to fix that could be measured
    AGREE_M, AGREE_DEG = 0.0025, 1.5  # the two halves
    MOST_M, MOST_DEG = 0.012, 8.0  # further off than this isn't a cover on its tracker
    FAST_MS = 0.6
    HINTS = ("Now tip it forwards and backwards.", "Now turn it left and right.", "Now roll it, like turning a key.")

    def __init__(self, covers, order: List[Tuple[str, str]], name: Callable, cover_name: Callable, log, voice=None):
        self.covers, self.todo = covers, list(order)  # [(tracker, cover)]
        self.name, self.cover_name, self.log, self.voice = name, cover_name, log, voice
        self.phase, self.message = "waiting", ""
        self.finished_at: Optional[float] = None
        self.results: List[str] = []
        self.good = 0
        self.rows: List[tuple] = []
        self.enough, self.why, self.fits = self.NEED_S, "", False
        self.progress = 0.0
        self.hint = -1
        self.now: Optional[Tuple[str, str]] = None
        self.since = self.last_seen = time.time()
        covers.watch = self.sight
        self._next()

    @property
    def active(self) -> bool:
        return self.phase in ("waiting", "moving")

    def _say(self, text: str) -> None:
        self.message = text
        if self.voice:
            self.voice.say(text, repeat_after=2)

    def _next(self) -> None:
        self.rows, self.progress, self.hint = [], 0.0, -1
        self.enough, self.why, self.fits = self.NEED_S, "", False
        self.since = self.last_seen = time.time()
        if not self.todo:
            self._end("done" if self.good else "failed", " ".join(self.results) or "No tracker with a QR cover is on.")
            return
        self.now, self.phase = self.todo.pop(0), "waiting"
        self._say(f"Hold {self.name(self.now[0])} in front of the headset, so it sees the QR cover.")

    def _end(self, phase: str, message: str) -> None:
        if self.covers.watch == self.sight:
            self.covers.watch = None
        self.phase, self.message, self.now, self.finished_at = phase, message, None, time.time()
        self.log(f"Fine tuning: {message}")
        if self.voice:
            self.voice.say("Fine tuning is done." if phase == "done" else "Fine tuning didn't work.", repeat_after=1)

    def cancel(self) -> None:
        if self.active:
            self._end("failed", "stopped.")

    def info(self, now: float) -> dict:
        return {"kind": "finetune", "phase": self.phase, "how": self.name(self.now[0]) if self.now else "",
                "message": self.message, "seconds_left": 0, "progress": self.progress, "samples": {}}

    # -- from the cameras
    def sight(self, key: str, cover: str, t: float, rot, pos, p_raw, r_raw, good: bool) -> None:
        if not self.active or self.now != (key, cover):
            return
        self.last_seen = time.time()
        if not good:
            return
        if self.rows and t <= self.rows[-1][0]:
            return
        if self.rows and t - self.rows[-1][0] < 0.5 and \
                float(np.linalg.norm(p_raw - self.rows[-1][4])) / (t - self.rows[-1][0]) > self.FAST_MS:
            return  # too fast to be exact
        self.rows.append((t, np.array(rot), np.array(pos), np.array(r_raw), np.array(p_raw)))
        if self.phase == "waiting":
            self.phase, self.since = "moving", time.time()
            self._say("Good. Turn it slowly in all directions, and keep the cover in view.")

    def tick(self, vr, now: float) -> None:
        if not self.active:
            return
        if self.phase == "waiting":
            if now - self.since > self.WAIT_S:
                self.results.append(f"{self.name(self.now[0])}: its QR cover wasn't seen.")
                self._next()
            return
        spread, axes = self._spread()
        seconds = sum(b[0] - a[0] for a, b in zip(self.rows, self.rows[1:]) if b[0] - a[0] < 0.5)
        self.progress = float(min(seconds / self.enough, 1.0) * 0.5 + min(spread[0] / self.NEED_TURN, 1.0) * 0.5)
        if seconds >= self.enough and spread[0] >= self.NEED_TURN:
            if not self._solve():
                self.enough = seconds + 6.0  # not sure yet: a bit more turning
                self._hint(4, "Nearly there. Keep turning it slowly.", now)
        elif now - self.since > self.LONGEST_S and self.fits:
            self.good += 1
            self.results.append(f"{self.name(self.now[0])}: its cover sits right. Nothing to fix.")
            self._next()
        elif now - self.since > self.LONGEST_S:
            self.results.append(f"{self.name(self.now[0])}: " +
                                (self.why or "it wasn't turned enough in every direction."))
            self._next()
        elif now - self.last_seen > 3.0:
            self._hint(3, "The headset can't see the QR cover. Hold it in front of you.", now)
        elif seconds > 7.0 and spread[0] < self.NEED_TURN:
            axis = int(np.argmax(np.abs(axes)))
            self._hint(axis, self.HINTS[axis], now)

    def _hint(self, which: int, text: str, now: float) -> None:
        if which != self.hint and now - getattr(self, "hinted", 0.0) > 5.0:
            self.hint, self.hinted = which, now
            self._say(text)

    def _spread(self) -> Tuple[np.ndarray, np.ndarray]:
        """How much it was turned (degrees), least-turned way first, and that way as the person sees it."""
        if len(self.rows) < 10:
            return np.zeros(3), np.array([0, 1.0, 0])
        rc = np.array([r[1] for r in self.rows[::3]])
        mean = tidy(rc.sum(axis=0))
        size, ways = np.linalg.eigh(np.cov(np.array([turn_of(r @ mean.T) for r in rc]).T))
        head = getattr(self.covers, "head_rot", None)
        way = head.T @ ways[:, 0] if head is not None else ways[:, 0]
        return np.degrees(np.sqrt(np.maximum(size, 0))), way

    # -- the result
    def _pieces(self) -> List[tuple]:
        out, start = [], 0
        for i in range(1, len(self.rows) + 1):
            if i == len(self.rows) or self.rows[i][0] - self.rows[i - 1][0] > 0.5 or \
                    self.rows[i][0] - self.rows[start][0] > self.PIECE_S:
                part = self.rows[start:i]
                start = i
                jump = max((float(np.linalg.norm(b[4] - a[4])) for a, b in zip(part, part[1:])), default=1.0)
                turned = max((float(np.degrees(np.linalg.norm(turn_of(part[0][3].T @ r[3])))) for r in part[::3]), default=0.0)
                # a tracker that lies still says nothing about its cover, only about the cameras
                if len(part) >= self.PIECE_MIN and jump < 0.08 and turned > self.PIECE_TURN:
                    out.append(tuple(np.array([r[k] for r in part]) for k in (1, 2, 3, 4, 0)))
        return out

    def _solve(self) -> bool:
        """True when this tracker is finished, False when more turning is needed."""
        key, cover = self.now
        who = self.name(key)
        pieces = self._pieces()
        if len(pieces) < 4:
            self.why = "the view was interrupted too often. Try again with more light."
            return False
        rot, pos, after = solve_mount(pieces, MOUNT_ROT, MOUNT_POS)
        halves = [solve_mount(pieces[n::2], MOUNT_ROT, MOUNT_POS)[:2] for n in (0, 1)]
        apart = float(np.linalg.norm(halves[0][1] - halves[1][1]))
        turned = float(np.degrees(np.linalg.norm(turn_of(halves[0][0] @ halves[1][0].T))))
        off = float(np.linalg.norm(pos - MOUNT_POS))
        crooked = float(np.degrees(np.linalg.norm(turn_of(rot @ MOUNT_ROT.T))))
        before = solve_mount(pieces, *self.covers.mount(cover), fixed=True)[2]
        self.log(f"Fine tuning {who}: {len(self.rows)} views, sits {off * 1000:.1f} mm and {crooked:.1f} deg from the drawing, "
                 f"halves {apart * 1000:.1f} mm and {turned:.1f} deg apart, fit {np.median(before) * 1000:.1f} -> "
                 f"{np.median(after) * 1000:.1f} mm.")
        if apart > self.AGREE_M or turned > self.AGREE_DEG:
            self.fits = turned < 3.0 and all(float(np.linalg.norm(h[1] - MOUNT_POS)) < self.FITS_M for h in halves)
            self.why = "the measurement didn't repeat well enough, so nothing was changed. Try again, slower and with more light."
            return False
        if off > self.MOST_M or crooked > self.MOST_DEG:
            self.results.append(f"{who}: the cover seems to sit {off * 1000:.0f} mm off. Check that it is on straight.")
        elif np.median(after) > np.median(before) + 1e-5:
            self.good += 1
            self.results.append(f"{who}: already as good as it gets.")
        else:
            self.covers.set_mount(cover, rot, pos)
            self.good += 1
            self.results.append(f"{who}: the cover sat {off * 1000:.1f} mm and {crooked:.1f} degrees off. Fixed.")
        self._next()
        return True
