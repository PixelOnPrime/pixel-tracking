"""A tracker and the QR cover on it, used together all the time.

The tracker is smooth and quick, but its idea of the room slowly wanders off.
The headset's view of the cover is right, but shaky, and gone when you look
away. So the tracker gives the movement and every sighting pulls its position
gently to the right place: no switching between the two, and no waiting.

How the cover sits on the tracker is known from the drawing (checked on real
movements: the turn is right to about a degree), so one short
look is enough to line a tracker up."""

from __future__ import annotations

import time
from collections import deque
from typing import Callable, Dict, Optional

import numpy as np

# cover axes -> tracker axes: half a turn about the diagonal between y and z
MOUNT_ROT = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
MOUNT_POS = np.array([-0.0155, -0.003, -0.014])  # the cover's zero point, in the tracker's axes
SCALE = 0.957  # the trackers' metres are a little longer than the headset's


def turn(v: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    x, y, z = v / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)


def turn_of(r: np.ndarray) -> np.ndarray:
    c = float(np.clip((np.trace(r) - 1) / 2, -1, 1))
    a = float(np.arccos(c))
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    s = float(np.linalg.norm(v))
    return v * (a / s) if s > 1e-9 else np.zeros(3)


def tidy(r: np.ndarray) -> np.ndarray:
    u, _, v = np.linalg.svd(r)
    return u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v


def lean(r: np.ndarray) -> float:
    """How far this tips the floor over, in degrees. The headset and the trackers both
    know where down is, so from the one's room to the other's there is only a turn."""
    return float(np.degrees(np.arccos(np.clip(r[1, 1], -1, 1))))


def drift(since: float, far: float = 0.0) -> float:
    """How far off (metres, in every direction) a tracker usually is, this long after the headset saw its cover and
    this far from there. (Measured: a tenth of the way in all, and 2 to 5 cm after minutes.)"""
    return float(np.sqrt(0.006 ** 2 + (0.05 * min(far, 0.8)) ** 2 + min(0.003 ** 2 * max(since, 0.0), 0.03 ** 2)))


class Follow:
    """Where a tracker is, by the headset's cameras alone. The pictures come in
    about a tenth of a second late, so its speed carries it on to now."""

    ACCEL = 0.7  # how lively a hand is, m/s2 ...
    BLUR_M = 0.004  # ... and how shaky one sighting
    FADE_S = 0.2  # the speed is believed for about this long
    GAP_S, LEAD_MAX_S = 0.4, 0.25
    ODD_M, NEAR_M = 0.15, 0.04
    STILL, MOVING = 0.04, 0.15  # m/s: a hand held still isn't carried on at all

    def __init__(self):
        self.x: Optional[np.ndarray] = None
        self.v, self.p, self.t, self.odd = np.zeros(3), np.zeros((2, 2)), -1e9, 0
        self.wild, self._votes = False, 0  # the tracker's own position can't be trusted now

    WILD_M, FINE_M, VOTES = 0.12, 0.05, 4

    def judge(self, off_m: float) -> None:
        """How far apart the two were at the moment of a picture."""
        against = off_m < self.FINE_M if self.wild else off_m > self.WILD_M
        self._votes = self._votes + 1 if against else 0
        if self._votes >= self.VOTES:
            self.wild, self._votes = not self.wild, 0

    def doubt(self) -> None:
        self.wild, self._votes = True, 0

    def see(self, t: float, z: np.ndarray, flat: Optional[np.ndarray] = None) -> None:
        """flat: see Fused.see"""
        dt = t - self.t
        if dt <= 0:
            return
        if self.x is None or dt > self.GAP_S:
            self.x, self.v, self.t, self.odd = np.array(z, float), np.zeros(3), t, 0
            self.p = np.diag([self.BLUR_M ** 2, 0.25])
            return
        e = np.exp(-dt / self.FADE_S)
        a = np.array([[1.0, self.FADE_S * (1 - e)], [0.0, e]])
        self.x, self.v, self.t = self.x + a[0, 1] * self.v, self.v * e, t
        self.p = a @ self.p @ a.T + self.ACCEL ** 2 * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        miss = z - self.x
        if float(np.linalg.norm(miss)) > self.ODD_M and self.odd < 2:
            self.odd += 1  # one false reading; three in a row are real
            return
        self.odd = 0
        if flat is not None and float(np.linalg.norm(miss)) < self.NEAR_M:
            miss = flat @ miss
        k = self.p[:, 0] / (self.p[0, 0] + self.BLUR_M ** 2)
        self.x, self.v = self.x + k[0] * miss, self.v + k[1] * miss
        self.p = self.p - np.outer(k, self.p[0])

    def state(self) -> tuple:
        return self.x, self.v, self.t

    def at(self, t: float, state: Optional[tuple] = None) -> np.ndarray:
        x, v, t0 = state or self.state()
        dt = min(max(t - t0, 0.0), self.LEAD_MAX_S)
        speed = float(np.linalg.norm(v))
        go = float(np.clip((speed - self.STILL) / (self.MOVING - self.STILL), 0, 1))
        return x + go * self.FADE_S * (1 - np.exp(-dt / self.FADE_S)) * v


class Fused:
    """Tracker map -> SteamVR for one tracker, kept right by its cover."""

    TAU_S = 0.30  # small errors are pulled in over this time ...
    TAU_FAST_S = 0.06  # ... big ones (the tracker is losing its place) nearly at once
    TAU_CALM_S = 1.5  # ... and while the hand is still and nearly right, slowly
    MOVING_MS, CALM_M = 0.15, 0.015
    SMALL_M, BIG_M = 0.03, 0.10
    LASTING_S = 0.20
    TAU_YAW_S, TAU_TILT_S = 2.0, 15.0
    JUMP_M, JUMP_DEG = 0.25, 35.0  # beyond this: another map, or a false reading
    JUMP_SEEN = 6  # (told apart by seeing it this many times in a row)
    GLANCE_M, GLANCE_SEEN = 0.12, 3  # after a while out of sight one picture isn't enough for a big correction
    # Back from being lost it is often somewhere else by the same amount all the time. Its cover
    # says so in single glimpses, seconds apart: when a few of them agree, that is what is right.
    LEAN_DEG, LEVEL_DEG = 25.0, 8.0  # a small flat code can be taken for one tipped the other way: no
    AGREE_M, AGREE_KEEP_S, AGREE_S, AGREE_SEEN, AGREE_MAX_M = 0.06, 8.0, 0.15, 4, 1.2
    # It lost its own place since its cover was last seen: then the first look at the cover is right and
    # it is wrong. (Measured: of 30 000 readings not one was more than 8 cm off.)
    SNAP_M, SNAP_DEG = 0.03, 15.0
    # Out of sight for this long, a hand has wandered off by a tenth of its way, and by more when the headset lost
    # its own place meanwhile. Then the first look counts in full, and the next ones are averaged with it. (Until
    # 1.29.0 short looks hardly moved it: a hand could stay 24 cm wrong through 32 looks.)
    GONE_S, FEW = 0.4, 6
    ONE_M = 0.30  # further than this it takes a second look that says the same (one of 189 first looks was 55 mm off, none more)

    def __init__(self, scale: float = SCALE, mount: tuple = (MOUNT_ROT, MOUNT_POS)):
        self.scale = scale
        self.mount = mount  # how the cover sits on this tracker
        self.rot: Optional[np.ndarray] = None
        self.pos: Optional[np.ndarray] = None
        self.t = -1e9  # last sighting used
        self.first = -1e9
        self.err_mm = 0.0
        self.anew = False  # line it up from nothing at the next sight
        self.rough = False  # last put right by the webcam, which only roughly knows how far away it is
        self.speed = 0.0
        self.looks = 0  # since it is back in sight
        self.kept: Optional[tuple] = None  # (rot, pos) from before it lost its own place, while the headset gives it one
        self.deep: Optional[tuple] = None  # (rot, pos, its own place, when): the last time its distance was seen exactly
        self._raw: Optional[np.ndarray] = None
        self._odd: list = []
        self._odd_t = -1e9
        self._lasting = np.zeros(3)
        self._off: deque = deque()  # the last big errors that weren't used: (time, how far and where to)

    @staticmethod
    def tracker_from_cover(rot: np.ndarray, pos: np.ndarray, mount: tuple = (MOUNT_ROT, MOUNT_POS)):
        r = rot @ mount[0].T
        return r, pos - r @ mount[1]

    def place(self, p_raw: np.ndarray, r_raw: np.ndarray):
        return self.scale * (self.rot @ p_raw) + self.pos, self.rot @ r_raw

    held = np.zeros(3)

    def set(self, rot: np.ndarray, pos: np.ndarray) -> None:
        self.rot, self.pos = np.array(rot, float), np.array(pos, float)
        self.deep = None

    def _line_up(self, t: float, seen: list) -> None:
        self.rot = tidy(np.mean([r @ rr.T for r, _, rr, _ in seen], axis=0))
        if lean(self.rot) > self.LEVEL_DEG:
            self.rot = turn(np.array([0.0, float(np.arctan2(self.rot[0, 2] - self.rot[2, 0], self.rot[0, 0] + self.rot[2, 2])), 0.0]))
        self.pos = np.median([p - self.scale * (self.rot @ pr) for _, p, _, pr in seen], axis=0)
        self.t = self.first = t
        self._odd, self.anew = [], False

    def _agreed(self, t: float, e: np.ndarray, shaky: bool) -> Optional[np.ndarray]:
        """The same big error in one glimpse after another, also when they are far apart."""
        self._off.append((t, e))
        while self._off and t - self._off[0][0] > self.AGREE_KEEP_S:
            self._off.popleft()
        if float(np.linalg.norm(e)) > self.AGREE_MAX_M:
            return None
        n = 2 if self.looks == 1 else self.AGREE_SEEN - 1 if shaky else self.AGREE_SEEN
        last = list(self._off)[-n:]
        if len(last) < n or last[-1][0] - last[0][0] < (self.AGREE_S / 2 if shaky else self.AGREE_S):
            return None
        d = np.array([x[1] for x in last])
        mid = np.median(d, axis=0)
        return mid if float(np.max(np.linalg.norm(d - mid, axis=1))) < self.AGREE_M else None

    # One camera alone tells very well in which direction a cover is, and seven times less well how far away
    # (measured: 0.6 and 4.5 mm; 1.4 mm when both cameras see it).
    DEPTH = 0.3
    NEAR_M = 0.04  # (only for small errors: a hand that is really wrong is put right at once)

    @classmethod
    def flattened(cls, ray: np.ndarray) -> np.ndarray:
        """Takes an error for what it is worth, when one camera saw it along this ray."""
        ray = np.asarray(ray, float) / max(float(np.linalg.norm(ray)), 1e-9)
        return np.eye(3) - (1 - cls.DEPTH) * np.outer(ray, ray)

    def see(self, t: float, code_rot, code_pos, p_raw, r_raw, trust: float = 1.0, lost: bool = False,
            shaky: bool = False, flat: Optional[np.ndarray] = None, ray: Optional[np.ndarray] = None, lost_since: Optional[bool] = None) -> str:
        """One sighting of the cover, with the tracker's own pose at that moment.
        shaky: it lost its own place since the last sighting that was used.
        flat: only one camera saw it, so its distance counts less (see flattened).
        ray: the way from the headset to it, for the same reason (see _as_deep). lost_since: like shaky, for that."""
        r, p = self.tracker_from_cover(code_rot, code_pos, self.mount)
        if lean(r @ r_raw.T) > self.LEAN_DEG:
            return "misread"
        exact = ray is None
        if not exact and not lost and self.rot is not None and not self.anew:
            p, exact = self._as_deep(t, p, p_raw, ray, shaky if lost_since is None else lost_since)
            flat = None
        what = self._see(t, r, p, p_raw, r_raw, trust, lost, shaky, flat)
        if exact and what in ("ok", "moved", "lined up") and self.rot is not None:
            self.deep = (self.rot, self.pos, np.array(p_raw, float), t)
        return what

    # What isn't read by both cameras is right to a few millimetres sideways, but 1 to 6 cm wrong in its distance, and
    # by the same amount for as long as the hand rests: no number of looks makes that better.
    DEEP = 0.06  # (metres for every metre away; measured)

    def _as_deep(self, t: float, p: np.ndarray, p_raw: np.ndarray, ray: np.ndarray, shaky: bool) -> tuple:
        """(the place with the distance that is most likely, is that as good as exact?)"""
        far = max(float(np.linalg.norm(ray)), 0.05)
        ray = np.asarray(ray, float) / far
        rot, pos, was, when = self.deep if self.deep is not None else (self.rot, self.pos, p_raw, self.t)
        along = float(ray @ (p - self.scale * (rot @ p_raw) - pos))
        own, rough = drift(t - when, self.scale * float(np.linalg.norm(p_raw - was))), self.DEEP * far
        if shaky or abs(along) > 3.0 * np.hypot(own, rough):  # its own distance is worth nothing any more
            return p, True
        return p - ray * along * rough ** 2 / (own ** 2 + rough ** 2), False

    def _see(self, t: float, r, p, p_raw, r_raw, trust: float, lost: bool, shaky: bool, flat: Optional[np.ndarray]) -> str:
        if lost:  # the tracker has no position of its own: the headset gives it
            if self.rot is None:
                return "looking"
            if self.kept is None:
                self.kept = (self.rot, self.pos)
            here, _ = self.place(p_raw, r_raw)
            self.err_mm = float(np.linalg.norm(p - here)) * 1000
            step = p - here
            if flat is not None and t - self.t < 0.3 and float(np.linalg.norm(step)) < self.NEAR_M:
                step = flat @ step
            self.pos = self.pos + (0.7 if t - self.t < 0.3 else 1.0) * step
            # it still turns by itself, and that slowly wanders off too
            w, dt = turn_of(r @ (self.rot @ r_raw).T), min(max(t - self.t, 0.0), 0.12)
            if float(np.linalg.norm(w)) < np.radians(self.JUMP_DEG):
                spot = self.scale * (self.rot @ p_raw) + self.pos
                self.rot = tidy(turn(np.array([0.0, w[1] * (1 - np.exp(-dt / self.TAU_YAW_S)), 0.0])) @ self.rot)
                self.pos = spot - self.scale * (self.rot @ p_raw)
                self._odd = []
            else:  # it started turning from another point
                self._odd.append((r, p, r_raw, p_raw))
                if len(self._odd) >= self.JUMP_SEEN:
                    self._line_up(t, self._odd[-self.JUMP_SEEN:])
            self.t = t
            self.held = here + step
            return "held"
        self.kept = None
        now = (r, p, r_raw, p_raw)
        if self.rot is None or self.anew:
            self._odd.append(now)
            if len(self._odd) < self.JUMP_SEEN:
                return "looking"
            self._line_up(t, self._odd[-self.JUMP_SEEN:])
            return "lined up"
        here, r_here = self.place(p_raw, r_raw)
        e, w = p - here, turn_of(r @ r_here.T)
        size, deg = float(np.linalg.norm(e)), float(np.degrees(np.linalg.norm(w)))
        self.err_mm = size * 1000
        self.looks = 1 if t - self.t > self.GONE_S else self.looks + 1
        if self.SNAP_M < size <= (self.AGREE_MAX_M if shaky else self.ONE_M if self.looks == 1 else 0.0) and deg <= self.SNAP_DEG:
            self.pos, self.t = self.pos + e, t
            self._odd, self._lasting = [], np.zeros(3)
            self._off.clear()
            return "moved"
        if t - self._odd_t > 1.0:
            self._odd = []  # odd ones only count together when they come together
        self._odd_t = t
        if deg <= self.JUMP_DEG and (size > self.JUMP_M or size > self.GLANCE_M and t - self.t > 0.5):
            agreed = self._agreed(t, e, shaky)
            if agreed is not None:  # (only moved: one small picture says little about how it is turned)
                self.pos, self.t = self.pos + agreed, t
                self._odd, self._lasting = [], np.zeros(3)
                self._off.clear()
                return "moved"
        if self.GLANCE_M < size <= self.JUMP_M and deg <= self.JUMP_DEG and t - self.t > 0.5:
            self._odd.append(now)
            last = [self.tracker_offset(x) for x in self._odd[-self.GLANCE_SEEN:]]
            if len(last) < self.GLANCE_SEEN or \
                    float(np.max(np.linalg.norm(np.array(last) - np.median(last, axis=0), axis=1))) > 0.05:
                return "odd"
        if size > self.JUMP_M or deg > self.JUMP_DEG:
            self._odd.append(now)
            if len(self._odd) < self.JUMP_SEEN:
                return "odd"
            last = [self.tracker_offset(x) for x in self._odd[-self.JUMP_SEEN:]]
            if float(np.max(np.linalg.norm(np.array(last) - np.median(last, axis=0), axis=1))) > 0.12:
                self._odd = self._odd[-self.JUMP_SEEN:]
                return "odd"  # the readings don't agree with each other either
            self._line_up(t, self._odd[-self.JUMP_SEEN:])
            return "lined up"
        self._off.clear()
        self._odd = []
        dt = min(max(t - self.t, 0.0), 0.12)
        self.t = t
        if self._raw is not None and dt > 1e-3:
            speed = self.scale * float(np.linalg.norm(p_raw - self._raw)) / dt
            self.speed += (1 - np.exp(-dt / 0.15)) * (speed - self.speed)
        self._raw = np.array(p_raw)
        if flat is not None and size < self.NEAR_M:
            e = flat @ e
        # In a fast move a sighting is blurred and a little early or late: only an error
        # that stays the same is worth hurrying for.
        self._lasting = self._lasting + (1 - np.exp(-dt / self.LASTING_S)) * (e - self._lasting)
        size = float(np.linalg.norm(self._lasting))
        f = float(np.clip((size - self.SMALL_M) / (self.BIG_M - self.SMALL_M), 0, 1))
        # A hand held still shouldn't tremble with the pictures: only what stays wrong is corrected.
        calm = float(np.clip(1 - self.speed / self.MOVING_MS, 0, 1)) * float(np.clip(2 - size / self.CALM_M, 0, 1))
        tau = (self.TAU_S * (1 - f) + self.TAU_FAST_S * f) * (1 - calm) + self.TAU_CALM_S * calm
        gain = max(1 - np.exp(-dt / tau), 1.0 / self.looks if self.looks <= self.FEW else 0.0) * trust
        w = w * np.array([1 - np.exp(-dt / self.TAU_TILT_S), 1 - np.exp(-dt / self.TAU_YAW_S),
                          1 - np.exp(-dt / self.TAU_TILT_S)]) * trust
        self.rot = tidy(turn(w) @ self.rot)
        self.pos = here + gain * e - self.scale * (self.rot @ p_raw)
        return "ok"

    def tracker_offset(self, seen) -> np.ndarray:
        r, p, r_raw, p_raw = seen
        return p - self.scale * ((r @ r_raw.T) @ p_raw)


class Covers:
    """Finds out which cover is on which tracker, by how they move, and keeps
    every tracker with a cover right."""

    PAIR_S = 3.0
    PAIR_MIN = 25
    AGAIN_MIN = 6  # the same cover on the same tracker as last time: a glance is enough
    SHIFT_M = 0.3  # the headset lost its place, and everything it sees is somewhere else now
    LATE_S = 0.01  # the tracker's poses arrive a little later than the headset's
    LEARN_AFTER_S = 2.0

    def __init__(self, cfg: dict, covers, name, log, dirty):
        self.cfg, self.covers, self.name, self.log, self.dirty = cfg, set(covers), name, log, dirty
        self.on: Dict[str, str] = {}  # tracker -> cover ("marker4")
        self.fused: Dict[str, Fused] = {}
        self.out: Dict[str, tuple] = {}  # tracker -> (rot, pos, scale, time of the last sighting), for the sender
        self.follow: Dict[str, Follow] = {}  # tracker -> the same by the cameras alone, for when it is lost
        self.seen: Dict[str, deque] = {}
        self.tried: Dict[str, float] = {}
        self.misfit: Dict[str, float] = {}
        self.last_raw: Dict[str, tuple] = {}
        self.wait: Dict[str, deque] = {}
        self.relined: Dict[str, deque] = {}
        self.errs: Dict[str, list] = {}
        self.recent: Dict[str, deque] = {}  # the last corrections, for the window
        # turned out to be wrong once, or its cover was changed: match it by movement
        self.doubt: set = set(cfg.get("covers_anew") or [])
        self.last_cell: Dict[str, float] = {}
        self.saved = 0.0
        # tracker -> (rot, pos, its own place, when): how the headset saw it last. What the webcam said since isn't in it.
        self.eyes: Dict[str, tuple] = {}
        self.home: Dict[str, tuple] = {}  # tracker -> (rot, pos, when) from before the headset lost its place
        self.since = float("inf")
        self.fresh_room: Optional[Callable[[str], None]] = None
        self.watch: Optional[Callable] = None  # fine tuning looks on
        self.head_rot: Optional[np.ndarray] = None
        self.whole_since: Optional[Callable[[str], float]] = None  # since when a tracker never lost its own place
        self.learn: Optional[Callable] = None  # (tracker, raw position, true position, rotation)

    def mount(self, cover: str) -> tuple:
        """How this cover sits: measured by fine tuning, else as drawn."""
        d = (self.cfg.get("cover_fit") or {}).get(cover)
        try:
            rot, pos = tidy(np.array(d["rotation"], float).reshape(3, 3)), np.array(d["offset"], float).reshape(3)
            if np.isfinite(rot).all() and float(np.linalg.norm(pos - MOUNT_POS)) < 0.02:
                return rot, pos
        except (TypeError, KeyError, ValueError):
            pass
        return MOUNT_ROT, MOUNT_POS

    def set_mount(self, cover: str, rot: Optional[np.ndarray], pos: Optional[np.ndarray] = None) -> None:
        """Use this from now on (None = back to the drawing)."""
        fits = self.cfg.setdefault("cover_fit", {})
        if rot is None:
            fits.pop(cover, None)
        else:
            fits[cover] = {"rotation": np.asarray(rot).tolist(), "offset": np.asarray(pos).tolist(),
                           "when": time.strftime("%Y-%m-%d %H:%M")}
        self.dirty()
        key = self.owner(cover)
        if key is None:
            return
        f = self.fused[key]
        if f.rot is not None and f._raw is not None:  # turn over to the new fit without a jump
            old_r, old_p = f.mount
            new_r, new_p = self.mount(cover)
            # the cover stays where it is seen, the tracker moves under it
            last = self.last_raw.get(key)
            if last is not None:
                p_raw, r_raw = last
                r = f.rot @ r_raw
                spot = f.scale * (f.rot @ p_raw) + f.pos + r @ old_p
                turned = r @ old_r @ new_r.T
                f.rot = tidy(turned @ r_raw.T)
                f.pos = spot - turned @ new_p - f.scale * (f.rot @ p_raw)
                f.deep = None
        f.mount = self.mount(cover)

    def _wears(self, key: str, cover: str) -> None:
        """A cover is on one tracker only: whoever had it before (or this same
        tracker, before its serial number was known) lets go of it."""
        for k in [k for k, c in self.on.items() if c == cover and k != key]:
            self.forget(k)
        self.on[key] = cover

    def owner(self, cover: str) -> Optional[str]:
        return next((k for k, c in self.on.items() if c == cover), None)

    def unsure(self, key: str) -> bool:
        """It lost its own place since its cover was last seen: what it says about where it is can't be trusted."""
        f = self.fused.get(key)
        return f is not None and self.whole_since is not None and 1e17 > self.whole_since(key) > f.t

    def sight(self, cover: str, t: float, rot, pos, trackers: dict, rough: bool = False, ray: Optional[np.ndarray] = None) -> None:
        """trackers: name -> (own position, own rotation, has a position) at time t. rough: seen by the webcam.
        ray: the way from the headset to it, when only one of its cameras saw it."""
        if cover not in self.covers:
            return
        d = self.seen.setdefault(cover, deque())
        d.append((t, rot, pos, trackers))
        while d and t - d[0][0] > self.PAIR_S:
            d.popleft()
        key = self.owner(cover)
        if key is None or key not in trackers:
            if t - self.tried.get(cover, -1e9) > (0.1 if cover in self.known_covers() else 0.4):
                self.tried[cover] = t
                self._pair(cover, t)
            return
        p_raw, r_raw, good = trackers[key]
        if self.watch is not None:
            self.watch(key, cover, t, rot, pos, p_raw, r_raw, good)
        f = self.fused[key]
        self.last_raw[key] = (p_raw, r_raw)
        before = (f.rot, f.pos, f.t)
        if f.rough and not rough:  # the headset sees it again: that counts in full
            f.t = min(f.t, t - f.GONE_S - 0.01)
        flat = Fused.flattened(ray) if ray is not None else None
        gone = self.unsure(key)
        what = f.see(t, rot, pos, p_raw, r_raw, lost=not good, shaky=gone or f.rough and not rough, flat=flat, ray=ray, lost_since=gone)
        if what not in ("misread", "odd", "looking"):
            f.rough = rough and (f.rough or what in ("moved", "held"))
        if what == "misread":
            self._check(cover, key, t, rot, r_raw)  # (or it is on another tracker now)
            return
        by = self.follow.setdefault(key, Follow())
        by.see(t, f.tracker_from_cover(rot, pos, f.mount)[1], flat)
        if good:
            by.judge(f.err_mm / 1000 if what in ("ok", "odd") else 1.0)
        self._check(cover, key, t, rot, r_raw)
        if f.rot is None or self.owner(cover) != key:
            return
        self.out[key] = (f.rot, f.pos, f.scale, t)
        if not rough and what != "odd":
            self.eyes[key] = (f.rot, f.pos, np.array(p_raw), t)
        if what == "ok":
            self.recent.setdefault(key, deque(maxlen=50)).append(f.err_mm)
        e = self.errs.setdefault(key, [t])
        if what != "odd":  # (a false reading corrects nothing)
            e.append(f.err_mm)
        if t - e[0] > 15.0 and len(e) > 1:
            self.log(f"{self.name(key)}: corrected by its QR cover {len(e) - 1} times, usually "
                     f"{np.median(e[1:]):.0f} mm, at most {max(e[1:]):.0f} mm.")
            del self.errs[key]
        if what == "lined up":
            self.wait.pop(key, None)
            self._all_moved(key, before, p_raw, t)
            again = self.relined.setdefault(key, deque())
            again.append(t)
            while t - again[0] > 10.0:
                again.popleft()
            if len(again) >= 4:  # never stays right: another tracker's cover, or it is losing its place
                again.clear()
                if self._swapped(cover, key):
                    return
            self.log(f"{self.name(key)}: lined up with its QR cover.")
        elif what == "moved":
            self.wait.pop(key, None)
            self._all_moved(key, before, p_raw, t)
            self.log(f"{self.name(key)}: put back to where its QR cover is ({f.err_mm / 10:.0f} cm).")
        elif what == "ok":
            self._learn(key, t, p_raw, f)
        if t - self.saved > 5.0 or what in ("lined up", "moved"):
            self.saved = t
            self._save(cover, key, t)

    def _all_moved(self, key: str, before: tuple, p_raw: np.ndarray, t: float) -> None:
        """This tracker never lost its place, yet the headset now sees it somewhere
        else: then the headset lost its own place, and the other trackers moved
        along with it. They don't have to be looked at first."""
        rot, pos, seen = before
        f = self.fused[key]
        if rot is None or seen < 0 or self.whole_since is None or self.whole_since(key) > seen - 0.5:
            return
        was, here = f.scale * (rot @ p_raw) + pos, f.scale * (f.rot @ p_raw) + f.pos
        if float(np.linalg.norm(here - was)) < self.SHIFT_M:
            return
        r = turn(np.array([0.0, turn_of(f.rot @ rot.T)[1], 0.0]))  # (the floor stays level)
        self.home.setdefault(key, (rot, pos, t))
        for k, o in self.fused.items():
            # one that was seen after this one may have been put right already
            if k == key or o.rot is None or o.t > seen + 1.0 or self.whole_since(k) > o.t - 0.5:
                continue
            self.home.setdefault(k, (o.rot, o.pos, t))
            o.set(r @ o.rot, r @ (o.pos - was) + here)
            if k in self.eyes:
                self.eyes[k] = (o.rot, o.pos, *self.eyes[k][2:])
            o._odd = []
            self.out[k] = (o.rot, o.pos, o.scale, o.t)
            self.follow.pop(k, None)
            self.wait.pop(k, None)
            self.log(f"{self.name(k)}: moved along with {self.name(key)}, because the headset had lost its place.")

    def by_eyes(self, key: str, t: float, p_raw: np.ndarray) -> tuple:
        """(where it is by the headset alone, how far off that may be), for the webcam."""
        f, e = self.fused.get(key), self.eyes.get(key)
        if f is None or f.rot is None or e is None:
            return None, 0.3
        rot, pos, was, when = e
        far = f.scale * float(np.linalg.norm(p_raw - was))
        lost = self.whole_since is not None and 1e17 > self.whole_since(key) > when
        return f.scale * (rot @ p_raw) + pos, 0.3 if lost else drift(t - when, far)

    AGAIN_M, AGAIN_S = 0.5, 5.0

    def found_itself(self, key: str, now: float, p_raw: np.ndarray) -> bool:
        """A tracker has a place of its own again. While it had none, its last one stood still and the headset said where
        it was; what came out of that means nothing for the new one. It knows the room as before, so what was right
        before is right again, to a hand's width. (Else a hand can stay half a metre beside its place for minutes.)"""
        f = self.fused.get(key)
        if f is None or f.kept is None or f.rot is None:
            return False
        (rot, pos), f.kept = f.kept, None
        spot, seen = f.scale * (rot @ p_raw) + pos, f.t
        if now - seen < self.AGAIN_S and float(np.linalg.norm(spot - f.held)) > self.AGAIN_M:
            f.set(f.rot, f.held - f.scale * (f.rot @ p_raw))  # (it found another room: the hand stays where it was seen)
        else:
            f.set(rot, pos)
        self.eyes.pop(key, None)
        self.follow.pop(key, None)
        self.out[key] = (f.rot, f.pos, f.scale, seen)
        return True

    HOME_S, HOME_M = 600.0, 0.30

    def head_leapt(self, d: np.ndarray) -> None:
        """The headset found its place again, and all that it sees is somewhere else at once: the
        trackers go along, so that every hand stays where it is for you."""
        for k, f in self.fused.items():
            if f.rot is None:
                continue
            f.pos = f.pos + d
            if f.deep is not None:
                f.deep = (f.deep[0], f.deep[1] + d, *f.deep[2:])
            f._odd = []
            f._off.clear()
            if k in self.eyes:
                self.eyes[k] = (self.eyes[k][0], self.eyes[k][1] + d, *self.eyes[k][2:])
            if k in self.out:
                self.out[k] = (f.rot, f.pos, f.scale, self.out[k][3])
            by = self.follow.get(k)
            if by is not None and by.x is not None:
                by.x = by.x + d
            self.wait.pop(k, None)

    def back_home(self, now: float, raw: Dict[str, np.ndarray]) -> list:
        """... and then it is mostly where it was before all that: exactly the old place fits again."""
        done, homes, self.home = [], self.home, {}
        for k, (rot, pos, when) in homes.items():
            f, p = self.fused.get(k), raw.get(k)
            if f is None or f.rot is None or p is None or now - when > self.HOME_S or \
                    self.whole_since is None or self.whole_since(k) > when - 0.5:
                continue
            if float(np.linalg.norm(f.scale * (rot @ p) + pos - f.scale * (f.rot @ p) - f.pos)) < self.HOME_M:
                f.set(rot, pos)
                if k in self.eyes:
                    self.eyes[k] = (f.rot, f.pos, *self.eyes[k][2:])
                self.out[k] = (f.rot, f.pos, f.scale, self.out[k][3]) if k in self.out else (f.rot, f.pos, f.scale, -1e9)
                done.append(k)
        return done

    def known_covers(self) -> set:
        per = self.cfg.get("per_tracker_calibration") or {}
        return {self._was_on(k) for k in {*per, *(self.cfg.get("cover_of") or {})} if k not in self.on and k not in self.doubt}

    def _was_on(self, key: str) -> Optional[str]:
        return (self.cfg.get("cover_of") or {}).get(key) or \
            ((self.cfg.get("per_tracker_calibration") or {}).get(key) or {}).get("device")

    def uses_cover(self, key: str, t: float) -> bool:
        """It is worn with a cover: nothing else should calibrate it, also while
        that cover is out of sight or not matched yet."""
        cover = self._was_on(key)
        if cover not in self.covers:
            return False
        self.since = min(self.since, t)
        d = self.seen.get(cover)
        return t - max(self.since, d[-1][0] if d else -1e9) < self.IN_USE_S

    IN_USE_S = 900.0

    def _fit(self, rows: list, known: bool = False, mount: tuple = (MOUNT_ROT, MOUNT_POS)) -> Optional[tuple]:
        """How well a cover's movement matches a tracker's; None = can't be it."""
        turns = np.array([Fused.tracker_from_cover(r, p, mount)[0] @ rr.T for r, p, _, rr in rows])
        mean = tidy(turns.mean(axis=0))
        apart = np.degrees(np.arccos(np.clip((np.einsum("ij,nij->n", mean, turns) - 1) / 2, -1, 1)))
        spread = float(np.sqrt(np.mean(apart ** 2)))
        tilt = float(np.degrees(np.arccos(np.clip(mean[1, 1], -1, 1))))
        r0 = rows[0][3]
        moved = max(float(np.degrees(np.linalg.norm(turn_of(r0.T @ x[3])))) for x in rows[::3])
        if spread > 7.0 or tilt > 10.0 or (moved < 25.0 and not known):
            return None
        left = np.array([Fused.tracker_from_cover(r, p, mount)[1] - SCALE * (mean @ pr) for r, p, pr, _ in rows])
        x = np.linspace(-1, 1, len(left))
        left = left - left.mean(axis=0)
        left = left - np.outer(x, (x @ left) / (x @ x))
        scatter = float(np.sqrt(np.mean(np.sum(left ** 2, axis=1))))
        return (spread + scatter * 200, mean) if scatter < 0.035 else None

    AGAIN_DEG = 12.0

    def _as_before(self, cover: str, t: float) -> bool:
        """The cover and the tracker from last time, and it is turned the way it should be: one look is enough. (After
        a start a tracker finds itself 10 or 25 cm beside its old place, and stayed there until you stared at it.)"""
        _, rot, pos, trackers = self.seen[cover][-1]
        for key, (p_raw, r_raw, good) in trackers.items():
            if not good or key in self.on or key in self.doubt or self._was_on(key) != cover:
                continue
            d = (self.cfg.get("per_tracker_calibration") or {}).get(key) or {}
            if d.get("device") != cover or not np.allclose(d.get("quat_frame", 0), np.diag([-1.0, -1.0, 1.0])):
                continue
            f = Fused(mount=self.mount(cover))
            f.set(tidy(np.array(d["rotation"], float).reshape(3, 3)), np.array(d["translation"], float))
            r, p = f.tracker_from_cover(rot, pos, f.mount)
            here, r_here = f.place(p_raw, r_raw)
            if float(np.degrees(np.linalg.norm(turn_of(r @ r_here.T)))) > self.AGAIN_DEG or \
                    float(np.linalg.norm(p - here)) > f.AGREE_MAX_M or lean(f.rot) > f.LEVEL_DEG:
                continue
            f.see(t, rot, pos, p_raw, r_raw, shaky=True)
            f.first = t
            self._begin(cover, key, f, t)
            return True
        return False

    def _pair(self, cover: str, t: float) -> None:
        if self._as_before(cover, t):
            return
        d = self.seen[cover]
        best = None
        for key in {k for x in d for k in x[3]}:
            if key in self.on:
                continue
            rows = [(x[1], x[2], x[3][key][0], x[3][key][1]) for x in d if key in x[3] and x[3][key][2]]
            known = self._was_on(key) == cover and key not in self.doubt  # same one as last time: no need to wait
            if known and not rows and len(d) >= self.AGAIN_MIN and not any(x[3][key][2] for x in d if key in x[3]):
                self._hold(cover, key, t)  # it has no position (yet): the headset can already show it
                return
            if len(rows) < (self.AGAIN_MIN if known else self.PAIR_MIN):
                continue
            fit = self._fit(rows, known, self.mount(cover))
            if fit is not None and (best is None or fit[0] < best[0]):
                best = (fit[0], key, rows)
        if best is None:
            clear = self._clearly(cover)
            if clear is None:
                return
            key, rows = clear
            if not rows:
                self._hold(cover, key, t)
                return
            if len(rows) < Fused.JUMP_SEEN:
                return
        else:
            _, key, rows = best
        f = Fused(mount=self.mount(cover))
        for r, p, pr, rr in rows[-Fused.JUMP_SEEN:]:
            f.see(t, r, p, pr, rr)
        self._begin(cover, key, f, t)

    def _begin(self, cover: str, key: str, f: Fused, t: float) -> None:
        self._wears(key, cover)
        old = (self.cfg.get("per_tracker_calibration") or {}).get(key) or {}
        if self.fresh_room is not None and \
                float(np.linalg.norm(np.array(old.get("x_offset") or [9.0] * 3) - self.mount(cover)[1])) > 0.012:
            self.fresh_room(key)  # its spots were learned with a less exact fit of the cover
        self.fused[key] = f
        self.misfit.pop(key, None)
        self.doubt.discard(key)
        if key in (self.cfg.get("covers_anew") or []):
            self.cfg["covers_anew"] = [k for k in self.cfg["covers_anew"] if k != key]
        self.out[key] = (f.rot, f.pos, f.scale, t)
        self._save(cover, key, t)
        self.log(f"{self.name(key)}: this is the one with the {self.covers_name(cover)}. Lined up.")

    CLEAR_MIN = 12

    def _clearly(self, cover: str) -> Optional[tuple]:
        """Too few or too rough pictures for a sure fit, or a tracker without a
        position: still, it is the one that turns like this cover, if none of the
        others comes close. (tracker, its rows with a position)"""
        d, spread = list(self.seen[cover]), {}
        if len(d) < self.CLEAR_MIN or max(np.degrees(np.linalg.norm(turn_of(d[0][1].T @ x[1]))) for x in d[::3]) < 35.0:
            return None  # it hardly turned: nothing can be told yet
        for key in {k for x in d for k in x[3]}:
            rows = [x for x in d if key in x[3]]
            if len(rows) < self.CLEAR_MIN:
                continue
            turns = np.array([Fused.tracker_from_cover(x[1], x[2], self.mount(cover))[0] @ x[3][key][1].T for x in rows])
            mean = tidy(turns.mean(axis=0))
            apart = np.degrees(np.arccos(np.clip((np.einsum("ij,nij->n", mean, turns) - 1) / 2, -1, 1)))
            level = float(np.degrees(np.arccos(np.clip(mean[1, 1], -1, 1)))) < 10.0
            spread[key] = (float(np.sqrt(np.mean(apart ** 2))), level)
        if not spread:
            return None
        key = min(spread, key=lambda k: spread[k][0])
        best, level = spread[key]
        others = [v[0] for k, v in spread.items() if k != key]
        if key in self.on or not level or best > 9.0 or (others and min(others) < max(12.0, 2.2 * best)):
            return None
        return key, [(x[1], x[2], x[3][key][0], x[3][key][1]) for x in d if key in x[3] and x[3][key][2]]

    def _hold(self, cover: str, key: str, t: float) -> None:
        rows = [x for x in self.seen[cover] if key in x[3]][-Fused.JUMP_SEEN:]
        if len(rows) < Fused.JUMP_SEEN:
            return
        f = self.fused[key] = Fused(mount=self.mount(cover))
        f._line_up(t, [(*f.tracker_from_cover(x[1], x[2], f.mount), x[3][key][1], x[3][key][0]) for x in rows])
        self._wears(key, cover)
        self.out[key] = (f.rot, f.pos, f.scale, t)
        self.log(f"{self.name(key)}: no position of its own yet; the headset shows it by its {self.covers_name(cover)}.")

    def live_mm(self, key: str, now: float) -> Optional[int]:
        """How far off it usually was in the last two seconds; None while its cover is out of sight."""
        o, d = self.out.get(key), self.recent.get(key)
        return int(round(float(np.median(list(d))))) if o is not None and d and now - o[3] < 1.0 else None

    covers_name = staticmethod(lambda c: c)

    def _check(self, cover: str, key: str, t: float, rot, r_raw) -> None:
        """The covers were swapped? Then the turns stop matching."""
        f = self.fused[key]
        if f.rot is None:
            return
        r = Fused.tracker_from_cover(rot, np.zeros(3), f.mount)[0]
        off = float(np.degrees(np.linalg.norm(turn_of(r @ (f.rot @ r_raw).T))))
        if off < 20.0:
            self.misfit.pop(key, None)
        elif t - self.misfit.setdefault(key, t) > 3.0:
            self.misfit[key] = t
            self._swapped(cover, key)

    def _swapped(self, cover: str, key: str) -> bool:
        """Only let go of a cover when it really moves with another tracker: one
        that keeps losing its place doesn't match its own cover either."""
        d = self.seen[cover]
        for k in {k for x in d for k in x[3]} - {key}:
            rows = [(x[1], x[2], x[3][k][0], x[3][k][1]) for x in d if k in x[3] and x[3][k][2]]
            if len(rows) >= self.PAIR_MIN and self._fit(rows, mount=self.mount(cover)) is not None:
                self.log(f"{self.name(key)}: the {self.covers_name(cover)} doesn't move with it any more.")
                self.forget(key)
                return True
        return False

    def reset(self, key: str) -> bool:
        """Its button was pressed: line it up from nothing as soon as its cover is seen."""
        f = self.fused.get(key)
        if f is None:
            return False
        f.anew, f._odd = True, []
        return True

    def same_room(self, key: str, other: str, t: float) -> bool:
        """It got the other one's map: from now on the same place has the same numbers for both."""
        h = self.fused.get(other)
        if h is None or h.rot is None:
            return False
        per = self.cfg.setdefault("per_tracker_calibration", {})
        if key in per:
            per[key] = {**per[key], "rotation": h.rot.tolist(), "translation": h.pos.tolist(), "scale": h.scale}
        f = self.fused.get(key)
        if f is not None:
            f.set(h.rot, h.pos)
            f.t, f.anew, f._odd = t, False, []
            self.out[key] = (f.rot, f.pos, f.scale, t)
        for d in (self.follow, self.wait, self.recent, self.relined, self.eyes):
            d.pop(key, None)
        self.dirty()
        return True

    def forget(self, key: str) -> None:
        self.doubt.add(key)
        for d in (self.on, self.fused, self.out, self.follow, self.misfit, self.wait, self.relined, self.eyes):
            d.pop(key, None)

    def _learn(self, key: str, t: float, p_raw, f: Fused) -> None:
        w = self.wait.setdefault(key, deque())
        if f.err_mm < 40 and t - self.last_cell.get(key, -1e9) > 0.2:
            self.last_cell[key] = t
            w.append((t, np.array(p_raw), f.scale * (f.rot @ p_raw) + f.pos, f.rot))
        while w and t - w[0][0] > self.LEARN_AFTER_S:
            _, raw, true, r = w.popleft()
            if self.learn is not None:
                self.learn(key, raw, true, r)

    def _save(self, cover: str, key: str, t: float) -> None:
        f = self.fused[key]
        per = self.cfg.setdefault("per_tracker_calibration", {})
        old = per.get(key) or {}
        self.cfg.setdefault("cover_of", {})[key] = cover
        per[key] = {"rotation": f.rot.tolist(), "translation": f.pos.tolist(), "scale": f.scale,
                    "pos_frame": np.eye(3).tolist(), "quat_frame": np.diag([-1.0, -1.0, 1.0]).tolist(),
                    "x_rotation": f.mount[0].tolist(), "x_offset": f.mount[1].tolist(), "device": cover,
                    "latency_ms": 10.0, "pos_error_mm": round(max(f.err_mm, 1.0), 1), "rot_error_deg": 2.0,
                    "extent_m": max(1.0, float(old.get("extent_m", 1.0))),
                    "calibrated_at": time.strftime("%Y-%m-%d %H:%M"), "map_id": None}
        self.dirty()
