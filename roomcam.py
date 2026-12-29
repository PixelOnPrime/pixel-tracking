"""A webcam (or a phone used as one) that watches the room like a small base station.

It sees the QR covers when the headset can't. Where it stands and how strong its lens is, it
finds out by itself: hold a tracker with a cover where both the headset and the camera see it,
and move it slowly around. Every such picture tells it a little more, until one place fits all.

From across the room a code is small: the camera knows very well in which direction it is, and
only roughly how far. So it corrects a hand sideways, and trusts the tracker for the distance.

The pictures stay in memory for a moment. They are never saved and never sent."""

from __future__ import annotations

import threading
import time
import traceback
from collections import deque
from typing import Callable, Dict, List, NamedTuple, Optional

import cv2
import numpy as np

import wholecover
from fusion import drift
from markers import BODIES, OWNER, Finder

HANDS = (6, 7, 8)
SIZES = ((3840, 2160), (2560, 1440), (1920, 1080), (1280, 720))


class RoomView:
    """The camera: where it stands in the room, and its lens. Used like the headset's cameras."""

    def __init__(self, w: int, h: int, f: float, k1: float = 0.0, rot=None, pos=None):
        self.w, self.h, self.k1 = int(w), int(h), float(k1)
        self.f, self.c = np.array([f, f], float), np.array([(w - 1) / 2, (h - 1) / 2], float)
        self.rot = np.eye(3) if rot is None else np.asarray(rot, float)  # picture axes (right, down, ahead) in the room
        self.pos = np.zeros(3) if pos is None else np.asarray(pos, float)

    @property
    def lens(self):
        return np.array([[self.f[0], 0, self.c[0]], [0, self.f[1], self.c[1]], [0, 0, 1]]), np.array([self.k1, 0, 0, 0, 0])

    def project(self, pts: np.ndarray) -> np.ndarray:
        x = (np.atleast_2d(pts) - self.pos) @ self.rot
        z = np.where(x[:, 2] > 1e-6, x[:, 2], 1e-6)
        a = x[:, :2] / z[:, None]
        r2 = np.minimum((a ** 2).sum(1), 4.0)
        return a * (1 + self.k1 * r2)[:, None] * self.f + self.c

    def rays(self, px: np.ndarray) -> np.ndarray:
        k, d = self.lens
        a = cv2.undistortPoints(np.asarray(px, float).reshape(-1, 1, 2), k, d).reshape(-1, 2)
        v = np.c_[a, np.ones(len(a))]
        return v / np.linalg.norm(v, axis=1)[:, None] @ self.rot.T

    def part(self, x0: int, y0: int, w: int, h: int) -> "RoomView":
        """The same camera, but only this part of its picture."""
        v = RoomView(w, h, self.f[0], self.k1, self.rot, self.pos)
        v.c = self.c - [x0, y0]
        return v

    def covers(self, px: np.ndarray) -> bool:
        px = np.atleast_2d(px)
        return bool((px >= 0).all() and (px[:, 0] < self.w).all() and (px[:, 1] < self.h).all())

    def ahead(self, pts: np.ndarray) -> bool:
        return bool(((np.atleast_2d(pts) - self.pos) @ self.rot[:, 2] > 0.1).all())


class Row(NamedTuple):
    """One code, once: where its corners were in the room (by the tracker), and where in the picture."""
    room: np.ndarray  # 4x3
    seen: np.ndarray  # 4x2
    sure: float  # how far off (metres) the tracker may have been
    group: tuple = ()  # what is wrong with a tracker for a while is wrong with all of its rows from that while
    t: float = 0.0


LENSES: dict = {}  # part of a camera's name -> (focal length in widths of the picture, how sure), when its lens is known
ANY_LENS = (0.75, 0.35)
CORNER_PX, SHAPE_M = 0.5, 0.0012  # how exactly a corner is read, and how exactly it is known where it sits (tilt, print)


def slopes(cam: RoomView, p: np.ndarray) -> tuple:
    """How the picture points of these places move -> with the place (Nx2x3), with the camera's turn (Nx2x3), its lens (Nx2x2)."""
    v = np.atleast_2d(p) - cam.pos
    x = v @ cam.rot
    z = np.maximum(x[:, 2], 1e-6)
    a = x[:, :2] / z[:, None]
    r2 = (a ** 2).sum(1)
    n = len(a)
    da = np.zeros((n, 2, 3))
    da[:, 0, 0] = da[:, 1, 1] = 1 / z
    da[:, :, 2] = -a / z[:, None]
    du = cam.f[0] * ((1 + cam.k1 * r2)[:, None, None] * np.eye(2) + 2 * cam.k1 * a[:, :, None] * a[:, None, :])
    place = du @ da @ cam.rot.T
    cross = np.zeros((n, 3, 3))
    cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    cross -= cross.transpose(0, 2, 1)
    lens = np.stack([cam.f[0] * a * (1 + cam.k1 * r2)[:, None], cam.f[0] * a * r2[:, None]], 2)
    return place, place @ cross, lens


class Fit(NamedTuple):
    cam: RoomView
    sure: np.ndarray  # 8x8: how sure its turn (3), place (3) and lens (2: focal length as a share, bend) are
    miss: float  # picture points, usually
    used: int  # rows that agree
    cost: float
    agree: Optional[np.ndarray] = None  # which ones

    def rough(self, p: np.ndarray) -> np.ndarray:
        """2x2: how far off (picture points) a place may be drawn, because the camera isn't known better."""
        a, b, c = slopes(self.cam, p)
        j = np.concatenate([b[0], -a[0], c[0]], 1)
        return j @ self.sure @ j.T

    def side(self, p: np.ndarray) -> float:
        """The same in metres, there."""
        z = float((np.asarray(p, float).ravel() - self.cam.pos) @ self.cam.rot[:, 2])
        return float(np.sqrt(np.linalg.eigvalsh(self.rough(p))[-1])) * max(z, 0.05) / self.cam.f[0]


def by_one_code(w: int, h: int, f: float, k1: float, row: Row) -> List[RoomView]:
    """Where the camera has to be to see this one code like that. (Two answers: a small square can be tipped either way.)"""
    k = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    out = []
    try:
        mid = row.room.mean(0)
        x, y = row.room[1] - row.room[0], row.room[0] - row.room[3]
        s = float(np.linalg.norm(x))
        turned = np.stack([x / s, y / np.linalg.norm(y), np.cross(x, y) / np.linalg.norm(np.cross(x, y))], 1)
        q = s / 2
        flat = np.array([[-q, q, 0], [q, q, 0], [q, -q, 0], [-q, -q, 0]])
        _, rv, tv, _ = cv2.solvePnPGeneric(flat, np.asarray(row.seen, np.float64), k, np.array([k1, 0, 0, 0, 0]), flags=cv2.SOLVEPNP_IPPE_SQUARE)
        for r, t in zip(rv, tv):
            r = cv2.Rodrigues(r)[0]
            rot = turned @ r.T
            out.append(RoomView(w, h, f, k1, rot, mid - rot @ t.ravel()))
    except cv2.error:
        pass
    return out


def fit_camera(w: int, h: int, rows: List[Row], lens: tuple = ANY_LENS, start: Optional[tuple] = None, bend: tuple = (0.0, 0.08)) -> Optional[Fit]:
    """Where the camera stands, by everything seen so far. lens: its focal length (widths of the picture) and how sure
    that is. start: (a camera, how sure its place is in metres, and its turn in degrees), from last time."""
    if len(rows) < 2 and start is None or not rows:
        return None
    p3, p2 = np.array([r.room for r in rows]), np.array([r.seen for r in rows])
    groups = sorted({r.group for r in rows})
    of = np.array([groups.index(r.group) for r in rows])
    loose = np.array([max(np.median([r.sure for r in rows if r.group == g]), 0.004) for g in groups])
    n, ng = len(rows), len(groups)

    def error(cam: RoomView, off: np.ndarray):
        p = (p3 + off[of][:, None]).reshape(-1, 3)
        z = np.maximum((p - cam.pos) @ cam.rot[:, 2], 0.05)
        own = np.array([r.sure for r in rows]).repeat(4) * 0.5  # (half of what is wrong is the same for its whole group)
        s = np.sqrt(CORNER_PX ** 2 + (SHAPE_M * cam.f[0] / z) ** 2)
        return p, (cam.project(p) - p2.reshape(-1, 2)), s, own * cam.f[0] / z

    def weigh(e, s, own):
        """Rows that don't fit count for little. The mid of a row can be off by its own share, its shape can't."""
        e4 = e.reshape(n, 4, 2)
        mid, shape = e4.mean(1), e4 - e4.mean(1, keepdims=True)
        s4, o4 = s.reshape(n, 4).mean(1), own.reshape(n, 4).mean(1)
        r2 = (mid ** 2).sum(1) / (s4 ** 2 / 4 + o4 ** 2) + (shape ** 2).sum((1, 2)) / s4 ** 2 / 3
        return 1.0 / (1.0 + r2 / 9.0), r2, s4, o4

    def cost(cam, off):
        _, e, s, own = error(cam, off)
        _, r2, _, _ = weigh(e, s, own)
        c = float((9.0 * np.log1p(r2 / 9.0)).sum() + ((off / loose[:, None]) ** 2).sum())
        c += (np.log(cam.f[0] / (lens[0] * w)) / lens[1]) ** 2 + ((cam.k1 - bend[0]) / bend[1]) ** 2
        if start is not None:
            c += float(((cam.pos - start[0].pos) ** 2).sum()) / start[1] ** 2 + (np.linalg.norm(_turn_of(cam.rot @ start[0].rot.T)) / np.radians(start[2])) ** 2
        return c if np.isfinite(c) else 1e18

    tries = [RoomView(w, h, start[0].f[0], start[0].k1, start[0].rot, start[0].pos)] if start is not None else []
    few = range(n) if n <= 8 else sorted({int(i) for i in np.linspace(0, n - 1, 8)})
    for i in few:
        for share in ((1.0,) if lens[1] < 0.1 else (0.75, 1.0, 1.35)):
            tries += by_one_code(w, h, share * lens[0] * w, bend[0], rows[i])
    none = np.zeros((ng, 3))
    tries = [c for c in tries if c.ahead(p3.reshape(-1, 3))]
    tries.sort(key=lambda c: cost(c, none))
    best = None
    for cam in tries[:3]:
        off, now, damp = none.copy(), cost(cam, none), 1e-3
        hess = None
        for _ in range(40):
            p, e, s, own = error(cam, off)
            keep, _, s4, o4 = weigh(e, s, own)
            a, b, c = slopes(cam, p)
            jc = np.concatenate([b, -a, c], 2)  # Nx2x8
            # each row: what its four corners say together about its mid counts less by its own share
            jr = np.zeros((n, 8, 8 + 3 * ng))
            jr[:, :, :8] = jc.reshape(n, 8, 8)
            ja = a.reshape(n, 8, 3)
            for i in range(n):
                jr[i, :, 8 + 3 * of[i]:11 + 3 * of[i]] = ja[i]
            er = e.reshape(n, 8)
            m = np.eye(8)[None] / s4[:, None, None] ** 2 - (np.kron(np.ones((4, 4)), np.eye(2))[None] * (o4 ** 2 / (s4 ** 2 * (s4 ** 2 + 4 * o4 ** 2)))[:, None, None])
            jm = np.einsum("nki,nkl->nil", jr, m * keep[:, None, None])
            hess = np.einsum("nil,nlj->ij", jm, jr)
            grad = np.einsum("nil,nl->i", jm, er)
            prior = np.r_[np.zeros(6), 1 / lens[1] ** 2, 1 / bend[1] ** 2, (1 / loose ** 2).repeat(3)]
            grad = grad + prior * np.r_[np.zeros(6), np.log(cam.f[0] / (lens[0] * w)), cam.k1 - bend[0], off.ravel()]
            if start is not None:
                prior = prior + np.r_[np.full(3, 1 / np.radians(start[2]) ** 2), np.full(3, 1 / start[1] ** 2), np.zeros(2 + 3 * ng)]
                grad = grad + np.r_[_turn_of(cam.rot @ start[0].rot.T) / np.radians(start[2]) ** 2, (cam.pos - start[0].pos) / start[1] ** 2, np.zeros(2 + 3 * ng)]
            hess = hess + np.diag(prior)
            moved = False
            for _ in range(6):
                try:
                    x = -np.linalg.solve(hess + damp * np.diag(np.diag(hess)), grad)
                except np.linalg.LinAlgError:
                    break
                x[:3] *= min(1.0, 0.5 / max(float(np.linalg.norm(x[:3])), 1e-12))
                new = RoomView(w, h, cam.f[0] * np.exp(np.clip(x[6], -0.3, 0.3)), float(np.clip(cam.k1 + x[7], -0.6, 0.6)), _turned(x[:3]) @ cam.rot, cam.pos + x[3:6])
                got = cost(new, off + x[8:].reshape(-1, 3))
                if got < now:
                    done = now - got < 1e-4 * (1 + now)
                    cam, off, now, damp, moved = new, off + x[8:].reshape(-1, 3), got, max(damp * 0.2, 1e-7), True
                    break
                damp *= 6
            if not moved or done:
                break
        if best is None or now < best[1]:
            best = (cam, now, off, hess)
    if best is None:
        return None
    cam, now, off, hess = best
    _, e, s, own = error(cam, off)
    keep, r2, _, _ = weigh(e, s, own)
    good = keep > 0.35
    if not cam.ahead(p3.reshape(-1, 3)) or good.sum() < max(0.6 * n, 1) or not 0.3 * w < cam.f[0] < 3.0 * w:
        return None
    try:
        sure = np.linalg.inv(hess)[:8, :8] * max(1.0, float(np.median(r2)) / 2.0)
    except np.linalg.LinAlgError:
        return None
    miss = float(np.median(np.sqrt((e.reshape(n, 4, 2) ** 2).sum(2).mean(1))))
    return Fit(cam, sure, miss, int(good.sum()), now, good)


def _turned(v: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))[0]


def _turn_of(r: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(r, float))[0].ravel()


def fit_room(w: int, h: int, rows: List[Row], lens: tuple, start: Optional[tuple], bend: tuple) -> Optional[Fit]:
    """fit_camera, and once more with any lens at all when this one can't be (zoomed in, or another camera)."""
    got = fit_camera(w, h, rows, lens, start, bend)
    if lens[1] < ANY_LENS[1] and len(rows) >= 6 and (got is None or got.cost > 6.0 * len(rows)):
        other = fit_camera(w, h, rows, ANY_LENS)
        if other is not None and (got is None or other.cost < 0.5 * got.cost):
            return other
    return got


class RoomCamera:
    """Watches with one camera on a thread of its own."""

    HZ = 15.0
    # While it learns: every look at a cover tells where the camera stands, as far as the tracker knows where it is itself
    # (Row.sure). Two different places of a hand are enough to begin with; how sure that is comes out of the same
    # sums, and it helps as soon as it is sure enough where the hand is. It never stops learning.
    APART_M, APART_PX, MOST = 0.05, 0.04, 40
    AGAIN_S = 20.0  # the same place of a hand again after this long: the newer one counts
    GROUP_S = 20.0
    OLD_S = 900.0  # what was learned longer ago than this counts no more, when there is enough else
    SOLVE_S = 0.4
    USE_M, NEED = 0.02, 3  # it helps where it is this sure, and never by less than this many looks
    QUICK_MS = 0.5  # nothing is used from faster hands ...
    CALM_MS, CALM_DEG_S = 0.15, 50.0  # ... or learned from hands that aren't nearly at rest
    SMALLEST = 11.0  # picture points of a code's side
    LATE_S, LATE_MAX_S = 0.06, 0.25  # a picture comes this late, to begin with; then it is measured on moving hands
    FULL_EVERY_S = 2.0  # looking through the whole (big) picture; in between only where the hands are
    WHOLE_PX = 45  # picture points of an all-around cover
    FRESH_S = 2.5  # the headset saw it this short ago: its tracker is right, so the camera has to agree with it
    ODD_M, ODD_SEEN, ODD_S, MOVED_SEEN = 0.08, 10, 0.7, 60
    STRAYS, STRAY_S, OTHER_M, OTHER_DEG = 5, 60.0, 0.10, 5.0

    def __init__(self, source, places: Callable, saved: Optional[dict] = None, on_placed=None, log=print, open_camera=None,
                 models: Optional[dict] = None):
        self.models = wholecover.load() if models is None else models
        self.sides: Optional[wholecover.SideReader] = None
        self.whole: List[tuple] = []
        self.source, self.places, self.on_placed, self.log = source, places, on_placed, log
        self.open_camera = open_camera or open_source
        self.saved = saved if isinstance(saved, dict) and str(saved.get("source")) == str(source) else None
        self.lens = next((v for k, v in LENSES.items() if k in str(source).lower()), ANY_LENS)
        self.bend = (0.0, 0.08)
        self.begin: Optional[tuple] = None  # where it stood last time: a first guess
        self.fit: Optional[Fit] = None
        self.finder: Optional[Finder] = None
        self.rows: List[Row] = []
        self.odd: deque = deque(maxlen=self.MOVED_SEEN)
        self.strays: List[Row] = []  # what doesn't fit to all the rest: false, or it stands somewhere else now
        self.raw: deque = deque(maxlen=400)  # for the recording
        self.apart: deque = deque(maxlen=300)  # how far it and the headset are apart on hands that both see
        self.shift: deque = deque()  # the headset leapt: (how far)
        self.seen: deque = deque(maxlen=200)
        self.count = self.noted = 0
        self.tally = [0, 0, 0]  # for the log: pictures looked through, with a cover in them, that taught something
        self.late, self.lates = self.LATE_S, deque(maxlen=60)
        self.last_seen: Dict[int, float] = {}
        self.sure_m = 9.0  # how sure it was where it saw a hand last
        self.helps = False
        self.state = "starting"
        self.was: Dict[int, deque] = {}
        self._next_full = self._solve_at = self._save_at = -1e9
        self._new = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="room camera", daemon=True)
        if self.saved is not None:
            try:
                v = RoomView(*self.saved["size"], self.saved["focal"], self.saved["bend"], self.saved["turn"], self.saved["place"])
                many = int(self.saved.get("from", 0)) >= 10
                self.lens = (float(v.f[0]) / v.w, 0.01 if many else 0.03)
                self.bend = (v.k1, 0.02 if many else 0.05)
                self.begin = (v, 0.15, 5.0)  # (the headset's room can lie a little differently every time)
                self.late = float(np.clip(self.saved.get("late", self.LATE_S), 0.0, self.LATE_MAX_S))
            except (KeyError, TypeError, ValueError):
                self.saved = None

    @property
    def view(self) -> Optional[RoomView]:
        return self.fit.cam if self.fit is not None else None

    # -- for the app
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def take(self) -> List[tuple]:
        """What it saw since the last time: (when, body, place, how far off that may be as a 3x3 spread, how big it was)."""
        out = []
        while self.seen:
            out.append(self.seen.popleft())
        return out

    def moved(self, d: np.ndarray) -> None:
        """The headset's room leapt by this much: the camera goes along with the trackers."""
        self.shift.append(np.array(d, float))

    def forget(self) -> None:
        self.fit, self.begin, self.rows, self.state = None, None, [], "learning"
        self.helps, self.sure_m = False, 9.0
        self.odd.clear()
        self.strays = []

    def status(self) -> dict:
        learned = 100 if self.helps else int(min(95.0, 100.0 * self.USE_M / max(self.sure_m, self.USE_M))) if self.fit is not None else 0
        return {"state": self.state, "learned": learned, "seen": self.count,
                "recent": sorted(b for b, t in self.last_seen.items() if time.time() - t < 1.5)}

    def note(self) -> str:
        """How it is going, in numbers, for the log."""
        (n, seen, used), self.tally = self.tally, [0, 0, 0]
        helped, self.noted = self.count - self.noted, self.count
        text = f"{self.state}, {len(self.rows)} places; looked {n} times, saw a cover {seen} times, learned from {used}, helped {helped} times"
        if self.fit is not None:
            text += f"; sure to {1000 * self.sure_m:.0f} mm there, lens {self.fit.cam.f[0] / self.fit.cam.w:.3f}, pictures {1000 * self.late:.0f} ms late"
        if self.apart:
            text += f"; {1000 * np.median(self.apart):.0f} mm apart from the headset, 90% within {1000 * np.percentile(self.apart, 90):.0f}"
            self.apart.clear()
        return text + "."

    # -- the thread
    def _run(self) -> None:
        told = False
        while not self._stop.is_set():
            cap = None
            try:
                cap = self.open_camera(self.source)
                if cap is None:
                    names = camera_names()
                    raise RuntimeError("it can't be opened (is another program using it?) " + str(TRIED.get(str(self.source)) or names))
                told = False
                self.log(f"Room camera: on, {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))} x {int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}.")
                self._watch(cap)
            except Exception as exc:
                self.state = "off"
                if not told:
                    self.log(f"Room camera: {exc}. Trying again now and then.")
                    if not isinstance(exc, RuntimeError):
                        traceback.print_exc()
                    told = True
            finally:
                if cap is not None:
                    cap.release()
            self._stop.wait(15.0)

    def _watch(self, cap) -> None:
        missed = 0
        self.state = "on" if self.helps else "learning"
        while not self._stop.is_set():
            t0 = time.monotonic()
            ok, img = cap.read()
            taken = time.time() - self.late
            if not ok or img is None:
                missed += 1
                if missed > 40:
                    raise RuntimeError("it stopped sending pictures")
                self._stop.wait(0.05)
                continue
            missed = 0
            self.look(taken, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img)
            while time.monotonic() - t0 < 1.0 / self.HZ and not self._stop.is_set():
                if not cap.grab():  # (keeps the newest picture ready, not an old one)
                    break

    def look(self, t: float, grey: np.ndarray) -> None:
        h, w = grey.shape
        self._size(w, h)
        while self.shift:
            self._go_along(self.shift.popleft())
        places = {b: x for b, x in self.places(t).items() if b in HANDS}
        speeds, rests = {}, {}
        for body, x in places.items():
            d = self.was.setdefault(body, deque())
            d.append((t, np.asarray(x["pos"], float), np.asarray(x["rot"], float)))
            while t - d[0][0] > 0.35:
                d.popleft()
            speeds[body] = (d[-1][1] - d[0][1]) / max(t - d[0][0], 0.05) if len(d) > 1 else np.full(3, 9.0)
            # (a hand that is waved comes back to where it was: the whole way counts)
            way = sum(float(np.linalg.norm(b[1] - a[1])) for a, b in zip(d, list(d)[1:])) / max(t - d[0][0], 0.05)
            turned = max((float(np.linalg.norm(_turn_of(d[-1][2] @ a[2].T))) for a in d), default=0.0) / max(t - d[0][0], 0.05)
            rests[body] = len(d) > 2 and way < self.CALM_MS and np.degrees(turned) < self.CALM_DEG_S
            if way > self.QUICK_MS:
                speeds[body] = speeds[body] * way / max(float(np.linalg.norm(speeds[body])), 1e-6)
        if not places:
            return
        codes = self._codes(t, grey, places)
        self.tally[0] += 1
        self.tally[1] += bool(codes)
        by: Dict[int, dict] = {}
        for i, px in codes.items():
            if OWNER.get(i) in places and np.linalg.norm(px - np.roll(px, 1, axis=0), axis=1).min() >= self.SMALLEST:
                by.setdefault(OWNER[i], {})[i] = px
        if by:
            self.raw.append((t, by, {b: (places[b]["since"], places[b]["good"], places[b].get("own", places[b]["pos"]), places[b]["rot"]) for b in by}))
        if self.fit is not None:
            self._see(t, grey, places, speeds, by)
        self._learn(t, w, h, places, rests, by)

    def _size(self, w: int, h: int) -> None:
        if self.finder is None or (self.finder.cams[0].w, self.finder.cams[0].h) != (w, h):
            if self.finder is not None or self.begin is not None and (self.begin[0].w, self.begin[0].h) != (w, h):
                self.forget()
            self.finder = Finder([])
            self.finder.lids = False
            self._aim(RoomView(w, h, self.lens[0] * w, self.bend[0]))

    def _aim(self, cam: RoomView) -> None:
        self.finder.cams = [cam]
        self.finder.last = self.finder.last or [{}]
        self.finder.next_full = [0.0]
        if self.sides is None:
            self.sides = wholecover.SideReader([cam], lambda *a: self.whole.append(a), lambda *a: None, self.models)
            self.sides.SMALLEST = self.WHOLE_PX
        self.sides.reader.cams = [cam]

    # -- reading
    def _codes(self, t: float, grey: np.ndarray, places: dict) -> Dict[int, np.ndarray]:
        """Around where the hands should be every time, and now and then everywhere (that takes longer)."""
        f, cam, out = self.finder, self.finder.cams[0], {}
        spots = []
        for b, x in places.items():
            pos = np.asarray(x["pos"], float)
            z = float((pos - cam.pos) @ cam.rot[:, 2]) if self.fit is not None else 0.0
            if z > 0.2:
                r = (0.10 + min(x["off"], 0.12) + min(self.fit.side(pos[None]), 0.15)) * cam.f[0] / z
                spots.append((cam.project(pos[None])[0], r))
        for px in (f.last[0] if f.last else {}).values():
            side = float(np.ptp(px, axis=0).max())
            if not any(np.abs(px.mean(0) - m).max() < r - side for m, r in spots):
                spots.append((px.mean(0), 14 + 1.6 * side))
        for mid, r in spots:
            x0, y0 = np.maximum(mid - r, 0).astype(int)
            x1, y1 = np.minimum(mid + r, [cam.w, cam.h]).astype(int)
            if min(x1 - x0, y1 - y0) >= 24:
                f._detect(cam, grey[y0:y1, x0:x1], x0, y0, out, True)
        if t >= self._next_full:
            self._next_full = t + (self.FULL_EVERY_S if self.helps else 0.25)
            self._everywhere(grey, cam, out)
        f.last = [{i: px for i, px in out.items() if OWNER[i] in HANDS}]
        if self.fit is not None:
            f.expected = {b: (np.asarray(x["rot"]), np.asarray(x["pos"]), x["off"]) for b, x in places.items()}
            f._ask(grey, t)
        return f.last[0]

    def _everywhere(self, grey: np.ndarray, cam: RoomView, out: dict) -> None:
        """A 4K picture is looked through at half its size, and what is there is read again in full."""
        if cam.w < 2500:
            self.finder._detect(cam, grey, 0, 0, out)
            return
        self._turn = getattr(self, "_turn", 0) + 1
        if self._turn % 6 == 0:  # (a cover far away can only be read in full)
            self.finder._detect(cam, grey, 0, 0, out)
            return
        small, found = cv2.resize(grey, (cam.w // 2, cam.h // 2), interpolation=cv2.INTER_AREA), {}
        self.finder._detect(RoomView(cam.w // 2, cam.h // 2, cam.f[0] / 2), small, 0, 0, found)
        for i, px in found.items():
            if i in out or OWNER[i] not in HANDS:
                continue
            px = (px + 0.5) * 2 - 0.5
            lo, hi = px.min(0), px.max(0)
            m = 10 + 0.4 * float((hi - lo).max())
            x0, y0 = np.maximum(lo - m, 0).astype(int)
            x1, y1 = np.minimum(hi + m, [cam.w, cam.h]).astype(int)
            self.finder._detect(cam, grey[y0:y1, x0:x1], x0, y0, out, True)

    # -- learning
    def _learn(self, t: float, w: int, h: int, places: dict, rests: dict, by: Dict[int, dict]) -> None:
        for b, codes in by.items():
            x = places[b]
            if not x["good"] or not rests.get(b):
                continue
            # (where the headset and the tracker say it is, and not what this camera itself said about it)
            pos, sure = np.asarray(x.get("own", x["pos"]), float), float(x.get("drift", drift(x["since"])))
            if sure > 0.1:
                continue
            for i, px in codes.items():
                row = Row(BODIES[b][i] @ np.asarray(x["rot"], float).T + pos, np.asarray(px, float), sure,
                          (b, int(t // self.GROUP_S)), t)
                self._new += self._keep(row, w)
        if self._new and t - self._solve_at > self.SOLVE_S and (len(self.rows) >= 2 or self.begin is not None):
            self.tally[2] += self._new
            self._new, self._solve_at = 0, t
            self._solve(t, w, h)

    def _keep(self, row: Row, w: int) -> int:
        """Only what is different from all before teaches something, or is newer or surer than it."""
        for n, r in enumerate(self.rows):
            if np.linalg.norm(row.room.mean(0) - r.room.mean(0)) < self.APART_M and np.linalg.norm(row.seen.mean(0) - r.seen.mean(0)) < self.APART_PX * w:
                if row.t - r.t > self.AGAIN_S and row.sure < 1.5 * r.sure or row.sure < 0.6 * r.sure:
                    self.rows[n] = row
                    return 1
                return 0
        self.rows.append(row)
        oldest = min(range(len(self.rows)), key=lambda n: self.rows[n].t)
        if len(self.rows) > self.MOST or len(self.rows) > 12 and row.t - self.rows[oldest].t > self.OLD_S:
            del self.rows[oldest]
        return 1

    def _solve(self, t: float, w: int, h: int) -> None:
        got = fit_room(w, h, self.rows, self.lens, self.begin, self.bend)
        if got is None:
            if self.begin is not None and len(self.rows) >= 6:
                self.begin = None  # it stands somewhere else than last time
            return
        if len(self.rows) >= 6 and not got.agree.all():  # what doesn't fit to the rest is kept apart
            self.strays = [r for r in self.strays if t - r.t < self.STRAY_S] + [r for r, ok in zip(self.rows, got.agree) if not ok]
            self.rows = [r for r, ok in zip(self.rows, got.agree) if ok]
            self.strays = self.strays[-12:]
            if self._elsewhere(t, w, h, got):
                return
        self.fit = got
        self._aim(got.cam)
        self.sure_m = float(np.median([got.side(r.room.mean(0)[None]) for r in self.rows[-6:]]))
        was, self.helps = self.helps, self.sure_m < self.USE_M * (1.5 if self.helps else 1.0) and got.used >= self.NEED - (self.begin is not None)
        self.state = "on" if self.helps else "learning"
        if self.helps and not was and self.count == 0:
            self.log("Room camera: found its place. It helps from now on.")
        if self.helps and (not was or t - self._save_at > 20.0) and self.on_placed is not None:
            self._save_at = t
            self.saved = {"source": str(self.source), "size": [w, h], "focal": round(float(got.cam.f[0]), 2), "bend": round(got.cam.k1, 5),
                          "turn": got.cam.rot.round(6).tolist(), "place": got.cam.pos.round(5).tolist(), "miss_px": round(got.miss, 2),
                          "from": got.used, "sure_mm": round(1000 * self.sure_m, 1), "late": round(self.late, 3)}
            self.on_placed(self.saved)

    def _elsewhere(self, t: float, w: int, h: int, was: Fit) -> bool:
        """Do the strays agree with each other, on another place of the camera? Then it was carried away or turned."""
        late = [r for r in self.strays if t - r.t < self.STRAY_S]
        if len(late) < self.STRAYS or late[-1].t - late[0].t < 2.0:
            return False
        lens, bend = (float(was.cam.f[0]) / was.cam.w, 0.01), (was.cam.k1, 0.02)  # (its lens is still the same)
        new = fit_camera(w, h, late, lens, None, bend)
        if new is None or new.used < 0.8 * len(late) or new.cost > 4.0 * len(late):
            return False
        far, turned = float(np.linalg.norm(new.cam.pos - was.cam.pos)), float(np.degrees(np.linalg.norm(_turn_of(new.cam.rot @ was.cam.rot.T))))
        side = float(np.median([new.side(r.room.mean(0)[None]) for r in late]))
        if side > 2 * self.USE_M or far < self.OTHER_M and turned < self.OTHER_DEG:
            return False
        self.log(f"Room camera: it was moved ({100 * far:.0f} cm, {turned:.0f} degrees). Learning its place again.")
        self.forget()
        self.lens, self.bend, self.rows, self._new = lens, bend, late, len(late)
        return True

    def _go_along(self, d: np.ndarray) -> None:
        """Everything in the headset's room is somewhere else by this much."""
        self.rows = [r._replace(room=r.room + d) for r in self.rows]
        self.strays = []
        if self.fit is not None:
            c = self.fit.cam
            self.fit = self.fit._replace(cam=RoomView(c.w, c.h, c.f[0], c.k1, c.rot, c.pos + d))
            self._aim(self.fit.cam)
        if self.begin is not None:
            c = self.begin[0]
            self.begin = (RoomView(c.w, c.h, c.f[0], c.k1, c.rot, c.pos + d), *self.begin[1:])
        for q in self.was.values():
            q.clear()
        self.odd.clear()

    # -- using
    def _see(self, t: float, grey: np.ndarray, places: dict, speeds: dict, by: Dict[int, dict]) -> None:
        read: set = set()
        for b, codes in by.items():
            cam, x = self.fit.cam, places[b]
            rot, pos = np.asarray(x["rot"], float), np.asarray(x["pos"], float)
            speed = float(np.linalg.norm(speeds[b]))
            got = where_is(cam, [(BODIES[b][i] @ rot.T, px) for i, px in codes.items()], pos, self.fit)
            if got is None or speed > self.QUICK_MS:
                continue
            place, spread, miss = got
            size = max(float(np.linalg.norm(px - np.roll(px, 1, axis=0), axis=1).mean()) for px in codes.values())
            if miss > max(2.5, 0.12 * size) or np.linalg.norm(pos - place) > 1.5:
                continue
            side = self.fit.side(place[None])
            if side > self.USE_M or not self.helps:
                continue
            read.add(b)
            if x["good"] and x["since"] < self.FRESH_S and not self._agrees(t, b, place, pos, speeds[b], side):
                continue
            self._found(t, b, place, spread + np.eye(3) * (0.02 * speed) ** 2, size)
        for b, x in places.items():  # the all-around covers can be read from any side
            if b in self.models and b not in read and np.linalg.norm(speeds[b]) < 0.7 * self.QUICK_MS and x["since"] > 0.5 and self.fit is not None and self.helps:
                self._whole(t, grey, b, x)

    def _agrees(self, t: float, b: int, place: np.ndarray, pos: np.ndarray, v: np.ndarray, side: float) -> bool:
        """The headset saw this hand just now, so its tracker is right: does the camera say the same?"""
        ray = place - self.fit.cam.pos
        flat = np.eye(3) - np.outer(ray, ray) / (ray @ ray)
        e, speed = flat @ (pos - place), flat @ v
        if 0.12 < np.linalg.norm(speed):  # on a moving hand: how late its pictures come
            self.lates.append(float(e @ speed) / float(speed @ speed))
            if len(self.lates) >= 20:
                late = float(np.median(self.lates))
                if abs(late) > 0.004:
                    self.late = float(np.clip(self.late + 0.7 * late, 0.0, self.LATE_MAX_S))
                self.lates.clear()
            return float(np.linalg.norm(e)) < 0.05 + 3 * side
        self.apart.append(float(np.linalg.norm(e)))
        if float(np.linalg.norm(e)) < max(self.ODD_M, 3 * side):
            self.odd.clear()
            return True
        self.odd.append((t, e, flat))
        if len(self.odd) >= self.ODD_SEEN and self.odd[-1][0] - self.odd[0][0] > self.ODD_S:
            a = sum(f for _, _, f in self.odd) + np.eye(3) * 0.05
            d = np.linalg.solve(a, sum(e for _, e, _ in self.odd))
            left = np.median([np.linalg.norm(e - f @ d) for _, e, f in self.odd])
            if left < 0.02:  # the headset has another idea of where the room is now
                self.log(f"Room camera: the headset's room moved by {100 * np.linalg.norm(d):.0f} cm; going along.")
                self._go_along(d)
            elif len(self.odd) == self.MOVED_SEEN:
                self.odd.clear()  # (whether it was moved shows in what it learns)
        return False

    def _found(self, t, b, place, spread, size) -> None:
        self.count += 1
        self.last_seen[b] = time.time()
        self.seen.append((t, b, place, spread, size))

    def _whole(self, t, grey, b, x) -> None:
        cam, pos = self.fit.cam, np.asarray(x["pos"], float)
        far = float((pos - cam.pos) @ cam.rot[:, 2])
        if far < 0.3 or t - self.sides.asked.get(b, -1e9) < self.sides._every(b, t) or self.fit.side(pos[None]) > self.USE_M:
            return
        mid, r = cam.project(pos[None])[0], int((0.05 + 0.09 * 1.2) / far * cam.f[0]) + 12
        x0, y0 = np.maximum(mid - r, 0).astype(int)
        x1, y1 = np.minimum(mid + r, [cam.w, cam.h]).astype(int)
        if min(x1 - x0, y1 - y0) < 24:
            return
        part, self.whole = cam.part(x0, y0, x1 - x0, y1 - y0), []
        self.sides.reader.cams = [part]
        self.sides.look(t, [grey[y0:y1, x0:x1]], {b: (np.asarray(x["rot"], float), pos, x["off"])})
        for _, _, _, place, _, size in self.whole:
            wide, place = np.sqrt(size), np.asarray(place, float)
            ray = (place - cam.pos) / np.linalg.norm(place - cam.pos)
            spread = np.eye(3) * (self.fit.side(place[None]) ** 2 + 0.006 ** 2) + np.outer(ray, ray) * (far / wide) ** 2
            self._found(t, b, place, spread, wide)  # (in depth: a picture point more or less in its width)


def where_is(cam: RoomView, codes: List[tuple], guess: np.ndarray, fit: Optional[Fit] = None) -> Optional[tuple]:
    """The place of a cover whose tilt is known. codes: (its corners, turned as it is, from its middle; the same in the
    picture). -> (place, how far off that may be as a 3x3 spread, how badly the corners fit in picture points)"""
    p = np.array(guess, float)
    if not cam.ahead(p[None]):
        return None
    pts, px = np.concatenate([a for a, _ in codes]), np.concatenate([b for _, b in codes])
    p = cam.pos + cam.rays(px.mean(0)[None])[0] * np.linalg.norm(p - cam.pos) - pts.mean(0)
    for _ in range(12):
        e = (cam.project(pts + p) - px).ravel()
        j = slopes(cam, pts + p)[0].reshape(-1, 3)
        try:
            s = np.linalg.solve(j.T @ j + 1e-9 * np.eye(3), -j.T @ e)
        except np.linalg.LinAlgError:
            return None
        s *= min(1.0, 0.3 / max(np.linalg.norm(s), 1e-9))
        p = p + s
        if np.linalg.norm(s) < 1e-5:
            break
    if not np.isfinite(p).all() or not cam.ahead((pts + p)):
        return None
    e = cam.project(pts + p) - px
    miss = float(np.sqrt((e ** 2).sum(1).mean()))
    z = max(float((p - cam.pos) @ cam.rot[:, 2]), 0.05)
    spread = np.linalg.inv(j.T @ j + 1e-9 * np.eye(3)) * (max(miss, 0.7) ** 2 + (SHAPE_M * cam.f[0] / z) ** 2)
    if fit is not None:  # ... and the camera's own place isn't known better than this (along its view hardly at all)
        ray = (p - cam.pos) / np.linalg.norm(p - cam.pos)
        spread = spread + np.eye(3) * fit.side(p[None]) ** 2 + np.outer(ray, ray) * float(np.trace(fit.sure[3:6, 3:6]))
    return p, spread, miss


def blend(guess: np.ndarray, off: float, place: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """The tracker says guess (and may be this far off), the camera says place (spread: see where_is): the best of both.
    Sideways that is mostly the camera, along its view mostly the tracker."""
    own = np.eye(3) * off ** 2
    return np.asarray(guess, float) + own @ np.linalg.solve(own + spread, np.asarray(place, float) - guess)


WAYS: Dict[str, tuple] = {}  # camera -> how it gave its sharpest picture (backend, format, size)
TRIED: Dict[str, list] = {}  # ... and what every way gave, for whoever wonders


def _open(n: int, backend: int, code: str, size: tuple):
    """This camera in this way. Cameras are picky about the order, so all is asked for at once."""
    cap = cv2.VideoCapture(n, backend, [cv2.CAP_PROP_FRAME_WIDTH, size[0], cv2.CAP_PROP_FRAME_HEIGHT, size[1], cv2.CAP_PROP_FPS, 30])
    if not cap.isOpened():
        cap.release()
        return None
    if code:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*code))
    if abs(cap.get(cv2.CAP_PROP_FRAME_WIDTH) - size[0]) > 1:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _reads(cap):
    """Its first picture (a camera that just woke up needs a moment), or None."""
    end = time.monotonic() + 4.0
    while time.monotonic() < end:
        ok, img = cap.read()
        if ok and img is not None:
            return img
        time.sleep(0.05)
    return None


def open_camera(n: int, name: str = ""):
    """As sharp as it can: from across the room a cover is small. The first time every way is tried."""
    import os

    if os.name != "nt":
        return _open(n, cv2.CAP_ANY, "MJPG", SIZES[2])
    name = name or str(n)
    if name in WAYS:
        cap = _open(n, *WAYS[name])
        if cap is not None and _reads(cap) is not None:
            return cap
        if cap is not None:
            cap.release()
        time.sleep(0.5)
    best, tried = None, []
    for backend, code, size in ((cv2.CAP_DSHOW, "MJPG", SIZES[0]), (cv2.CAP_DSHOW, "", SIZES[0]), (cv2.CAP_DSHOW, "NV12", SIZES[0]),
                                (cv2.CAP_DSHOW, "MJPG", SIZES[1]), (cv2.CAP_DSHOW, "MJPG", SIZES[2]), (cv2.CAP_DSHOW, "MJPG", SIZES[3])):
        t = time.monotonic()
        cap = _open(n, backend, code, size)
        if cap is None:
            tried.append((backend, code, *size, "closed"))
            break  # (nothing there: no other way will help)
        img = _reads(cap)
        got = (img.shape[1], img.shape[0]) if img is not None else (0, 0)
        if got == size:  # (kept open: opening it again right away can fail)
            TRIED[name], WAYS[name] = tried + [(backend, code, *size, got, round(time.monotonic() - t, 1))], (backend, code, got)
            return cap
        cap.release()
        tried.append((backend, code, *size, got, round(time.monotonic() - t, 1)))
        if got[0] and (best is None or got[0] > best[1][0]):
            best = ((backend, code, got), got)
        if 0 < got[0] < 1000:  # (a small one is an eye tracker or the like)
            break
    TRIED[name] = tried
    if best is None:
        return None
    WAYS[name] = best[0]
    for _ in range(3):
        cap = _open(n, *best[0])
        if cap is not None:
            return cap
        time.sleep(0.7)
    return None


def camera_names() -> List[str]:
    """What Windows calls its cameras, in the order of their numbers, without opening any of them."""
    import os

    if os.name != "nt":
        return []
    try:
        return _names()
    except Exception:
        traceback.print_exc()
        return []


def _names() -> List[str]:
    import ctypes as c
    import uuid

    ole, aut, ptr = c.windll.ole32, c.windll.oleaut32, c.c_void_p
    guid = lambda s: (c.c_ubyte * 16).from_buffer_copy(uuid.UUID(s).bytes_le)
    aut.SysAllocString.restype = ptr

    def call(obj, n, types, *args):
        table = c.cast(c.cast(obj, c.POINTER(ptr))[0], c.POINTER(ptr))
        return c.WINFUNCTYPE(c.c_long, ptr, *types)(table[n])(obj, *args)

    class Variant(c.Structure):
        _fields_ = [("kind", c.c_ushort), ("_", c.c_ushort * 3), ("text", ptr), ("_2", ptr)]

    began = ole.CoInitializeEx(None, 0) in (0, 1)
    out, maker, listing = [], ptr(), ptr()
    try:
        if ole.CoCreateInstance(guid("62be5d10-60eb-11d0-bd3b-00a0c911ce86"), None, 1,
                                guid("29840822-5b84-11d0-bd3b-00a0c911ce86"), c.byref(maker)) != 0:
            return []
        if call(maker, 3, (ptr, ptr, c.c_ulong), guid("860bb310-5d01-11d0-bd3b-00a0c911ce86"), c.byref(listing), 0) != 0 or not listing:
            return []
        while len(out) < 20:
            one, bag, got, v = ptr(), ptr(), c.c_ulong(), Variant()
            if call(listing, 3, (c.c_ulong, ptr, ptr), 1, c.byref(one), c.byref(got)) != 0 or not one:
                break
            name = ""
            if call(one, 9, (ptr, ptr, ptr, ptr), None, None, guid("55272a00-42cb-11ce-8135-00aa004bb851"), c.byref(bag)) == 0:
                if call(bag, 3, (c.c_wchar_p, ptr, ptr), "FriendlyName", c.byref(v), None) == 0 and v.kind == 8 and v.text:
                    name = c.wstring_at(v.text)
                aut.VariantClear(c.byref(v))
                call(bag, 2, ())
            call(one, 2, ())
            out.append(name)
    finally:
        for x in (listing, maker):
            if x:
                call(x, 2, ())
        if began:
            ole.CoUninitialize()
    return out


def plain(name: str) -> str:
    return name.split("[")[0].strip().lower()  # (one camera says "[USB2]" behind its name when it hangs on a slow port)


def number_of(name: str) -> Optional[int]:
    return next((i for i, x in enumerate(camera_names()) if plain(x) == plain(name)), None)


def open_source(source):
    """A camera's number or "name:..." (numbers change when something is plugged in or out), or the web address of a
    phone's camera app (in the same Wi-Fi)."""
    text = str(source).strip()
    if text.startswith("name:"):
        n = number_of(text[5:])
        return None if n is None else open_camera(n, text)
    if text.isdigit():
        return open_camera(int(text))
    if not text.lower().startswith(("http://", "https://", "rtsp://")):
        return None
    cap = cv2.VideoCapture(text)
    if not cap.isOpened():
        cap.release()
        return None
    return cap
