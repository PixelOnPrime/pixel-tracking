"""Finds the printed covers in the headset's own cameras (read only).

A marker is a flat 48 mm black/white square (OpenCV DICT_4X4_50; number 0 =
left hand, 1 = right hand, 2 = spare), or the cap that sits on a tracker with
three patterns, read together as one object (3 = left, 4 = right, 5 = spare). Both headset cameras are used together,
so a marker's position comes out in metres from the headset, in the same axes
SteamVR uses (x right, y up, -z forward). No picture is kept or saved."""

from __future__ import annotations

import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

_LIB = Path(__file__).resolve().parent / "vision"  # OpenCV lives apart from the app's own packages
if _LIB.is_dir() and str(_LIB) not in sys.path:
    sys.path.append(str(_LIB))
import cv2  # noqa: E402

from faraway import FarReader  # noqa: E402
from guided import GuidedReader  # noqa: E402
from wholecover import SideReader  # noqa: E402

SIZE_M = 0.048
NAMES = {0: "left QR code", 1: "right QR code", 2: "spare QR code",
         3: "left QR cover", 4: "right QR cover", 5: "spare QR cover",
         6: "left QR cover", 7: "right QR cover", 8: "third QR cover",
         9: "chest plate", 10: "hip plate", 11: "left thigh lid", 12: "right thigh lid"}
_H = SIZE_M / 2
CORNERS = np.array([[-_H, _H, 0], [_H, _H, 0], [_H, -_H, 0], [-_H, -_H, 0]])  # top left, clockwise
# Corners of each pattern on the caps, in mm, from the drawing (tracker's own axes).
CAPS = {
    3: {
        6: [[-19.5, 19.5, 28.05], [19.5, 19.5, 28.05], [19.5, -19.5, 28.05], [-19.5, -19.5, 28.05]],
        16: [[14.1, 40.2839, 0.6947], [14.1, 27.5889, 25.8756], [-14.1, 27.5889, 25.8756], [-14.1, 40.2839, 0.6947]],
        38: [[14.1, -40.2839, 0.6947], [-14.1, -40.2839, 0.6947], [-14.1, -27.5889, 25.8756], [14.1, -27.5889, 25.8756]],
    },
    4: {
        5: [[-19.5, 19.5, 28.05], [19.5, 19.5, 28.05], [19.5, -19.5, 28.05], [-19.5, -19.5, 28.05]],
        37: [[-14.1, 40.2839, 0.6947], [14.1, 40.2839, 0.6947], [14.1, 27.5889, 25.8756], [-14.1, 27.5889, 25.8756]],
        12: [[14.1, -40.2839, 0.6947], [-14.1, -40.2839, 0.6947], [-14.1, -27.5889, 25.8756], [14.1, -27.5889, 25.8756]],
    },
    5: {
        7: [[-19.5, 19.5, 28.05], [19.5, 19.5, 28.05], [19.5, -19.5, 28.05], [-19.5, -19.5, 28.05]],
        35: [[-14.1, 40.2839, 0.6947], [14.1, 40.2839, 0.6947], [14.1, 27.5889, 25.8756], [-14.1, 27.5889, 25.8756]],
        26: [[14.1, -27.5889, 25.8756], [14.1, -40.2839, 0.6947], [-14.1, -40.2839, 0.6947], [-14.1, -27.5889, 25.8756]],
    },
    # the snug covers (straight sides)
    6: {
        9: [[-19.5, 19.5, 28.05], [19.5, 19.5, 28.05], [19.5, -19.5, 28.05], [-19.5, -19.5, 28.05]],
        30: [[12.5, 32.1, 0.425], [12.5, 32.1, 25.425], [-12.5, 32.1, 25.425], [-12.5, 32.1, 0.425]],
        34: [[12.5, -32.1, 0.425], [-12.5, -32.1, 0.425], [-12.5, -32.1, 25.425], [12.5, -32.1, 25.425]],
    },
    7: {
        8: [[-19.5, 19.5, 28.05], [19.5, 19.5, 28.05], [19.5, -19.5, 28.05], [-19.5, -19.5, 28.05]],
        17: [[12.5, 32.1, 25.425], [-12.5, 32.1, 25.425], [-12.5, 32.1, 0.425], [12.5, 32.1, 0.425]],
        28: [[-12.5, -32.1, 0.425], [-12.5, -32.1, 25.425], [12.5, -32.1, 25.425], [12.5, -32.1, 0.425]],
    },
    8: {
        10: [[-19.5, 19.5, 28.05], [19.5, 19.5, 28.05], [19.5, -19.5, 28.05], [-19.5, -19.5, 28.05]],
        41: [[-12.5, 32.1, 25.425], [-12.5, 32.1, 0.425], [12.5, 32.1, 0.425], [12.5, 32.1, 25.425]],
        44: [[12.5, -32.1, 25.425], [12.5, -32.1, 0.425], [-12.5, -32.1, 0.425], [-12.5, -32.1, 25.425]],
    },
}
# Lids for SlimeVR trackers with the pattern built in: body -> pattern
LID_M = 0.026
LIDS = {9: 49, 10: 40, 11: 23, 12: 43}
BODIES = {i: {i: CORNERS} for i in (0, 1, 2)}
BODIES.update({b: {i: CORNERS * (LID_M / SIZE_M)} for b, i in LIDS.items()})
BODIES.update({b: {i: np.array(c) / 1000.0 for i, c in d.items()} for b, d in CAPS.items()})
OWNER = {i: b for b, d in BODIES.items() for i in d}
OLD = {0, 1, 2, 3, 4, 5}  # the flat markers and first covers, from before the snug ones
SMALLEST_PX = 4.0  # a side shorter than this has no room for the pattern's six squares: something else in the room
IGNORE: set = set()  # bodies that hang on a wall or curtain now (set by the app)
_GL = np.diag([1.0, -1.0, -1.0])  # picture axes (x right, y down, z ahead) <-> camera pose axes


@dataclass
class Seen:
    id: int
    pos: np.ndarray  # metres from the headset
    rot: np.ndarray  # marker axes in the headset's axes
    err_px: float  # how badly the corners fit
    cams: int  # cameras that saw it (1 or 2)
    sure: bool  # its tilt is unambiguous
    size_px: float
    apart_mm: Optional[float] = None  # disagreement between the cameras when each works alone
    faces: int = 1  # patterns of it that were seen
    corners: Optional[list] = None  # its corners in each camera (for the recording)


def _rodrigues(v: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))[0]


class Camera:
    def __init__(self, info: dict):
        x, y, z, w = np.array(info["quat"], float) / np.linalg.norm(info["quat"])
        r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        self.rot = r @ _GL  # picture axes -> headset axes
        self.pos = np.array(info["pos"], float)
        self.w, self.h = info["size"]
        self.f = np.array(info["focal"], float)
        self.c = np.array(info["centre"], float)
        self.k = np.array(info["distortion"][1:5], float)
        self.flat = not info["distortion"][0]  # an ordinary picture, already straightened

    def rays(self, px: np.ndarray) -> np.ndarray:
        """Picture points -> directions in the headset's axes."""
        d = (np.asarray(px, float) - self.c) / self.f
        if self.flat:
            v = np.c_[d, np.ones(len(d))]
            return (v / np.linalg.norm(v, axis=1, keepdims=True)) @ self.rot.T
        rd = np.linalg.norm(d, axis=1)
        th = rd.copy()
        for _ in range(8):  # fisheye model, solved for the angle
            t2 = th * th
            k1, k2, k3, k4 = self.k
            f = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - rd
            df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
            th -= f / df
        s = np.where(rd > 1e-9, np.sin(th) / np.maximum(rd, 1e-9), 1.0)
        return np.stack([d[:, 0] * s, d[:, 1] * s, np.cos(th)], axis=1) @ self.rot.T

    def covers(self, px: np.ndarray) -> bool:
        """Not in the outermost corners, where the lens data stops being valid."""
        return self.flat or bool(np.all(np.linalg.norm((px - self.c) / self.f, axis=1) < 1.45))

    def project(self, pts: np.ndarray) -> np.ndarray:
        """Points in the headset's axes -> picture points."""
        v = (np.asarray(pts, float) - self.pos) @ self.rot
        if self.flat:
            return v[:, :2] / np.maximum(v[:, 2:], 1e-6) * self.f + self.c
        r = np.hypot(v[:, 0], v[:, 1])
        th = np.arctan2(r, v[:, 2])
        t2 = th * th
        k1, k2, k3, k4 = self.k
        td = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
        s = np.where(r > 1e-9, td / np.maximum(r, 1e-9), 1.0)
        return v[:, :2] * s[:, None] * self.f + self.c


def _start_poses(cam: Camera, px: np.ndarray, corners: np.ndarray = CORNERS) -> List[tuple]:
    """The two tilts that fit one camera's view of one pattern, through a small
    virtual camera that looks straight at it (works right to the picture's edge)."""
    rays = cam.rays(px)
    z = rays.mean(axis=0)
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0] if abs(z[1]) < 0.9 else [1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    v = np.stack([x, np.cross(z, x), z])  # headset -> virtual camera
    p = rays @ v.T
    mid = corners.mean(axis=0)
    right, up = corners[1] - corners[0], corners[0] - corners[3]
    h = float(np.linalg.norm(right)) / 2
    own = np.stack([right / (2 * h), up / (2 * h), np.cross(right, up) / (4 * h * h)], axis=1)  # pattern -> body
    flat = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    ok, rv, tv, _ = cv2.solvePnPGeneric(flat, p[:, :2] / p[:, 2:], np.eye(3), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    out = []
    for r, t in zip(rv, tv) if ok else ():
        rot = v.T @ _rodrigues(r) @ own.T
        out.append((rot, v.T @ t.ravel() + cam.pos - rot @ mid))
    return out


def _refine(rot, pos, views) -> tuple:
    """Least squares over every corner in every camera. views: (camera, picture points, body points)"""
    def miss(r, p):
        return np.concatenate([(c.project(pts @ r.T + p) - px).ravel() for c, px, pts in views])

    e, damp = miss(rot, pos), 1e-3
    for _ in range(12):
        j = np.empty((len(e), 6))
        for i in range(6):
            d = np.zeros(6)
            d[i] = 1e-5
            j[:, i] = (miss(_rodrigues(d[:3]) @ rot, pos + d[3:]) - e) / 1e-5
        a = j.T @ j
        step = np.linalg.solve(a + damp * np.diag(np.diag(a) + 1e-9), -j.T @ e)
        r2, p2 = _rodrigues(step[:3]) @ rot, pos + step[3:]
        e2 = miss(r2, p2)
        if e2 @ e2 < e @ e:
            done = e @ e - e2 @ e2 < 1e-6
            rot, pos, e, damp = r2, p2, e2, damp * 0.2
            if done:
                break
        else:
            damp *= 10
            if damp > 1e4:
                break
    return rot, pos, float(np.sqrt(np.mean(e ** 2) * 2))


class Finder:
    """Markers in one side-by-side picture of both cameras."""

    FAR_EVERY_S = 0.5  # (looking for the small patterns takes long: rarely, until one is in sight)
    FULL_EVERY_S = 0.2  # whole pictures this often, in between only around known markers

    def __init__(self, infos: List[dict], tuning: Optional[dict] = None):
        self.cams = [Camera(i) for i in infos]
        if tuning and len(self.cams) == 2:
            turn, shift = np.array(tuning["turn"], float), np.array(tuning["shift"], float)
            for c, side in zip(self.cams, (-0.5, 0.5)):
                c.rot, c.pos = _rodrigues(side * turn) @ c.rot, c.pos + side * shift
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        p.cornerRefinementWinSize = 4
        p.relativeCornerRefinmentWinSize = 0.25
        p.adaptiveThreshWinSizeMin, p.adaptiveThreshWinSizeMax, p.adaptiveThreshWinSizeStep = 7, 39, 16
        p.minMarkerPerimeterRate = 0.01
        p.errorCorrectionRate = 0.3  # stricter than normal: a false marker is worse than a missed one
        book = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.det = cv2.aruco.ArucoDetector(book, p)
        p.adaptiveThreshWinSizeMax = 23
        self.det_near = cv2.aruco.ArucoDetector(book, p)  # around a code that was just seen: less work
        self.far = FarReader(book, LIDS.values())
        self.maybe: Dict[tuple, tuple] = {}  # (camera, small pattern) -> (time, place) when it was read once
        self.last: List[Dict[int, np.ndarray]] = [{} for _ in self.cams]
        self.guided = GuidedReader(book, [i for b in (6, 7, 8) for i in CAPS[b]])
        self.expected: Dict[int, tuple] = {}  # body -> (tilt, place, how far off that may be in metres), set for each picture
        self.up: Optional[np.ndarray] = None  # which way is up, in the headset's axes, for each picture
        self.asked: Dict[tuple, float] = {}  # (camera, pattern) -> when it was last looked for where it should be
        self.hint: Dict[tuple, tuple] = {}  # (camera, pattern) -> (time, how far from where it should be) when found once
        self.missed: Dict[tuple, int] = {}  # (camera, pattern) -> times in a row that it wasn't there
        self.light: Dict[int, list] = {}  # body -> what was seen there, in numbers (for the log)
        self.next_full = [0.0] * len(self.cams)
        self.far_next = self.far_seen = -1e9
        self.lids = True  # also look for the small patterns on SlimeVR lids
        self.careful = False  # also measure each camera alone (for the check tool)
        self.known: Dict[int, tuple] = {}  # body -> (time, tilt) when it was last beyond doubt

    def _detect(self, cam: Camera, img: np.ndarray, x0: int, y0: int, out: Dict[int, np.ndarray],
                near: bool = False, now: float = 0.0, before: Optional[dict] = None) -> None:
        if min(img.shape) < 16:
            return
        up = 2 if cam.f[0] < 330 else 1  # sharper cameras don't need enlarging
        big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC) if up == 2 else img
        corners, ids, rest = (self.det_near if near else self.det).detectMarkers(big)
        for c, i in zip(corners, [] if ids is None else ids.ravel()):
            px = (c.reshape(4, 2) + 0.5) / up - 0.5 + [x0, y0]
            if int(i) in OWNER and OWNER[int(i)] not in IGNORE and cam.covers(px) and \
                    (int(i) in LIDS.values() or np.linalg.norm(px - np.roll(px, 1, axis=0), axis=1).min() > SMALLEST_PX):
                out[int(i)] = px
        if not self.lids or now < self.far_next and not (before and any(i in LIDS.values() for i in before)):
            return
        self.far_next = now + (0.0 if now - self.far_seen < 5.0 else self.FAR_EVERY_S)
        shapes = list(rest)
        for i, px in (before or {}).items():
            if i in LIDS.values() and i not in out:
                shapes.append((px - [x0, y0] + 0.5) * up - 0.5)  # where it was a moment ago
        for i, (c, like, ahead) in self.far.read(big, shapes, up).items():
            px = (c + 0.5) / up - 0.5 + [x0, y0]
            if i in out or not cam.covers(px):
                continue
            mid, size, key = px.mean(axis=0), float(np.ptp(px, axis=0).max()), (self.cams.index(cam), i)
            t, was = self.maybe.get(key, (-1e9, mid))
            self.far_seen = now
            self.maybe[key] = (now, mid)
            if (before and i in before) or (now - t < 0.7 and np.linalg.norm(mid - was) < 4 * size):
                out[i] = px  # (something else that looks like it once is not enough)

    def corners(self, grey: np.ndarray, now: float) -> List[Dict[int, np.ndarray]]:
        # one camera's whole picture at a time, so no single moment gets heavy
        turn = min(range(len(self.cams)), key=lambda n: self.next_full[n])
        for n, cam in enumerate(self.cams):
            full = now >= self.next_full[n] and (n == turn or self.next_full[n] == 0.0)
            if full:
                self.next_full[n] = now + self.FULL_EVERY_S
            img, out = grey[:, n * cam.w:(n + 1) * cam.w], {}
            if full:
                self._detect(cam, img, 0, 0, out, now=now, before=self.last[n])
            else:
                for i, px in self.last[n].items():
                    lo, hi = px.min(axis=0), px.max(axis=0)
                    m = 14 + 0.6 * float((hi - lo).max())
                    x0, y0 = np.maximum(lo - m, 0).astype(int)
                    x1, y1 = (hi + m).astype(int)
                    self._detect(cam, img[y0:y1, x0:x1], x0, y0, out, True, now, {i: px})
            self.last[n] = out
        self._ask(grey, now)
        return self.last

    ASK_EVERY_S, ASK_AT_ONCE = 0.12, 3  # (each question takes 5 ms)
    AROUND_M, AROUND_AFTER = 0.16, 4  # not there for a while: also look this far around it, one side after another

    def _ask(self, grey: np.ndarray, now: float) -> None:
        """Look for the hand covers where they should be, for when the light is bad."""
        todo, read = [], {OWNER[i] for f in self.last for i in f}
        for body, (rot, pos, off) in self.expected.items():
            if body not in CAPS or body in IGNORE:
                continue
            for i, pts in BODIES[body].items():
                if i not in self.guided.bits:
                    continue
                spot = pts @ rot.T + pos
                mid = spot.mean(axis=0)
                out = np.cross(spot[1] - spot[0], spot[0] - spot[3])
                for n, cam in enumerate(self.cams):
                    to = cam.pos - mid
                    if i in self.last[n] or (mid - cam.pos) @ cam.rot[:, 2] < 0.05 or \
                            out @ to < self.guided.STEEP * np.linalg.norm(out) * np.linalg.norm(to):
                        continue
                    px = cam.project(spot)
                    if not cam.covers(px) or px.min() < 3 or px[:, 0].max() > cam.w - 4 or px[:, 1].max() > cam.h - 4:
                        continue
                    key = (n, i)
                    was = self.hint.get(key)
                    fresh = was is not None and now - was[0] < 0.5
                    waited = now - self.asked.get(key, -1e9)
                    if fresh or waited >= self.ASK_EVERY_S:
                        side = float(np.linalg.norm(pts[1] - pts[0]))
                        k, at = self.missed.get(key, 0), px + (was[1] if fresh else 0.0)
                        if not fresh and k >= self.AROUND_AFTER and k % 2:
                            ahead = (mid - cam.pos) / np.linalg.norm(mid - cam.pos)
                            x = np.cross(ahead, [0.0, 1.0, 0.0] if abs(ahead[1]) < 0.9 else [1.0, 0.0, 0.0])
                            x, a = x / np.linalg.norm(x), (k // 2) * 0.75 * np.pi  # (opposite sides in turn)
                            at = cam.project(spot + self.AROUND_M * (np.cos(a) * x + np.sin(a) * np.cross(ahead, x)))
                        # A hand that no camera reads comes before the second look at one that is read already.
                        todo.append((body in read and not fresh, not fresh, -waited, key, body, px, at, 0.5 if fresh else min(off / side, 2.5)))
        for _, new, _, key, body, base, px, reach in sorted(todo, key=lambda x: x[:3])[:self.ASK_AT_ONCE]:
            n, i = key
            cam = self.cams[n]
            self.asked[key] = now
            got, info = self.guided.read(grey[:, n * cam.w:(n + 1) * cam.w], px, i, reach)
            seen = self.light.setdefault(body, [0, 0, []])
            seen[0] += 1
            if len(info) > 1:
                seen[2].append((info["sure"], info["white"], info["black"], info["glare"]))
                del seen[2][:-200]
            if got is None or not cam.covers(got):
                self.missed[key] = self.missed.get(key, 0) + 1
                if not new:
                    self.hint.pop(key, None)
                continue
            self.missed[key] = 0
            self.hint[key] = (now, (got - base).mean(axis=0))
            if not new or any(self.hint.get((m, j), (-1e9,))[0] == now for m in range(len(self.cams)) for j in BODIES[body] if (m, j) != key):
                self.last[n][i] = got  # (once alone isn't enough: twice in a row, or by both cameras)
                seen[1] += 1

    AGREES_DEG, LEVEL_DEG, AGAINST_DEG = 20.0, 15.0, 25.0

    def _off(self, body: int, rot: np.ndarray) -> Tuple[float, float]:
        """How far this turn is from the one its tracker reports, in degrees: in all, and only which way is
        down. (That the tracker always knows. The rest can be wrong, when it started its room anew.)"""
        between = rot @ np.asarray(self.expected[body][0]).T
        turn = float(np.degrees(np.arccos(np.clip((np.trace(between) - 1) / 2, -1, 1))))
        return turn, turn if self.up is None else float(np.degrees(np.arccos(np.clip(self.up @ between @ self.up, -1, 1))))

    def _level(self, body: int, fits: List[tuple], most: float) -> List[tuple]:
        """A flat pattern seen from the side fits two tilts, and the wrong one can even fit a little
        better. Only one of them has down where the tracker has it: keep to that one."""
        if not fits or body not in self.expected:
            return fits
        best = min(f[2] for f in fits)
        fair = [(self._off(body, f[0]), f) for f in fits if f[2] < min(max(3.0 * best, best + 0.8), most)]
        return [f for (turn, _), f in fair if turn < self.AGREES_DEG] or [f for (_, down), f in fair if down < self.LEVEL_DEG] or fits

    def find(self, grey: np.ndarray, now: Optional[float] = None) -> List[Seen]:
        now = time.monotonic() if now is None else now
        found = self.corners(grey, now)
        out = []
        for body in sorted({OWNER[i] for f in found for i in f}):
            shape = BODIES[body]
            views = [(c, f[i], shape[i]) for c, f in zip(self.cams, found) for i in shape if i in f]
            per_cam = [[v for v in views if v[0] is c] for c in self.cams]
            both = len(self.cams) == 2 and all(per_cam)
            before, most = self.known.get(body), 2.5 if both else 1.5  # (the two cameras disagree by about a pixel)
            # (taken for the wrong one of two tilts a moment ago: don't stay with that)
            doubtful = before is not None and body in self.expected and self._off(body, before[1])[0] > self.AGAINST_DEG
            fits = []
            if before is not None and not doubtful and now - before[0] < 0.15 and now < before[3]:
                quick = _refine(before[1], before[2], views)  # it can only have moved a little
                if np.isfinite(quick[2]) and quick[2] < max(0.8, 1.4 * before[4]) and \
                        np.trace(quick[0].T @ before[1]) > 1 + 2 * np.cos(np.radians(25)):
                    fits = [quick]
            checked = not fits
            if checked:
                fits = [_refine(r, p, views) for v in views for r, p in _start_poses(*v)]
                fits = self._level(body, [f for f in fits if np.isfinite(f[2])], most)
            if not fits:
                continue
            fits.sort(key=lambda f: f[2])
            rot, pos, err = fits[0]
            others = [f[2] for f in fits[1:] if np.trace(f[0].T @ rot) < 1 + 2 * np.cos(np.radians(8))]
            limit = max(1.8 * err, err + 0.15)
            sure = not others or min(others) > limit
            if not sure and before is not None and now - before[0] < 0.4:
                # seen flat from the front, two tilts fit about equally: it is the one it had a moment ago
                turn = [(float(np.degrees(np.arccos(np.clip((np.trace(f[0].T @ before[1]) - 1) / 2, -1, 1)))), k)
                        for k, f in enumerate(fits) if f[2] <= limit]
                angle, k = min(turn)
                if angle < 20.0:
                    (rot, pos, err), sure = fits[k], True
            if not sure and body in self.expected:  # ... or the one that the tracker says it has
                turn = [(float(np.degrees(np.arccos(np.clip((np.trace(f[0].T @ self.expected[body][0]) - 1) / 2, -1, 1)))), k)
                        for k, f in enumerate(fits) if f[2] <= limit]
                angle, k = min(turn)
                if angle < 15.0:
                    (rot, pos, err), sure = fits[k], True
            if sure:
                self.known[body] = (now, rot, pos, now + 0.25 if checked else before[3], err if checked else before[4])
            size = float(np.mean([np.linalg.norm(v[1] - np.roll(v[1], 1, axis=0), axis=1).mean() for v in views]))
            apart = None
            if both and self.careful:
                alone = [min((_refine(r, p, vs) for v in vs for r, p in _start_poses(*v)), key=lambda f: f[2])[1]
                         for vs in per_cam]
                apart = float(np.linalg.norm(alone[0] - alone[1])) * 1000
            if err < most:
                out.append(Seen(body, pos, rot, err, 1 + both, sure, size, apart, len({i for f in found for i in f if i in shape}),
                                [{i: f[i] for i in shape if i in f} for f in found]))
        return out


def tune_cameras(infos: List[dict], sights: List[tuple]) -> Optional[dict]:
    """The factory data places the two cameras about a pixel wrong against each
    other. From many sightings by both cameras at once, find the small turn and
    shift between them that makes them agree. sights: (points in camera 0, body
    points, points in camera 1, body points). None if it doesn't clearly help."""
    def cams(x):
        a, b = Camera(infos[0]), Camera(infos[1])
        a.rot, b.rot = _rodrigues(-x[:3] / 2) @ a.rot, _rodrigues(x[:3] / 2) @ b.rot
        a.pos, b.pos = a.pos - x[3:] / 2, b.pos + x[3:] / 2
        return a, b

    def miss(x, rot, pos, s):
        a, b = cams(x)
        return np.concatenate([(a.project(s[1] @ rot.T + pos) - s[0]).ravel(),
                               (b.project(s[3] @ rot.T + pos) - s[2]).ravel()])

    a, b = cams(np.zeros(6))
    poses = []
    for s in sights:
        views = [(a, s[0], s[1]), (b, s[2], s[3])]
        fits = [_refine(r, p, views) for c, px, pts in views for r, p in _start_poses(c, px[:4], pts[:4])]
        poses.append(min(fits, key=lambda f: f[2])[:2])
    x = np.zeros(6)
    weak = np.array([1 / np.radians(2)] * 3 + [1 / 0.004] * 3)  # expected size of the fault: 2 degrees, 4 mm

    def typical(x, poses):
        return float(np.median([np.sqrt(np.mean(miss(x, r, p, s) ** 2) * 2) for (r, p), s in zip(poses, sights)]))

    before = typical(x, poses)
    for _ in range(8):
        h, g, parts = np.diag(weak ** 2), -weak ** 2 * x, []
        for (r, p), s in zip(poses, sights):
            e = miss(x, r, p, s)
            w = 1.0 / max(1.0, float(np.sqrt(np.mean(e ** 2))) / 1.5)  # odd ones count less
            jx, jp = np.empty((len(e), 6)), np.empty((len(e), 6))
            for i in range(6):
                d = np.zeros(6)
                d[i] = 1e-5
                jx[:, i] = (miss(x + d, r, p, s) - e) / 1e-5
                jp[:, i] = (miss(x, _rodrigues(d[:3]) @ r, p + d[3:], s) - e) / 1e-5
            pp = np.linalg.inv(jp.T @ jp + 1e-6 * np.eye(6))
            k = jx.T @ jp @ pp
            h = h + w * (jx.T @ jx - k @ jp.T @ jx)
            g = g + w * (-jx.T @ e + k @ jp.T @ e)
            parts.append((pp, jp, jx, e))
        dx = np.linalg.solve(h, g)
        x = x + dx
        poses = [(_rodrigues(q[:3]) @ r, p + q[3:]) for (r, p), (pp, jp, jx, e) in zip(poses, parts)
                 for q in [pp @ jp.T @ (-e - jx @ dx)]]
        if np.linalg.norm(dx[:3]) < 1e-5 and np.linalg.norm(dx[3:]) < 1e-5:
            break
    after = typical(x, poses)
    if not np.all(np.isfinite(x)) or after > 0.75 * before or np.linalg.norm(x[:3]) > np.radians(4) \
            or np.linalg.norm(x[3:]) > 0.012:
        return None
    return {"turn": x[:3].round(6).tolist(), "shift": x[3:].round(6).tolist(),
            "before_px": round(before, 2), "after_px": round(after, 2)}


def next_picture(last_idx: Optional[int], age_s: float) -> int:
    """Pictures queue up (50 a second): skip to the newest when falling behind."""
    return 0 if last_idx is None else last_idx + max(1, int(age_s / 0.02))


class MarkerCameras:
    """Watches the headset cameras in the background and keeps the last few
    seconds of marker sightings as (time, Seen)."""

    HZ = 25.0
    TUNE_WITH = 50  # different sightings by both cameras needed to line the cameras up

    def __init__(self, make_link=None, log=print, tuning: Optional[dict] = None, on_tuned=None):
        self.make_link, self.log = make_link, log
        self.tuning, self.on_tuned = tuning, on_tuned
        self.last_seen: Dict[int, tuple] = {}  # body -> (when, Seen)
        self.count: Dict[int, int] = {}
        self._sights: List[tuple] = []
        self.seen: deque = deque(maxlen=600)
        self.up: Optional[Callable] = None  # (when) -> which way is up in the headset's axes, set by the app
        self.expect: Optional[Callable] = None  # (when) -> where the hand covers should be, set by the app
        self.finder: Optional[Finder] = None
        self.sides: Optional[SideReader] = None  # the all-around covers, from any side
        self._by_side: set = set()  # covers that the side reader saw last
        self.state = "starting"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="markers", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def take(self) -> List[tuple]:
        out = []
        while self.seen:
            out.append(self.seen.popleft())
        return out

    def _run(self) -> None:
        cv2.setNumThreads(1)  # games need the processor more
        while not self._stop.is_set():
            link = None
            try:
                if self.make_link is None:
                    from steamvr_cameras import open_cameras

                    link = open_cameras()
                else:
                    link = self.make_link()
                self._watch(link)
            except Exception as exc:
                if self.state != "off":
                    self.log(f"Headset cameras not available ({exc}); trying again later.")
                    if str(exc) != "the pictures stopped":  # (normal when SteamVR closes)
                        traceback.print_exc()
                self.state = "off"
            finally:
                if self.sides is not None:
                    self.sides.stop()
                    self.sides = None
                if link is not None:
                    try:
                        link.close()
                    except Exception:
                        pass
            self._stop.wait(20.0)

    def _watch(self, link) -> None:
        n = link.camera_type()
        if n not in (1, 2) or link.camera_format() not in (1, 2):
            raise RuntimeError("no headset cameras")
        infos = [link.camera_info(i) for i in range(n)]
        name = getattr(link, "name", "Pimax")
        if self.tuning is not None and self.tuning.get("headset", "Pimax") != name:
            self.tuning = None  # measured with another headset
        finder = Finder(infos, self.tuning)
        self.sides = SideReader(finder.cams, self._from_side, self.log)
        self.sides.start()
        self.state = "on"
        self.log(f"Watching for QR codes with the headset cameras ({name}).")
        last_idx, last_new, age = None, time.monotonic(), 0.0
        while not self._stop.is_set():
            t0 = time.monotonic()
            r, f = link.frame(next_picture(last_idx, age))
            grey = link.grey(f) if r == 0 and f.idx != last_idx else None
            if grey is not None:
                last_idx, last_new = f.idx, t0
                age = min(max(0.0, link.time() - f.t), 1.0)
                taken = time.time() - age
                self.finder = finder
                try:
                    finder.expected = self.expect(taken) if self.expect is not None else {}
                    finder.up = self.up(taken) if self.up is not None else None
                except Exception as exc:
                    finder.expected, finder.up, self.expect = {}, None, None
                    self.log(f"Looking for the covers where they should be is off ({exc}).")
                    traceback.print_exc()
                for s in finder.find(grey[:finder.cams[0].h]):
                    self._by_side.discard(s.id)
                    self.seen.append((taken, s))
                    self.last_seen[s.id] = (taken, s)
                    self.count[s.id] = self.count.get(s.id, 0) + 1
                    if self.tuning is None and s.cams == 2 and self._collect(s.id, finder.last):
                        self.tuning = tune_cameras(infos, self._sights)
                        self._sights = self._sights[self.TUNE_WITH // 2:]
                        if self.tuning:
                            self.tuning["headset"] = name
                            finder = Finder(infos, self.tuning)
                            self.sides.reader = type(self.sides.reader)(finder.cams)
                            self.log(f"Lined up the headset's two cameras ({self.tuning['before_px']} -> "
                                     f"{self.tuning['after_px']} pixels apart).")
                            if self.on_tuned:
                                self.on_tuned(self.tuning)
                w, h = finder.cams[0].w, finder.cams[0].h
                self.sides.offer(taken, [grey[:h, i * w:(i + 1) * w] for i in range(len(finder.cams))], finder.expected,
                                 {b for b, (when, _) in self.last_seen.items() if taken - when < 0.25 and b not in self._by_side})
            elif t0 - last_new > 0.5 and age:
                last_idx, age = None, 0.0  # skipped too far: take whatever is newest
            elif t0 - last_new > 5.0:
                raise RuntimeError("the pictures stopped")
            self._stop.wait(max(0.002, 1.0 / self.HZ - (time.monotonic() - t0)))

    def _from_side(self, taken: float, body: int, rot, pos, like: float, size: float) -> None:
        last = self.last_seen.get(body)
        if body in IGNORE or last is not None and last[0] >= taken:
            return
        s = Seen(body, pos, rot, 1.0, 2, True, float(np.sqrt(size / 2)), None, 3, [{}, {}])
        self._by_side.add(body)
        self.seen.append((taken, s))
        self.last_seen[body] = (taken, s)
        self.count[body] = self.count.get(body, 0) + 1

    def _collect(self, body: int, found: List[Dict[int, np.ndarray]]) -> bool:
        """Keep sightings that differ from each other; True when there are enough."""
        shape = BODIES[body]
        ids = [[i for i in shape if i in f] for f in found]
        px = [np.concatenate([f[i] for i in i_]) for f, i_ in zip(found, ids) if i_]
        if len(px) < 2 or any(np.linalg.norm(px[0].mean(0) - s[0].mean(0)) < 25 for s in self._sights):
            return False
        pts = [np.concatenate([shape[i] for i in i_]) for i_ in ids]
        self._sights.append((px[0], pts[0], px[1], pts[1]))
        return len(self._sights) >= self.TUNE_WITH
