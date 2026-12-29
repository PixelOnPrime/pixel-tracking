"""Reads a cover as a whole: from any side, with whatever part of its pattern can be seen.

The tracker says how it is turned, so we know what its cover should look like from here.
That view is looked for in both pictures, and then moved and turned until it fits."""
from __future__ import annotations
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np


def rodrigues(v):
    return cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))[0]


class Model:
    def __init__(self, pts, normals, light, area):
        self.p, self.n, self.a = np.asarray(pts, float), np.asarray(normals, float), np.asarray(light, float)
        self.w = np.asarray(area, float)


class WholeReader:
    LIKE, ITER = 0.60, 7

    def __init__(self, cams):
        self.cams = cams

    def _view(self, m: Model, cam, rot, pos):
        """What can be seen of it from this camera: which points, where in the picture, how much each counts."""
        x = m.p @ rot.T + pos
        v = cam.pos - x
        d = np.linalg.norm(v, axis=1)
        face = ((m.n @ rot.T) * v).sum(1) / d
        k = np.where((face > 0.12) & ((x - cam.pos) @ cam.rot[:, 2] > 0.03))[0]
        if len(k) < 30:
            return None
        px = cam.project(x[k])
        ok = (px[:, 0] > 2) & (px[:, 0] < cam.w - 3) & (px[:, 1] > 2) & (px[:, 1] < cam.h - 3) & \
             (np.linalg.norm((px - cam.c) / cam.f, axis=1) < 1.45)
        k, px, face, d = k[ok], px[ok], face[k][ok], d[k][ok]
        return (k, px, m.w[k] * face / d ** 2, x[k]) if len(k) >= 30 else None

    @staticmethod
    def _splat(px, val, w, blur=0.9):
        lo = np.floor(px.min(0)).astype(int) - 3
        size = np.ceil(px.max(0)).astype(int) + 4 - lo
        q = px - lo
        i = np.floor(q).astype(int)
        f = q - i
        s = np.zeros((2, size[1] * size[0]))
        for dx in (0, 1):
            for dy in (0, 1):
                ww = w * (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                at = (i[:, 1] + dy) * size[0] + i[:, 0] + dx
                s[0] += np.bincount(at, ww * val, s.shape[1])
                s[1] += np.bincount(at, ww, s.shape[1])
        t, m = (cv2.GaussianBlur(a.reshape(size[1], size[0]).astype(np.float32), (0, 0), blur) for a in s)
        return t / np.maximum(m, 1e-12), m, lo

    def _search(self, m: Model, cam, img, rot, pos, reach):
        got = self._view(m, cam, rot, pos)
        if got is None:
            return []
        k, px, w, x = got
        t, cover, lo = self._splat(px, m.a[k], w)
        mask = (cover > 0.35 * np.median(cover[cover > cover.max() * 0.05])).astype(np.float32)
        if mask.sum() < 25 or t[mask > 0].std() < 0.12:
            return []
        h, wd = t.shape
        x0, y0 = np.maximum(lo - reach, 0)
        x1, y1 = np.minimum(lo + [wd, h] + reach, [cam.w, cam.h])
        part = img[y0:y1, x0:x1]
        if part.shape[0] < h or part.shape[1] < wd:
            return []
        r = cv2.matchTemplate(part.astype(np.float32), (t * 100).astype(np.float32), cv2.TM_CCOEFF_NORMED, mask=mask)
        r[~np.isfinite(r)] = -1
        out = []
        for _ in range(3):
            _, like, _, at = cv2.minMaxLoc(r)
            if like < 0.4:
                break
            out.append((like, np.array([x0 + at[0], y0 + at[1]]) - lo))
            cv2.circle(r, at, 4, -1, -1)
        return out

    def _like(self, m, imgs, rot, pos, full=False):
        """Fit of this pose, in both pictures; full: also the step that makes it better."""
        num = den1 = den2 = 0.0
        A, B, px_seen = np.zeros((6, 6)), np.zeros(6), 0.0
        for cam, img in zip(self.cams, imgs):
            got = self._view(m, cam, rot, pos)
            if got is None:
                continue
            k, px, w, x = got
            t, cover, lo = self._splat(px, m.a[k], w)
            q = (px - lo).astype(np.float32)
            a = cv2.remap(t, q[:, 0], q[:, 1], cv2.INTER_LINEAR).ravel().astype(float)
            z = cv2.remap(img, px[:, 0].astype(np.float32), px[:, 1].astype(np.float32), cv2.INTER_LINEAR).ravel().astype(float)
            w = w / w.sum()
            f = np.linalg.norm(cam.f) / 1.414
            w = w * np.sqrt(max(1.0, float(cover[cover > cover.max() * .2].size)))
            w = np.where(z > 246, 0.0, w)
            if w.sum() <= 0:
                continue
            # light: brightness = a * step + a plane over the cover (a lamp from one side)
            c = (px - px.mean(0)) / (px.std(0).max() + 1e-6)
            base = np.stack([np.ones(len(k)), c[:, 0], c[:, 1]], 1)
            wb = base * w[:, None]
            g = np.linalg.pinv(base.T @ wb)
            ra, rz = a - base @ (g @ (wb.T @ a)), z - base @ (g @ (wb.T @ z))
            saa, saz, szz = (w * ra * ra).sum(), (w * ra * rz).sum(), (w * rz * rz).sum()
            gain = max(saz / max(saa, 1e-9), 1e-3)
            num, den1, den2 = num + saz / max(gain, 1.0), den1 + saa, den2 + szz / max(gain, 1.0) ** 2
            px_seen += (cover > cover.max() * .2).sum()
            if not full:
                continue
            gx = cv2.remap(self._gx[id(cam)], px[:, 0].astype(np.float32), px[:, 1].astype(np.float32), cv2.INTER_LINEAR).ravel()
            gy = cv2.remap(self._gy[id(cam)], px[:, 0].astype(np.float32), px[:, 1].astype(np.float32), cv2.INTER_LINEAR).ravel()
            e = 1e-4
            dp = np.stack([(cam.project(x + np.eye(3)[j] * e) - px) / e for j in range(3)], 2)  # n,2,3
            gX = gx[:, None] * dp[:, 0] + gy[:, None] * dp[:, 1]  # n,3
            r = x - pos
            J = np.hstack([np.cross(r, gX), gX]) / gain
            res = (rz - gain * ra) / gain
            wr = w / np.maximum(1.0, np.abs(res) / 0.35)
            J = J - base @ (g @ (wb.T @ J))
            A += J.T @ (J * wr[:, None])
            B -= J.T @ (wr * res)
        like = num / np.sqrt(den1 * den2) if den1 > 0 and den2 > 0 else 0.0
        return like, A, B, px_seen

    def read(self, m: Model, imgs: List[np.ndarray], rot, pos, off: float, deg: float = 6.0, start: Optional[tuple] = None):
        """rot, pos: where it should be. off: how far off that may be (m), deg: how much its tilt.
        -> (rot, pos, likeness, next best likeness, picture points)"""
        soft = [cv2.GaussianBlur(i, (0, 0), 0.6).astype(np.float32) for i in imgs]
        self._gx = {id(c): cv2.Sobel(i, cv2.CV_32F, 1, 0, ksize=3) / 8 for c, i in zip(self.cams, soft)}
        self._gy = {id(c): cv2.Sobel(i, cv2.CV_32F, 0, 1, ksize=3) / 8 for c, i in zip(self.cams, soft)}
        cand = []
        for n, (cam, img) in enumerate(zip(self.cams, soft)):
            v = pos - cam.pos
            d = float(np.linalg.norm(v))
            if v @ cam.rot[:, 2] < 0.05:
                continue
            reach = int(np.ceil(off / d * cam.f[0])) + 2
            for s in ((1.0,) if off < 0.03 else (1.0, 0.87, 1.15)):
                p = cam.pos + v * s
                mid = cam.project(p[None])
                for like, move in self._search(m, cam, img, rot, p, reach):
                    a, b = cam.rays(np.vstack([mid, mid + move]))
                    cand.append((like, p + (b - a) * d * s))
        if not cand:
            return None
        cand.sort(key=lambda c: -c[0])
        done = []
        for like, p0 in cand[:12]:
            l0 = self._like(m, soft, rot, p0)[0]
            done.append((l0, p0))
        done.sort(key=lambda c: -c[0])
        out = []
        for l0, p0 in done[:3]:
            if out and min(np.linalg.norm(p0 - o[3]) for o in out) < 0.012:
                continue
            r, p, lam = rot.copy(), p0.copy(), 1e-2
            turned = np.zeros(3)
            like, A, B, seen = self._like(m, soft, r, p, True)
            for _ in range(self.ITER):
                P = np.diag(np.r_[np.full(3, 0.02 / np.radians(deg) ** 2), np.full(3, 0.02 / 0.08 ** 2)])
                b = B - P @ np.r_[turned, p - p0]
                try:
                    s = np.linalg.solve(A + P + lam * np.diag(np.diag(A)), b)
                except np.linalg.LinAlgError:
                    break
                n = np.linalg.norm(s[3:])
                s = s * min(1.0, 0.02 / max(n, 1e-9), np.radians(5) / max(np.linalg.norm(s[:3]), 1e-9))
                r2, p2 = rodrigues(s[:3]) @ r, p + s[3:]
                new = self._like(m, soft, r2, p2, True)
                if new[0] > like - 1e-4:
                    better = new[0] - like
                    turned = turned + s[:3]
                    r, p, (like, A, B, seen), lam = r2, p2, new, lam * 0.3
                    if better < 5e-4 and n < 2e-4:
                        break
                else:
                    lam *= 6
                    if lam > 50:
                        break
            out.append((like, r, p, p0, seen))
        out.sort(key=lambda o: -o[0])
        best = out[0]
        rival = max([o[0] for o in out[1:] if np.linalg.norm(o[2] - best[2]) > 0.015] or [0.0])
        return best[1], best[2], best[0], rival, best[4]


PATTERNS = Path(__file__).resolve().parent / "covers" / "patterns.npz"
BODY = {6: "left", 7: "right", 8: "spare"}


def load(path=PATTERNS) -> Dict[int, Model]:
    """The all-around covers: points on them, which way they face, black or white."""
    if not Path(path).exists():
        return {}
    out = {}
    with np.load(path) as d:
        for body, name in BODY.items():
            if name in d:
                a = d[name].astype(float)
                a = a[np.random.default_rng(0).permutation(len(a))[:len(a) // 2]]  # (half of them is as exact, and faster)
                out[body] = Model(a[:, :3] / 1000, a[:, 3:6], a[:, 6], np.ones(len(a)))
    return out


def turned(a, b) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1))))


class SideReader:
    """Looks for the all-around covers on a thread of its own, so it never holds up the normal reader."""

    SURE, STILL_SURE = 0.80, 0.70  # likeness to find it, and to go on following it
    AHEAD = 0.08  # better than any other place by this much
    FOLLOW_S, LOOK_S, UNKNOWN_S = 0.16, 0.35, 1.0  # how often: followed, lost, never seen since the start
    KEEP_S = 0.8
    SMALLEST = 90  # picture points of it, in both cameras together

    def __init__(self, cams, found: Callable, log=print, models: Optional[dict] = None):
        self.reader, self.found, self.log = WholeReader(cams), found, log
        self.models = load() if models is None else models
        self.last: Dict[int, tuple] = {}  # body -> (time, turn, shift) of where it was against where it should be, times in a row
        self.asked: Dict[int, float] = {}
        self.worn: set = set()  # the covers that were really seen
        self.count: Dict[int, list] = {}  # body -> [looked, read, likenesses] for the log
        self._new = threading.Event()
        self._job, self._stop, self._thread = None, False, None

    def start(self) -> None:
        if self.models and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="side reader", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop = True
        self._new.set()

    def offer(self, taken: float, pictures: List[np.ndarray], expected: dict, skip=()) -> None:
        """The newest pictures (kept only if there is something to do)."""
        todo = [b for b in expected if b in self.models and b not in skip and taken - self.asked.get(b, -1e9) >= self._every(b, taken)]
        if todo and self._job is None:
            self._job = (taken, [p.copy() for p in pictures], {b: expected[b] for b in todo})
            self._new.set()

    def _every(self, body: int, t: float) -> float:
        was = self.last.get(body)
        if was is not None and t - was[0] < self.KEEP_S:
            return self.FOLLOW_S
        return self.LOOK_S if body in self.worn else self.UNKNOWN_S

    def _run(self) -> None:
        while not self._stop:
            self._new.wait(1.0)
            self._new.clear()
            job = self._job
            if job is None:
                continue
            try:
                self.look(*job)
            except Exception:
                self.log("The side reader stopped (see bridge.log); the codes on top still work.")
                traceback.print_exc()
                self.models = {}
                return
            finally:
                self._job = None

    def look(self, t: float, pictures, expected: dict) -> None:
        for body, (rot, pos, off) in expected.items():
            self.asked[body] = t
            was = self.last.get(body)
            follow = was is not None and t - was[0] < self.KEEP_S
            r0, p0 = (was[1] @ rot, pos + was[2]) if follow else (rot, pos)
            n = self.count.setdefault(body, [0, 0, []])
            n[0] += 1
            got = self.reader.read(self.models[body], pictures, r0, p0, 0.02 if follow else float(np.clip(off, 0.05, 0.09)))
            if got is None:
                continue
            r, p, like, rival, size = got
            n[2].append(round(float(like), 2))
            del n[2][:-200]
            steady = follow and np.linalg.norm(p - p0) < 0.03 and turned(r, r0) < 8.0
            if size < self.SMALLEST or like < (self.STILL_SURE if steady else self.SURE) or rival > like - self.AHEAD or turned(r, rot) > 15.0:
                continue
            times = was[3] + 1 if steady else 1
            self.last[body] = (t, r @ rot.T, p - pos, times)
            if times >= 2:  # (once alone isn't enough)
                n[1] += 1
                if body not in self.worn and times >= 3:
                    self.worn.add(body)
                    self.log(f"All-around cover seen: {BODY[body]}.")
                self.found(t, body, r, p, float(like), float(size))
