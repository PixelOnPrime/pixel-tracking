"""Reads the small patterns on the SlimeVR lids from further away.

The normal reader needs every little square of a pattern to be clearly black or
white. On a lid half a metre away a square is only one or two picture points
wide. We only have a few such patterns though, so each four-sided shape in the
picture is compared with how those would look, blurred, and then lined up."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

CELL, SHOWN = 8, 7  # points per square; squares that are compared (the pattern and half a square around it)
BLURS = (2.5, 4.5, 6.5)
UNIT = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32)
_E = CELL / 2 - 0.5
FLAT = np.array([[_E, _E], [_E + 6 * CELL, _E], [_E + 6 * CELL, _E + 6 * CELL], [_E, _E + 6 * CELL]], np.float32)


class FarReader:
    TRY = (1.0, 1.17, 0.84, 0.71)  # the shape found may be the pattern, the white rim or something in between
    SMALLEST, LARGEST = 4.5, 24.0  # side in picture points (nearer ones are read the normal way)
    FIRST, GOOD, AHEAD = 0.55, 0.86, 0.13  # likeness at first, once lined up, and how far the next best must be behind

    def __init__(self, book, ids):
        self.keys = [(int(i), r) for i in ids for r in range(4)]
        self.pics, self.bank = [], []
        for blur in BLURS:
            row = []
            for i, r in self.keys:
                t = np.pad((cv2.aruco.generateImageMarker(book, i, 6) > 0).astype(np.float32), 1, constant_values=1.0)
                t = cv2.GaussianBlur(np.kron(t, np.ones((CELL, CELL), np.float32)), (0, 0), blur)
                half = CELL // 2
                row.append(np.ascontiguousarray(np.rot90(t[half:-half, half:-half], r)))
            self.pics.append(row)
            b = np.stack([t.ravel() for t in row])
            b -= b.mean(axis=1, keepdims=True)
            self.bank.append(b / np.linalg.norm(b, axis=1, keepdims=True))

    @staticmethod
    def _flat(img: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        m = cv2.getPerspectiveTransform(c.astype(np.float32), FLAT)
        n = SHOWN * CELL
        return cv2.warpPerspective(img, m, (n, n), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE).astype(np.float32), m

    def _like(self, p: np.ndarray, k: int) -> np.ndarray:
        v = p.ravel() - p.mean()
        n = float(np.linalg.norm(v))
        return self.bank[k] @ (v / n) if n > 200.0 else np.zeros(len(self.keys))  # (n: hardly any contrast at all)

    def read(self, img: np.ndarray, shapes: List[np.ndarray], up: float) -> Dict[int, Tuple[np.ndarray, float, float]]:
        """-> pattern: (corners as the normal reader gives them, likeness, how far ahead)"""
        out: Dict[int, Tuple[np.ndarray, float, float]] = {}
        for q in shapes:
            got = self._one(img, np.asarray(q, np.float32).reshape(4, 2), up)
            if got is not None and got[2] > out.get(got[0], (None, 0.0))[1]:
                out[got[0]] = got[1:]
        return out

    def _one(self, img: np.ndarray, q: np.ndarray, up: float) -> Optional[tuple]:
        e = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1) / up
        if e.max() > self.LARGEST * 1.4 or e.max() < self.SMALLEST or e.min() < 2.2:
            return None
        h = cv2.getPerspectiveTransform(UNIT, q)
        k, best = 0 if e.min() > 13 else 1, None
        for f in self.TRY:
            c = cv2.perspectiveTransform((UNIT * f)[None], h)[0]
            p, m = self._flat(img, c)
            v = self._like(p, k)
            j = int(v.argmax())
            if best is None or v[j] > best[0]:
                best = (float(v[j]), j, c, p, m)
        if best[0] < self.FIRST:
            return None
        _, j, c, p, m = best
        try:
            _, move = cv2.findTransformECC(self.pics[k][j], p, np.eye(3, dtype=np.float32), cv2.MOTION_HOMOGRAPHY,
                                           (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 25, 1e-3), None, 3)
        except cv2.error:
            return None
        fine = cv2.perspectiveTransform(cv2.perspectiveTransform(FLAT[None], move), np.linalg.inv(m).astype(np.float32))[0]
        if not np.isfinite(fine).all() or np.abs(fine - c).max() > 0.35 * e.max() * up:
            return None
        p, _ = self._flat(img, fine)
        v = np.max([self._like(p, n) for n in range(len(BLURS))], axis=0)
        j = int(v.argmax())
        i, r = self.keys[j]
        ahead = float(v[j] - np.max(np.delete(v, j)))
        if v[j] < self.GOOD or ahead < self.AHEAD:
            return None
        return i, np.roll(fine, r, axis=0), float(v[j]), ahead
