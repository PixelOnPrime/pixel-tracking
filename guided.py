"""Reads a hand cover where it is expected to be, also in bad light.

The normal reader needs a clean square with every one of its small squares right:
a lamp shining on it, a shadow across it or a finger over the edge, and it sees
nothing. A tracker that is lined up tells us where its cover must be and how it
is turned, so we only have to ask: is this very pattern there? That can be
answered even when a part of it is washed out."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

CELL = 6  # points per small square in the straightened picture
N = 6 * CELL
RING = 2  # a little of the white around it
EDGE = np.array([[0, 0], [N, 0], [N, N], [0, N]], np.float32) - 0.5
SPOTS = np.arange(6) * CELL + CELL // 2


def even(p: np.ndarray) -> np.ndarray:
    """The same picture with light and shadow taken out: each point against what is around it."""
    p = p.astype(np.float32)
    s = 1.6 * CELL
    mid = cv2.GaussianBlur(p, (0, 0), s)
    var = cv2.GaussianBlur((p - mid) ** 2, (0, 0), s)
    return (p - mid) / np.sqrt(var + 9.0)


class GuidedReader:
    SCALES = (1.0, 0.88, 1.14)
    # Side in picture points; how much of its face it must show; how thin it may look, in picture points. (It
    # used to be 0.30 for all: a hand resting just beyond that was never read, however near and big it was.)
    SMALLEST, STEEP, THIN = 7.0, 0.12, 3.6
    LIKE, SURE, AHEAD, RIGHT = 0.42, 0.76, 0.04, 30  # likeness at first and once lined up, how far any other is behind, right squares of 36

    def __init__(self, book, ids):
        self.bits: Dict[int, np.ndarray] = {}
        self.pics: Dict[int, list] = {}
        for i in ids:
            b = (cv2.aruco.generateImageMarker(book, int(i), 6) > 0).astype(np.float32)
            self.bits[int(i)] = b * 2 - 1
            t = np.kron(np.pad(b, 1, constant_values=1.0), np.ones((CELL, CELL), np.float32)) * 100
            t = cv2.GaussianBlur(t, (0, 0), 1.6)
            row = []
            for f in self.SCALES:
                e = even(cv2.resize(t, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f != 1.0 else t)
                o = (e.shape[0] - int(round((N + 2 * RING) * f))) // 2
                row.append(np.ascontiguousarray(e[o:e.shape[0] - o, o:e.shape[0] - o]))
            self.pics[int(i)] = row
        self.keys = [(i, r) for i in self.bits for r in range(4)]
        whole = []
        for i, r in self.keys:
            b = np.rot90((self.bits[i] + 1) / 2, r)
            t = cv2.GaussianBlur(np.kron(np.pad(b, 2, constant_values=1.0), np.ones((CELL, CELL), np.float32)) * 100, (0, 0), 1.6)
            whole.append(even(t)[2 * CELL - RING:-2 * CELL + RING, 2 * CELL - RING:-2 * CELL + RING])
        self.bank = np.stack(whole)
        self.fine = {i: np.ascontiguousarray(self.bank[k]) for k, (i, r) in enumerate(self.keys) if r == 0}

    def read(self, img: np.ndarray, px: np.ndarray, i: int, reach: float) -> Tuple[Optional[np.ndarray], dict]:
        """px: where its corners should be. reach: how far off that may be, in sides of the pattern.
        -> (its corners or None, what was seen there in numbers)"""
        px = np.asarray(px, np.float32)
        side = np.linalg.norm(px - np.roll(px, 1, axis=0), axis=1)
        area = abs(float(cv2.contourArea(px)))
        if side.max() < self.SMALLEST or area < float(side.max()) * max(self.STEEP * float(side.max()), self.THIN):
            return None, {}
        m = int(np.ceil(N * reach)) + 2 * CELL
        to = EDGE + m
        h = cv2.getPerspectiveTransform(px, to)
        size = N + 2 * m
        flat = cv2.warpPerspective(img, h, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ev = even(flat)
        best = None
        for f, t in zip(self.SCALES, self.pics[i]):
            _, like, _, at = cv2.minMaxLoc(cv2.matchTemplate(ev, t, cv2.TM_CCOEFF_NORMED))
            if best is None or like > best[0]:
                best = (like, f, at)
        like, f, (x, y) = best
        info = {"like": round(like, 2)}
        if like < self.LIKE:
            return None, info
        start = np.array([[f, 0, x], [0, f, y], [0, 0, 1]], np.float32)
        best = None
        tries = [start]
        try:
            for how in (cv2.MOTION_AFFINE, cv2.MOTION_HOMOGRAPHY):
                w = tries[-1] if how == cv2.MOTION_HOMOGRAPHY else tries[-1][:2]
                _, w = cv2.findTransformECC(self.fine[i], ev, w.copy(), how,
                                            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 1e-3), None, 1)
                tries.append(w if w.shape[0] == 3 else np.vstack([w, [0, 0, 1]]).astype(np.float32))
        except cv2.error:
            pass
        c0 = cv2.perspectiveTransform((EDGE + RING)[None], start)[0]
        for w in tries:
            c = cv2.perspectiveTransform((EDGE + RING)[None], w)[0]
            if not np.isfinite(c).all() or np.abs(c - c0).max() > 0.25 * N * f:
                continue
            got = self._compare(ev, flat, w, i)
            if best is None or got["sure"] > best[1]["sure"]:
                best = (c, got)
        if best is None:
            return None, info
        c, got = best
        info.update(got)
        if got["sure"] < self.SURE or got["ahead"] < self.AHEAD or got["right"] < self.RIGHT or got["step"] < 6:
            return None, info
        return cv2.perspectiveTransform(c[None].astype(np.float32), np.linalg.inv(h).astype(np.float32))[0], info

    def _compare(self, ev: np.ndarray, flat: np.ndarray, w: np.ndarray, i: int) -> dict:
        """How much is it like this pattern, and how much like the others? Washed-out parts don't count."""
        n, how = N + 2 * RING, cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        p = cv2.warpPerspective(ev, w, (n, n), flags=how, borderMode=cv2.BORDER_REPLICATE)
        g = cv2.warpPerspective(flat, w, (n, n), flags=how, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        ok = (g < 248).astype(np.float32)
        if ok.mean() < 0.55:
            return {"sure": 0.0, "ahead": 0.0, "right": 0, "step": 0, "white": 255, "black": 0, "glare": round(1 - float(ok.mean()), 2)}
        t = self.bank * ok
        total = float(ok.sum())
        v = p * ok
        v = (v - v.sum() / total) * ok
        t = (t - (t.sum(axis=(1, 2)) / total)[:, None, None]) * ok
        like = (t * v).sum(axis=(1, 2)) / (np.sqrt((t * t).sum(axis=(1, 2))) * np.sqrt(float((v * v).sum())) + 1e-6)
        k = self.keys.index((i, 0))
        at = np.ix_(SPOTS + RING, SPOTS + RING)
        z, want, seen = cv2.blur(p, (3, 3))[at], self.bank[k][at], ok[at] > 0
        right = np.abs(z - want) < np.abs(z + np.sign(want) * 0.9)
        light = cv2.blur(g, (3, 3))[at]
        b = self.bits[i] > 0
        white, black = float(np.median(light[b])), float(np.median(light[~b]))
        # (the step from black to white, between neighbours: a shadow over the half of it doesn't hide it)
        s = [abs(float(light[y, x] - light[y, x + 1])) for y in range(6) for x in range(5) if b[y, x] != b[y, x + 1] and seen[y, x] and seen[y, x + 1]]
        return {"sure": round(float(like[k]), 3), "ahead": round(float(like[k] - np.max(np.delete(like, k))), 3),
                "right": int((right | ~seen).sum()), "step": round(float(np.median(s))) if s else 0,
                "white": round(white), "black": round(black), "glare": round(1 - float(ok.mean()), 2)}
