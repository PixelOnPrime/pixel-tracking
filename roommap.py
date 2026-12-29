"""Room memory: how far off a tracker is at every spot of the room.

While a tracker rides on a controller (or the headset) the live correction
knows its true position. Each spot visited is remembered as a pair (where the
tracker's own map says it is, where it really is). Later, with nothing to
compare against, the pairs around the tracker give the correction there.

After a restart the headset (or the tracker) may count from a new starting
point: the whole room is then shifted and turned, but its shape is the same.
The old spots are kept aside, and a few new ones are enough to move all of
them to where they belong now."""

from __future__ import annotations

import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

CELL_M = 0.35
REACH_M = 0.50  # how far a remembered spot's own correction reaches
MIN_CELLS = 6
WRONG_M = 0.12  # further off than this at a known spot, again and again: everything has shifted
WRONG_FAR_M = 0.25  # the same where no spot is known nearby


def _mean_rotation(rs: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(rs.sum(axis=0))
    return u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt


# How the remembered spots are blended (Gaussian process; numbers chosen on
# 65 real spots, by predicting each one from the others).
BEND_M, NOISE_M, STRETCH, LOCAL_M = 0.03, 0.015, 0.02, 0.01
ARM_M = 0.5  # how much a spot's direction counts against its position when moving the old spots
OLD_FITS_M = 0.06  # the old spots must land this close to the new ones, else it is another room


class RoomMap:
    def __init__(self, d: Optional[dict] = None):
        d = d or {}
        self.map_id = d.get("map_id")
        # cell -> [raw xyz, true xyz, rotation (9), weight]
        self.cells: Dict[str, list] = {k: [np.array(v[0], float), np.array(v[1], float),
                                           np.array(v[2], float).reshape(3, 3), float(v[3])]
                                       for k, v in (d.get("cells") or {}).items()}
        self.wrong = 0
        self.trusted = True
        self._fit: Optional[tuple] = None
        self.old: Optional["RoomMap"] = RoomMap(d["old"]) if d.get("old") else None  # from before a restart
        self._moved: Optional[tuple] = None  # (yaw rotation, shift) that brings the old spots to now
        self._lock = threading.RLock()  # learned in one thread, used in another

    def to_dict(self) -> dict:
        out = {"old": self.old.to_dict()} if self.old is not None else {}
        return {**out, "map_id": self.map_id,
                "cells": {k: [np.round(v[0], 4).tolist(), np.round(v[1], 4).tolist(),
                              np.round(v[2].ravel(), 5).tolist(), round(v[3], 1)] for k, v in self.cells.items()}}

    def ready(self) -> bool:
        return self.trusted and (len(self.cells) >= MIN_CELLS or self._moved is not None)

    def spots(self) -> int:
        return len(self.cells) + (len(self.old.cells) if self._moved is not None else 0)

    def add(self, raw: np.ndarray, true: np.ndarray, rot: np.ndarray, map_id=None) -> str:
        with self._lock:
            return self._add(raw, true, rot, map_id)

    def _add(self, raw: np.ndarray, true: np.ndarray, rot: np.ndarray, map_id=None) -> str:
        """Learn one spot. Returns "reset" when the old memory turned out to
        belong to another map and was thrown away."""
        out = ""
        if len(self.cells) >= MIN_CELLS:
            r, s, t = self._local(raw)
            known = min(float(np.linalg.norm(c[0] - raw)) for c in self.cells.values()) < 0.6
            if float(np.linalg.norm(s * (r @ raw) + t - true)) > (WRONG_M if known else WRONG_FAR_M):
                self.wrong += 1
                self.trusted = False
                if self.wrong < 10:
                    return out
                if len(self.cells) >= 12 or self.old is None:  # (a barely started memory isn't worth more than the older one)
                    self.old = RoomMap({"map_id": self.map_id})
                    self.old.cells = dict(self.cells)
                self.cells.clear()
                self._moved = None
                out = "reset"
            self.wrong = 0
            self.trusted = True
        self.map_id = map_id if map_id is not None else self.map_id
        key = ",".join(str(int(np.floor(v / CELL_M))) for v in raw)
        c = self.cells.get(key)
        if c is None:
            self.cells[key] = [np.array(raw, float), np.array(true, float), np.array(rot, float), 1.0]
        else:
            a = 1.0 / min(c[3] + 1.0, 30.0)
            c[0] = c[0] + a * (raw - c[0])
            c[1] = c[1] + a * (true - c[1])
            c[2] = _mean_rotation(np.stack([c[2] * (1 - a), rot * a]))
            c[3] += 1.0
        self._fit = None
        return self._move_old() or out

    def _move_old(self) -> str:
        """Bring the spots from before the restart to where they are now."""
        if self.old is None:
            return ""
        vals = list(self.cells.values())
        if sum(v[3] for v in vals) < 8:
            return ""
        w = np.minimum(np.array([v[3] for v in vals]), 10.0)
        then, now = [], []
        for v in vals:
            r, s, t = self.old._local(v[0])
            p = s * (r @ v[0]) + t
            then.append(np.vstack([p, p + ARM_M * r.T, p - ARM_M * r.T]))  # the spot and its directions
            now.append(np.vstack([v[1], v[1] + ARM_M * v[2].T, v[1] - ARM_M * v[2].T]))
        then, now = np.array(then), np.array(now)
        w7 = np.repeat(w, 7)
        a, b = then.reshape(-1, 3), now.reshape(-1, 3)
        ma, mb = np.average(a, axis=0, weights=w7), np.average(b, axis=0, weights=w7)
        da, db = a - ma, b - mb
        yaw = np.arctan2(float((w7 * (da[:, 2] * db[:, 0] - da[:, 0] * db[:, 2])).sum()),
                         float((w7 * (da[:, 0] * db[:, 0] + da[:, 2] * db[:, 2])).sum()))  # both know which way is up
        rot = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
        shift = mb - rot @ ma
        miss = float(np.median(np.linalg.norm(then[:, 0] @ rot.T + shift - now[:, 0], axis=1)))
        first = self._moved is None
        if miss > OLD_FITS_M:
            self._moved = None
            if len(vals) >= 15:
                self.old = None  # truly another room, or a tracker map with another shape
            return ""
        self._moved = (rot, shift)
        here = np.array([v[1] for v in vals])
        if len(vals) >= 15 and float(np.linalg.norm(np.ptp(here, axis=0))) > 1.5:  # settled: one memory again
            for k, v in self.old.cells.items():
                self.cells.setdefault(k, [v[0], rot @ v[1] + shift, rot @ v[2], min(v[3], 3.0)])
            self.old = self._moved = None
        return "recovered" if first else ""

    def _all(self) -> List[list]:
        vals = list(self.cells.values())
        if self._moved is not None:
            rot, shift = self._moved
            vals += [[v[0], rot @ v[1] + shift, rot @ v[2], min(v[3], 3.0)]
                     for k, v in self.old.cells.items() if k not in self.cells]
        return vals

    def _fit_all(self) -> tuple:
        """One rotation / scale / shift for the whole room, plus what is left at each spot."""
        if self._fit is None:
            vals = self._all()
            raw = np.array([v[0] for v in vals])
            true = np.array([v[1] for v in vals])
            w = np.minimum(np.array([v[3] for v in vals]), 10.0)
            r = _mean_rotation(np.array([v[2] * wi for v, wi in zip(vals, w)]))
            rp = raw @ r.T
            mr, mt = np.average(rp, axis=0, weights=w), np.average(true, axis=0, weights=w)
            a, b = rp - mr, true - mt
            den = float((w[:, None] * a * a).sum())
            s = float((w[:, None] * a * b).sum()) / den if den > 1e-6 else 1.0
            spread = np.sqrt(den / w.sum())
            s = float(np.clip(s, 0.85, 1.15)) if spread > 0.3 else 1.0
            t = mt - s * mr
            left = true - (s * rp + t)
            mid = np.average(raw, axis=0, weights=w)
            k = self._alike(raw, raw, mid) + np.diag(NOISE_M ** 2 * (0.3 + 1.0 / w))
            self._fit = (r, s, t, raw, np.linalg.solve(k, left), mid)
        return self._fit

    @staticmethod
    def _alike(a: np.ndarray, b: np.ndarray, mid: np.ndarray) -> np.ndarray:
        """How much the leftover errors at places a and b have in common."""
        d2 = ((a[:, None] - b[None]) ** 2).sum(-1)
        return BEND_M ** 2 * np.exp(-d2 / (2 * REACH_M ** 2)) + STRETCH ** 2 * ((a - mid) @ (b - mid).T) + LOCAL_M ** 2

    def _local(self, raw: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        r, s, t, spots, pull, mid = self._fit_all()
        return r, s, t + (self._alike(raw[None], spots, mid) @ pull)[0]

    def at(self, raw: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        """(rotation, scale, translation) that is right around `raw`."""
        with self._lock:
            return self._local(np.asarray(raw, float))
