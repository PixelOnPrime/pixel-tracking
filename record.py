"""Numbers from real use of the QR codes (no pictures), to tune the app with:
where the codes, the headset, the controllers and the trackers were. Written
only while a code is in use, at most 40 MB, the last two runs are kept."""

import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np


def _r(a, n=5):
    with np.errstate(invalid="ignore"):
        return np.round(np.asarray(a, float), n).ravel().tolist()


class Recorder:
    MAX_BYTES = 40_000_000
    AFTER_S = 30.0  # keep going this long after a code was last seen
    BEFORE_S = 20.0  # a marked moment also keeps what came just before it

    def __init__(self, folder: Path):
        self.path = Path(folder) / "qr_record.jsonl"
        self.f = None
        self.size = 0
        self.until = 0.0
        self.flush_at = 0.0
        self.head_t = 0.0
        self.broken = False
        self.before: deque = deque()  # the last seconds, while nothing is being written
        self.marks: list = []

    def mark(self, now: float, name: str) -> None:
        """Something felt wrong just now: keep this moment."""
        self.marks.append([round(now, 3), name])
        self.until = max(self.until, now + self.AFTER_S)

    def tick(self, now: float, sights, devices: dict, trackers: dict, sent: dict, cals, head=(), motion=(), slime=None, web=()) -> None:
        if sights:
            self.until = now + self.AFTER_S
        if self.broken:
            self._close()
            return
        if self.size > self.MAX_BYTES:  # full: this one becomes the "before", a new one goes on
            self._close()
            self.size = 0
        try:
            row = self._row(now, sights, devices, trackers, sent, head, motion, slime)
            if web:  # what the webcam read: when, the corners in its picture, and where the hands were said to be
                row["web"] = [[round(t, 4), {str(b): {str(i): _r(p, 2) for i, p in c.items()} for b, c in by.items()},
                               {str(b): [round(float(s), 2), bool(g), _r(p), _r(q)] for b, (s, g, p, q) in at.items()}] for t, by, at in web]
            if now > self.until:
                self._close()
                self.before.append(row)
                while self.before and now - self.before[0]["t"] > self.BEFORE_S:
                    self.before.popleft()
                return
            if self.f is None:
                if self.size == 0 and self.path.exists():
                    os.replace(self.path, self.path.with_name("qr_record_before.jsonl"))
                self.f = open(self.path, "a", encoding="utf-8")
                self._put({"started": time.strftime("%Y-%m-%d %H:%M:%S"), "cal": cals()})
                while self.before:
                    self._put(self.before.popleft())
            if self.marks:
                row["mark"], self.marks = self.marks, []
            self._put(row)
            if now >= self.flush_at:
                self.flush_at = now + 2.0
                self.f.flush()
        except Exception as exc:  # never get in the way of tracking
            self.broken = True
            print("recording stopped:", exc, flush=True)

    def _close(self) -> None:
        if self.f is not None:
            self.f.close()
            self.f = None

    def _row(self, now, sights, devices, trackers, sent, head, motion, slime) -> dict:
        row = {"t": round(now, 4),
                       "dev": {k: [round(d[-1][0], 4), _r(d[-1][1]), _r(d[-1][2])] for k, d in devices.items()
                               if d and not k.startswith("marker") and now - d[-1][0] < 0.2},
                       "trk": {k: [round(s.t, 4), int(s.status), _r(s.position), _r(s.quat_wxyz), s.map_id]
                               for k, s in trackers.items() if now - s.t < 0.5},
                       "out": {k: [round(v[0], 4), _r(v[1])] for k, v in sent.items() if now - v[0] < 0.5},
                       "head": [[round(x[0], 4), _r(x[1]), _r(x[2])] for x in head if x[0] > self.head_t],
                       "imu": [[k, round(t1, 4), st, *(_r(a, 4) for a in rest)] for k, t1, st, *rest in motion],
                       "qr": [[round(t, 4), s.id, _r(s.pos), _r(s.rot), round(float(s.err_px), 3), s.cams, bool(s.sure),
                               [{str(i): _r(p, 2) for i, p in c.items()} for c in (s.corners or ())]]
                              for t, s in sights]}
        if slime:
            row["slime"] = {k: [round(v[0], 4), _r(v[1])] for k, v in slime.items()}
        self.head_t = head[-1][0] if head else self.head_t
        return row

    def _put(self, row: dict) -> None:
        self.size += self.f.write(json.dumps(row, separators=(",", ":")) + "\n")
