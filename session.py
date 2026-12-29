"""A short summary of every session (no pictures, only on this PC), so one day
can be compared with another: how long each tracker knew its place, how often it
lost it, how quickly it was lined up and how far off its QR cover showed it."""

import json
import os
import time
from pathlib import Path

import numpy as np


class Session:
    KEEP = 200
    SAVE_S = 30.0

    def __init__(self, folder: Path, version: str, now: float):
        self.done, self.open = Path(folder) / "sessions.jsonl", Path(folder) / "session_now.json"
        self.d = {"started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)), "version": version, "minutes": 0.0,
                  "trackers": {}, "plates": {}, "marks": [], "slow_s": 0}
        self.t0, self.last, self.saved = now, now, now
        self.mm, self.state, self.begun = {}, {}, {}
        self._finish(self.open)  # one that didn't end properly

    def mark(self, name: str, now: float) -> None:
        self.d["marks"].append([time.strftime("%H:%M:%S", time.localtime(now)), name])

    def tick(self, now: float, trackers: list, plates: dict) -> None:
        """Once a second. trackers: (name, knows its place, cover seen, on a cover, mm off or None)."""
        dt, self.last = now - self.last, now
        if dt > 1.6:
            self.d["slow_s"] += round(dt - 1)  # the app was held up
        dt = min(max(dt, 0.0), 2.0)
        for name, own, seen, paired, mm in trackers:
            r = self.d["trackers"].setdefault(name, {"on_s": 0.0, "own_place_s": 0.0, "lost": 0, "cover_seen_s": 0.0,
                                                     "lined_up_after_s": None})
            r["on_s"] += dt
            r["own_place_s"] += dt * own
            r["cover_seen_s"] += dt * seen
            r["lost"] += int(self.state.get(name, False) and not own)
            self.state[name] = own
            if seen and r["lined_up_after_s"] is None:
                self.begun.setdefault(name, now)
                if paired:
                    r["lined_up_after_s"] = round(now - self.begun[name], 1)
            if mm is not None:
                self.mm.setdefault(name, []).append(float(mm))
        for name, (seen, corrected) in plates.items():
            p = self.d["plates"].setdefault(name, {"seen_s": 0.0, "set_straight": 0})
            p["seen_s"] += dt * seen
            p["set_straight"] = corrected
        if now - self.saved > self.SAVE_S:
            self.save()

    def result(self) -> dict:
        d = json.loads(json.dumps(self.d))
        d["minutes"] = round((self.last - self.t0) / 60, 1)
        for name, r in d["trackers"].items():
            v = self.mm.get(name)
            r["mm_usual"], r["mm_worst_tenth"] = (round(float(x)) for x in np.percentile(v, [50, 90])) if v else (None, None)
        for part in (d["trackers"], d["plates"]):
            for r in part.values():
                for k in r:
                    if k in ("on_s", "own_place_s", "cover_seen_s", "seen_s"):
                        r[k] = round(r[k])
        return d

    def save(self) -> None:
        self.saved = self.last
        if self.d["trackers"]:  # nothing to tell without a tracker
            tmp = self.open.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.result()), encoding="utf-8")
            os.replace(tmp, self.open)

    def close(self) -> None:
        self.save()
        self._finish(self.open)

    def _finish(self, path: Path) -> None:
        try:
            if path.exists():
                old = self.done.read_text(encoding="utf-8").splitlines() if self.done.exists() else []
                self.done.write_text("\n".join([*old, path.read_text(encoding="utf-8")][-self.KEEP:]) + "\n", encoding="utf-8")
                path.unlink()
        except OSError:
            pass
