"""Room sweep: every tracker learns the room and keeps it, before you play.

A tracker finds its place from a map of the room it makes itself. It only writes
that map down when it is told to, and one that was never written down is gone
when the tracker is switched off. So all trackers (the spare too) are carried
through the room together, and once each has seen enough, all are told to keep
what they learned."""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

import numpy as np

KEPT = ("MAP_SAVE_OK", "MAP_REUSE_OK")  # written down just now / recognised
WRITTEN = KEPT + ("MAP_EXIST",)  # written down, still looking for its place in it


class Sweep:
    with_tracking = True  # the covers go on correcting while it runs

    NEED_S = 60.0  # seconds with a position, for every tracker
    WAYS, NEED_WAYS = 12, 10  # directions it looked in
    CELL_M, NEED_SPOTS = 0.5, 8  # how much of the room it was carried through
    STILL_S, KEEP_S, LONGEST_S = 6.0, 40.0, 480.0
    HOPELESS_S, GONE_S = 25.0, 30.0
    FIRST_S = 45.0  # how long to go on holding still for trackers that don't know where they are yet
    LEFT_S = 45.0  # one that hasn't been moved for so long isn't being swept
    FAST_M_S, FLEW_S = 2.5, 6.0  # carried slowly: faster is a tracker flying off, and so is the way just before it gets lost
    REST_S, REST_LONGEST_S = 30.0, 120.0  # where you sit or lie: seconds with a position, and when to go on without
    # the bed, when one tracker is carried for all: first low above it, then as you lie in it
    BED = (("Now the bed. Hold it just above the mattress and turn it slowly all the way around.", 30.0, 0.0, 150.0),
           ("Now lie down as you do in VR. Point it slowly at every wall, then at the ceiling.", 60.0, 8.0, 200.0))  # seconds, of them steep, at most
    BED_LONGEST_S, LOST_S = 480.0, 2.0

    def __init__(self, source, name: Callable, tell: Callable, log: Callable, voice, kept: Callable, fresh: Optional[Callable] = None,
                 only: Optional[str] = None):
        self.only = only  # just this one is carried around
        self.bed: Optional[dict] = None  # what it has seen in this part of the bed step
        self.part, self.redone, self.short = 0, 0, False
        self.path: List[list] = []  # [time, x, y, z, in bed] of the one that is carried, for the report on the map
        self.fresh, self.freshened = fresh, {}  # starts a tracker's map from nothing
        self.source, self.name, self.tell, self.log, self.voice, self.kept = source, name, tell, log, voice, kept
        self.phase, self.message, self.saving = "waiting", "", False
        self.resting: Optional[float] = None  # since when it learns the place where you sit or lie
        self.finished_at: Optional[float] = None
        self.got: Dict[str, dict] = {}
        self.started = self.last = self.since = time.time()
        self.said: Dict[str, float] = {}
        self.heard: Dict[str, float] = {}
        self._say(f"Take {name(only)}. Hold it still, facing the room." if only else
                  "Switch on every tracker, the spare too. Hold them still for a moment.")

    @property
    def active(self) -> bool:
        return self.phase in ("waiting", "moving")

    def _say(self, text: str) -> None:
        self.message = text
        if self.voice:
            self.voice.say(text, repeat_after=2)

    def _enough(self, g: dict) -> float:
        return min(1.0, g["s"] / self.NEED_S, max(map(len, g["ways"])) / self.NEED_WAYS, len(g["spots"]) / self.NEED_SPOTS)

    def _flew(self, g: dict) -> None:
        """It just got lost or jumped: forget the straight line it flew along before that."""
        path = g.pop("path", None) or []
        if not path:
            return
        since, i = path[-1][0] - self.FLEW_S, len(path) - 1
        end, k = path[-1][1], max(0, len(path) - 5)
        way = end - path[k][1]
        while i > 0 and np.linalg.norm(way) > 0.1:
            step = path[i][1] - path[i - 1][1]
            if step @ way < 0.9 * np.linalg.norm(step) * np.linalg.norm(way):
                break
            i -= 1
        since = min(since, path[i][0])
        for cell in [c for c, t in g.get("new", {}).items() if t > since]:
            g["spots"].discard(cell)
            g["new"].pop(cell)

    def _lying(self, g: dict) -> bool:
        """Left on the table while another one is carried around."""
        return self.last - g.get("moved", self.last) > self.LEFT_S and self._enough(g) < 1.0

    # -- the bed (every one lives from this map, and the bed is where they got lost)
    def _bed_part(self, now: float, again: bool = False) -> None:
        self.bed = {"since": now, "s": 0.0, "ways": [set(), set(), set()], "steep": [0.0] * 3, "lost": again, "hint": now}
        if not again:
            self._say(self.BED[self.part][0])

    def _bed_done(self) -> float:
        _, need, steep, _ = self.BED[self.part]
        b = self.bed
        around = max(((min(1.0, len(w) / self.NEED_WAYS) + min(1.0, b["steep"][n] / steep if steep else 1.0)) / 2 for n, w in enumerate(b["ways"])))
        return min(b["s"] / need, around)

    def _bed_tick(self, now: float) -> bool:
        """True once the bed is done."""
        b, g = self.bed, self.got.get(self.only)
        if g is None or now - g["ok"] > self.LOST_S:
            if not b["lost"]:
                self.redone += 1
                self.log(f"Room sweep: lost in the bed step ({self.part + 1} of {len(self.BED)}), it starts again.")
                self._bed_part(now, again=True)
                self._say("It lost its place. Turn it slowly to another part of the room. Then this step starts again.")
        elif b["lost"]:
            self._bed_part(now)
        elif self._bed_done() >= 1.0:
            return self._bed_next(now)
        elif now - b["since"] > self.BED[self.part][3]:
            self.short = True
            return self._bed_next(now)
        elif now - b["hint"] > 25.0:
            b["hint"] = now
            wide = max(b["ways"], key=len)
            self._say("Turn it further around, slowly." if len(wide) < self.NEED_WAYS else
                      "Point it at the ceiling too." if self._bed_done() < 1.0 and b["s"] > self.BED[self.part][1] / 2 and self.BED[self.part][2] else "Good. Go on slowly.")
        if now - self.resting > self.BED_LONGEST_S:
            self.short = True
            return True
        return False

    def _bed_next(self, now: float) -> bool:
        self.part += 1
        if self.part >= len(self.BED):
            return True
        self._bed_part(now)
        return False

    @property
    def progress(self) -> float:
        parts = [self._enough(g) for g in self.got.values() if not self._lying(g)]
        return min(parts, default=0.0)

    def tick(self, _vr, now: float) -> None:
        dt, self.last = min(0.2, max(0.0, now - self.last)), now
        snap = {k: s for k, s in self.source.snapshot().items() if now - s.t < 1.0 and self.only in (None, k)}
        if self.saving:
            return self._save(now, snap)
        for k in snap:
            self.heard[k] = now
        for k in [k for k in self.got if k not in snap and now - self.heard.get(k, now) > self.GONE_S]:
            self.got.pop(k)  # switched off or gone quiet: don't wait for it
        for k, s in snap.items():
            g = self.got.setdefault(k, {"s": 0.0, "ways": [set(), set(), set()], "spots": set(), "ok": now, "done": False})
            if (int(s.status) & 15) != 2:
                self._flew(g)
                # (only one that is really lost: one that still makes its map would be thrown back to the start,
                # and starting again takes a tracker most of a minute)
                g["lost"] = g.get("lost", now) if (int(s.status) & 15) == 4 else now
                if (self.fresh is not None and self.phase == "moving" and self.resting is None and now - g["lost"] > self.HOPELESS_S
                        and g["s"] < 10.0 and self.source.map_state(s.slot) not in WRITTEN and self.freshened.get(k, 0) < 1):
                    self.freshened[k] = self.freshened.get(k, 0) + 1
                    self.fresh(k)  # it knows so little that it can't find its place again
                    self.got.pop(k)
                    self.said[k] = now
                    self._say(f"{self.name(k)} starts again. Hold it still, facing the room.")
                    continue
                if self.phase == "moving" and self.bed is None and now - g["ok"] > 4.0 and now - self.said.get(k, 0.0) > 20.0:
                    self.said[k] = now
                    self._say(f"{self.name(k)} lost tracking. Hold it still, then go on slowly.")
                continue
            g["ok"] = now
            g.pop("lost", None)
            if self.phase == "moving" and self.voice and now - self.said.get("fast", 0.0) > 20.0 and \
                    now - (getattr(self.source.comms(), "fast", None) or {}).get(s.slot, 0.0) < 1.0:
                self.said["fast"] = now  # (its pictures blur: that makes a poor map)
                self.voice.say("Keep turning it slowly.")
            at = np.asarray(s.position, float)
            if k == self.only and (not self.path or now - self.path[-1][0] >= 0.25):
                self.path.append([round(now, 2), *np.round(at, 3).tolist(), int(self.bed is not None and not self.bed["lost"])])
            if "at" not in g or np.linalg.norm(at - g["at"]) > 0.25:
                g["at"], g["moved"] = at, now
            if self.phase != "moving":
                continue
            spot, path = np.asarray(s.position, float)[[0, 2]], g.setdefault("path", [])
            if not path or now - path[-1][0] > 0.25:
                far = float(np.linalg.norm(spot - path[-1][1])) if path else 0.0
                g["fast"] = bool(path) and far > self.FAST_M_S * (now - path[-1][0])
                if far > 1.0:  # jumped back to where it really is
                    self._flew(g)
                    if self.bed is not None and not self.bed["lost"]:
                        g["ok"] = now - self.LOST_S - 1.0  # it had been lost without saying so
                path.append((now, spot))
            if g.get("fast"):
                continue
            g["s"] += dt
            if self.resting is not None:
                g["rest"] = g.get("rest", 0.0) + dt
            b = self.bed if k == self.only and self.bed is not None and not self.bed["lost"] else None
            if b is not None:
                b["s"] += dt
            g["here"] = [round(float(s.position[0]) / self.CELL_M, 2), round(float(s.position[2]) / self.CELL_M, 2)]
            cell = (int(s.position[0] // self.CELL_M), int(s.position[2] // self.CELL_M))
            if cell not in g["spots"]:
                g["spots"].add(cell)
                g.setdefault("new", {})[cell] = now
            w, x, y, z = s.quat_wxyz / max(1e-9, float(np.linalg.norm(s.quat_wxyz)))
            # where each side of the tracker points, seen from above (y is up in its own room)
            for n, (a, c) in enumerate(((1 - 2 * (y * y + z * z), 2 * (x * z - w * y)), (2 * (x * y - w * z), 2 * (y * z + w * x)),
                                        (2 * (x * z + w * y), 1 - 2 * (x * x + y * y)))):
                if a * a + c * c > 0.3:
                    way = int((np.arctan2(a, c) + np.pi) / (2 * np.pi) * self.WAYS) % self.WAYS
                    g["ways"][n].add(way)
                    if b is not None:
                        b["ways"][n].add(way)
                if b is not None and a * a + c * c < 0.75:
                    b["steep"][n] += dt
            if self._enough(g) >= 1.0 and not g["done"]:
                g["done"] = True
                self.log(f"Room sweep: {self.name(k)} has seen enough.")
        if self.phase == "waiting":
            lost = [k for k, s in snap.items() if (int(s.status) & 15) != 2]
            if lost and now - self.since < self.FIRST_S:
                if now - self.since > 15.0 and now - self.said.get("first", 0.0) > 15.0:
                    self.said["first"] = now
                    self._say(f"This is {self.name(lost[0])}, no position. Hold it still, facing the room.")
            elif snap and now - self.since > self.STILL_S:
                self.phase = "moving"
                self._say("Now carry them slowly through the whole room. Turn all the way around in every corner.")
            elif not snap and now - self.started > 120.0:
                self._end("failed", "No tracker is on.")
            elif not snap:
                self.since = now
            return
        late = now - self.started > self.LONGEST_S
        if self.resting is None:
            if self.progress >= 1.0 and not late:
                self.resting = now
                if self.only:
                    self._bed_part(now)
                else:
                    self._say("Now sit or lie down where you play. Go slowly and look around with the trackers.")
                return
        elif self.only:
            if not self._bed_tick(now):
                return
        elif now - self.resting < self.REST_LONGEST_S and min((g.get("rest", 0.0) for g in self.got.values() if now - g.get("moved", now) < 15.0), default=0.0) < self.REST_S:
            return
        if self.resting is not None or late:
            self.saving, self.since, self.asked = True, now, 0
            self._say("That's enough. Hold them still while they save the room. They stop for a moment, that's normal.")

    def _save(self, now: float, snap: dict) -> None:
        if now - self.since < 3.0:
            return
        if self.asked == 0 or (self.asked == 1 and now - self.since > 18.0):
            self.asked += 1
            for k, s in snap.items():
                if k in self.got and self.source.map_state(s.slot) not in WRITTEN and self.got[k]["s"] > 10.0:
                    self.tell(s.slot)
        keep = [k for k in self.got if k in snap and self.source.map_state(snap[k].slot) in KEPT]
        if len(keep) < len(self.got) and now - self.since < self.KEEP_S:
            return
        looking = [k for k in self.got if k not in keep and k in snap and self.source.map_state(snap[k].slot) in WRITTEN]
        for k in keep + looking:
            self.kept(k)
        parts: List[str] = [f"{self.name(k)} knows the room." for k in keep]
        parts += [f"{self.name(k)} saved the room. Turn it slowly until it finds its place." for k in looking]
        parts += [f"{self.name(k)} didn't save the room." for k in self.got if k not in keep + looking]
        # (saved all the same, but one that lay on the table hasn't seen the room)
        parts += [f"{self.name(k)} wasn't carried around yet. Sweep it too." for k in keep + looking if self._enough(self.got[k]) < 0.5]
        if self.only and self.resting is not None and self.short:
            parts.append("The bed was not fully seen. Sweep again if you play there.")
        self._end("done" if keep or looking else "failed", " ".join(parts))

    def _end(self, phase: str, message: str) -> None:
        self.phase, self.saving, self.finished_at = phase, False, time.time()
        self.message = message
        self.log(f"Room sweep: {message}")
        if self.voice:
            self.voice.say(message, repeat_after=1)

    def save_now(self) -> None:
        if self.active and not self.saving and self.got:
            self.phase, self.saving, self.since, self.asked = "moving", True, time.time(), 0
            self._say("Hold them still while they save the room. They stop for a moment, that's normal.")

    def cancel(self) -> None:
        if self.active:
            self._end("failed", "Stopped.")

    def picture(self, key: str) -> dict:
        """What a tracker has seen, for drawing: directions (of 12) and squares of the floor."""
        g = self.got.get(key)
        if g is None:
            return {"ways": [], "spots": []}
        return {"ways": sorted(max(g["ways"], key=len)), "spots": sorted(map(list, g["spots"]))[:400]}

    @property
    def step(self) -> int:
        """hold still, walk, sit or lie down, save"""
        return 0 if self.phase == "waiting" else 3 if self.saving else 1 if self.resting is None else 2

    def info(self, now: float) -> dict:
        dials = [dict(self.picture(k), key=k, name=self.name(k), here=g.get("here"), lost=now - g["ok"] > 1.5,
                      part=round(min(1.0, (self.part + self._bed_done()) / len(self.BED) if self.part < len(self.BED) else 1.0) if self.bed is not None else
                                 min(1.0, g.get("rest", 0.0) / self.REST_S) if self.resting is not None else self._enough(g), 2))
                 for k, g in self.got.items()]
        rows = "  ".join(f"{self.name(k)} {100 * self._enough(g):.0f}%" for k, g in self.got.items())
        return {"kind": "sweep", "phase": self.phase, "how": "", "seconds_left": 0, "progress": self.progress, "samples": {}, "step": self.step, "dials": dials, "saving": self.saving,
                "message": self.message + (f"  ({rows})" if self.phase == "moving" and rows else "")}
