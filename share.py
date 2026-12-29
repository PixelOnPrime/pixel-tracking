"""One room for all trackers: a single one is carried around, the others get its map
over the small Wi-Fi it opens, as with VIVE's own setup. What the trackers and the
app say to each other is kept in link.log (without passwords)."""

import re
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import sweep
from pyvut.hub_way import CLIENT, HOST

SECRET = re.compile(r"^(Wp|Ws|Wt|WS|WH|C|c)(.*)$", re.S)


class LinkLog:
    """Every line between the app and the trackers, repeated ones only now and then."""

    FULL, AGAIN_S = 1_500_000, 60.0

    def __init__(self, path: Path):
        self.path, self.last = path, {}

    def note(self, way: str, slot: int, text: str) -> None:
        now = time.time()
        if now - self.last.get((way, slot, text), -1e9) < self.AGAIN_S:
            return
        if len(self.last) > 3000:
            self.last.clear()
        self.last[(way, slot, text)] = now
        m = SECRET.match(text)
        text = f"{m[1]}(hidden, {len(m[2])} letters)" if m and m[2] else text
        try:
            if self.path.exists() and self.path.stat().st_size > self.FULL:
                self.path.replace(self.path.with_name("link_before.log"))
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%m-%d %H:%M:%S')} {way} {slot} {text!r}\n")
        except OSError:
            pass


class OneRoom:
    with_tracking = True
    WIFI_S, JOIN_S, SEND_S, STEADY_S = 25.0, 25.0, 180.0, 3.0

    def __init__(self, source, name: Callable, log: Callable, voice, kept: Callable, done: Callable, walk: bool = True):
        self.again = walk  # make a new map first; otherwise one that is there already is given to the others
        self.source, self.name, self.log, self.voice, self.kept, self.done = source, name, log, voice, kept, done
        self.phase, self.message, self.stage = "waiting", "", "start"
        self.finished_at: Optional[float] = None
        self.started = self.since = time.time()
        self.host: Optional[int] = None
        self.others: Dict[int, str] = {}
        self.good: Dict[int, float] = {}
        self.have: List[int] = []
        self.walk: Optional[sweep.Sweep] = None
        self.marks: List[str] = []
        self.asked = 0
        self.landed: Callable[[str, str], None] = lambda key, host: None  # (set by the engine: it uses the other one's map now)
        self.left: set = set()  # those that let go of their own map
        self.got: set = set()
        self.knew: Callable[[str], bool] = lambda key: False  # (set by the engine: it had a saved room)
        self._say("Leave all trackers switched on. They are being linked.")

    @property
    def active(self) -> bool:
        return self.phase in ("waiting", "moving")

    @property
    def saving(self) -> bool:
        return self.walk is not None and self.walk.saving

    def _say(self, text: str) -> None:
        self.message = text
        if self.voice:
            self.voice.say(text, repeat_after=2)

    def _go(self, stage: str, now: float) -> None:
        self.stage, self.since = stage, now
        self.log(f"One room: {stage}.")

    def tick(self, vr, now: float) -> None:
        c = self.source.comms()
        if c is None:
            return
        snap = {s.slot: (k, s) for k, s in self.source.snapshot().items() if now - s.t < 2.0}
        if self.stage in ("join", "walk", "send"):
            self.left |= {i for i in self.others if i in snap and self.source.map_state(i) not in sweep.KEPT}
        getattr(self, "_" + self.stage)(c, snap, vr, now)

    def _start(self, c, snap, _vr, now) -> None:
        if not snap:
            if now - self.started > 60.0:
                self._end("failed", "No tracker is on.")
            return
        if now - self.started < 3.0:
            return
        charge = getattr(self.source, "battery", {})
        # (one that was on before the app started doesn't always tell its map state again: then what the
        # app knows from before counts, as long as it is tracking)
        knows = [i for i in snap if (int(snap[i][1].status) & 15) == 2 and
                 (self.source.map_state(i) in sweep.KEPT or self.source.map_state(i) == "MAP_NOT_CHECKED" and self.knew(snap[i][0]))]
        if not self.again and not knows:
            if now - self.started < 60.0:
                return
            knows = [i for i in snap if self.source.map_state(i) in sweep.WRITTEN]
            if not knows:
                self._end("failed", "No tracker knows the room yet.")
                return
        self.host = max(snap if self.again else knows, key=lambda i: (charge.get(snap[i][0], 0), -i))
        self.host_key = snap[self.host][0]
        self.others = {i: snap[i][0] for i in snap if i != self.host}
        c.one_room, c.has_room = True, set()
        c.wants.clear()
        c.current_host_id = self.host
        c.host_ssid = ""
        # It runs already: only ask for its Wi-Fi. Starting it again makes it look for its place anew.
        self.source.do(lambda c: c.tell(self.host, "FW2", "WH"))
        self._go("wifi", now)

    def _wifi(self, c, snap, _vr, now) -> None:
        if c.host_ssid and now - self.since > 2.0:
            if self.again:  # first, so the others don't fetch the old room
                self.source.do(lambda c: c.new_room(self.host))
            for i in self.others:
                self.source.do(lambda c, i=i: c.start_tracker(i, CLIENT))
            self._go("join", now)
        elif self.asked < 3 and now - self.since > (3.0, 6.0, 15.0)[self.asked]:
            self.asked += 1
            self.source.do((lambda c: c.start_tracker(self.host, HOST)) if self.asked == 2 else (lambda c: c.tell(self.host, "FW2", "WH")))
        elif now - self.since > self.WIFI_S:
            self.log("One room: the first tracker doesn't open its Wi-Fi.")
            self._walk_off(now) if self.again else self._end("failed", "The room could not be shared.")

    def _join(self, c, snap, _vr, now) -> None:
        if all(c.connected_to_host[i] for i in self.others) or now - self.since > self.JOIN_S:
            self.log("One room: " + (", ".join(f"{self.name(k)} {'joined' if c.connected_to_host[i] else 'did not join'}"
                                               for i, k in self.others.items()) or "no other tracker is on") + ".")
            if self.again:
                self._walk_off(now)
            else:
                self._hand_over(c, now)

    def _walk_off(self, now) -> None:
        if self.stage == "wifi":  # not linked: just this one, then
            self.source.do(lambda c: c.new_room(self.host))
        self.walk = sweep.Sweep(self.source, self.name, self._keep, self.log, self.voice, lambda k: None, None, only=self.host_key)
        self.phase, self.marks = "moving", ["pMS_SC", "pMS_ILA", "pMS_IHA"]
        self._go("walk", now)

    def _keep(self, slot: int) -> None:
        self.source.send_ack(slot, "pMS_ES")
        self.source.send_ack(slot, "ALE", delay=3.9)

    def _walk(self, c, snap, vr, now) -> None:
        w = self.walk
        w.tick(vr, now)
        self.message = w.message
        done = 0 if w.phase == "waiting" else 1 if w.progress < 0.15 else 2 if w.progress < 0.6 else 3
        while w.active and self.marks and 3 - len(self.marks) < done:  # how far the setup is, as VIVE's own tells it
            self.source.send_ack(self.host, self.marks.pop(0))
        if w.active:
            return
        if w.phase != "done":
            self._end("failed", w.message)
            return
        self.kept(self.host_key)
        self._hand_over(c, now)

    def _hand_over(self, c, now) -> None:
        self.phase = "moving"
        c.has_room = {self.host_key}
        if not self.others:
            self._finish(c)
            return
        self._say("The room is saved. The others get it now. Turn them slowly, facing the room.")
        self._go("send", now)

    def _send(self, c, snap, _vr, now) -> None:
        for i, key in self.others.items():
            if i in self.left and i not in self.got and i in snap and self.source.map_state(i) in sweep.KEPT:  # (it doesn't always say that it received a map)
                self.got.add(i)
                self.landed(key, self.host_key)
            if i in snap and i in self.got and (int(snap[i][1].status) & 15) == 2:
                if now - self.good.setdefault(i, now) > self.STEADY_S and i not in self.have:
                    self.have.append(i)
                    c.has_room.add(key)
                    self.kept(key)
                    self.log(f"One room: {self.name(key)} has it.")
            else:
                self.good.pop(i, None)
        if len(self.have) == len(self.others) or now - self.since > self.SEND_S:
            self._finish(c)

    def _finish(self, c) -> None:
        for i, key in self.others.items():
            if (i in self.got or c.has_host_map[i]) and i not in self.have:  # it has it, but hasn't found its place yet
                self.have.append(i)
                c.has_room.add(key)
            self.log(f"One room, {self.name(key)}: Wi-Fi {c.connected_to_host[i]}, map {c.has_host_map[i]}, {self.source.map_state(i)}")
            if i not in self.have:  # back to a room of its own
                self.source.do(lambda c, i=i: c.start_tracker(i, HOST))
        if not self.have:
            c.one_room = False
        self.done(sorted(c.has_room) if self.have else [])
        parts = [f"{self.name(self.host_key)} knows the room."]
        parts += [f"{self.name(k)} {'knows the room' if i in self.have else 'did not get the room'}." for i, k in self.others.items()]
        self._end("done", " ".join(parts))

    def _end(self, phase: str, message: str) -> None:
        c = self.source.comms()
        if phase == "failed" and c is not None:
            c.one_room = False
        self.phase, self.message, self.finished_at = phase, message, time.time()
        self.log("One room: " + message)
        if self.voice:
            self.voice.say(message, repeat_after=1)

    def save_now(self) -> None:
        if self.walk is not None and self.stage == "walk":
            self.walk.save_now()

    def cancel(self) -> None:
        if self.active:
            c = self.source.comms()
            for i in self.others if c is not None else ():
                self.source.do(lambda c, i=i: c.start_tracker(i, HOST))
            self._end("failed", "Stopped.")

    def picture(self, key: str) -> dict:
        return self.walk.picture(self.host_key) if self.walk is not None else {"ways": [], "spots": []}

    def info(self, now: float) -> dict:
        if self.walk is not None and self.stage == "walk":
            return dict(self.walk.info(now), message=self.message)
        part = {"start": 0.0, "wifi": 0.1, "join": 0.2}.get(self.stage, min(1.0, (now - self.since) / self.SEND_S))
        return {"kind": "sweep", "phase": self.phase, "how": "", "seconds_left": 0, "progress": part, "samples": {}, "message": self.message}
