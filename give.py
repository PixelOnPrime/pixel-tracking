"""First test of giving a room from the PC to a tracker on the dongle. SWITCHED OFF: it only runs when
config.json says "map_test": "as it is" (later "cleaned" or "merged") and somebody asks for it.

Only the tracker called Spare, and only while it is the only one switched on. In this order:
 1 its own room is copied to the PC first and kept (the way back; without it nothing goes on);
 2 the PC opens its own small Wi-Fi with the address where trackers look for the room;
 3 Spare is told to follow another one's room (the lines that worked between Left and Right)
   and gets the name of that Wi-Fi; it fetches the room from the PC;
 4 it goes back to everyday tracking and has to find its place in the new room;
 5 the room is copied back from it and compared.
What isn't known: whether a dongle tracker takes a room from a PC at all. If it goes wrong, its own
copy can be given back the same way; if that doesn't work either, a new room sweep always does."""

import threading
import time
from pathlib import Path
from typing import Callable, Optional

import roomclean
import roommerge
import sweep
import vault
from pyvut.hub_way import CLIENT, HOST

KINDS = ("as it is", "cleaned", "merged")
WAY_BACK = "If Spare doesn't find its place, do a room sweep."


def choose(home: Path, kind: str, but: str) -> Path:
    """Which room to give: never Spare's own, and only one that passed every check."""
    own = [d for d in roomclean.copies(home) if not d.name.endswith(" " + but) and not (d / "keep").exists()]
    if kind == "merged":
        good = [p for p in roommerge.newest(home) if (p.parent if p.name == "cleaned" else p) in own]
        if len(good) < 2:
            raise vault.Refused("There are no two good copies to put together.")
        roommerge.merge(good, home / "merged")
        found = home / "merged"
    else:
        for d in reversed(own):
            if kind == "cleaned" and (d / "cleaned" / "room.json").is_file():
                found = d / "cleaned"
                break
            if kind == "as it is" and not roomclean.lost_views(roomclean.Room(d)):
                found = d
                break
        else:
            raise vault.Refused("There is no copy to give yet. Copy the room to this PC first.")
    room = roomclean.Room(found)
    if room.faults() or roomclean.lost_views(room) or not (found / "gravity_info").is_file():
        raise vault.Refused("The copy didn't pass its check.")
    return found


class GiveTest:
    with_tracking = True
    LONGEST = {"wait": 30.0, "own": 240.0, "open": 90.0, "join": 60.0, "send": 180.0, "back": 120.0, "again": 240.0}

    def __init__(self, source, name: Callable, log: Callable, voice, home: Path, kind: str, copy: Callable, spot: Callable,
                 giver: Callable = vault.Giver, who: str = "Spare"):
        self.source, self.name, self.log, self.voice, self.home, self.kind = source, name, log, voice, home, kind
        self.copy, self.make_spot, self.giver, self.who = copy, spot, giver, who
        self.phase, self.message, self.stage = "waiting", "", "wait"
        self.finished_at: Optional[float] = None
        self.started = self.since = time.time()
        self.key = self.slot = self.job = self.spot = self.serve = self.room = self.own = self.worker = None
        self.told = False  # Spare was told to let go of its room
        self.trouble: Optional[str] = None
        self._say("Switch on Spare only. The others stay off.")

    @property
    def active(self) -> bool:
        return self.phase in ("waiting", "moving")

    def _say(self, text: str) -> None:
        self.message = text
        self.log("Map test: " + text)
        if self.voice:
            self.voice.say(text, repeat_after=2)

    def _go(self, stage: str, now: float) -> None:
        self.stage, self.since = stage, now
        self.log(f"Map test: {stage}.")

    def tick(self, vr, now: float) -> None:
        if not self.active:
            return
        c = self.source.comms()
        on = {k: s for k, s in self.source.snapshot().items() if now - s.t < 3.0}
        if c is None:
            return
        if any(not self._is_spare(k) for k in on):
            return self._stop("Another tracker is on. Only Spare may be on for this.")
        if now - self.since > self.LONGEST[self.stage]:
            return self._stop({"wait": "Spare isn't tracking.", "own": "Spare's own room could not be saved.", "open": "The PC's own Wi-Fi didn't open.",
                               "join": "Spare didn't come into the PC's Wi-Fi.", "send": "Spare didn't fetch the room.",
                               "back": "Spare has the room but doesn't find its place yet.", "again": "The room could not be copied back."}[self.stage])
        getattr(self, "_" + self.stage)(c, on, vr, now)

    def _is_spare(self, key: str) -> bool:
        return self.name(key).split(" tracker")[0].strip().lower() == self.who.lower()

    def _wait(self, c, on, vr, now) -> None:
        for k, s in on.items():
            if (int(s.status) & 15) != 2 or now - self.started < 3.0:
                return
            if self.source.battery.get(k, 100) < 30:
                return self._stop("Charge Spare first.")
            try:
                self.room = choose(self.home, self.kind, self.name(k))
            except vault.Refused as exc:
                return self._stop(str(exc))
            self.key, self.slot, self.phase = k, s.slot, "moving"
            self.job = self.copy(k)
            self._say("First Spare's own room is saved on this PC.")
            return self._go("own", now)

    def _own(self, c, on, vr, now) -> None:
        self.job.tick(vr, now)
        if self.job.active:
            return
        if self.job.phase != "done" or self.job.folder is None:
            return self._stop("Spare's own room could not be saved. Nothing was changed.")
        self.own = self.job.folder
        (self.own / "keep").write_text("Spare's own room from before the map test. Delete it when the test went well.")
        if vault.look(self.own)["id"] == vault.look(self.room)["id"]:
            return self._stop("Spare has this room already. Nothing to test.")
        self._say("Now the PC opens its own small Wi-Fi. If Windows asks, click Yes.")
        self.worker = threading.Thread(target=self._open_spot, daemon=True)
        self._go("open", now)
        self.worker.start()

    def _open_spot(self) -> None:
        try:
            self.spot = self.make_spot()
            self.spot.open()
            self.serve = self.giver(self.room)
        except Exception as exc:
            self.log(f"Map test: {exc!r}")
            self.trouble = str(exc) or "The PC's own Wi-Fi didn't open."

    def _open(self, c, on, vr, now) -> None:
        if self.worker.is_alive():
            return
        if self.trouble:
            return self._stop(self.trouble + " Nothing was changed on Spare.")
        mine = (self.spot.name, self.spot.key, self.spot.freq)

        def ask(c):
            c.mine = {self.slot: mine}
            c.start_tracker(self.slot, CLIENT)

        self.told = True
        self.source.do(ask)
        self._say("Spare gets the room now. Leave it on, facing the room.")
        self._go("join", now)

    def _join(self, c, on, vr, now) -> None:
        if c.connected_to_host[self.slot] or self.serve.took:
            self._go("send", now)

    def _send(self, c, on, vr, now) -> None:
        if any(self.serve.done.values()) and any(len(x) == len(self.serve.list) for x in self.serve.took.values()):
            self._home()
            self.source.do(lambda c: c.start_tracker(self.slot, HOST))
            self._say("Spare has the room. Turn it slowly until it finds its place.")
            self._go("back", now)

    def _back(self, c, on, vr, now) -> None:
        s = on.get(self.key)
        if s is not None and now - self.since > 5.0 and (int(s.status) & 15) == 2 and self.source.map_state(self.slot) in sweep.KEPT:
            self.job = self.copy(self.key)
            self._say("It found its place. Now the room is copied back to compare.")
            self._go("again", now)

    def _again(self, c, on, vr, now) -> None:
        self.job.tick(vr, now)
        if self.job.active:
            return
        if self.job.phase != "done" or self.job.folder is None:
            return self._stop("Spare tracks with the new room, but it could not be copied back.")
        self._end("done", compare(self.room, self.job.folder))

    def _home(self) -> None:
        """Everything of the PC as it was."""
        if self.serve is not None:
            self.serve.close()
        if self.spot is not None:
            threading.Thread(target=self.spot.close, daemon=True).start()
            self.spot = None
        c = self.source.comms()
        if c is not None:
            c.mine = {}

    def _stop(self, why: str) -> None:
        if self.job is not None and self.job.active:
            self.job.cancel()
        worker = self.worker
        if worker is not None and worker.is_alive():  # (the Wi-Fi is just opening: close it as soon as it is open)
            threading.Thread(target=lambda: (worker.join(), self._home()), daemon=True).start()
        else:
            self._home()
        if self.told and self.stage in ("join", "send"):
            self.source.do(lambda c: c.start_tracker(self.slot, HOST))
        self._end("failed", why + (" " + WAY_BACK if self.told else ""))

    def _end(self, phase: str, message: str) -> None:
        self._say(message)
        self.phase, self.finished_at = phase, time.time()

    def cancel(self) -> None:
        if self.active:
            self._stop("Stopped.")

    def info(self, now: float) -> dict:
        order = list(self.LONGEST)
        return {"kind": "copy", "phase": self.phase, "how": "", "seconds_left": 0, "progress": 1.0 if self.phase == "done" else order.index(self.stage) / len(order),
                "samples": {}, "message": self.message}


def compare(given: Path, back: Path) -> str:
    """Did it arrive whole? (What it learned since then may be on top.)"""
    a, b = roomclean.Room(given), roomclean.Room(back)
    missing = len(set(a.good) - set(b.good))
    moved = [k for k in set(a.good) & set(b.good) if abs(a.at[k] - b.at[k]).max() > 0.05]
    if a.about["id"] != b.about["id"]:
        return "Spare has another room than the one it was given. " + WAY_BACK
    if missing or moved:
        return f"Spare has the room, but {missing} of {len(a.good)} views are missing and {len(moved)} lie elsewhere."
    return f"It works. Spare has the room from the PC, all {len(a.good)} views."
