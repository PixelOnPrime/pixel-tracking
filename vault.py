"""A copy of a tracker's room on the PC, over the small Wi-Fi the tracker opens.

To the tracker the PC looks like one more tracker that asks for its room; giving works
the other way round (class Giver: the PC looks like the tracker that has the room).
How trackers pass a room on was found out by others: github.com/Kanaeasda-cloud/UTK-WiFi-MapHub
(MIT licence, Copyright (c) 2026 UTK Wi-Fi MapHub Contributors) and github.com/uzugu/vive-ultimate-linux.
This is written anew from their description.

A room holds PICTURES OF THE ROOM. The copies stay in room_copies on this PC; nothing here
sends them anywhere but to a tracker."""

import json
import os
import re
import shutil
import socket
import sqlite3
import struct
import threading
import time
import zlib
from pathlib import Path
from typing import Callable, Dict, List, Optional

HOST_IP = "192.168.49.1"  # the tracker's address in the Wi-Fi it opens
TALK, FILES = 8054, 8053
ASKS, HAS = 0xA8C6, 0xB9D7  # first two bytes of what the asking one / the one with the room sends
FRAME, CHUNK, BIGGEST = 128, 256 * 1024, 600_000_000
PARTS = re.compile(r"(?:^|_)(general\.db|map_\d+\.db|kf_\d+\.db|gravity_info)(?:_\d+)?$")
KEEP = 4  # copies
PUBLIC_KEY = b"""-----BEGIN RSA PUBLIC KEY-----
MIIBCgKCAQEA0VaqNHTGjClKwcevdXijyLx0Dd2xNGhUJyVMIyKUU5BF0wuXj1ze
lsQ7tGyb8y9tDKf1/GJseXkmmK3fTf+I4d+JUPcZnkUSRcncuQ6PBRlN5/j0/iD+
BI1FcftsgbNXOtw8jaSUrhI4F+CZewIK9l59CZuzYCX0s+y62I9g628cs8TfXuYz
EQ+uBQyulLUNlHyCp5f4TE025MYkkij06H6ftjYuSz1XKslXRfhQMrDaeQcTJ198
Qfhy9ghPEeC58/1iU3Cpom1v+9cNFOO7qiGHq/r74/rFbzbA0PAmXKGyKCJPGhHA
n9Z2dJJbAnojPsrhI/TTSyZ0fNhtzY7WoQIDAQAB
-----END RSA PUBLIC KEY-----
"""


class Refused(Exception):
    """Something is not as described; the text is for the person."""


def head(who: int, number: int, kind: int) -> bytearray:
    f = bytearray(FRAME)
    struct.pack_into("<HHB", f, 0, who, number, kind)
    return f


def read(sock: socket.socket, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        part = sock.recv(min(CHUNK, n - len(out)))
        if not part:
            raise Refused("The connection to the tracker ended.")
        out += part
    return bytes(out)


def mask(data: bytes, key: int) -> bytes:
    return data.translate(bytes(i ^ key for i in range(256))) if key else data


def pack_list(folder: str, stamp: int, sender: int, files: List[tuple]) -> bytes:
    """The small list that goes ahead of the files."""
    out = {f"file{i}": {"device_id": str(sender), "file_path": p, "file_type": kind, "is_encrypted": "0"} for i, (p, kind) in enumerate(files)}
    out["info"] = {"device_id": str(sender), "file_path": f"{folder}/file_pack_info_{stamp}_5.json"}
    return json.dumps(out).encode("ascii")


# -- a room that lies on the PC
def look(folder: Path) -> dict:
    """What is in a copy; raises Refused if it isn't whole."""
    def ask(name, *questions):
        path = folder / name
        if not path.is_file():
            raise Refused(f"{name} is missing.")
        con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            if con.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise Refused(f"{name} is damaged.")
            return [con.execute(q).fetchone() for q in questions]
        except (sqlite3.Error, ValueError, OverflowError) as exc:
            raise Refused(f"{name} can't be read ({exc}).") from None
        finally:
            con.close()

    row, = ask("general.db", "SELECT map_id FROM multimap_file LIMIT 1")
    if not row or row[0] is None:
        raise Refused("There is no room in it.")
    if not str(row[0]).isdigit():
        raise Refused("The room has an odd number.")
    number = int(row[0])
    room, views, own_views, points = ask(
        f"map_{number}.db", "SELECT uuid_, create_sys_time_ FROM Map_main LIMIT 1",
        "SELECT count(*) FROM KeyFrame_main WHERE mbBad=0", "SELECT count(*) FROM KeyFrame_main WHERE mbBad=0 AND deviceId!=0",
        "SELECT count(*) FROM MapPoint_main WHERE mbBad=0")
    (pictures,), = ask(f"kf_{number}.db", "SELECT count(*) FROM KeyFrame_pyramid")
    if not room or not str(room[0]).isdigit() or not int(room[0]) or int(room[0]) >= 1 << 64:
        raise Refused("The room has no number of its own.")
    return {"room": number, "id": int(room[0]), "made": str(room[1]), "views": views[0], "added": own_views[0],
            "points": points[0], "pictures": pictures}


def tidy(home: Path, keep: int = KEEP) -> None:
    done = sorted((d for d in home.iterdir() if (d / "room.json").is_file() and d.name != "merged"), key=lambda d: d.stat().st_mtime) if home.is_dir() else []
    for d in done[:-keep]:
        if not (d / "keep").exists():  # (the way back of a test)
            shutil.rmtree(d, ignore_errors=True)


def last_copy(home: Path, name: str) -> float:
    return max((d.stat().st_mtime for d in home.glob(f"* {name}") if (d / "room.json").is_file()), default=0.0) if home.is_dir() else 0.0


# -- fetching
class Fetch:
    """Asks the tracker at `ip` for its room."""

    def __init__(self, ip: str = HOST_IP, talk: int = TALK, files: int = FILES, log: Callable = lambda t: None, wait_s: float = 25.0,
                 me: Optional[str] = None):
        self.me = me  # the PC's own address in the tracker's network
        self.ip, self.ports, self.log, self.wait_s = ip, (talk, files), log, wait_s
        self.offered, self.their_id, self.number, self.stop = 0, None, 0, False
        self.lock, self.quiet = threading.Lock(), threading.Event()
        self.got_bytes = 0

    def say(self, text: bytes = b"") -> None:
        with self.lock:
            f = head(ASKS, 32, 1)
            f[6:6 + len(text)] = text
            f[102] = len(text)
            self.talk.sendall(f)
            back = read(self.talk, FRAME)
        if struct.unpack_from("<H", back)[0] != HAS:
            raise Refused("The tracker answers in an unknown way.")
        offered = back[4:20].split(b"\0", 1)[0]
        if offered.isdigit():
            self.offered = max(self.offered, int(offered))
        said = back[25:25 + back[66]]
        if said.startswith(b"P82:1:") and len(said) >= 14:
            self.their_id = struct.unpack_from("<Q", said, 6)[0]

    def wait_for(self, number: int, text: bytes = b"") -> None:
        end = time.monotonic() + self.wait_s
        while self.offered < number:
            if self.stop or time.monotonic() > end:
                raise Refused("Stopped." if self.stop else "The tracker didn't hand out its room.")
            self.say(text)
            time.sleep(0.15)

    def _stay(self) -> None:  # it hangs up after about 20 s of silence
        while not self.quiet.wait(1.0):
            try:
                self.say()
            except (OSError, Refused):
                return

    def one(self, number: int, folder: Path) -> str:
        self.number += 1
        f = head(ASKS, self.number, 21)
        name = str(number).encode()
        f[5:5 + len(name)] = name
        f[38], f[127] = 1, 10
        self.files.sendall(f)
        h = read(self.files, FRAME)
        size = struct.unpack_from("<I", h, 6)[0]
        if h[4] != 22 or size > BIGGEST:
            raise Refused("The tracker sent something unexpected.")
        path, key = h[12:108].split(b"\0", 1)[0].decode("ascii", "replace"), h[108] ^ h[109]
        m = PARTS.search(path.rsplit("/", 1)[-1])
        # (only names that are known are written, whatever path it says)
        out = open(folder / m[1], "wb") if m and not path.endswith(".json") else None
        crc, left = 0, size
        try:
            while left:
                if self.stop:
                    raise Refused("Stopped.")
                part = self.files.recv(min(CHUNK, left))
                if not part:
                    raise Refused("The connection to the tracker ended.")
                left -= len(part)
                self.got_bytes += len(part)
                part = mask(part, key)
                crc = zlib.crc32(part, crc)
                if out:
                    out.write(part)
        finally:
            if out:
                out.close()
        end = read(self.files, FRAME)
        if end[4] != 23 or struct.unpack_from("<I", end, 5)[0] != crc:
            raise Refused("A part of the room arrived damaged.")
        self.files.sendall(head(ASKS, self.number, 24))
        return m[1] if out else ""

    def give(self, path: str, data: bytes) -> None:
        self.number += 1
        f = head(ASKS, self.number, 11)
        f[5:5 + len(path)] = path.encode()
        struct.pack_into("<I", f, 101, len(data))
        f[106], f[127] = 1, 10
        self.files.sendall(f)
        ok = read(self.files, FRAME)
        if ok[4] != 12:
            raise Refused("The tracker sent something unexpected.")
        end = head(ASKS, self.number, 13)
        struct.pack_into("<I", end, 5, zlib.crc32(data))
        end[9:12] = b"0,u"
        self.files.sendall(mask(data, ok[8] ^ ok[9]) + end)
        read(self.files, 2 * FRAME)

    def _open(self, port: int, timeout: float) -> socket.socket:
        return socket.create_connection((self.ip, port), timeout, source_address=(self.me, 0) if self.me else None)

    def _reach(self, port: int) -> socket.socket:
        """Just after joining a Wi-Fi the PC has no address in it yet: that takes some seconds."""
        end = time.monotonic() + self.wait_s
        while True:
            try:
                s = self._open(port, 5)
                self.log(f"Room copy: connected as {s.getsockname()[0]}.")
                return s
            except OSError:
                if self.stop or time.monotonic() > end:
                    try:
                        self.log(f"Room copy: this PC's addresses {socket.gethostbyname_ex(socket.gethostname())[2]}")
                    except OSError:
                        pass
                    raise
                time.sleep(0.5)

    def run(self, folder: Path) -> dict:
        """Everything into `folder` (new); gives what look() says about it."""
        self.talk = self.files = None
        folder.mkdir(parents=True)
        try:
            self.talk = self._reach(self.ports[0])
            self.talk.settimeout(20)
            hello = head(ASKS, 0, 31)
            who = b"NWOT11,ID0,SNFA99P%07d" % (int.from_bytes(os.urandom(4), "little") % 10_000_000)
            hello[6:6 + len(who)] = who
            self.talk.sendall(hello)
            if struct.unpack_from("<H", read(self.talk, FRAME))[0] != HAS:
                raise Refused("The tracker answers in an unknown way.")
            self.say(b"P61:5,0")
            self.say(b"P61:0,1")
            self.wait_for(1)
            first = self.offered
            threading.Thread(target=self._stay, daemon=True).start()
            self.files = self._open(self.ports[1], 10)
            self.files.settimeout(30)
            self.one(first, folder)
            other = ((self.their_id or 0) ^ 0x55AA55AA55AA55AA).to_bytes(8, "little")  # "I have another room": else it sends nothing
            self.wait_for(first + 1, b"P82:1:" + other)
            self.one(first + 1, folder)
            now = int(time.time())
            place = "/data/lambda/5/ed"
            self.give(f"{place}/file_pack_info_{now}_0.json",
                      json.dumps({"file0": {"device_id": "5", "file_path": f"{place}/{now}_0_pubkey.pem", "file_type": "2", "is_encrypted": "0"},
                                  "info": {"device_id": "5", "file_path": f"{place}/file_pack_info_{now}_0.json"}}).encode())
            self.give(f"{place}/{now}_0_pubkey.pem", PUBLIC_KEY)
            self.say(b"P61:1,1")
            self.say(b"P61:2,1")
            have, n = set(), first + 2
            while sum(x.endswith(".db") for x in have) < 3 and n < first + 20:
                self.wait_for(n)
                have.add(self.one(n, folder))
                n += 1
            self.quiet.set()
            self.say(b"P61:3,1")
            self.say(b"P61:5,1")
            about = look(folder)
            (folder / "room.json").write_text(json.dumps(about, indent=1))
            return about
        except BaseException as exc:
            shutil.rmtree(folder, ignore_errors=True)
            if isinstance(exc, OSError):
                raise Refused(f"The tracker can't be reached ({exc}).") from None
            raise
        finally:
            self.quiet.set()
            for s in (self.talk, self.files):
                if s is not None:
                    s.close()


# -- giving
class Giver:
    """Hands the room in `folder` to trackers that ask for it. Not used by the app yet: nobody has
    shown it with trackers on the dongle. (In the tests it plays the tracker for Fetch.)"""

    def __init__(self, folder: Path, only: Optional[set] = None, ip: str = HOST_IP, talk: int = TALK, files: int = FILES):
        self.about, self.only = look(folder), only
        t, n = int(time.time()), self.about["room"]
        ed, gr, gm = (f"/data/lambda/0/{x}" for x in ("ed", "gravity_info", "general_map"))
        key, grav = f"{ed}/{t}_5_pubkey.pem", f"{gr}/{t + 2}_5_gravity_info_5"
        room = [(f"{gm}/{t + 4}_5_{x}", folder / x) for x in ("general.db", f"map_{n}.db", f"kf_{n}.db")]
        if not (folder / "gravity_info").is_file():
            raise Refused("gravity_info is missing.")
        self.list = [(f"{ed}/file_pack_info_{t}_5.json", pack_list(ed, t, 0, [(key, "2")])), (key, PUBLIC_KEY),
                     (f"{gr}/file_pack_info_{t + 2}_5.json", pack_list(gr, t + 2, 0, [(grav, "3")])), (grav, folder / "gravity_info"),
                     (f"{gm}/file_pack_info_{t + 4}_5.json", pack_list(gm, t + 4, 0, [(p, "0") for p, _ in room])), *room]
        self.offer: Dict[str, int] = {}
        self.took: Dict[str, set] = {}
        self.say: Dict[str, List[bytes]] = {}  # what each is told next
        self.done: Dict[str, bool] = {}  # says it has the room
        self.open: List[socket.socket] = []
        self.ports = []
        for port, serve in ((talk, self._talk), (files, self._files)):
            s = socket.create_server((ip, port))
            self.open.append(s)
            self.ports.append(s.getsockname()[1])
            threading.Thread(target=self._accept, args=(s, serve), daemon=True).start()

    def close(self) -> None:
        for s in self.open:
            s.close()

    def _accept(self, server, serve) -> None:
        while True:
            try:
                sock, (ip, _) = server.accept()
            except OSError:
                return
            if self.only is not None and ip not in self.only:
                sock.close()
                continue
            threading.Thread(target=self._run, args=(serve, sock, ip), daemon=True).start()

    def _run(self, serve, sock, ip) -> None:
        with sock:
            sock.settimeout(60)
            try:
                while True:
                    f = read(sock, FRAME)
                    if struct.unpack_from("<H", f)[0] != ASKS:
                        return
                    serve(sock, ip, f)
            except (OSError, Refused):
                pass

    def _talk(self, sock, ip, f) -> None:
        if f[4] == 31:
            self.offer[ip] = 0
            sock.sendall(head(HAS, 0, 30))
            self.say[ip] = [b"FK10"]
            return
        said, next_up = f[6:6 + f[102]], self.say.setdefault(ip, [])
        if said == b"P61:0,1":
            self.offer[ip] = 1
            next_up += [b"P61:0,1", b"P82:1:" + struct.pack("<Q", self.about["id"])]
        elif said == b"P61:1,1":
            next_up.append(b"P61:4,%d" % self.about["room"])
        elif said == b"P61:2,1":
            self.offer[ip] = 3
        elif said == b"P61:3,1":
            self.offer[ip], self.done[ip] = 0, True
        answer = next_up.pop(0) if next_up else b""
        back = head(HAS, 33, 0)
        if self.offer.get(ip):
            back[4] = ord(str(self.offer[ip]))
        back[25:25 + len(answer)] = answer
        back[66] = len(answer)
        sock.sendall(back)

    def _files(self, sock, ip, f) -> None:
        number, kind = struct.unpack_from("<HB", f, 2)
        if kind == 21:
            want = f[5:38].split(b"\0", 1)[0]
            if not want.isdigit() or not 1 <= int(want) <= len(self.list):
                raise Refused("It wants a file that doesn't exist.")
            self.now = int(want)
            path, src = self.list[self.now - 1]
            data = src if isinstance(src, bytes) else src.read_bytes()
            h = head(HAS, number, 22)
            struct.pack_into("<IH", h, 6, len(data), 0x0400)
            h[12:12 + len(path)] = path.encode()
            h[108], h[109] = 0xA7, 0x1C + self.now
            end = head(HAS, number, 23)
            struct.pack_into("<I", end, 5, zlib.crc32(data))
            end[9:12] = b"0,d"
            sock.sendall(bytes(h) + mask(data, h[108] ^ h[109]) + end)
        elif kind == 24:
            self.took.setdefault(ip, set()).add(self.now)
            if self.now == 1:
                self.offer[ip] = 2
            elif 3 <= self.now < len(self.list):
                self.offer[ip] = self.now + 1
        elif kind == 11:
            size = struct.unpack_from("<I", f, 101)[0]
            if size > 65536:
                raise Refused("Too big.")
            ok = head(HAS, number, 12)
            ok[7], ok[8], ok[9] = 4, 0x7B, 0x36
            sock.sendall(ok)
            read(sock, size + FRAME)
            sock.sendall(head(HAS, number, 15) + head(HAS, number, 14))


# -- the job in the app
class Copy:
    """One copy of the shared room onto the PC, when the person asks for it."""
    with_tracking = True

    def __init__(self, source, name: Callable, log: Callable, home: Path, knew: Callable[[str], bool], wifi: Callable, fetch: Callable = Fetch,
                 only: Optional[str] = None, walk: Optional[Path] = None):
        self.only, self.walk, self.folder = only, walk, None  # just this tracker; where the last sweep went; what came of it
        self.source, self.name, self.log, self.home, self.knew, self.wifi, self.fetch = source, name, log, home, knew, wifi, fetch
        self.phase, self.message = "waiting", "Asking a tracker for its room."
        self.started = self.since = time.time()
        self.finished_at: Optional[float] = None
        self.slot: Optional[int] = None
        self.asked, self.worker, self.job, self.end = 0, None, None, None

    @property
    def active(self) -> bool:
        return self.phase in ("waiting", "moving")

    def tick(self, _vr, now: float) -> None:
        c = self.source.comms()
        if self.worker is not None:
            if not self.worker.is_alive():
                self._end(*self.end)
            return
        if c is None:
            return
        if self.slot is None:
            on = {s.slot: k for k, s in self.source.snapshot().items() if now - s.t < 2.0 and int(s.status) & 15 == 2 and (k == self.only if self.only else self.knew(k))}
            if not on:
                if now - self.started > 20.0:
                    self._end("failed", "No tracker that knows the room is tracking.")
                return
            # each learns more on its own: the one whose last copy is oldest, then the fullest
            self.slot = min(on, key=lambda i: (last_copy(self.home, self.name(on[i])), -self.source.battery.get(on[i], 0), i))
            self.key, c.current_host_id, c.host_ssid = on[self.slot], self.slot, ""
        if c.host_ssid:
            self.phase = "moving"
            self.message = "Copying the room to this PC."
            self.log(f"Room copy: {self.name(self.key)} opened its Wi-Fi.")
            self.worker = threading.Thread(target=self._work, args=(c.host_ssid, c.host_passwd), daemon=True)
            self.worker.start()
        elif self.asked < 3 and now - self.since > 4.0 * self.asked:
            self.asked += 1
            self.source.do(lambda c: c.tell(self.slot, "FW2", "WH"))
        elif now - self.since > 20.0:
            self._end("failed", "The tracker doesn't open its Wi-Fi.")

    def _work(self, ssid: str, key: str) -> None:
        self.end, wifi, home, got = ("failed", "The room could not be copied."), None, True, None
        try:
            wifi = self.wifi()
            if not wifi.has_address():
                self.message = "Windows asks for your permission. Click Yes. This is only needed once."
                self.log("Room copy: asking Windows for an address in the tracker's Wi-Fi.")
                wifi.need_address()
                self.log("Room copy: the address is there.")
                self.message = "Copying the room to this PC."
            if wifi.before:
                self.message = "Copying the room to this PC. Its Wi-Fi is off for about half a minute."
            wifi.join(ssid, key)
            self.job = self.fetch(log=self.log, me=wifi.address)
            got = self.home / time.strftime(f"%Y-%m-%d %H%M%S {self.name(self.key)}")
            about = self.job.run(got)
            self.folder = got
            self.end = ("done", f"The room is saved on this PC: {about['views']} views, {about['points']} points.")
            self.log(f"Room copy: {about}")
            tidy(self.home)
        except Exception as exc:
            self.log(f"Room copy failed: {exc!r}")
            if str(exc):
                self.end = ("failed", str(exc))
        finally:
            if wifi is not None:
                home = wifi.back()
            if self.end[0] == "done" and got is not None:
                self.message = "Checking the copy for bad views."
                self.end = ("done", f"{self.end[1]} {self.check(got)}")
            if not home:
                self.end = (self.end[0], self.end[1] + " Your PC is not back in your Wi-Fi yet. Please check it.")

    def check(self, folder: Path) -> str:
        try:
            import roomclean

            out = roomclean.clean(folder, self.log)
            if out["bad"] is not None:
                return " ".join([out["text"], *self.bed(folder)])
        except Exception as exc:  # (the copy is there and stays as it is)
            self.log(f"Room copy, check: {exc!r}")
        return "It could not be checked for bad views."

    def bed(self, folder: Path) -> List[str]:
        """What it knows about the bed, if the last sweep went there."""
        try:
            import roomclean
            import roomreport

            path = json.loads(self.walk.read_text())["path"]
            return [x for x in roomreport.report(roomclean.best(folder), path=path)["lines"] if x.startswith("At the bed")]
        except Exception as exc:  # (no sweep with the bed yet)
            self.log(f"Room copy, bed: {exc!r}")
            return []

    def _end(self, phase: str, message: str) -> None:
        self.phase, self.message, self.finished_at = phase, message, time.time()
        self.log("Room copy: " + message)

    def cancel(self) -> None:
        if self.job is not None:
            self.job.stop = True  # the worker goes back to the home Wi-Fi first
        elif self.worker is None and self.active:
            self._end("failed", "Stopped.")

    def info(self, now: float) -> dict:
        part = 0.05 if self.worker is None else min(0.95, 0.2 + (self.job.got_bytes / 9e7 if self.job else 0.0))
        return {"kind": "copy", "phase": self.phase, "how": "", "seconds_left": 0, "progress": 1.0 if self.phase == "done" else part,
                "samples": {}, "message": self.message}
