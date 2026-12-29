"""Keeps SlimeVR trackers from turning away, with a flat QR plate on them.

SlimeVR's trackers know up and down, but slowly lose which way is forward. The
headset sees how a cover on the thigh is really turned. SlimeVR can set a single
body part straight again ("yaw reset"), but only to where the head looks. So we
wait for the moment that head and thigh really point the same way (that happens
all the time) and ask for it then. Nothing in SlimeVR itself is changed."""

from __future__ import annotations

import base64
import os
import socket
import struct
import threading
import time
from collections import deque
from typing import Callable, Dict, List, Optional

import numpy as np

from fusion import tidy, turn_of

HOST, PORT = "127.0.0.1", 21110  # SlimeVR's own interface (SolarXR), on this PC only
HEAD, CHEST, WAIST, HIP, LEFT_THIGH, RIGHT_THIGH, UPPER_CHEST = 1, 3, 4, 5, 6, 7, 22
# flat QR plate or lid -> the body part it can be on (the first one that has a tracker)
PARTS = {0: (LEFT_THIGH,), 1: (RIGHT_THIGH,), 9: (CHEST, UPPER_CHEST), 10: (HIP, WAIST), 11: (LEFT_THIGH,), 12: (RIGHT_THIGH,)}
NAMES = {CHEST: "chest", UPPER_CHEST: "upper chest", WAIST: "waist", HIP: "hip",
         LEFT_THIGH: "left thigh", RIGHT_THIGH: "right thigh"}
YAW, FULL, MOUNTING = 0, 1, 2


# ---------------------------------------------- the little bit of FlatBuffers needed
class Table:
    """Reads one FlatBuffers table."""

    def __init__(self, b: bytes, at: int):
        self.b, self.at = b, at
        self.vt = at - struct.unpack_from("<i", b, at)[0]
        self.n = struct.unpack_from("<H", b, self.vt)[0]

    @classmethod
    def root(cls, b: bytes) -> "Table":
        return cls(b, struct.unpack_from("<I", b, 0)[0])

    def pos(self, field: int) -> int:
        o = 4 + 2 * field
        off = struct.unpack_from("<H", self.b, self.vt + o)[0] if o < self.n else 0
        return self.at + off if off else 0

    def u8(self, field: int, default: int = 0) -> int:
        p = self.pos(field)
        return self.b[p] if p else default

    def floats(self, field: int, n: int) -> Optional[tuple]:
        p = self.pos(field)
        return struct.unpack_from(f"<{n}f", self.b, p) if p else None

    def table(self, field: int) -> Optional["Table"]:
        p = self.pos(field)
        return Table(self.b, p + struct.unpack_from("<I", self.b, p)[0]) if p else None

    def _vector(self, field: int):
        p = self.pos(field)
        if not p:
            return 0, 0
        p += struct.unpack_from("<I", self.b, p)[0]
        if p + 4 > len(self.b):
            return 0, 0
        return p + 4, struct.unpack_from("<I", self.b, p)[0]

    def tables(self, field: int) -> List["Table"]:
        p, n = self._vector(field)
        at = [q + struct.unpack_from("<I", self.b, q)[0] for q in range(p, p + 4 * n, 4)]
        return [Table(self.b, x) for x in at if x + 4 <= len(self.b)]  # (SlimeVR writes "nothing" as the end)

    def bytes_(self, field: int) -> bytes:
        p, n = self._vector(field)
        return self.b[p:p + n]


def pack(fields: list) -> bytes:
    """Writes one message. A table is a list of (field, kind, value); kinds:
    'u8', 'u16', 'f32', 'table', 'tables', 'bytes'."""
    out = bytearray(4)

    def align(n):
        while len(out) % n:
            out.append(0)

    def table(items) -> int:
        n = max([f for f, _, _ in items], default=-1) + 1
        align(4)
        vt = len(out)
        out.extend(bytes(4 + 2 * n))
        align(4)
        at = len(out)
        out.extend(struct.pack("<i", at - vt))
        later = []
        for f, kind, v in items:
            align({"u8": 1, "u16": 2}.get(kind, 4))
            if kind == "f32":
                struct.pack_into("<H", out, vt + 4 + 2 * f, len(out) - at)
                out.extend(struct.pack("<f", v))
                continue
            struct.pack_into("<H", out, vt + 4 + 2 * f, len(out) - at)
            if kind in ("u8", "u16"):
                out.extend(struct.pack("<B" if kind == "u8" else "<H", v))
            else:
                later.append((len(out), kind, v))
                out.extend(bytes(4))
        struct.pack_into("<HH", out, vt, 4 + 2 * n, len(out) - at)
        for spot, kind, v in later:
            if kind == "table":
                to = table(v)
            elif kind == "bytes":
                align(4)
                to = len(out)
                out.extend(struct.pack("<I", len(v)) + bytes(v))
            else:
                align(4)
                to = len(out)
                out.extend(struct.pack("<I", len(v)) + bytes(4 * len(v)))
                for i, x in enumerate(v):
                    s = to + 4 + 4 * i
                    struct.pack_into("<I", out, s, table(x) - s)
            struct.pack_into("<I", out, spot, to - spot)
        return at

    at = table(fields)
    struct.pack_into("<I", out, 0, at)
    return bytes(out)


def ask_for_data(every_ms: int = 15) -> bytes:
    mask = [(0, "u8", 1), (2, "u8", 1), (8, "u8", 1)]  # what it is, and how it is turned after SlimeVR's resets
    config = [(0, "u16", every_ms), (1, "table", [(0, "table", mask), (1, "u8", 1)]), (2, "table", mask)]
    return pack([(0, "tables", [[(0, "u8", 2), (1, "table", [(0, "tables", [config])])]])])


def ask_for_reset(part: int, kind: int = YAW) -> bytes:
    return pack([(1, "tables", [[(1, "u8", 3), (2, "table", [(0, "u8", kind), (1, "bytes", bytes([part])), (2, "f32", 0.0)])]])])


# ---------------------------------------------- connection
class SlimeLink:
    """SlimeVR on this PC: how its trackers are turned, and single resets."""

    def __init__(self, log: Callable[[str], None] = print, host: str = HOST, port: int = PORT):
        self.log, self.at = log, (host, port)
        self.connected = False
        self.turned: Dict[int, deque] = {}  # body part -> (time, rotation)
        self.resets: deque = deque(maxlen=50)  # (time, kind, body parts; empty = all)
        self._sock: Optional[socket.socket] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="slimevr", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        s = self._sock
        if s is not None:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=2)

    def reset_yaw(self, part: int) -> bool:
        return self._send(ask_for_reset(part))

    def at_time(self, part: int, t: float, slack: float = 0.06) -> Optional[np.ndarray]:
        d = self.turned.get(part)
        best = min(list(d), key=lambda x: abs(x[0] - t)) if d else None
        return best[1] if best is not None and abs(best[0] - t) < slack else None

    def _send(self, data: bytes, op: int = 2) -> bool:
        s = self._sock
        if s is None:
            return False
        mask, n = os.urandom(4), len(data)
        head = bytes([0x80 | op]) + (bytes([0x80 | n]) if n < 126 else bytes([0xFE]) + struct.pack(">H", n))
        try:
            with self._lock:
                s.sendall(head + mask + bytes(c ^ mask[i % 4] for i, c in enumerate(data)))
            return True
        except OSError:
            return False

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._talk()
            except (OSError, ConnectionError):
                pass
            except Exception as exc:
                self.log(f"SlimeVR sent something unexpected ({exc!r}).")
            self._sock = None
            if self.connected:
                self.connected = False
                self.turned.clear()
                self.log("SlimeVR closed.")
            self._stop.wait(5.0)

    def _talk(self) -> None:
        with socket.create_connection(self.at, timeout=2.0) as s:
            key = base64.b64encode(os.urandom(16)).decode()
            s.sendall((f"GET / HTTP/1.1\r\nHost: {self.at[0]}:{self.at[1]}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                       f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
            f = s.makefile("rb")
            if b" 101 " not in f.readline():
                raise ConnectionError("not SlimeVR")
            while f.readline() not in (b"\r\n", b""):
                pass
            s.settimeout(10.0)
            self._sock, self.connected = s, True
            self.log("Connected to SlimeVR.")
            self._send(ask_for_data())
            whole = b""
            while not self._stop.is_set():
                a, b = self._read(f, 2)
                n = b & 127
                n = struct.unpack(">H", self._read(f, 2))[0] if n == 126 else struct.unpack(">Q", self._read(f, 8))[0] if n == 127 else n
                if n > 5_000_000:
                    raise ConnectionError("too long")
                data, op = self._read(f, n), a & 15
                if op == 8:
                    return
                if op == 9:
                    self._send(data, 10)
                elif op in (0, 2):
                    whole += data
                    if a & 0x80:
                        self.take(whole, time.time())
                        whole = b""

    @staticmethod
    def _read(f, n: int) -> bytes:
        b = f.read(n)
        if len(b) < n:
            raise ConnectionError("closed")
        return b

    def take(self, message: bytes, now: float) -> None:
        m = Table.root(message)
        for h in m.tables(0):
            if h.u8(0) != 3:
                continue
            up = h.table(1)
            for tr in [x for d in up.tables(0) for x in d.tables(4)] + up.tables(1):
                info, q = tr.table(1), tr.floats(9, 4)
                part = info.u8(1) if info is not None else 0
                if part == HEAD and q is None:
                    q = tr.floats(3, 4)  # (a headset is never reset)
                if q is None or part not in (HEAD, *NAMES) or (part != HEAD and not info.u8(6)):
                    continue
                x, y, z, w = q
                d = self.turned.setdefault(part, deque(maxlen=80))
                d.append((now, np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])))
        for h in m.tables(1):
            if h.u8(1) == 4:
                r = h.table(2)
                if r is not None and r.u8(1) == 1:  # finished
                    self.resets.append((now, r.u8(0), tuple(r.bytes_(2))))


# ---------------------------------------------- the correction
def about_up(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def heading(r: np.ndarray) -> float:
    """Which way a body part points, the way SlimeVR counts it (degrees)."""
    return float(np.degrees(np.arctan2(-r[2, 0], r[0, 0])))


def looks(r: np.ndarray) -> float:
    """Which way the head looks, the way SlimeVR takes it for a reset."""
    return float(np.degrees(2 * np.arctan2(r[0, 2] - r[2, 0], 1 + np.trace(r))))


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def how_it_sits(pairs: list) -> tuple:
    """SlimeVR's rotation S and the cover's C, seen many times -> (turn, fit, error, how unsure):
    S = turn(about up) @ C @ fit.T. The turn is there because SlimeVR's idea of
    "forward" is never exactly yours. It only shows when the leg also tilts."""
    s, c = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])

    def spread(deg):
        m = np.einsum("nji,jk,nkl->nil", s, about_up(deg), c)
        mean = tidy(m.mean(axis=0))
        cos = np.clip((np.einsum("ij,nij->n", mean, m) - 1) / 2, -1, 1)
        return float(np.sqrt(np.mean(np.sort(np.arccos(cos) ** 2)[:max(3, int(0.85 * len(m)))]))), mean

    best = min(np.arange(-180, 180, 6.0), key=lambda d: spread(d)[0])
    for step in (2.0, 0.5):
        best = min(best + step * np.arange(-3, 4), key=lambda d: spread(d)[0])
    e, mean = spread(best)
    worse = min(spread(best - 12)[0], spread(best + 12)[0])
    unsure = 12.0 * e / (np.sqrt(len(pairs) * max(worse ** 2 - e ** 2, 1e-12)))  # degrees, of the turn
    return best, mean, float(np.degrees(e)), float(unsure)


class Leg:
    def __init__(self):
        self.sits: Optional[tuple] = None  # how the cover sits on this body part (see how_it_sits)
        self.old: Optional[tuple] = None  # the same, from before your last reset
        self.first: deque = deque(maxlen=1500)
        self.since = -1e9  # last reset by you: SlimeVR is right at that moment
        self.kind = FULL
        self.near: deque = deque(maxlen=10)
        self.tried = -1e9
        self.off: deque = deque()  # (time, how far SlimeVR is turned away)
        self.asked = -1e9
        self.before = 0.0
        self.earlier = False  # "old" is from another day: the plate may have been put on again since
        self.seen, self.straightened = -1e9, 0
        self.cover: Optional[int] = None  # the plate or lid it was learned with


class Legs:
    PARTS = PARTS
    FRESH_S = 180.0  # this soon after a reset by you, SlimeVR is still right
    LEARN_S, LEARN_N = 90.0, 40  # learned from the last so many seconds, seen at least so often
    SAME_DEG, SAME_TURN_DEG = 8.0, 12.0  # the plate still sits as before your reset
    LEARN_ERR_DEG, LEARN_SURE_DEG = 4.0, 2.0
    WINDOW_S, MIN_N, APART_DEG = 1.5, 10, 4.0
    WORTH_DEG = 4.0  # smaller errors are left alone
    MEET_DEG = 2.0  # head and thigh point the same way
    HEAD_DEG_S = 40.0
    PAUSE_S = 4.0

    def __init__(self, link: SlimeLink, log: Callable[[str], None] = print, kept: Optional[dict] = None,
                 dirty: Callable[[], None] = lambda: None):
        self.link, self.log = link, log
        self.kept, self.dirty = {} if kept is None else kept, dirty  # how the plates sat last time
        self.legs: Dict[int, Leg] = {}
        self._seen_resets = 0.0
        self.turned: Dict[int, float] = {}  # for the window: how far off it is now

    def _resets(self) -> None:
        for t, kind, parts in list(self.link.resets):
            if t <= self._seen_resets:
                continue
            self._seen_resets = t
            for part, leg in self.legs.items():
                if parts and part not in parts:
                    continue
                if kind == YAW and t - leg.asked < 1.0:  # that was us
                    leg.off.clear()
                    continue
                leg.earlier = leg.earlier and leg.sits is None
                leg.sits, leg.old, leg.since, leg.kind = None, leg.sits or leg.old, t, kind
                leg.first.clear()
                leg.near.clear()
                leg.off.clear()

    def _learn(self, leg: Leg, part: int, t: float, mine: np.ndarray, cov: np.ndarray) -> None:
        """After a reset by you: how the plate sits now. This can happen at any time.
        Soon after the reset SlimeVR itself says what is right. Later it may have
        turned already, but the plate usually still sits as it did before."""
        fresh = t - leg.since <= self.FRESH_S
        if leg.old is not None and not (leg.earlier and leg.kind == YAW):
            way, fit = leg.old
            m = mine @ (way @ cov @ fit.T).T
            deg = float(np.degrees(np.arctan2(m[0, 2] - m[2, 0], m[0, 0] + m[2, 2])))
            if fresh:
                rest = about_up(-deg) @ m
                leg.near.append((deg, float(np.degrees(np.arccos(np.clip((np.trace(rest) - 1) / 2, -1, 1))))))
                if len(leg.near) == leg.near.maxlen:
                    deg = float(np.median([wrap(d - deg) for d, _ in leg.near])) + deg
                    if np.median([x for _, x in leg.near]) < self.SAME_DEG and (leg.kind == YAW or abs(wrap(deg)) < self.SAME_TURN_DEG):
                        return self._found(leg, part, (about_up(deg) @ way, fit), "still lined up after your reset")
            elif leg.kind == YAW:  # (this never moves the plate)
                return self._found(leg, part, leg.old, "still lined up after your reset")
        leg.first.append((t, mine, cov))
        while leg.first and t - leg.first[0][0] > self.LEARN_S:
            leg.first.popleft()
        if len(leg.first) < self.LEARN_N or t - leg.tried < 0.5:
            return
        leg.tried = t
        pairs = [x[1:] for x in leg.first]
        deg, fit, err, unsure = how_it_sits(pairs[::max(1, len(pairs) // 150)])
        if err > self.LEARN_ERR_DEG or unsure > self.LEARN_SURE_DEG:
            return
        if not fresh and leg.old is not None and not leg.earlier \
                and np.degrees(np.arccos(np.clip((np.trace(fit @ leg.old[1].T) - 1) / 2, -1, 1))) < self.SAME_DEG:
            return self._found(leg, part, leg.old, "still lined up after your reset")
        self._found(leg, part, (about_up(deg), fit), "plate lined up" if fresh else "plate lined up, as it stands now")

    def _found(self, leg: Leg, part: int, sits: tuple, how: str) -> None:
        leg.sits, leg.old, leg.earlier = sits, None, False
        leg.first.clear()
        leg.near.clear()
        self.kept[str(part)] = [np.asarray(x).tolist() for x in sits] + [leg.cover]
        self.dirty()
        self.log(f"SlimeVR {NAMES[part]}: {how}. It is kept straight from now on.")

    def _leg(self, part: int, cover: int) -> Leg:
        leg = self.legs.get(part)
        if leg is None or leg.cover != cover:  # (a lid in place of the plate sits differently)
            new = Leg()
            new.cover = cover
            if leg is not None:
                new.since, new.kind, new.straightened = leg.since, leg.kind, leg.straightened
            leg = self.legs[part] = new
            try:
                row = self.kept[str(part)]
                way, fit = (np.array(x, float).reshape(3, 3) for x in row[:2])
                learned = row[2] if len(row) > 2 else {LEFT_THIGH: 0, RIGHT_THIGH: 1}.get(part)
                if learned == cover and np.isfinite(way).all() and np.isfinite(fit).all():
                    leg.old, leg.earlier = (tidy(way), tidy(fit)), True
            except (KeyError, TypeError, ValueError):
                pass
        return leg

    def now(self, now: float) -> dict:
        """The turns SlimeVR has right now, for the recording (only while a plate was just seen)."""
        if not any(now - x.seen < 5.0 for x in self.legs.values()):
            return {}
        return {str(p): d[-1] for p, d in list(self.link.turned.items()) if d}

    def summary(self, now: float) -> dict:
        return {NAMES[p]: (now - x.seen < 1.0, x.straightened) for p, x in self.legs.items()}

    def sight(self, cover: int, t: float, rot: np.ndarray, head: np.ndarray, now: Optional[float] = None) -> None:
        """A cover, and the headset, as SteamVR has them at time t."""
        parts = PARTS.get(cover)
        if parts is None:
            return
        part = next((p for p in parts if self.link.turned.get(p)), parts[0])
        now = time.time() if now is None else now
        leg = self._leg(part, cover)
        leg.seen = now
        if leg.since < 0:
            done = [r for r in self.link.resets if not r[2] or part in r[2]]
            leg.since = done[-1][0] if done else -1e9
        self._resets()
        mine, slime_head = self.link.at_time(part, t), self.link.at_time(HEAD, t)
        if mine is None or slime_head is None or now - leg.asked < 0.3:
            return
        # SlimeVR's room can be turned against SteamVR's: the headset is in both
        room = about_up(np.degrees(np.arctan2(*(lambda m: (m[0, 2] - m[2, 0], m[0, 0] + m[2, 2]))(slime_head @ head.T))))
        cov = room @ rot
        if leg.sits is None:
            if leg.since > 0 and t >= leg.since:
                self._learn(leg, part, t, mine, cov)
            return
        true = leg.sits[0] @ cov @ leg.sits[1].T
        m = mine @ true.T
        off = float(np.degrees(np.arctan2(m[0, 2] - m[2, 0], m[0, 0] + m[2, 2])))
        leg.off.append((t, off))
        while leg.off and t - leg.off[0][0] > self.WINDOW_S:
            leg.off.popleft()
        if len(leg.off) < self.MIN_N:
            return
        v = np.array([x[1] for x in leg.off])
        mid = v[-1] + float(np.median([wrap(x - v[-1]) for x in v]))
        self.turned[part] = round(wrap(mid), 1)
        if float(np.percentile(np.abs([wrap(x - mid) for x in v]), 80)) > self.APART_DEG or abs(wrap(mid)) < self.WORTH_DEG \
                or now - leg.asked < self.PAUSE_S:
            return
        # now, not at the moment of the picture: that is when SlimeVR will do it
        d, h = self.link.turned.get(part), self.link.turned.get(HEAD)
        if not d or not h or now - h[-1][0] > 0.1 or len(h) < 4:
            return
        ahead = looks(h[-1][1])
        speed = abs(wrap(ahead - looks(h[-4][1]))) / max(h[-1][0] - h[-4][0], 1e-3)
        if speed > self.HEAD_DEG_S or abs(wrap(heading(d[-1][1]) - mid - ahead)) > self.MEET_DEG:
            return
        if self.link.reset_yaw(part):
            leg.asked, leg.before = now, wrap(mid)
            leg.straightened += 1
            leg.off.clear()
            self.log(f"SlimeVR {NAMES[part]}: had turned {abs(leg.before):.0f} degrees away; set straight.")
