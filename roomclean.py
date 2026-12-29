"""Finds the views in a copy of the room that were taken while a tracker was lost, and writes a
second copy without them. Decided by numbers only (where a view was taken from, how fast it moved,
which points it shares with the others): no picture is ever opened, and the copy itself is never
changed. The cleaned one lies in the folder "cleaned" inside the copy. Nothing goes to a tracker."""

import json
import os
import shutil
import sqlite3
import struct
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np

import vault

Key = Tuple[int, int]  # who made it (0 = the shared room), its number
GAP_MS = 3000.0  # views closer in time than this belong to one run
TOO_HIGH = 2.2  # m above or below the usual height: nobody's hand gets there
FAR, FAST = 5.0, 3.0  # m from every other view, at m/s over half a second or more
VERY_FAR = 15.0
LINKS = 20  # points it shares with views of other times: then its place is right
LEAST, MOST = 30, 0.4  # leave at least so many views, never take more than this part
LISTS = {"mspChildrens": 16, "mConnectedKeyFrameWeights": 24, "mvpOrderedConnectedKeyFrames": 16}  # name: bytes for each
NO = "The copy was not changed: "


def ids(blob, step: int = 16) -> List[Key]:
    """The names in a list. After the first number lie 4 bytes that mean nothing."""
    b = blob or b""
    return [(struct.unpack_from("<i", b, i)[0], struct.unpack_from("<q", b, i + 8)[0]) for i in range(0, len(b) - step + 1, step)]


def name_of(k: Key) -> bytes:
    return struct.pack("<iiq", k[0], 0, k[1])


def pose(blob) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Turn and shift from the room into the camera."""
    if not blob or len(blob) != 28:
        return None
    x, y, z, w, *t = struct.unpack("<7f", blob)
    n = (x * x + y * y + z * z + w * w) ** 0.5
    if not 0.5 < n < 2 or not np.isfinite(t).all():
        return None
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]), np.array(t)


def files(n: int) -> Tuple[str, str, str]:
    return f"map_{n}.db", "general.db", f"kf_{n}.db"


class Room:
    """The numbers of a room, without its pictures."""

    def __init__(self, folder: Path):
        self.about = vault.look(folder)  # (raises Refused if a file is damaged)
        self.number, self.folder = self.about["room"], folder
        con, g, k = (sqlite3.connect((folder / n).resolve().as_uri() + "?mode=ro", uri=True) for n in files(self.number))
        try:
            self.views = {(a, b): {"bad": bool(z), "t": float(t or 0), "parent": (pa, pb)} for a, b, z, t, pa, pb in con.execute(
                "SELECT deviceId, mnId, mbBad, mTimeStamp, mpParent_deviceId, mpParent FROM KeyFrame_main")}
            self.first = con.execute("SELECT mnInitKeyframe_deviceId, mnInitKeyframeId FROM Map_main").fetchone()
            self.points = {(a, b): {"bad": bool(z), "obs": int(n or 0), "ref": (ra, rb), "found": (int(f or 0), int(v or 0)), "seen": [], "at": None}
                           for a, b, z, n, ra, rb, f, v in con.execute(
                "SELECT deviceId, mnId, mbBad, nObs, mpRefKF_deviceId, mpRefKF, mnFound, mnVisible FROM MapPoint_main")}
            self.pose: Dict[Key, dict] = defaultdict(dict)
            self.lists: Dict[str, Dict[Key, bytes]] = {n: {} for n in LISTS}
            for a, b, n, d in con.execute("SELECT deviceId, mnId, name, data FROM KeyFrame_container WHERE name IN "
                                          "('mTcw_0','mTcw_1','mspChildrens','mConnectedKeyFrameWeights','mvpOrderedConnectedKeyFrames')"):
                if n in LISTS:
                    self.lists[n][(a, b)] = d
                else:
                    self.pose[(a, b)][int(n[-1])] = pose(d)
            for a, b, n, d in con.execute("SELECT deviceId, mnId, name, data FROM MapPoint_container WHERE name LIKE 'mObservations%'"):
                if (a, b) in self.points and d:
                    self.points[(a, b)]["seen"] += [(k, int(n[-1])) for k in ids(d, 24)]
            for a, b, d in con.execute("SELECT deviceId, mnId, data FROM MapPoint_mat WHERE name='mWorldPos'"):
                if (a, b) in self.points and d and len(d) == 12:
                    self.points[(a, b)]["at"] = np.frombuffer(d, "<f4").astype(float)
            self.map_lists = {n: ids(d) for n, d in con.execute("SELECT name, data FROM Map_container") if n.startswith(("msp", "mlp"))}
            up = con.execute("SELECT data FROM Map_mat WHERE name='IMU_INFO_gravity_C0'").fetchone()
            up = np.frombuffer(up[0], "<f8") if up and up[0] and len(up[0]) == 24 else np.zeros(3)
            size = float(np.linalg.norm(up))
            self.up = -up / size if 9.0 < size < 10.6 else None  # (it points down: checked against a recorded walk)
            self.words = set(g.execute("SELECT DISTINCT keyframe_device_id, keyframe_id FROM database WHERE map_id=?", (self.number,)).fetchall())
            self.pictures = set(k.execute("SELECT DISTINCT deviceId, mnId FROM KeyFrame_pyramid").fetchall())  # (names only)
        except (sqlite3.Error, struct.error, TypeError, ValueError, OverflowError) as exc:
            raise vault.Refused(NO + f"it looks different from the rooms known so far ({exc}).") from None
        finally:
            for c in (con, g, k):
                c.close()
        self.good = [k for k, v in self.views.items() if not v["bad"]]
        self.at = {k: -p[0][0].T @ p[0][1] for k, p in self.pose.items() if p.get(0)}

    def faults(self) -> List[str]:
        """Names that lead nowhere."""
        out, v, p = [], set(self.views), set(self.points)
        good = set(self.good)
        if not good or not good <= set(self.at):
            out.append("a view has no place")
        for n, by in self.lists.items():
            if any(not set(ids(d, LISTS[n])) <= v for k, d in by.items() if k in good):
                out.append(n)
        if any(self.views[k]["parent"][1] not in (None, -1) and self.views[k]["parent"] not in v for k in good):
            out.append("parents")
        for k, x in self.points.items():
            if not x["bad"] and (x["ref"] not in v or any(s not in v for s, _ in x["seen"])):
                out.append("points")
                break
        for n, names in self.map_lists.items():
            if not set(names) <= (v if "KeyFrame" in n else p) and "Bad" not in n:
                out.append(n)
        if not self.words <= v or not self.pictures <= v:
            out.append("pictures or words")
        # (one view can be missing in the word list, as in every copy from the tracker that made the room: it just isn't found by it)
        if not good <= self.pictures or len(good - self.words) > 3:
            out.append("a view without its picture")
        if self.first and self.first[1] is not None and tuple(self.first) not in v:
            out.append("the first view")
        return out

    def runs(self) -> List[List[Key]]:
        out: List[List[Key]] = []
        for k in sorted(self.good):
            last = out[-1][-1] if out else None
            if last and last[0] == k[0] and 0 <= self.views[k]["t"] - self.views[last]["t"] <= GAP_MS:
                out[-1].append(k)
            else:
                out.append([k])
        return out

    def in_front(self, view: Key, cam: int, at) -> Optional[bool]:
        p = self.pose[view].get(cam)
        return None if p is None or at is None else bool((p[0] @ at + p[1])[2] > 0)

    def links(self) -> Dict[Key, int]:
        """For each good view: points it shares with views of other runs, and that lie where it looks."""
        whose = {k: i for i, r in enumerate(self.runs()) for k in r}
        out: Dict[Key, int] = defaultdict(int)
        for x in self.points.values():
            by = {k for k, _ in x["seen"] if k in whose}
            if x["bad"] or len({whose[k] for k in by}) < 2:
                continue
            for k in by:
                if any(self.in_front(k, c, x["at"]) for j, c in x["seen"] if j == k):
                    out[k] += 1
        return out


def lost_views(room: Room) -> Dict[Key, str]:
    """The views that were taken while lost, each with the reason."""
    at, shared, out = room.at, room.links(), {}
    middle = np.median([at[k] for k in room.good], axis=0)
    for r in room.runs():
        own = set(r)
        others = np.array([at[k] for k in room.good if k not in own])
        fast = max((float(np.linalg.norm(at[b] - at[a])) / dt * 1000 for x, a in enumerate(r) for b in r[x + 1:]
                    if 500 <= (dt := room.views[b]["t"] - room.views[a]["t"]) <= 2000), default=0.0)
        away: Dict[Key, str] = {}
        for k in r:
            off = at[k] - middle
            high = float(off @ room.up) if room.up is not None else 0.0
            flat = float(np.linalg.norm(off - high * room.up)) if room.up is not None else float(np.linalg.norm(off))
            near = float(np.linalg.norm(others - at[k], axis=1).min()) if len(others) else 0.0
            if abs(high) > TOO_HIGH:
                away[k] = "height"
            elif shared[k] < LINKS and (flat > VERY_FAR or (near > FAR and fast > FAST)):
                away[k] = "distance"
        if away:  # it flew off: the rest of that run only counts where the room confirms it
            out.update({k: away.get(k, "flying off") for k in r if k in away or shared[k] < LINKS})
    return out


def _keep(blob, step: int, gone: Set[Key]) -> Tuple[Optional[bytes], List[int]]:
    stay = [i for i, k in enumerate(ids(blob, step)) if k not in gone]
    return b"".join(blob[i * step:(i + 1) * step] for i in stay) or None, stay


def opened(folder: Path, n: int) -> List[sqlite3.Connection]:
    return [sqlite3.connect(folder / x) for x in files(n)]


def put(con, table: str, k: Key, name: str, blob, count: int) -> None:
    con.execute(f"UPDATE {table} SET data=?, data_size=? WHERE deviceId=? AND mnId=? AND name=?", (blob or None, count, *k, name))


def new_name(con) -> None:  # a tracker skips a room it thinks it has
    con.execute("UPDATE Map_main SET uuid_=?", (str(int.from_bytes(os.urandom(8), "little") >> 1 or 1),))


def take_out(room: Room, gone: Set[Key], to: Path) -> int:
    """`to` holds a copy of the files: takes the views out. Gives how many points went with them."""
    n = room.number
    left = [k for k in room.good if k not in gone]
    m, g, p = opened(to, n)
    try:
        for t in ("KeyFrame_main", "KeyFrame_container", "KeyFrame_mat"):
            m.executemany(f"DELETE FROM {t} WHERE deviceId=? AND mnId=?", gone)
        p.executemany("DELETE FROM KeyFrame_pyramid WHERE deviceId=? AND mnId=?", gone)
        g.executemany("DELETE FROM database WHERE keyframe_device_id=? AND keyframe_id=? AND map_id=?", [(*k, n) for k in gone])

        # the other views: neighbours (three lists in step), children, parents
        for k, d in room.lists["mConnectedKeyFrameWeights"].items():
            if k not in gone and gone & set(ids(d, 24)):
                b, stay = _keep(d, 24, gone)
                put(m, "KeyFrame_container", k, "mConnectedKeyFrameWeights", b, len(stay))
        for k, d in room.lists["mvpOrderedConnectedKeyFrames"].items():
            if k not in gone and gone & set(ids(d)):
                b, stay = _keep(d, 16, gone)
                (w,), = m.execute("SELECT data FROM KeyFrame_container WHERE deviceId=? AND mnId=? AND name='mvOrderedWeights'", k)
                if len(w or b"") != len(d) // 4:
                    raise vault.Refused(NO + "two lists in it don't belong together.")
                put(m, "KeyFrame_container", k, "mvpOrderedConnectedKeyFrames", b, len(stay))
                put(m, "KeyFrame_container", k, "mvOrderedWeights", b"".join(w[4 * i:4 * i + 4] for i in stay), len(stay))
        children = {k: _keep(d, 16, gone)[0] or b"" for k, d in room.lists["mspChildrens"].items() if k not in gone}
        changed = {k for k, d in room.lists["mspChildrens"].items() if k not in gone and gone & set(ids(d))}
        parent = {k: room.views[k]["parent"] for k in left}

        def above(k):
            out = set()
            while k in parent and k not in out:
                out.add(k)
                k = parent[k]
            return out

        for k in left:
            if parent[k] in gone:
                near = [x for x in ids(room.lists["mvpOrderedConnectedKeyFrames"].get(k)) if x in parent]
                near += sorted(left, key=lambda x: float(np.linalg.norm(room.at[x] - room.at[k])))
                parent[k] = next((x for x in near if x != k and k not in above(x)), None)
                if parent[k] is None:
                    raise vault.Refused(NO + "the views left don't hang together.")
                m.execute("UPDATE KeyFrame_main SET mpParent_deviceId=?, mpParent=? WHERE deviceId=? AND mnId=?", (*parent[k], *k))
                children[parent[k]] = children.get(parent[k], b"") + name_of(k)
                changed.add(parent[k])
        for k in changed:
            put(m, "KeyFrame_container", k, "mspChildrens", children[k], len(children[k]) // 16)

        # the points: those with too few views left are set aside the way the tracker does it
        dropped = []
        for k, x in room.points.items():
            if x["bad"] or not (x["ref"] in gone or any(s in gone for s, _ in x["seen"])):
                continue
            stay = [(s, c) for s, c in x["seen"] if s not in gone]
            behind = sum(room.in_front(s, c, x["at"]) is False for s, c in stay)
            weak = len(stay) <= 2 or 2 * behind > len(stay)
            for name, d in m.execute("SELECT name, data FROM MapPoint_container WHERE deviceId=? AND mnId=? AND name LIKE 'mObservations%'", k).fetchall():
                if d:
                    b, kept = (None, []) if weak else _keep(d, 24, gone)
                    put(m, "MapPoint_container", k, name, b, len(kept))
            if weak:
                dropped.append(k)
                m.execute("UPDATE MapPoint_main SET mbBad=1, nObs=0, mpRefKF=-1, mpRefKF_deviceId=-1 WHERE deviceId=? AND mnId=?", k)
            else:
                ref = x["ref"] if x["ref"] not in gone else stay[0][0]
                m.execute("UPDATE MapPoint_main SET nObs=?, mpRefKF_deviceId=?, mpRefKF=? WHERE deviceId=? AND mnId=?",
                          (max(len(stay), x["obs"] - (len(x["seen"]) - len(stay))), *ref, *k))
        for a, b_, name, d in m.execute("SELECT deviceId, mnId, name, data FROM Map_container").fetchall():
            if "KeyFrames" in name and gone & set(ids(d)):
                b, stay = _keep(d, 16, gone)
                put(m, "Map_container", (a, b_), name, b, len(stay))
            elif name == "mlpBadMapPoints" and dropped:
                b = (d or b"") + b"".join(map(name_of, dropped))
                put(m, "Map_container", (a, b_), name, b, len(b) // 16)
        new_name(m)
        for con in (m, g, p):
            con.commit()
            con.execute("VACUUM")  # (so the pictures are really gone from the file)
        return len(dropped)
    except (sqlite3.Error, struct.error, TypeError, ValueError, KeyError) as exc:
        raise vault.Refused(NO + f"it looks different from the rooms known so far ({exc}).") from None
    finally:
        for con in (m, g, p):
            con.close()


def beside(folder: Path, number: int, to: Path) -> None:
    """The files of a room into a new, empty folder."""
    shutil.rmtree(to, ignore_errors=True)
    to.mkdir(parents=True)
    for x in (*files(number), "gravity_info"):
        if (folder / x).is_file():
            shutil.copyfile(folder / x, to / x)


def clean(folder: Path, log: Callable = lambda t: None) -> dict:
    """Looks through the copy in `folder`. {"good", "bad", "cleaned", "text"}; the text is for the person."""
    try:
        out = _clean(folder)
    except vault.Refused as exc:
        out = {"good": None, "bad": None, "cleaned": False, "text": str(exc)}
    log(f"Room copy: {out}")
    try:
        path = folder / "room.json"
        when, about = path.stat(), json.loads(path.read_text())
        about["checked"] = out
        path.write_text(json.dumps(about, indent=1))
        os.utime(path, ns=(when.st_atime_ns, when.st_mtime_ns))
    except (OSError, ValueError):
        pass
    return out


def _clean(folder: Path) -> dict:
    room = Room(folder)
    wrong = room.faults()
    if wrong:
        raise vault.Refused(NO + f"something in it doesn't fit together ({', '.join(wrong)}).")
    gone = lost_views(room)
    good, why = len(room.good) - len(gone), {x: list(gone.values()).count(x) for x in sorted(set(gone.values()))}
    out = {"good": good, "bad": len(gone), "why": why, "cleaned": False}
    if not gone:
        return {**out, "text": f"All {good} views are good."}
    found = f"{good} views are good, {len(gone)} are bad (taken while a tracker was lost)."
    too_much = {**out, "text": found + " That is too much to repair. A new room sweep is better."}
    if len(gone) > MOST * len(room.good) or good < LEAST or tuple(room.first or ()) in gone:
        return too_much
    part, to = folder / "cleaned.part", folder / "cleaned"
    try:
        beside(folder, room.number, part)
        dropped = take_out(room, set(gone), part)
        new = Room(part)
        if new.faults() or lost_views(new) or new.about["views"] != good:
            raise vault.Refused(NO + "the result didn't pass its check.")
        if dropped > MOST * sum(not x["bad"] for x in room.points.values()):
            return too_much
        (part / "room.json").write_text(json.dumps(new.about, indent=1))
        shutil.rmtree(to, ignore_errors=True)
        part.rename(to)
    finally:
        shutil.rmtree(part, ignore_errors=True)
    return {**out, "cleaned": True, "points": new.about["points"], "points dropped": dropped,
            "text": found + " A cleaned copy without them lies beside it."}


def best(folder: Path) -> Path:
    """The cleaned one if there is one."""
    return folder / "cleaned" if (folder / "cleaned" / "room.json").is_file() else folder


def copies(home: Path) -> List[Path]:
    return sorted(d for d in home.iterdir() if (d / "room.json").is_file() and d.name != "merged") if home.is_dir() else []


def unchecked(home: Path, log: Callable = lambda t: None) -> None:
    """The copies made before this check existed."""
    for d in copies(home):
        about = json.loads((d / "room.json").read_text()).get("checked")
        if not about or about.get("good") is None:  # (one that was refused is tried again)
            clean(d, log)
