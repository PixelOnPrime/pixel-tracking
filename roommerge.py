"""One room out of several copies of the same scan: what each tracker learned on its own is put together.
Only good views (roomclean), only where the shared points agree, and no bigger than what a tracker
makes itself. The copies are never changed; the result is a new folder. Nothing goes to a tracker."""

import json
import shutil
import sqlite3
import struct
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np

import roomclean as rc
import roomreport
import vault
from roomclean import Key, ids, name_of, put

VIEWS, POINTS = 160, 1500  # real trackers keep 101 to 144 views and 830 to 1320 points
AGREE_M, AGREE_PART = 0.05, 0.03  # a shared point may lie so far apart in two copies (and so much more with its distance)
NEW_M, NEW_DEG = 0.25, 20.0  # a view from the same place in the same direction brings nothing
FULL = "This copy has another layout than the others."


def _columns(con, table: str) -> List[str]:
    return [c[1] for c in con.execute(f'PRAGMA table_info("{table}")')]


def _rows(src, dst, table: str, k: Key, to: Key, names=("deviceId", "mnId")) -> None:
    cols = _columns(src, table)
    if cols != _columns(dst, table) or not cols:
        raise vault.Refused(FULL)
    a, b = cols.index(names[0]), cols.index(names[1])
    rows = [list(r) for r in src.execute(f"SELECT * FROM {table} WHERE {names[0]}=? AND {names[1]}=?", k)]
    for r in rows:
        r[a], r[b] = to
    dst.executemany(f"INSERT INTO {table} VALUES({','.join('?' * len(cols))})", rows)


def _agree(base: rc.Room, other: rc.Room) -> Dict[Key, bool]:
    """Points both copies know: do they lie at the same place?"""
    middle = np.median([base.at[k] for k in base.good], axis=0)
    out = {}
    for k, x in other.points.items():
        y = base.points.get(k)
        if y and not x["bad"] and not y["bad"] and x["at"] is not None and y["at"] is not None:
            out[k] = float(np.linalg.norm(x["at"] - y["at"])) <= AGREE_M + AGREE_PART * float(np.linalg.norm(y["at"] - middle))
    return out


def _worth(base: rc.Room, taken: List[tuple], room: rc.Room, k: Key) -> bool:
    z = room.pose[k][0][0][2]
    return not any(np.linalg.norm(room.at[k] - at) < NEW_M and z @ d > np.cos(np.radians(NEW_DEG)) for at, d in taken)


def merge(folders: List[Path], to: Path, log: Callable = lambda t: None, views: int = VIEWS, points: int = POINTS) -> dict:
    """The first one that is good gives the frame; from the others come views from places it doesn't know."""
    rooms = []
    for f in folders:
        r = rc.Room(f)
        if r.faults():
            raise vault.Refused(f"{f.name}: something in it doesn't fit together.")
        if rc.lost_views(r):
            raise vault.Refused(f"{f.name}: it still has bad views in it.")
        rooms.append(r)
    if not rooms:
        raise vault.Refused("There is no copy.")
    # the scan that most copies are of, and of that the copy that knows most
    base = max(rooms, key=lambda r: (sum(roomreport.same_scan(r, o) for o in rooms), len(r.good), sum(not x["bad"] for x in r.points.values())))
    used, skipped, added, new_points = 1, {}, 0, 0
    part = to.with_name(to.name + ".part")
    try:
        rc.beside(base.folder, base.number, part)
        for other in [r for r in rooms if r is not base]:
            if not roomreport.same_scan(base, other):
                skipped[other.folder.name] = "another scan"
                continue
            same = _agree(base, other)
            if len(same) < 50 or sum(same.values()) < 0.8 * len(same):
                skipped[other.folder.name] = "its points lie elsewhere"
                continue
            now = rc.Room(part)
            got = _bring(now, other, same, part, views, points)
            used, added, new_points = used + 1, added + got[0], new_points + got[1]
        con = rc.opened(part, base.number)
        try:
            if added:
                rc.new_name(con[0])
            for c in con:
                c.commit()
        finally:
            for c in con:
                c.close()
        new = rc.Room(part)
        if new.faults() or rc.lost_views(new) or len(new.good) != len(base.good) + added:
            raise vault.Refused(f"The result didn't pass its check ({', '.join(new.faults())}).")
        (part / "room.json").write_text(json.dumps({**new.about, "from": [r.folder.name for r in rooms]}, indent=1))
        shutil.rmtree(to, ignore_errors=True)
        part.rename(to)
    except (sqlite3.Error, struct.error, TypeError, ValueError, KeyError) as exc:
        raise vault.Refused(f"The copies can't be put together ({exc}).") from None
    finally:
        shutil.rmtree(part, ignore_errors=True)
    out = {"used": used, "skipped": skipped, "views": len(new.good), "added": added, "points": new.about["points"], "points added": new_points,
           "text": f"{used} of {len(rooms)} copies put together: {len(new.good)} views, {added} of them new."}
    log(f"Room merge: {out}")
    return out


def _bring(base: rc.Room, other: rc.Room, same: Dict[Key, bool], to: Path, most_views: int, most_points: int):
    linked = other.links()
    ok = {k for k, x in same.items() if x}
    # what a new view shares with the base by points that agree
    ties: Dict[Key, int] = {}
    for p in ok:
        for k in {k for k, _ in other.points[p]["seen"]}:
            ties[k] = ties.get(k, 0) + 1
    known = {(k, base.views[k]["t"]) for k in base.good}
    wanted = [k for k in other.good if (k, other.views[k]["t"]) not in known and ties.get(k, 0) >= rc.LINKS]
    wanted.sort(key=lambda k: (-linked[k], k))
    taken = [(base.at[k], base.pose[k][0][0][2]) for k in base.good]
    chosen: List[Key] = []
    for k in wanted:
        if len(base.good) + len(chosen) >= most_views:
            break
        if _worth(base, taken, other, k):
            chosen.append(k)
            taken.append((other.at[k], other.pose[k][0][0][2]))
    if not chosen:
        return 0, 0

    # numbers: two trackers may have given the same one to different things
    n = base.number
    free_v = max(k[1] for k in list(base.views) + list(other.views)) + 1
    free_p = max(k[1] for k in list(base.points) + list(other.points)) + 1
    view: Dict[Key, Key] = {k: k for k in other.views if (k, other.views[k]["t"]) in {(a, base.views[a]["t"]) for a in base.views}}
    for k in chosen:
        if k in base.views:
            view[k], free_v = (k[0], free_v), free_v + 1
        else:
            view[k] = k
    present = {a for a, b in view.items()}  # views of the other copy that will be there

    # points: those both know get the new views; new ones come along if enough of their views do
    fresh = []
    for p, x in other.points.items():
        if x["bad"] or x["at"] is None or p in same or not any(k in chosen for k, _ in x["seen"]):
            continue
        shared_id = p in base.points
        if shared_id and p[0] == (base.first or (0,))[0]:
            continue  # the scan's own point that is bad or gone here
        stay = [(k, c) for k, c in x["seen"] if k in present]
        if len(stay) > 2:
            fresh.append((-len(stay), p, stay))
    fresh.sort()
    room_left = max(0, most_points - sum(not x["bad"] for x in base.points.values()))
    fresh = fresh[:room_left]
    point: Dict[Key, Key] = {}
    for _, p, _ in fresh:
        if p in base.points:
            point[p], free_p = (p[0], free_p), free_p + 1
        else:
            point[p] = p

    ms, gs, ps = (sqlite3.connect((other.folder / x).resolve().as_uri() + "?mode=ro", uri=True) for x in rc.files(n))
    m, g, p_ = rc.opened(to, n)
    try:
        for k in chosen:
            for t in ("KeyFrame_main", "KeyFrame_container", "KeyFrame_mat"):
                _rows(ms, m, t, k, view[k])
            _rows(ps, p_, "KeyFrame_pyramid", k, view[k])
            _rows(gs, g, "database", k, view[k], ("keyframe_device_id", "keyframe_id"))

        def again(blob, step):  # a list of the other copy, with only what is there, by its new names
            keep = [i for i, k in enumerate(ids(blob, step)) if k in present]
            return [(view[ids(blob[i * step:(i + 1) * step], step)[0]], blob[i * step + 16:(i + 1) * step]) for i in keep]

        # neighbours: both ways, the strongest first
        near: Dict[Key, Dict[Key, int]] = {}
        for k in base.views:
            d = base.lists["mConnectedKeyFrameWeights"].get(k) or b""
            near[k] = {x: struct.unpack_from("<i", d, 24 * i + 16)[0] for i, x in enumerate(ids(d, 24))}
        touched = set()
        for k in chosen:
            near[view[k]] = {x: struct.unpack_from("<i", tail)[0] for x, tail in again(other.lists["mConnectedKeyFrameWeights"].get(k) or b"", 24)}
            touched.add(view[k])
        for k in chosen:
            for x, w in list(near[view[k]].items()):
                near[x][view[k]] = w
                touched.add(x)
        for k in touched:
            order = sorted(near[k], key=lambda x: (-near[k][x], x))
            put(m, "KeyFrame_container", k, "mConnectedKeyFrameWeights",
                b"".join(name_of(x) + struct.pack("<ii", near[k][x], 0) for x in sorted(near[k])), len(order))
            put(m, "KeyFrame_container", k, "mvpOrderedConnectedKeyFrames", b"".join(map(name_of, order)), len(order))
            put(m, "KeyFrame_container", k, "mvOrderedWeights", struct.pack(f"<{len(order)}i", *(near[k][x] for x in order)), len(order))

        # parents: one that was there already, or its strongest neighbour among those
        settled = set(base.good)
        children = {k: base.lists["mspChildrens"].get(k) or b"" for k in base.views}
        left = [view[k] for k in chosen]
        while left:
            k = max(left, key=lambda k: max((w for x, w in near[k].items() if x in settled), default=-1))
            best = max((x for x in near[k] if x in settled), key=lambda x: (near[k][x], x), default=None)
            if best is None:
                here = next(o for o in chosen if view[o] == k)
                best = min(base.good, key=lambda x: float(np.linalg.norm(base.at[x] - other.at[here])))
            m.execute("UPDATE KeyFrame_main SET mpParent_deviceId=?, mpParent=? WHERE deviceId=? AND mnId=?", (*best, *k))
            children[best] = children.get(best, b"") + name_of(k)
            children.setdefault(k, b"")
            settled.add(k)
            left.remove(k)
        for k, d in children.items():
            if d != (base.lists["mspChildrens"].get(k) or b"") or k not in base.views:
                put(m, "KeyFrame_container", k, "mspChildrens", d, len(d) // 16)

        def entries(q, only):  # {list: bytes} of what the given views see of a point of the other copy
            out = {}
            for name, d in ms.execute("SELECT name, data FROM MapPoint_container WHERE deviceId=? AND mnId=? AND name LIKE 'mObservations%'", q):
                got = b"".join(name_of(view[k]) + d[24 * i + 16:24 * i + 24] for i, k in enumerate(ids(d, 24)) if k in only)
                out[name] = got
            return out

        bringing = set(chosen)
        for q in ok:
            more = entries(q, bringing)
            count = sum(map(len, more.values())) // 24
            if not count:
                continue
            for name, d in more.items():
                if d:
                    (was,), = m.execute("SELECT data FROM MapPoint_container WHERE deviceId=? AND mnId=? AND name=?", (*q, name))
                    put(m, "MapPoint_container", q, name, (was or b"") + d, (len(was or b"") + len(d)) // 24)
            m.execute("UPDATE MapPoint_main SET nObs=nObs+?, mnFound=mnFound+?, mnVisible=mnVisible+? WHERE deviceId=? AND mnId=?", (count, count, count, *q))
        for _, q, stay in fresh:
            for t in ("MapPoint_main", "MapPoint_container", "MapPoint_mat"):
                _rows(ms, m, t, q, point[q])
            for name, d in entries(q, present).items():
                put(m, "MapPoint_container", point[q], name, d, len(d) // 24)
            ref = other.points[q]["ref"]
            ref = view[ref] if ref in present else view[stay[0][0]]
            m.execute("UPDATE MapPoint_main SET nObs=?, mpRefKF_deviceId=?, mpRefKF=? WHERE deviceId=? AND mnId=?", (len(stay), *ref, *point[q]))
        for a, b, name, d in m.execute("SELECT deviceId, mnId, name, data FROM Map_container").fetchall():
            more = {"mspKeyFrames": [view[k] for k in chosen], "mspMapPoints": [point[q] for _, q, _ in fresh]}.get(name)
            if more:
                d = (d or b"") + b"".join(map(name_of, more))
                put(m, "Map_container", (a, b), name, d, len(d) // 16)
        # the numbers the tracker will give next
        for con, table, col, top in ((m, "KeyFrame_main", "nextId", free_v), (m, "MapPoint_main", "nNextId", free_p), (g, "multimap_main", "MFrame_g_next_id_", free_v)):
            if col in _columns(con, table):
                con.execute(f"UPDATE {table} SET {col}=? WHERE {col}<?", (top, top))
        for con in (m, g, p_):
            con.commit()
        return len(chosen), len(fresh)
    finally:
        for con in (ms, gs, ps, m, g, p_):
            con.close()


def newest(home: Path) -> List[Path]:
    """The last copy of each tracker, the cleaned one where there is one, and only those that passed the check."""
    last: Dict[str, Path] = {}
    for d in rc.copies(home):
        try:
            checked = json.loads((d / "room.json").read_text()).get("checked") or {}
        except (OSError, ValueError):
            continue
        if checked.get("cleaned") or checked.get("bad") == 0:
            last[d.name.split(" ", 2)[-1]] = d
    return [rc.best(d) for d in last.values()]
