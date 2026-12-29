"""What is in the copies of the room and how they differ: names, sizes and counts,
and from where the trackers looked. No picture is opened. Writes room_look.json."""

import collections
import json
import sqlite3
import struct
from pathlib import Path

import numpy as np


def opened(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def number(folder: Path) -> int:
    con = opened(folder / "general.db")
    try:
        return int(con.execute("SELECT map_id FROM multimap_file LIMIT 1").fetchone()[0])
    finally:
        con.close()


def tables(con) -> dict:
    out = {}
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        cols = [(c[1], c[2], c[5]) for c in con.execute(f'PRAGMA table_info("{t}")')]
        out[t] = {"rows": con.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0], "cols": cols}
    return out


def pose(blob):
    """Where a view was taken from and which way it looked (in the tracker's own room, y up)."""
    if not blob or len(blob) != 28:
        return None
    x, y, z, w, *t = struct.unpack("<7f", blob)
    n = (x * x + y * y + z * z + w * w) ** 0.5
    if not 0.5 < n < 2:
        return None
    x, y, z, w = x / n, y / n, z / n, w / n
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return -r.T @ np.array(t), r[2]


def one(folder: Path) -> tuple:
    n = number(folder)
    con = opened(folder / f"map_{n}.db")
    g, k = opened(folder / "general.db"), opened(folder / f"kf_{n}.db")
    try:
        out = {"tables": {"map": tables(con), "general": tables(g), "kf": tables(k)}, "parts": {}}
        kfs = {(a, b): bad for a, b, bad in con.execute("SELECT deviceId, mnId, mbBad FROM KeyFrame_main")}
        mps = {(a, b): (bad, obs, vis, found) for a, b, bad, obs, vis, found in
               con.execute("SELECT deviceId, mnId, mbBad, nObs, mnVisible, mnFound FROM MapPoint_main")}
        kid, mid = {b for _, b in kfs}, {b for _, b in mps}
        for t in ("Map_container", "KeyFrame_container", "MapPoint_container", "Map_mat", "KeyFrame_mat", "MapPoint_mat"):
            cols = [c[1] for c in con.execute(f'PRAGMA table_info("{t}")')]
            size = [c for c in ("data_size", "type_size", "rows", "cols", "type") if c in cols]
            seen = {}
            for name, blob, *more in con.execute(f'SELECT name, data{"".join(f", {c}" for c in size)} FROM "{t}"'):
                s = seen.setdefault(name, {"n": 0, "empty": 0, "len": [], **{c: set() for c in size}, "pairs": collections.Counter()})
                s["n"] += 1
                s["empty"] += not blob
                s["len"].append(len(blob or b""))
                for c, v in zip(size, more):
                    if len(s[c]) < 6:
                        s[c].add(v)
                count = more[size.index("data_size")] if "data_size" in size else 0
                if blob and count and s["n"] <= 400:  # does it name views or points?
                    each = len(blob) // count
                    for i in range(0, min(count, 2000)):
                        for at in range(0, min(each, 48) - 15, 8):
                            pair = struct.unpack_from("<qq", blob, i * each + at)
                            s["pairs"][f"{each}@{at}"] += 1
                            s["pairs"][f"{each}@{at} view"] += pair in kfs
                            s["pairs"][f"{each}@{at} point"] += pair in mps
            out["parts"][t] = {a: {"n": s["n"], "empty": s["empty"], "len": [min(s["len"]), int(np.median(s["len"])), max(s["len"])],
                                   **{c: sorted(map(str, s[c])) for c in size}, "pairs": dict(s["pairs"])} for a, s in seen.items()}
        out["views"] = dict(collections.Counter(f"{a} {'bad' if bad else 'good'}" for (a, _), bad in kfs.items()))
        out["points"] = dict(collections.Counter(f"{a} {'bad' if v[0] else 'good'}" for (a, _), v in mps.items()))
        out["ids"] = {"view": [min(kid), max(kid)], "point": [min(mid), max(mid)]}
        # do the lists name the same devices as the rows?
        out["lists"] = {}
        whose = {"view": collections.defaultdict(set), "point": collections.defaultdict(set)}
        for x, rows in (("view", kfs), ("point", mps)):
            for d, i in rows:
                whose[x][i].add(d)
        for name, blob in con.execute("SELECT name, data FROM Map_container"):
            if name.startswith(("msp", "mlp")) and blob:
                x = "view" if "KeyFrame" in name else "point"
                c = collections.Counter()
                for i in range(0, len(blob) - 15, 16):
                    d, m = struct.unpack_from("<qq", blob, i)
                    c[f"listed as {d}, rows {sorted(whose[x].get(m, []))}"] += 1
                out["lists"][name] = dict(c.most_common(12))
        for name, step in (("mConnectedKeyFrameWeights", 24), ("mspChildrens", 16)):
            c = collections.Counter()
            for own, blob in con.execute("SELECT deviceId, data FROM KeyFrame_container WHERE name=?", (name,)):
                for i in range(0, len(blob or b"") - step + 1, step):
                    d, m = struct.unpack_from("<qq", blob, i)
                    c[f"in a view of {own}: {d}, rows {sorted(whose['view'].get(m, []))}"] += 1
            out["lists"][name] = dict(c.most_common(14))
        c = collections.Counter()
        for own, blob in con.execute("SELECT deviceId, data FROM MapPoint_container WHERE name IN ('mObservations_0','mObservations_1')"):
            for i in range(0, len(blob or b"") - 23, 24):
                d, m, n = struct.unpack_from("<qqq", blob, i)
                c[f"in a point of {own}: {d}, rows {sorted(whose['view'].get(m, []))}, place {'ok' if 0 <= n < 5000 else 'odd'}"] += 1
        out["lists"]["mObservations"] = dict(c.most_common(14))
        out["lists"]["parents"] = dict(collections.Counter(
            f"view of {a}: parent {b}, rows {sorted(whose['view'].get(m, []))}"
            for a, b, m in con.execute("SELECT deviceId, mpParent_deviceId, mpParent FROM KeyFrame_main")).most_common(14))
        out["lists"]["refs"] = dict(collections.Counter(
            f"point of {a} {'bad' if z else 'good'}: view {b}, rows {sorted(whose['view'].get(m, []))}"
            for a, z, b, m in con.execute("SELECT deviceId, mbBad, mpRefKF_deviceId, mpRefKF FROM MapPoint_main")).most_common(14))
        out["mats"] = {n: np.frombuffer(d, "<f8").tolist() for n, d in con.execute("SELECT name, data FROM Map_mat") if d and len(d) % 8 == 0}
        out["order"] = [[a, b, bad, round(float(t), 3), c] for a, b, bad, t, c in con.execute(
            "SELECT deviceId, mnId, mbBad, mTimeStamp, mnSourceState FROM KeyFrame_main ORDER BY mTimeStamp")]
        out["spots"] = [[a, int(bool(mps[(a, b)][0])), *mps[(a, b)][1:], *np.round(np.frombuffer(d, "<f4"), 2).tolist()] for a, b, d in
                        con.execute("SELECT deviceId, mnId, data FROM MapPoint_mat WHERE name='mWorldPos'") if d and len(d) == 12 and (a, b) in mps]
        out["states"] = {c: dict(collections.Counter(str(r) for r in con.execute(f"SELECT deviceId, mbBad, {c} FROM KeyFrame_main")).most_common(8))
                         for c in ("mnSourceState", "mbIsBAFixed", "mbIsFixed", "bIsAlreadyMature", "mbIsLoadFromMap", "mnCamNum")}
        out["words"] = dict(collections.Counter(str(r) for r in g.execute(
            "SELECT keyframe_device_id, cam_i, map_id, count(DISTINCT keyframe_id) FROM database GROUP BY 1, 2, 3")))
        out["pics"] = dict(collections.Counter(str(r) for r in k.execute(
            "SELECT deviceId, camId, mapId, count(DISTINCT mnId) FROM KeyFrame_pyramid GROUP BY 1, 2, 3")))
        try:
            out["main"] = {c: str(v) for c, v in zip([d[0] for d in con.execute("SELECT * FROM Map_main").description],
                                                     con.execute("SELECT * FROM Map_main").fetchone())}
            out["general"] = {t: [[str(x)[:60] if not isinstance(x, bytes) else f"{len(x)} bytes" for x in row]
                                  for row in g.execute(f"SELECT * FROM {t} LIMIT 6")] for t in ("multimap_main", "multimap_file", "multimap_container")}
        except sqlite3.Error as exc:
            out["main"] = repr(exc)
        poses = {(a, b): pose(d) for a, b, d in con.execute("SELECT deviceId, mnId, data FROM KeyFrame_container WHERE name='mTcw_0'")}
        spots = {(a, b): np.frombuffer(d, "<f4") for a, b, d in con.execute("SELECT deviceId, mnId, data FROM MapPoint_mat WHERE name='mWorldPos'")
                 if d and len(d) == 12}
        pics = set(k.execute("SELECT DISTINCT deviceId, mnId FROM KeyFrame_pyramid").fetchall())
        words = set(g.execute("SELECT DISTINCT keyframe_device_id, keyframe_id FROM database").fetchall())
        out["with pictures"], out["in the word list"] = len(pics & set(kfs)), len(words & set(kfs))
        return out, kfs, mps, poses, spots
    finally:
        for c in (con, g, k):
            c.close()


def compare(home: Path) -> dict:
    out, got = {"copies": {}}, []
    for d in sorted(x for x in home.iterdir() if (x / "room.json").is_file()):
        about, *rest = one(d)
        out["copies"][d.name] = about
        got.append((d.name, *rest))
        about["from"] = [[a, b, int(bool(rest[0][(a, b)])), *np.round(p[0], 2).tolist(), *np.round(p[1], 2).tolist()]
                         for (a, b), p in rest[2].items() if p is not None and (a, b) in rest[0]]
    out["pairs"] = []
    for i in range(len(got)):
        for j in range(i + 1, len(got)):
            (na, ka, ma, pa, sa), (nb, kb, mb, pb, sb) = got[i], got[j]
            both, pts = set(ka) & set(kb), set(sa) & set(sb)
            far = [float(np.linalg.norm(pa[k][0] - pb[k][0])) for k in both if pa.get(k) and pb.get(k)]
            off = [float(np.linalg.norm(sa[k] - sb[k])) for k in pts]
            q = lambda v: [round(1000 * float(np.percentile(v, p)), 1) for p in (50, 90, 100)] if v else None
            out["pairs"].append({"a": na, "b": nb, "views both": len(both), "only a": len(set(ka) - both), "only b": len(set(kb) - both),
                                 "good only a": sum(not ka[k] for k in set(ka) - both), "good only b": sum(not kb[k] for k in set(kb) - both),
                                 "views moved mm": q(far), "points both": len(pts), "points only a": len(set(ma) - set(mb)),
                                 "points only b": len(set(mb) - set(ma)), "points moved mm": q(off)})
    return out


def write(home: Path, to: Path) -> dict:
    out = compare(home)
    to.write_text(json.dumps(out), encoding="utf-8")
    return out
