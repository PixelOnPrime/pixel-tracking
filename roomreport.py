"""How good a copy of the room is, in plain words and numbers. No picture is opened.

Where in the room: the sweep keeps where the tracker was carried and when it lay in bed
(sweep_path.json). The copy counts from another point and in another direction; the two are
lined up by when and where its views were taken."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

import roomclean
import vault

CELL = 1.0  # m, squares of the floor
NEAR = 1.0  # m around the bed
WAYS = 8  # directions, seen from above
FEW, WEAK = 3, 60  # views in a square; points a view should see (real trackers got lost with 22 to 41, and were steady with 83 and more)
SIDES = ("ahead", "ahead right", "right", "behind right", "behind", "behind left", "left", "ahead left")


def _flat(up: np.ndarray):
    """Two directions along the floor."""
    a = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.8 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    return a, np.cross(up, a)


def line_up(room: roomclean.Room, path: List[list]) -> Optional[dict]:
    """path: [seconds, x, y, z (up is y), in bed] -> how a place of the walk is found in the copy, or None."""
    if room.up is None or len(path) < 20:
        return None
    p = np.array([q[:4] for q in path], float)
    p = p[np.argsort(p[:, 0])]
    keys = [k for k in sorted(room.good) if room.views[k]["t"] > 0]
    a, b = _flat(room.up)
    v = np.array([[room.views[k]["t"] / 1000, room.at[k] @ a, room.at[k] @ room.up, room.at[k] @ b] for k in keys])
    if len(v) < 12:
        return None
    best = None

    def at(off):
        t = v[:, 0] + off
        i = np.clip(np.searchsorted(p[:, 0], t), 1, len(p) - 1)
        ok = (p[i, 0] - p[i - 1, 0] < 1.5) & (t >= p[i - 1, 0]) & (t <= p[i, 0])
        if ok.sum() < 12:
            return None
        f = ((t - p[i - 1, 0]) / np.maximum(1e-6, p[i, 0] - p[i - 1, 0]))[ok, None]
        q = p[i - 1, 1:][ok] * (1 - f) + p[i, 1:][ok] * f
        w = v[ok, 1:]
        if np.ptp(w, axis=0).max() < 0.8:
            return None
        mq, mw = np.median(q, axis=0), np.median(w, axis=0)
        x, y = (w - mw)[:, [0, 2]], (q - mq)[:, [0, 2]]
        out = None
        for s in (1, -1):  # (which way round the second direction runs isn't known beforehand)
            z, c = (x * [1, s]) @ [1, 1j], y @ [1, 1j]
            turn = (np.conj(z) * c).sum()
            turn /= abs(turn) + 1e-12
            shift = np.median((c - z * turn).real) + 1j * np.median((c - z * turn).imag)
            e = float(np.median(np.hypot(np.abs(c - z * turn - shift), (q - mq - w + mw)[:, 1])))
            if out is None or e < out["miss"]:
                out = {"miss": e, "n": int(ok.sum()), "s": s, "turn": turn, "shift": shift, "mq": mq, "mw": mw, "off": float(off)}
        return out

    span = np.arange(p[0, 0] - v[-1, 0], p[-1, 0] - v[0, 0], 0.5)
    for off in span if len(span) < 40_000 else ():
        got = at(off)
        if got and (best is None or got["miss"] / math.sqrt(got["n"]) < best["miss"] / math.sqrt(best["n"])):
            best = got
    for off in np.arange(-0.6, 0.61, 0.05) + best["off"] if best else ():
        got = at(off)
        if got and got["n"] >= best["n"] and got["miss"] < best["miss"]:
            best = got
    if best is None or best["miss"] > 0.12 or best["n"] < 0.4 * len(v):
        return None
    best.update(a=a, b=b, up=room.up)
    return best


def into_copy(fit: dict, place) -> np.ndarray:
    """A place of the walk, in the copy's own numbers."""
    q = np.asarray(place, float) - fit["mq"]
    z = ((q[0] + 1j * q[2]) - fit["shift"]) / fit["turn"]
    w = np.array([z.real, q[1], z.imag * fit["s"]]) + fit["mw"]
    return w[0] * fit["a"] + w[1] * fit["up"] + w[2] * fit["b"]


def ways(room: roomclean.Room, keys) -> Counter:
    """(direction from above or None when steep, "up" / "level" / "down") of everything the cameras looked at."""
    up = room.up
    a, b = _flat(up)
    out: Counter = Counter()
    used = defaultdict(set)
    for x in room.points.values():
        for k, c in x["seen"]:
            used[k].add(c)
    for k in keys:
        for c in used.get(k, ()):
            p = room.pose[k].get(c)
            if p is None:
                continue
            z = p[0][2]
            high = float(z @ up)
            level = "up" if high > 0.4 else "down" if high < -0.4 else "level"
            side = None if abs(high) > 0.85 else int(round(math.atan2(z @ b, z @ a) / (2 * math.pi) * WAYS)) % WAYS
            out[(side, level)] += 1
    return out


def report(folder: Path, before: Optional[Path] = None, path: Optional[List[list]] = None) -> dict:
    """Everything about one copy; "lines" is the text."""
    room = roomclean.Room(folder)
    wrong = room.faults()
    if wrong:
        raise vault.Refused(f"Something in this copy doesn't fit together ({', '.join(wrong)}).")
    if room.up is None:
        raise vault.Refused("This copy doesn't say which way is up.")
    lost = roomclean.lost_views(room)
    keys = [k for k in room.good if k not in lost]
    pts = [x for x in room.points.values() if not x["bad"]]
    a, b = _flat(room.up)
    flat = np.array([[room.at[k] @ a, room.at[k] @ b] for k in keys])
    high = np.array([room.at[k] @ room.up for k in keys])
    sees = Counter(k for x in pts for k in {k for k, _ in x["seen"]})
    per = np.array([sees[k] for k in keys])
    out = {"views": {"good": len(keys), "bad": len(lost), "from the scan": sum(room.views[k]["t"] <= _scan_end(room) for k in keys)},
           "points": {"good": len(pts), "seen from 5 places or more": sum(len({k for k, _ in x["seen"]}) >= 5 for x in pts)},
           "links": {"points in a view, usually": int(np.median(per)), "weak views": int((per < WEAK).sum())}}
    lines = [f"{len(keys)} good views, {len(lost)} bad ones. {len(pts)} points."]

    # the floor in squares, and heights
    middle = np.median(flat, axis=0)
    cells: Dict[tuple, list] = defaultdict(list)
    for i, f in enumerate(np.floor((flat - middle) / CELL + 0.5).astype(int)):
        cells[tuple(int(x) for x in f)].append(i)
    out["squares"] = [{"at": list(c), "views": len(i), "directions": len({s for s, _ in ways(room, [keys[j] for j in i]) if s is not None}),
                       "low": int((high[i] < np.median(high) - 0.35).sum()), "high": int((high[i] > np.median(high) + 0.35).sum())}
                      for c, i in sorted(cells.items())]
    thin = [s for s in out["squares"] if s["views"] < FEW]
    out["size m"] = [round(float(x), 1) for x in (*np.ptp(flat, axis=0), np.ptp(high))]
    lines.append(f"The views cover {len(cells)} square meters of floor and {out['size m'][2]} m of height. {len(thin)} of the squares have fewer than {FEW} views.")

    # directions
    w = ways(room, keys)
    sides, levels = Counter(), Counter()
    for (s, l), n in w.items():
        levels[l] += n
        if s is not None:
            sides[s] += n
    out["directions"] = [sides.get(i, 0) for i in range(WAYS)]
    out["up, level, down"] = [levels.get(x, 0) for x in ("up", "level", "down")]
    usual = np.median(out["directions"])
    out["weak directions"] = [i for i, n in enumerate(out["directions"]) if n < max(FEW, 0.35 * usual)]
    total = max(1, sum(levels.values()))
    first = room.pose.get(tuple(room.first or ()), {}).get(0)
    ahead = int(round(math.atan2(first[0][2] @ b, first[0][2] @ a) / (2 * math.pi) * WAYS)) % WAYS if first else 0
    out["weak sides"] = [SIDES[(i - ahead) % WAYS] for i in out["weak directions"]]
    if out["weak sides"]:
        lines.append(f"Few views look {', '.join(out['weak sides'])} (seen from where the scan started).")
    lines.append(f"{round(100 * levels['up'] / total)}% look up, {round(100 * levels['down'] / total)}% look down.")
    lines.append(f"A view usually sees {out['links']['points in a view, usually']} points; {out['links']['weak views']} views see fewer than {WEAK}.")

    # the bed
    fit = line_up(room, path) if path else None
    lying = [q[1:4] for q in path or () if len(q) > 4 and q[4]]
    out["bed"] = None
    if fit and lying:
        bed = into_copy(fit, np.median(np.array(lying, float), axis=0))
        near = [k for k in keys if np.linalg.norm(room.at[k] - bed) < NEAR]
        bw = ways(room, near)
        out["bed"] = {"views": len(near), "directions": len({s for s, _ in bw if s is not None}), "up": sum(n for (_, l), n in bw.items() if l == "up"),
                      "usual points": int(np.median([sees[k] for k in near])) if near else 0, "fits to mm": round(1000 * fit["miss"])}
        x = out["bed"]
        lines.append(f"At the bed: {x['views']} good views in {x['directions']} of {WAYS} directions, {x['up']} of them look up.")
    elif path:
        lines.append("The bed can't be found in this copy (it doesn't fit to the last sweep).")

    if before is not None:
        out["since"] = _since(room, keys, before)
        lines.append(out["since"]["text"])
    out["lines"] = lines
    return out


def _scan_end(room) -> float:
    """The scan is the first stretch without a pause of 5 minutes."""
    t = sorted(room.views[k]["t"] for k in room.good if k[0] == (room.first or (0,))[0])
    for x, y in zip(t, t[1:]):
        if y - x > 300_000:
            return x
    return t[-1] if t else 0.0


def same_scan(a: roomclean.Room, b: roomclean.Room) -> bool:
    if a.number != b.number or a.about["made"] != b.about["made"] or a.first != b.first:
        return False
    both = [k for k in set(a.good) & set(b.good) if k[0] == a.first[0]]
    return len(both) >= 10 and float(np.median([np.linalg.norm(a.at[k] - b.at[k]) for k in both])) < 0.05


def _since(room, keys, before: Path) -> dict:
    try:
        old = roomclean.Room(before)
    except vault.Refused:
        return {"text": "The copy before this one can't be read."}
    if not same_scan(room, old):
        return {"text": "The copy before this one is of another scan."}
    lost = roomclean.lost_views(old)
    was = set(old.good) - set(lost)
    new, gone = set(keys) - was, was - set(keys)
    moved = [1000 * float(np.linalg.norm(room.points[k]["at"] - x["at"])) for k, x in old.points.items()
             if not x["bad"] and k in room.points and not room.points[k]["bad"] and x["at"] is not None and room.points[k]["at"] is not None]
    return {"new": len(new), "gone": len(gone), "bad before": len(lost), "points moved mm": [round(float(np.percentile(moved, p))) for p in (50, 90)] if moved else None,
            "text": f"Since the copy before: {len(new)} new good views, {len(gone)} gone" + (f"; points moved {round(float(np.median(moved)))} mm." if moved else ".")}


def write(home: Path, to: Path, path_file: Path) -> dict:
    """All copies (and their cleaned ones) into one file; the copies stay where they are."""
    try:
        walk = json.loads(path_file.read_text())["path"]
    except (OSError, ValueError, KeyError, TypeError):
        walk = None
    out, last = {}, None
    for d in roomclean.copies(home):
        for x in [d] + ([d / "cleaned"] if (d / "cleaned" / "room.json").is_file() else []):
            name = d.name + (" cleaned" if x != d else "")
            try:
                out[name] = report(x, last if x == d else d, walk)
            except vault.Refused as exc:
                out[name] = {"lines": [str(exc)]}
        last = d
    to.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
