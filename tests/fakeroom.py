"""A made-up room in the trackers' own file format (the tables, names and list layouts of a real copy,
which were read as counts and numbers). No picture: random bytes stand where they would be."""
import os
import sqlite3
import struct

import numpy as np

W, D, H = 6.0, 5.0, 2.5  # the room, metres (z up here; turned into a tracker's own frame below)
TILT = np.linalg.qr(np.array([[0.30, 0.9, 0.1], [0.72, -0.2, 0.6], [-0.62, 0.1, 0.8]]))[0]
if np.linalg.det(TILT) < 0:
    TILT[:, 0] *= -1  # columns: where the room's x, y, z lie in the tracker's frame
JUNK = lambda: os.urandom(4)  # the 4 bytes that mean nothing


def quat(r):
    w = np.sqrt(max(1e-12, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    if w > 0.05:
        return np.array([(r[2, 1] - r[1, 2]) / 4 / w, (r[0, 2] - r[2, 0]) / 4 / w, (r[1, 0] - r[0, 1]) / 4 / w, w])
    vals, vecs = np.linalg.eigh(np.array([[r[0, 0] - r[1, 1] - r[2, 2], r[0, 1] + r[1, 0], r[0, 2] + r[2, 0], r[2, 1] - r[1, 2]],
                                          [r[0, 1] + r[1, 0], r[1, 1] - r[0, 0] - r[2, 2], r[1, 2] + r[2, 1], r[0, 2] - r[2, 0]],
                                          [r[0, 2] + r[2, 0], r[1, 2] + r[2, 1], r[2, 2] - r[0, 0] - r[1, 1], r[1, 0] - r[0, 1]],
                                          [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], r[0, 0] + r[1, 1] + r[2, 2]]]))
    return vecs[:, -1]


def looking(yaw, pitch):
    """Camera turn (room -> camera) that looks that way."""
    z = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def scan(start_ms=29_000.0):
    """The room scan: a low and a standing round in the middle of the room, in several runs."""
    out, t, i = [], start_ms, 2
    for h in (0.5, 1.3):
        for wall in range(4):
            for k in range(8):
                a = wall * np.pi / 2 + (k - 3.5) * 0.2
                out.append(((0, i), t, np.array([3.0 + 0.35 * np.cos(a), 2.5 + 0.35 * np.sin(a), h + 0.03 * k]), a, (k % 4 - 1) * 0.3))
                t, i = t + 400, i + 11
            t, i = t + 5000, i + 120
    return out


def stay(dev, first, start_ms, at, n=10, spread=0.35, seed=1, up=0.3):
    """Views added while playing at one place."""
    r = np.random.default_rng(seed)
    return [((dev, first + 7 * k), start_ms + 5000 * k, np.array(at) + r.uniform(-spread, spread, 3) * [1, 1, 0.4], k * 2.4 + seed, up + r.uniform(-0.3, 0.3))
            for k in range(n)]


def flight(dev, first, start_ms, at, n=39, speed=1.0, seconds=6.0, way=(0.75, 0.45, 0.35), away=2.0):
    """A tracker that lost its place: slowly at first, then off in a straight line."""
    way = np.array(way) / np.linalg.norm(way)
    return [((dev, first + k), start_ms + 1000 * seconds * k / n, np.array(at) + way * speed * (seconds * k / n) ** away * 0.6, 0.4 + 0.01 * k, 0.1)
            for k in range(n)]


def build(folder, more=(), lost=(), seed=7, uuid=9035609846785561046, number=3, loaded=False, pictures=60, wrong_by=0.0, scan_views=None):
    """`more`: views that see the room, `lost`: views that only see things that aren't there."""
    folder.mkdir(parents=True)
    r = np.random.default_rng(seed)
    n = 900
    wall = r.integers(0, 6, n)
    world = r.uniform(0, 1, (n, 3)) * [W, D, H]
    for k, (axis, v) in enumerate(((0, 0), (0, W), (1, 0), (1, D), (2, 0), (2, H))):
        world[wall == k, axis] = v
    points = {(0, 45 + 37 * k): p for k, p in enumerate(world)}
    first = (scan_views or scan)()
    views = first + list(more) + list(lost)
    lost_ids = {v[0] for v in lost}
    origin = first[0][2]
    base_r = looking(*first[0][3:])
    # the tracker's frame: gravity as in a real copy (TILT), origin at the first view
    into = lambda p: TILT @ (np.asarray(p, float) - origin)
    poses, seen, own = {}, {k: [] for k in points}, {}
    for key, t, at, yaw, pitch in views:
        rc = looking(yaw, pitch)
        for cam, rot in ((0, rc), (1, np.diag([-1.0, 1.0, -1.0]) @ rc)):
            poses[(key, cam)] = (rot @ TILT.T, into(at))
            see = [k for k, p in points.items() if (lambda v: v[2] > 0.25 * np.linalg.norm(v) and np.linalg.norm(v) < 6)(rot @ (p - at))]
            pick = np.random.default_rng([seed, key[0], key[1], cam]).random(len(see)) < (0.35 if cam == 0 else 0.1)
            if key in lost_ids:
                far = np.linalg.norm(at - first[0][2]) > 1.2
                pick[:] = pick & (np.arange(len(see)) % 9 == 0) & (not far)
                for j in range(12):  # points of its own, shared with the views just before and after
                    own.setdefault((key[0], 900_000 + key[1] // 3 * 40 + j), []).append((key, cam, at + rot.T @ np.array([0.4 * (j % 4) - 0.6, 0.3 * (j // 4), 2.0])))
            for k, yes in zip(see, pick):
                if yes:
                    seen[k].append((key, cam))
    for k, by in own.items():
        points[k], seen[k] = np.mean([b[2] for b in by], axis=0), [(a, c) for a, c, _ in by]
    keys = [v[0] for v in views]
    good = {k for k, by in seen.items() if len(by) > 2}
    share = {}
    for k in good:
        by = sorted({v for v, _ in seen[k]})
        for i, a in enumerate(by):
            for b in by[i + 1:]:
                share[(a, b)] = share.get((a, b), 0) + 1
    near = {k: {} for k in keys}
    for (a, b), w in share.items():
        if w >= 15 or (a in lost_ids and w >= 5):
            near[a][b] = near[b][a] = w
    parent, kids = {}, {k: [] for k in keys}
    for i, k in enumerate(keys):
        before = [x for x in keys[:i] if x in near[k]]
        parent[k] = max(before, key=near[k].get) if before else keys[i - 1] if i else (0, -1)
        if i:
            kids[parent[k]].append(k)

    name = lambda k: struct.pack("<i", k[0]) + JUNK() + struct.pack("<q", k[1])
    con = sqlite3.connect(folder / f"map_{number}.db")
    con.execute("CREATE TABLE Map_main(IMU_INFO_score REAL, create_sys_time_ TEXT, last_enter_oder_ INT, mnId INT PRIMARY KEY, mnInitKeyframeId INT, "
                "mnInitKeyframe_deviceId INT, uuid_ TEXT)")
    con.execute("INSERT INTO Map_main VALUES(0.1,'01-03 17:00:47.179',8,?,?,?,?)", (number, keys[0][1], keys[0][0], str(uuid)))
    for t in ("Map", "KeyFrame", "MapPoint", "MarkerRecorder"):
        con.execute(f"CREATE TABLE {t}_container(data BLOB, data_size INT, deviceId INT, mnId INT, name TEXT, type_size INT, PRIMARY KEY(deviceId, mnId, name))")
    for t in ("Map", "KeyFrame", "MapPoint"):
        con.execute(f"CREATE TABLE {t}_mat(cols INT, data BLOB, deviceId INT, mnId INT, name TEXT, rows INT, type INT, PRIMARY KEY(deviceId, mnId, name))")
    con.execute("CREATE TABLE KeyFrame_main(deviceId INT, mTimeStamp REAL, mbBad INT, mbIsFixed INT, mbIsLoadFromMap INT, mnId INT, mpParent INT, mpParent_deviceId INT, "
                "nextId INT, PRIMARY KEY(deviceId, mnId))")
    con.execute("CREATE TABLE MapPoint_main(deviceId INT, mbBad INT, mnFirstKFdeviceId INT, mnFirstKFid INT, mnFound INT, mnId INT, mnVisible INT, mpRefKF INT, "
                "mpRefKF_deviceId INT, nNextId INT, nObs INT, PRIMARY KEY(deviceId, mnId))")
    box = lambda t, k, n, d, count, size: con.execute(f"INSERT INTO {t}_container VALUES(?,?,?,?,?,?)", (d or None, count, *k, n, size))
    mat = lambda t, k, n, a, kind: con.execute(f"INSERT INTO {t}_mat VALUES(?,?,?,?,?,?,?)", (a.shape[1], a.tobytes(), *k, n, a.shape[0], kind))
    top = max(k[1] for k in points) + 1
    for i, (key, t, *_x) in enumerate(views):
        con.execute("INSERT INTO KeyFrame_main VALUES(?,?,0,?,?,?,?,?,?)", (key[0], t, int(i < len(first)), int(loaded and i < len(first)), key[1], parent[key][1], parent[key][0], 20_000))
        for cam in (0, 1):
            rot, at = poses[(key, cam)]
            box("KeyFrame", key, f"mTcw_{cam}", struct.pack("<7f", *quat(rot), *(-rot @ at)), 1, 28)
            box("KeyFrame", key, f"features_{cam}", os.urandom(104 * 5), 5, 104)
            mat("KeyFrame", key, f"descriptors_{cam}", np.random.default_rng(key).integers(0, 256, (5, 32), dtype=np.uint8), 0)
        order = sorted(near[key], key=lambda x: -near[key][x])
        box("KeyFrame", key, "mConnectedKeyFrameWeights", b"".join(name(x) + struct.pack("<i", near[key][x]) + JUNK() for x in sorted(near[key])), len(order), 24)
        box("KeyFrame", key, "mvpOrderedConnectedKeyFrames", b"".join(map(name, order)), len(order), 16)
        box("KeyFrame", key, "mvOrderedWeights", struct.pack(f"<{len(order)}i", *(near[key][x] for x in order)), len(order), 4)
        box("KeyFrame", key, "mspChildrens", b"".join(map(name, kids[key])), len(kids[key]), 16)
    for k, p in points.items():
        by, ok = seen[k], k in good
        con.execute("INSERT INTO MapPoint_main VALUES(?,?,?,?,?,?,?,?,?,?,?)", (k[0], int(not ok), 0, keys[0][1], 5 * len(by), k[1], 9 * len(by) + 1, by[0][0][1] if ok else -1, by[0][0][0] if ok else -1, top, len(by) if ok else 0))
        for cam in range(4):
            mine = [v for v, c in by if c == cam] if ok else []
            box("MapPoint", k, f"mObservations_{cam}", b"".join(name(v) + struct.pack("<i", 3) + JUNK() for v in mine), len(mine), 24)
        moved = into(p) + (wrong_by if k[0] == 0 else 0.0)
        mat("MapPoint", k, "mWorldPos", moved.astype("<f4")[:, None], 5)
        mat("MapPoint", k, "mNormalVector", np.array([[0], [0], [1]], "<f4"), 5)
        mat("MapPoint", k, "mDescriptor", np.random.default_rng(k).integers(0, 256, (1, 32), dtype=np.uint8), 0)
    bad = [k for k in points if k not in good]
    for nm, names in (("mspKeyFrames", keys), ("mspMapPoints", list(points)), ("mlpBadKeyFrames", []), ("mlpBadMapPoints", bad), ("mspNonFixedKeyFrames", keys[-2:]), ("mspTempKeyFrames", [])):
        box("Map", (-1, number), nm, b"".join(map(name, names)), len(names), 16)
    box("Map", (-1, number), "checkmap_info_", os.urandom(48), 12, 4)
    mat("Map", (-1, number), "IMU_INFO_gravity_C0", (-9.81 * TILT[:, 2]).astype("<f8")[:, None], 6)
    con.commit()
    con.close()

    g = sqlite3.connect(folder / "general.db")
    g.execute("CREATE TABLE multimap_file(keyframe_image_file TEXT, map_file TEXT, map_id INT PRIMARY KEY)")
    g.execute("INSERT INTO multimap_file VALUES(?,?,?)", (f"/data/mapdata/kf_{number}.db", f"/data/mapdata/map_{number}.db", number))
    g.execute("CREATE TABLE multimap_main(MFrame_g_next_id_ INT, enter_map_count_ INT, integrity INT, map_size INT, next_id_ INT)")
    g.execute("INSERT INTO multimap_main VALUES(85332, 8, 1, 3, 4)")
    g.execute("CREATE TABLE database(cam_i INT, keyframe_device_id INT, keyframe_id INT, map_id INT, word_id INT)")
    g.executemany("INSERT INTO database VALUES(?,?,?,?,?)", [(c, *k, number, w) for k in keys for c in (0, 1) for w in range(4)])
    g.commit()
    g.close()
    p = sqlite3.connect(folder / f"kf_{number}.db")
    p.execute("CREATE TABLE KeyFrame_pyramid(camId INT, cols INT, data BLOB, deviceId INT, level INT, mapId INT, mnId INT, rows INT, type INT, "
              "PRIMARY KEY(camId, deviceId, level, mapId, mnId))")
    p.executemany("INSERT INTO KeyFrame_pyramid VALUES(?,?,?,?,?,?,?,?,?)", [(c, 8, os.urandom(pictures), k[0], 0, number, k[1], 8, 0) for k in keys for c in (0, 1)])
    p.commit()
    p.close()
    (folder / "gravity_info").write_bytes(bytes(range(256)) + bytes(80))
    (folder / "room.json").write_text("{}")
    return folder
