"""The small patterns on the SlimeVR lids, through the real lens data."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import markers  # noqa: E402
from markers import Camera, Finder  # noqa: E402
from test_markers import INFOS, facing  # noqa: E402


def picture(rot, pos, pattern, rng, mm=26.0, lid=34.5, around=45.0):
    book, s = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 20
    n, k = int(lid * s), int(mm * s)
    o = (n - k) // 2
    tex = np.full((n, n), 190.0)
    tex[o:o + k, o:o + k] = np.where(cv2.resize(cv2.aruco.generateImageMarker(book, pattern, 6), (k, k),
                                                interpolation=cv2.INTER_NEAREST) > 0, 190.0, 30.0)
    out = []
    for info in INFOS:
        c = Camera(info)
        im, mid, ss = np.full((c.h, c.w), around), c.project(pos[None])[0], 8
        x0, y0 = np.maximum(mid - 24, 0).astype(int)
        x1, y1 = np.minimum(mid + 24, [c.w, c.h]).astype(int)
        u, v = np.meshgrid((np.arange((x1 - x0) * ss) + .5) / ss - .5 + x0, (np.arange((y1 - y0) * ss) + .5) / ss - .5 + y0)
        r = c.rays(np.stack([u.ravel(), v.ravel()], 1))
        t = ((pos - c.pos) @ rot[:, 2]) / (r @ rot[:, 2])
        at = (c.pos + r * t[:, None] - pos) @ rot * 1000 * s
        tx, ty = n / 2 + at[:, 0], n / 2 - at[:, 1]
        good = (t > 0) & (tx >= 0) & (tx < n) & (ty >= 0) & (ty < n)
        q = np.full(len(t), around)
        q[good] = tex[ty[good].astype(int), tx[good].astype(int)]
        im[y0:y1, x0:x1] = q.reshape(y1 - y0, ss, x1 - x0, ss).mean(axis=(1, 3))
        out.append(cv2.GaussianBlur(im, (0, 0), .6) + rng.normal(0, 3, im.shape))
    return np.clip(np.hstack(out), 0, 255).astype(np.uint8)


def test_every_lid_is_read_on_a_black_tracker_at_thigh_distance():
    rng, seen = np.random.default_rng(2), {b: 0 for b in markers.LIDS}
    for body, pattern in markers.LIDS.items():
        for k in range(5):
            d = np.array([rng.uniform(-.25, .25), rng.uniform(-1.2, -.7), -1])
            pos = d / np.linalg.norm(d) * .6
            rot, f = facing(pos, [rng.uniform(-.4, .4), rng.uniform(-.4, .4), rng.uniform(0, 6)]), Finder(INFOS)
            for i in range(4):
                got = f.find(picture(rot, pos, pattern, rng), i * .21)
            assert all(s.id == body for s in got), (body, got)
            if got:
                seen[body] += 1
                assert np.linalg.norm(got[0].pos - pos) < .05
    assert min(seen.values()) >= 3 and sum(seen.values()) >= 17, seen


def test_nothing_is_read_where_there_is_nothing():
    rng, f = np.random.default_rng(4), Finder(INFOS)
    for i in range(12):  # patches and lines, moving
        g = cv2.resize(rng.integers(0, 255, (60, 160)).astype(np.uint8), (1280, 480), interpolation=cv2.INTER_NEAREST)
        assert not f.find(g, i * .21)
