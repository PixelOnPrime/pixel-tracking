"""Rendered fisheye pictures of a marker through the real headset's lens data."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from markers import Camera, Finder, _rodrigues

INFOS = [
 {"size": [640, 480], "focal": [233.0366, 233.2232], "centre": [323.073, 251.056], "pos": [-0.054523, -0.009762, -0.033148], "quat": [-0.2374133, -0.2216078, -0.9455093, -0.0231777], "distortion": [1, 0.0613142, -0.0612588, 0.0296378, -0.0071142]},
 {"size": [640, 480], "focal": [231.7637, 231.9934], "centre": [318.5347, 240.1986], "pos": [0.056763, -0.010097, -0.034317], "quat": [0.2277212, 0.229732, -0.0279433, -0.9458253], "distortion": [1, 0.062151, -0.0619862, 0.0309595, -0.007655]}]


def picture(rot, pos, mid=1, noise=3.0, blur=0.6, rng=None):
    rng = rng or np.random.default_rng(0)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    tex = np.full((600, 600), 190.0)
    tex[60:540, 60:540] = np.where(cv2.aruco.generateImageMarker(d, mid, 480) > 0, 190.0, 25.0)
    ss, out = 4, []
    for info in INFOS:
        c = Camera(info)
        u, v = np.meshgrid((np.arange(c.w * ss) + .5) / ss - .5, (np.arange(c.h * ss) + .5) / ss - .5)
        rays = c.rays(np.stack([u.ravel(), v.ravel()], 1))
        n = rot[:, 2]
        den = rays @ n
        s = ((pos - c.pos) @ n) / np.where(abs(den) < 1e-9, 1e-9, den)
        loc = (c.pos + rays * s[:, None] - pos) @ rot
        tx, ty = 300 + loc[:, 0] * 10000, 300 - loc[:, 1] * 10000
        good = (s > 0) & (den < 0) & (tx >= 0) & (tx < 599) & (ty >= 0) & (ty < 599)
        im = np.full(len(s), 70.0)
        im[good] = tex[ty[good].astype(int), tx[good].astype(int)]
        im = im.reshape(c.h * ss, c.w * ss).reshape(c.h, ss, c.w, ss).mean(axis=(1, 3))
        out.append(cv2.GaussianBlur(im, (0, 0), blur) + rng.normal(0, noise, (c.h, c.w)))
    return np.clip(np.hstack(out), 0, 255).astype(np.uint8)


def facing(pos, tilt):
    z = -pos / np.linalg.norm(pos)
    x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1) @ _rodrigues(tilt)


def test_lens_round_trip():
    c = Camera(INFOS[0])
    px = np.array([[60, 100], [320, 240], [560, 400.]])
    assert np.allclose(c.project(c.pos + c.rays(px) * .5), px, atol=1e-3)


def test_cameras_look_ahead_and_down():
    for i in INFOS:
        f = Camera(i).rot[:, 2]
        assert f[2] < -.7 and f[1] < -.3


def test_finds_marker_in_front():
    for pos in ([.15, -.25, -.4], [-.2, -.1, -.35], [.3, -.3, -.3]):
        pos = np.array(pos); rot = facing(pos, [.4, .3, .8])
        seen = Finder(INFOS).find(picture(rot, pos), 0)
        assert len(seen) == 1 and seen[0].id == 1, pos
        assert np.linalg.norm(seen[0].pos - pos) < .012, (pos, seen[0])


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    import time
    for dist in (.3, .45, .6, .75):
        e, a, n, two, T = [], [], 0, 0, 0
        for k in range(14):
            d = np.array([rng.uniform(-.7, .7), rng.uniform(-.9, .1), -1]); pos = d / np.linalg.norm(d) * dist
            rot = facing(pos, rng.uniform(-.7, .7, 3))
            im = picture(rot, pos, rng=rng); t = time.time(); s = Finder(INFOS).find(im, 0); T += time.time() - t
            if s:
                n += 1; two += s[0].cams == 2; e.append(np.linalg.norm(s[0].pos - pos) * 1000)
                a.append(np.degrees(np.arccos(np.clip((np.trace(s[0].rot.T @ rot) - 1) / 2, -1, 1))))
        print(f"{dist} m: found {n}/14, both cams {two}, error median {np.median(e):.1f} max {max(e):.1f} mm, tilt median {np.median(a):.1f} max {max(a):.1f} deg, {T/14*1000:.0f} ms full scan")
