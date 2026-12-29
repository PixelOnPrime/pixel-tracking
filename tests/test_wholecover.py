"""The all-around covers, read from any side."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import markers  # noqa: E402
import wholecover as wc  # noqa: E402
from markers import Camera  # noqa: E402
from test_markers import INFOS  # noqa: E402

CAMS = [Camera(i) for i in INFOS]
MODELS = wc.load()


def picture(body, rot, pos, rng, light=1.0):
    """What the cameras see of a cover: drawn from its points."""
    out, reader = [], wc.WholeReader(CAMS)
    for cam in CAMS:
        im = np.full((cam.h, cam.w), 60.0, np.float32)
        got = reader._view(MODELS[body], cam, rot, pos) if body is not None else None
        if got is not None:
            k, px, w, _ = got
            t, m, lo = reader._splat(px, MODELS[body].a[k], w, 0.8)
            on = (m > 0.35 * np.median(m[m > m.max() * 0.05])).astype(np.float32)
            y, x = np.maximum(lo[::-1], 0)
            h, wd = min(t.shape[0], cam.h - y), min(t.shape[1], cam.w - x)
            c = (20 + 170 * t) * light
            im[y:y + h, x:x + wd] = np.where(on[:h, :wd] > 0, c[:h, :wd], im[y:y + h, x:x + wd])
        out.append(np.clip(im + rng.normal(0, 3, im.shape), 0, 255).astype(np.uint8))
    return out


def scene(rng, el, az):
    """The hand somewhere below the face, seen from this side of the tracker, turned any way."""
    d = np.array([rng.uniform(-.3, .3), rng.uniform(-.8, -.3), -1])
    pos = d / np.linalg.norm(d) * rng.uniform(.35, .55)
    v = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])

    def frame(z):
        x = np.cross(z, rng.normal(size=3))
        x /= np.linalg.norm(x)
        return np.stack([x, np.cross(z, x), z], 1)

    return frame(-pos / np.linalg.norm(pos)) @ frame(v).T, pos


def about(rot, pos, rng):
    return markers._rodrigues(rng.normal(0, .035, 3)) @ rot, pos + rng.normal(0, .015, 3), .05


def test_all_three_patterns_are_there():
    assert set(MODELS) == {6, 7, 8}
    a, b = MODELS[6], MODELS[7]
    assert len(a.p) > 1000 and np.abs(a.p).max() < .05 and .3 < b.a.mean() < .7


def test_read_from_every_side():
    rng, good, n = np.random.default_rng(1), 0, 0
    for el in (0.0, .5, 1.1):
        for az in np.arange(0, 6.2, 1.05):
            body, got = 6 + n % 3, []
            rot, pos = scene(rng, el, az)
            r, guess = wc.SideReader(CAMS, lambda *a: got.append(a), print, MODELS), about(rot, pos, rng)  # (off by the same all the time)
            for i in range(5):
                r.look(i * .2, picture(body, rot, pos, rng), {body: guess})
            n += 1
            for g in got:
                assert g[1] == body and np.linalg.norm(g[3] - pos) < .02 and wc.turned(g[2], rot) < 8
            good += bool(got)
    assert good >= .85 * n, (good, n)


def test_nothing_is_read_when_it_is_not_there_or_is_the_other_hand():
    rng, got = np.random.default_rng(2), []
    for k in range(14):
        rot, pos = scene(rng, rng.uniform(-.1, 1.2), rng.uniform(0, 6))
        r = wc.SideReader(CAMS, lambda *a: got.append(a), print, MODELS)
        for i in range(4):
            r.look(i * .2, picture(None if k % 2 else 7, rot, pos, rng), {6: about(rot, pos, rng)})
    assert not got


def test_it_runs_beside_the_normal_reader():
    rng, got = np.random.default_rng(3), []
    r = wc.SideReader(CAMS, lambda *a: got.append(a), print, MODELS)
    r.start()
    rot, pos = scene(rng, .3, 0.0)
    im = picture(7, rot, pos, rng)
    slow, t = 0.0, 0.0
    while t < 6.0 and len(got) < 3:
        s = time.perf_counter()
        r.offer(t, im, {7: about(rot, pos, rng)})
        slow = max(slow, time.perf_counter() - s)
        time.sleep(.04)
        t += .04 if not got else .2
    r.stop()
    assert len(got) >= 3 and 7 in r.worn and slow < .05


def test_missing_patterns_only_switch_it_off(tmp_path):
    assert wc.load(tmp_path / "none.npz") == {}
    r = wc.SideReader(CAMS, None, print, {})
    r.start()
    r.offer(0.0, [np.zeros((480, 640), np.uint8)] * 2, {7: (np.eye(3), np.zeros(3), .05)})
    assert r._thread is None and r._job is None
