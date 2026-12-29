"""The hand covers in bad light, read where they should be."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import markers  # noqa: E402
from markers import CAPS, Camera, Finder  # noqa: E402
from test_markers import INFOS, facing  # noqa: E402

BOOK, S, UP = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 8, 0.02805


def picture(rot, pos, i, light, rng):
    """The top of a cover (45 x 63 mm, code 39 mm); light changes the drawing."""
    w, h, k = 45 * S, 63 * S, 39 * S
    t = np.full((h, w), 190.0, np.float32)
    m = cv2.resize(cv2.aruco.generateImageMarker(BOOK, i, 6), (k, k), interpolation=cv2.INTER_NEAREST)
    t[(h - k) // 2:(h + k) // 2, (w - k) // 2:(w + k) // 2] = np.where(m > 0, 190.0, 30.0)
    y, x = np.mgrid[0:h, 0:w] / S
    t, out, mid = light(t, x - 22.5, y - 31.5), [], pos + rot[:, 2] * UP
    for info in INFOS:
        c = Camera(info)
        im, at = np.full((c.h, c.w), 60.0, np.float32), c.project(mid[None])[0]
        x0, y0 = np.maximum(at - 60, 0).astype(int)
        x1, y1 = np.minimum(at + 60, [c.w, c.h]).astype(int)
        if x1 - x0 > 8 and y1 - y0 > 8:
            u, v = np.meshgrid((np.arange((x1 - x0) * 4) + .5) / 4 - .5 + x0, (np.arange((y1 - y0) * 4) + .5) / 4 - .5 + y0)
            r = c.rays(np.stack([u.ravel(), v.ravel()], 1))
            p = (c.pos + r * (((mid - c.pos) @ rot[:, 2]) / (r @ rot[:, 2]))[:, None] - mid) @ rot * 1000 * S
            q = cv2.remap(t, (w / 2 + p[:, 0]).reshape(u.shape).astype(np.float32), (h / 2 - p[:, 1]).reshape(u.shape).astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=60.0)
            im[y0:y1, x0:x1] = cv2.resize(q, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        out.append(cv2.GaussianBlur(im, (0, 0), .7) + rng.normal(0, 3, im.shape))
    return np.clip(np.hstack(out), 0, 255).astype(np.uint8)


LIGHTS = {
    "a lamp on it": lambda t, x, y: t + 260 * np.exp(-((x - 6) ** 2 + (y + 5) ** 2) / 90),
    "half in shadow": lambda t, x, y: t * np.where(x + 0.4 * y > 2, 1, 0.3),
    "dark": lambda t, x, y: 14 + t * 0.12,
    "a finger over the edge": lambda t, x, y: np.where(y > 15, 95, t),
}


def scene(rng):
    d = np.array([rng.uniform(-.3, .3), rng.uniform(-.8, -.3), -1])
    pos = d / np.linalg.norm(d) * rng.uniform(.3, .5)
    return facing(pos, [rng.uniform(-.5, .5), rng.uniform(-.5, .5), rng.uniform(0, 6)]), pos


def about(rot, pos, rng):  # where the tracker says it is: two centimetres and three degrees off
    return markers._rodrigues(rng.normal(0, .03, 3)) @ rot, pos + rng.normal(0, .015, 3), .05


def test_read_in_bad_light():
    rng = np.random.default_rng(3)
    for name, light in LIGHTS.items():
        before = after = 0
        for _ in range(8):
            rot, pos = scene(rng)
            for guided in (False, True):
                f, got = Finder(INFOS), []
                f.lids = False
                for i in range(5):
                    f.expected = {7: about(rot, pos, rng)} if guided else {}
                    got = f.find(picture(rot, pos, 8, light, rng), i * .04)
                if got:
                    assert got[0].id == 7 and np.linalg.norm(got[0].pos - pos) < .04, (name, got[0].pos - pos)
                    before, after = before + (not guided), after + guided
        assert after >= 5 and after > before, (name, before, after)


def test_nothing_there_is_not_read():
    rng = np.random.default_rng(5)
    for k in range(25):
        g = cv2.resize(rng.integers(0, 255, (60, 160)).astype(np.uint8), (1280, 480), interpolation=cv2.INTER_NEAREST) \
            if k % 2 else np.clip(rng.normal(90, 6, (480, 1280)), 0, 255).astype(np.uint8)
        f = Finder(INFOS)
        rot, pos = scene(rng)
        for i in range(6):
            f.expected = {6: about(rot, pos, rng), 7: about(*scene(rng), rng)}
            assert not f.find(g, i * .04)


def test_the_other_hand_is_not_taken_for_this_one():
    rng = np.random.default_rng(6)
    for _ in range(12):
        rot, pos = scene(rng)
        f = Finder(INFOS)
        for i in range(5):
            f.expected = {6: about(rot, pos, rng)}  # the left one should be here, and it is the right one
            assert all(s.id == 7 for s in f.find(picture(rot, pos, 8, LIGHTS["a finger over the edge"] if i % 2 else lambda t, x, y: t, rng), i * .04))


def test_found_when_the_hand_is_further_off():
    rng, found = np.random.default_rng(8), 0
    for _ in range(6):
        rot, pos = scene(rng)
        f = Finder(INFOS)
        f.lids = False
        wrong = rng.normal(size=3)
        wrong *= .17 / np.linalg.norm(wrong)
        im = picture(rot, pos, 8, LIGHTS["a finger over the edge"], rng)
        for i in range(60):
            f.expected = {7: (rot, pos + wrong, .06)}
            got = f.find(im, i * .04)
            if got:
                assert np.linalg.norm(got[0].pos - pos) < .08  # (one camera, small and half hidden: its distance is rough)
                found += 1
                break
    assert found >= 4, found


def test_it_does_not_take_long():
    import time

    rng = np.random.default_rng(9)
    f, g = Finder(INFOS), np.clip(rng.normal(90, 6, (480, 1280)), 0, 255).astype(np.uint8)
    took = []
    for i in range(50):
        f.expected = {6: about(*scene(rng), rng), 7: about(*scene(rng), rng)}
        t = time.perf_counter()
        f._ask(g, i * .04)
        took.append(time.perf_counter() - t)
    assert np.mean(took) < .04, np.mean(took)
    print("asking takes %.1f ms" % (1000 * np.mean(took)))
