"""A flat code seen from the side fits two tilts. The tracker knows which way is down, so the wrong one is never taken."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import markers  # noqa: E402

INFO = {"size": [640, 480], "focal": [233.0, 233.2], "centre": [320.0, 243.0], "pos": [0.0, 0.0, 0.0], "quat": [0.0, 0.0, 0.0, 1.0],
        "distortion": [1, 0.061, -0.061, 0.030, -0.007, 0, 0, 0, 0]}
UP = np.array([0.0, 1.0, 0.0])


def deg(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def finder():
    f = markers.Finder([INFO])
    f.corners = lambda grey, now: f.shown
    return f


def seen_from_the_side(rng, tilt):
    """The code on top of the left cover, tilt degrees away from facing the camera."""
    ahead = np.array([rng.uniform(-.3, .3), rng.uniform(-.3, .1), -1.0])
    ahead /= np.linalg.norm(ahead)
    x = np.cross(rng.normal(size=3), -ahead)
    x /= np.linalg.norm(x)
    facing = np.stack([np.cross(x, -ahead) * -1, x, -ahead], 1)
    facing = facing @ np.diag([1, 1, np.sign(np.linalg.det(facing))])
    a = rng.uniform(0, 2 * np.pi)
    rot = markers._rodrigues(np.radians(tilt) * (np.cos(a) * facing[:, 0] + np.sin(a) * facing[:, 1])) @ facing
    return rot, ahead * rng.uniform(.5, .75)


def run(told, tilt, bias, n=150):
    """-> how many were read, and how far off their tilt was"""
    rng, off, was = np.random.default_rng(3), [], 0
    for _ in range(n):
        f = finder()
        rot, pos = seen_from_the_side(rng, tilt)
        px = f.cams[0].project(markers.BODIES[6][9] @ rot.T + pos)
        px = px + rng.normal(0, bias, px.shape)  # (paint by hand, a lens that isn't quite as they say)
        was += 1
        f.expected = {6: (markers._rodrigues(rng.normal(0, np.radians(told), 3)) @ rot, pos + rng.normal(0, .02, 3), .05)} if told is not None else {}
        f.up = UP
        f.known[6] = (99.96, *min(((r, p) for r, p in markers._start_poses(f.cams[0], px, markers.BODIES[6][9])),
                                  key=lambda x: -deg(x[0], rot)), 100.2, .1)  # a moment ago it was taken for the wrong one
        f.shown = [{9: px}]
        off += [deg(s.rot, rot) for s in f.find(None, 100.0) if s.id == 6 and s.sure]
    return len(off), np.array(off)


def test_the_wrong_tilt_is_given_up_at_once():
    n, off = run(2.0, 60.0, .3)
    assert n > 140 and np.mean(off > 25) < .02, (n, np.percentile(off, [50, 90, 100]))


def test_without_a_tracker_nothing_changes():
    n, off = run(None, 60.0, .3)
    assert n > 100  # (then the one from a moment ago is kept, as before)


def test_a_cover_on_another_tracker_is_still_read():
    """What the tracker says is useless then: the code alone has to do, seen from the front there is no doubt about its turn."""
    rng, f = np.random.default_rng(4), finder()
    rot, pos = seen_from_the_side(rng, 35.0)
    f.up, f.expected = UP, {6: (markers._rodrigues([1.2, .3, .4]) @ rot, pos, .05)}
    f.shown = [{9: f.cams[0].project(markers.BODIES[6][9] @ rot.T + pos)}]
    s = f.find(None, 100.0)
    assert len(s) == 1 and deg(s[0].rot, rot) < 3


def picture(cams, items, light=(190, 40)):
    """The covers' top codes, drawn as both cameras see them."""
    import cv2

    book, out = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), []
    for cam in cams:
        im, n = np.full((480 * 4, 640 * 4), 90, np.uint8), 4
        for i, pts in items:
            t = np.full((320, 320), light[0], np.uint8)
            t[40:280, 40:280] = np.where(cv2.aruco.generateImageMarker(book, i, 240) > 0, *light)
            q = np.array([[40, 40], [280, 40], [280, 280], [40, 280]], np.float32) - .5
            m = cv2.getPerspectiveTransform(q, ((cam.project(pts) + .5) * n - .5).astype(np.float32))
            a, k = (cv2.warpPerspective(x, m, (640 * n, 480 * n), flags=cv2.INTER_AREA) for x in (t, np.full_like(t, 255)))
            im = np.where(k > 128, a, im)
        im = cv2.GaussianBlur(cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), .45)
        out.append(np.clip(im + np.random.default_rng(1).normal(0, 2, im.shape), 0, 255).astype(np.uint8))
    return np.hstack(out)


def two_cameras():
    f = markers.Finder([dict(INFO, pos=[-.055, 0, 0]), dict(INFO, pos=[.055, 0, 0])])
    f.lids, f.up = False, UP
    return f


def resting(body, x, facing, far=.40):
    """A hand that rests there, its cover turned away so that it shows this much of its face."""
    mid = np.array([x, -.12, -far])
    to = -mid / np.linalg.norm(mid)
    a = np.cross(to, [0.3, 1.0, 0.2])
    n = markers._rodrigues(a / np.linalg.norm(a) * np.arccos(facing)) @ to
    side = np.cross([0.2, 0.1, 1.0], n)
    side /= np.linalg.norm(side)
    rot = np.stack([side, np.cross(n, side), n], 1)
    i = 9 if body == 6 else 8
    return i, rot, mid - rot @ markers.BODIES[body][i].mean(0)


def test_a_near_cover_is_read_also_when_it_is_turned_far_away():
    """It used to be given up at 0.30, however big it was in the picture."""
    f = two_cameras()
    i, rot, pos = resting(6, -.05, .25)
    im = picture(f.cams, [(i, markers.BODIES[6][i] @ rot.T + pos)])
    f.expected = {6: (rot, pos + [.01, 0, .01], .06)}
    seen = [any(s.id == 6 and s.sure and np.linalg.norm(s.pos - pos) < .04 for s in f.find(im, 100 + n * .04)) for n in range(15)]
    assert sum(seen[5:]) >= 8, seen


def test_one_hand_never_keeps_the_other_waiting():
    """However hard one hand is to read, the one that nobody has read yet is asked for first."""
    f, asked = two_cameras(), []
    f.corners = markers.Finder.corners.__get__(f)
    f._detect = lambda *a, **k: None
    what = {b: resting(b, x, .5) for b, x in ((6, -.05), (7, .05))}
    f.expected = {b: (rot, pos, .06) for b, (_, rot, pos) in what.items()}

    def read(img, px, i, reach):
        asked.append(i)
        return (np.asarray(px, float), {}) if i == 8 else (None, {})  # the right one is found in both cameras, the left one never

    f.guided.read = read
    grey = np.zeros((480, 1280), np.uint8)
    for n in range(100):  # four seconds
        f.last = [{}, {}]
        f._ask(grey, 100 + n * .04)
    assert asked.count(9) >= 30, (asked.count(9), asked.count(8))
