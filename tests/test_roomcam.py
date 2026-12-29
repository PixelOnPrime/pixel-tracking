"""A webcam that finds out where it stands and then helps."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import roomcam as rc  # noqa: E402
from markers import BODIES, _rodrigues  # noqa: E402

BOOK = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
W, H = 1280, 720


def camera():
    """On a shelf, 2.1 m up, looking down into the room."""
    z = np.array([0.0, -.45, -1.0]) / np.linalg.norm([0.0, -.45, -1.0])
    x = np.cross(z, [0, 1.0, 0])
    x /= np.linalg.norm(x)
    return rc.RoomView(W, H, 980.0, -.06, np.stack([x, np.cross(z, x), z], 1), [.3, 2.1, 1.2])


def draw(cam, bodies, rng):
    im = np.full((H, W), 80, np.uint8)
    for b, (rot, pos) in bodies.items():
        for i, pts in BODIES[b].items():
            p = pts @ rot.T + pos
            n = np.cross(p[1] - p[0], p[0] - p[3])
            if n @ (cam.pos - p.mean(0)) < .25 * np.linalg.norm(n) * np.linalg.norm(cam.pos - p.mean(0)):
                continue
            t = np.full((320, 320), 230, np.uint8)
            t[40:280, 40:280] = cv2.aruco.generateImageMarker(BOOK, i, 240)
            q = np.array([[40, 40], [280, 40], [280, 280], [40, 280]], np.float32) - .5
            big = 3
            m = cv2.getPerspectiveTransform(q, ((cam.project(p) + .5) * big - .5).astype(np.float32))
            lo = np.maximum(cam.project(p).min(0) - 12, 0).astype(int)
            hi = np.minimum(cam.project(p).max(0) + 12, [W, H]).astype(int)
            if (hi - lo).min() < 4:
                continue
            m = np.array([[1, 0, -lo[0] * big], [0, 1, -lo[1] * big], [0, 0, 1.0]]) @ m
            s = tuple(((hi - lo) * big).tolist())
            a = cv2.warpPerspective(t, m, s, flags=cv2.INTER_AREA)
            k = cv2.warpPerspective(np.full_like(t, 255), m, s)
            part = cv2.resize(im[lo[1]:hi[1], lo[0]:hi[0]], s, interpolation=cv2.INTER_NEAREST)
            im[lo[1]:hi[1], lo[0]:hi[0]] = cv2.resize(np.where(k > 128, a, part), tuple((hi - lo).tolist()), interpolation=cv2.INTER_AREA)
    return np.clip(cv2.GaussianBlur(im, (0, 0), .6) + rng.normal(0, 2, im.shape), 0, 255).astype(np.uint8)


def held(cam, rng, pos=None):
    """The cover somewhere in the room, more or less towards the camera."""
    pos = np.array([rng.uniform(-.8, 1.2), rng.uniform(.6, 1.6), rng.uniform(-1.2, .1)]) if pos is None else pos
    z = cam.pos - pos
    z /= np.linalg.norm(z)
    x = np.cross([0, 1.0, 0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1) @ _rodrigues(rng.normal(0, .3, 3)), pos


class World:
    def __init__(self):
        self.now, self.off = {}, np.zeros(3)
        self.good, self.since = True, .1

    def places(self, t):
        return {b: {"rot": r, "pos": p + self.off, "off": .06, "good": self.good, "since": self.since} for b, (r, p) in self.now.items()}


def learned(cam, rng, world, source=0, **k):
    got, said = [], []
    r = rc.RoomCamera(source, world.places, on_placed=got.append, log=said.append, **k)
    r.first = None
    t = 100.0
    for n in range(40):
        world.now = {7: held(cam, rng)}
        t += 1.0
        for _ in range(5):  # held still for a moment
            t += .08
            r.look(t, draw(cam, world.now, rng))
        if got and r.first is None:
            r.first = len(r.rows)
        if got and n >= 11:
            break
    return r, got, t


def test_it_finds_its_own_place_and_then_corrects():
    rng, cam, world = np.random.default_rng(1), camera(), World()
    r, got, t = learned(cam, rng, world)
    assert got and r.first < 9, r.first  # (a few places of a hand are enough)
    assert r.status()["state"] == "on" and r.status()["learned"] == 100
    r.take()
    # the hand is really 8 cm from where the tracker says, and the headset doesn't see it
    world.off, world.since, off = np.array([.07, .04, 0]), 200.0, []
    for _ in range(12):
        world.now, t = {7: held(cam, rng)}, t + 1.0
        for _ in range(5):
            t += .08
            r.look(t, draw(cam, world.now, rng))
        for _, b, place, spread, size in r.take()[-1:]:
            real = world.now[7][1]
            assert b == 7
            off.append(np.linalg.norm(rc.blend(real + world.off, .05, place, spread) - real))
    assert len(off) >= 7 and np.median(off) < .035, off


def test_it_says_how_sure_it_is():
    """Learned from one corner of the room it doesn't pretend to know the rest."""
    rng, cam, world = np.random.default_rng(6), camera(), World()
    rows = []
    for i in range(6):
        rot, pos = held(cam, rng, np.array([.2, 1.1, -.3]) + rng.normal(0, .05, 3))
        p = BODIES[7][8] @ rot.T + pos
        rows.append(rc.Row(p + rng.normal(0, .004, 3), cam.project(p) + rng.normal(0, .3, (4, 2)), .006, (7, i), i))
    fit = rc.fit_camera(W, H, rows, (.766, .03))
    near, far = np.array([[.2, 1.1, -.3]]), np.array([[-1.0, .4, .3]])
    miss = lambda p: np.linalg.norm(fit.cam.project(p) - cam.project(p)) * np.linalg.norm(p - cam.pos) / 980
    assert miss(near) < .015 and fit.side(near) < .012 and fit.side(far) > 2 * fit.side(near)
    assert miss(far) < 4 * fit.side(far)


def test_a_false_reading_does_not_spoil_it():
    rng, cam = np.random.default_rng(8), camera()
    rows = []
    for i in range(12):
        rot, pos = held(cam, rng)
        p = BODIES[7][8] @ rot.T + pos
        px = cam.project(p) + rng.normal(0, .3, (4, 2)) + ([150, -90] if i in (2, 7) else [0, 0])
        rows.append(rc.Row(p + rng.normal(0, .006, 3), px, .008, (7, i), i))
    fit = rc.fit_camera(W, H, rows)
    assert np.linalg.norm(fit.cam.pos - cam.pos) < .08 and fit.used == 10


def test_nothing_is_learned_from_a_fast_hand():
    rng, cam, world = np.random.default_rng(2), camera(), World()
    r = rc.RoomCamera(0, world.places, log=lambda *a: None)
    for i in range(20):
        world.now = {7: held(cam, rng, np.array([-.5 + i * .06, 1.1, -.5]))}
        r.look(100 + i * .08, draw(cam, world.now, rng))
    assert not r.rows


def test_it_goes_along_when_the_headset_has_another_idea_of_the_room():
    rng, cam, world = np.random.default_rng(3), camera(), World()
    r, got, t = learned(cam, rng, world)
    said, r.log = [], None
    r.log = said.append
    world.off = np.array([.2, 0, .1])  # (everything the headset sees is 22 cm further on now; the camera stands still)
    for _ in range(5):
        world.now, t = {7: held(cam, rng)}, t + 1.0
        for _ in range(8):
            t += .08
            r.look(t, draw(cam, world.now, rng))
    assert any("moved" in s for s in said) and r.helps
    assert np.linalg.norm(r.view.pos - cam.pos - world.off) < .08
    r.moved(np.array([0, 0, .5]))  # ... and when the app says so
    pos = r.view.pos
    r.look(t + .08, np.zeros((H, W), np.uint8))
    assert np.allclose(r.view.pos - pos, [0, 0, .5])


def test_it_notices_that_it_stands_somewhere_else():
    rng, cam, world, said = np.random.default_rng(3), camera(), World(), []
    r, got, t = learned(cam, rng, world)
    r.log = said.append
    z = np.array([-.5, -.3, -1.0]) / np.linalg.norm([-.5, -.3, -1.0])  # turned and carried away
    x = np.cross(z, [0, 1.0, 0]) / np.linalg.norm(np.cross(z, [0, 1.0, 0]))
    cam = rc.RoomView(W, H, 980.0, -.06, np.stack([x, np.cross(z, x), z], 1), [1.3, 1.7, 1.5])
    for _ in range(25):
        world.now, t = {7: held(cam, rng)}, t + 1.0
        for _ in range(8):
            t += .08
            r.look(t, draw(cam, world.now, rng))
    assert r.helps and np.linalg.norm(r.view.pos - cam.pos) < .10, said


def test_the_place_is_kept_for_next_time():
    rng, cam, world = np.random.default_rng(4), camera(), World()
    _, got, _ = learned(cam, rng, world)
    r = rc.RoomCamera(0, world.places, saved=got[-1], log=lambda *a: None)
    for n in range(2):  # (one or two looks at a hand say whether it still fits)
        world.now = {7: held(cam, rng, np.array([.2 - .2 * n, 1.1, -.4]))}
        for i in range(5):
            r.look(500 + n + i * .08, draw(cam, world.now, rng))
    assert r.status()["state"] == "on" and r.take()
    assert rc.RoomCamera(1, world.places, saved=got[-1]).saved is None  # (another camera has another place)
    old = {k: v for k, v in got[-1].items() if k not in ("late", "sure_mm")}  # (as version 1.29.0 wrote it)
    assert rc.RoomCamera(0, world.places, saved=old).begin is not None
    assert rc.RoomCamera(0, world.places, saved={"source": "0", "size": "?"}).begin is None


def test_what_it_said_itself_teaches_it_nothing():
    """A hand that only this camera has seen for a long while is where the camera says: that proves nothing."""
    rng, cam, world = np.random.default_rng(5), camera(), World()
    places = world.places
    world.places = lambda t: {b: {**x, "own": x["pos"] + [.4, 0, 0], "drift": .3} for b, x in places(t).items()}
    r = rc.RoomCamera(0, world.places, log=lambda *a: None)
    for n in range(3):
        world.now = {7: held(cam, rng)}
        for i in range(5):
            r.look(100 + n + i * .08, draw(cam, world.now, rng))
    assert not r.rows


def test_how_late_its_pictures_come_is_measured():
    rng, cam, world = np.random.default_rng(9), camera(), World()
    r, got, t = learned(cam, rng, world)
    at = lambda t: np.array([.2 + .3 * np.sin(t), 1.1, -.4])
    rot = held(cam, rng, at(0))[0]
    r.late = .05
    codes = {}
    r._codes = lambda *a: {i: cam.project(p @ rot.T + at(world.t - .11)) for i, p in BODIES[7].items() if i == 8}
    for i in range(400):
        world.t = t + 2 + i * .07  # now; the picture is from 0.11 s ago, and the app takes it for r.late old
        world.places = r.places = lambda tt: {7: {"rot": rot, "pos": at(tt), "off": .06, "good": True, "since": .1}}
        r.look(world.t - r.late, np.zeros((H, W), np.uint8))
    assert abs(r.late - .11) < .012, r.late


def test_a_4k_picture():
    """Its lens is known, its picture is big, and codes in it are read in two steps."""
    global W, H
    was, W, H = (W, H), 3840, 2160
    try:
        c = camera()
        rng, cam, world = np.random.default_rng(7), rc.RoomView(W, H, .565 * W, -.03, c.rot, c.pos), World()
        r = rc.RoomCamera("name:Test Camera 4K", world.places, log=lambda *a: None)
        for n in range(3):
            world.now = {7: held(cam, rng, np.array([-.3 + .35 * n, 1.1, -.4])), 6: held(cam, rng, np.array([.1 + .25 * n, 1.3, -.2]))}
            im = draw(cam, world.now, rng)
            for i in range(6):
                r.look(100 + n + i * .08, im)
        assert r.helps and np.linalg.norm(r.view.pos - cam.pos) < .08, (r.sure_m, len(r.rows))
    finally:
        W, H = was


def test_distance_is_left_to_the_tracker_unless_it_is_lost():
    ray = np.outer([0, 0, 1.0], [0, 0, 1.0])
    real, spread = np.array([0, 0, -3.0]), np.eye(3) * .004 ** 2 + ray * .15 ** 2
    seen = real + [.0, .0, -.2]  # the camera is 20 cm wrong in distance, and knows that it is rough
    assert np.linalg.norm(rc.blend(real, .015, seen, spread) - real) < .01
    assert np.linalg.norm(rc.blend(real + [.1, 0, 0], .03, seen, spread) - real) < .02


def test_only_cameras_and_web_addresses():
    assert rc.open_source("C:\\film.mp4") is None and rc.open_source("file:///etc/passwd") is None and rc.open_source("") is None


def test_no_camera_is_no_crash():
    said = []
    r = rc.RoomCamera(0, lambda t: {}, log=said.append, open_camera=lambda s: None)
    r.start()
    import time
    time.sleep(.3)
    r.stop()
    assert r.state == "off" and len(said) == 1


def test_the_app_uses_it_only_when_the_headset_does_not_see_the_cover():
    import types

    import utk_bridge as ub

    a = ub.AutoCalibrator.__new__(ub.AutoCalibrator)
    x = {"rot": np.eye(3), "pos": np.array([0, 1.0, -2.0]), "off": .06, "good": True, "since": 10.0,
         "own": np.array([0, 1.0, -2.0]), "drift": .03}
    told, spread = [], np.diag([.003, .003, .2]) ** 2
    a.covers_in_room = lambda t: {7: x}
    a._trackers_at = lambda t: {}
    a.covers = types.SimpleNamespace(sight=lambda *k, **how: told.append(k))
    a.room_cam = types.SimpleNamespace(take=lambda: [(5.0, 7, np.array([.1, 1.0, -2.2]), spread, 15.0)])
    a._place_room_cam()
    assert told[0][0] == "marker7" and abs(told[0][3][0] - .1) < .01 and abs(told[0][3][2] + 2.0) < .03
    x["since"] = .1
    a._place_room_cam()
    assert len(told) == 1
    x.update(since=10.0, good=False)
    a._place_room_cam()  # lost: the camera's distance counts too
    assert abs(told[1][3][2] + 2.2) < 1e-6


def test_an_all_around_cover_is_read_from_the_side_by_a_sharp_camera():
    """4K, three metres away, the square on top turned away: the pattern around it is enough."""
    import wholecover as wc

    rng, models = np.random.default_rng(5), wc.load()
    cam = rc.RoomView(3840, 2160, 2380.0, -.03, *(getattr(camera(), n) for n in ("rot", "pos")))
    saved = {"size": [3840, 2160], "focal": 2380.0, "bend": -.03, "turn": cam.rot.tolist(), "place": cam.pos.tolist(), "source": "0"}
    world, off, tried = World(), [], 6
    for n in range(tried):
        b = 6 + n % 2
        r = rc.RoomCamera(0, world.places, saved=saved, log=lambda *a: None, models=models)
        r._size(3840, 2160)
        r.fit, r.helps = rc.Fit(cam, np.eye(8) * 1e-9, .5, 20, 1.0), True
        r._aim(cam)
        away = np.array([rng.uniform(-.5, .5), rng.uniform(-.3, .3), 3.0]) @ cam.rot.T
        pos, z = cam.pos + away, -away / np.linalg.norm(away)
        side = np.array([np.cos(n), np.sin(n), .15]) / np.linalg.norm([1, .15])  # this side of it faces the camera
        x = np.cross([.2, 1, .1], z)
        x /= np.linalg.norm(x)
        a = np.cross([0, 0, 1.0], side)
        a /= np.linalg.norm(a)
        rot = np.stack([x, np.cross(z, x), z], 1) @ np.stack([a, np.cross(side, a), side], 1).T
        im, draw_with = np.full((2160, 3840), 60.0, np.float32), wc.WholeReader([cam])
        k, px, w, _ = draw_with._view(models[b], cam, rot, pos)
        t, m, lo = draw_with._splat(px, models[b].a[k], w, 1.2)
        on = m > .35 * np.median(m[m > m.max() * .05])
        im[lo[1]:lo[1] + t.shape[0], lo[0]:lo[0] + t.shape[1]] = np.where(on, 20 + 80 * t, 60)
        im = np.clip(im + rng.normal(0, 4, im.shape), 0, 255).astype(np.uint8)
        world.now, world.off, world.since = {b: (_rodrigues(rng.normal(0, .03, 3)) @ rot, pos)}, np.array([.03, -.02, .02]), 20.0
        for i in range(8):
            r.look(200 + i * .2, im)
        got = r.take()
        if got:
            _, _, place, rough, _ = got[-1]
            fixed = rc.blend(pos + world.off, .03, place, rough)
            ray = away / np.linalg.norm(away)
            off.append(np.linalg.norm(np.cross(fixed - pos, ray)))
            assert abs((fixed - pos) @ ray) < .06
    assert len(off) >= tried - 2 and max(off) < .006, off


def test_a_camera_is_found_by_its_name_even_when_the_numbers_changed(monkeypatch):
    opened = []
    monkeypatch.setattr(rc, "open_camera", lambda n, name="": opened.append((n, name)) or "cam")
    monkeypatch.setattr(rc, "camera_names", lambda: ["eye tracker", "Test Camera 4K [USB2]"])
    assert rc.open_source("name:Test Camera 4K") == "cam" and opened == [(1, "name:Test Camera 4K")]
    monkeypatch.setattr(rc, "camera_names", lambda: ["eye tracker"])
    assert rc.open_source("name:Test Camera 4K") is None and len(opened) == 1  # never another camera instead


def test_the_webcam_picture_never_leaves_the_app():
    """No way to save, show or send what the webcam sees: not in the part that reads it, not in the window."""
    import re

    home = Path(rc.__file__).parent
    for name in ("roomcam.py", "wholecover.py"):
        text = (home / name).read_text(encoding="utf-8")
        assert not re.search(r"imwrite|imencode|VideoWriter\(|tobytes|open\(.*[\"']wb|socket|http\.server|urlopen|requests", text), name
    for name in ("utk_web.py", "utk_bridge.py"):
        assert not re.search(r"imwrite|imencode|image/jpeg|camera_check", (home / name).read_text(encoding="utf-8")), name
    r = rc.RoomCamera(0, lambda t: {}, models={})
    assert set(r.status()) == {"state", "learned", "seen", "recent"}  # all that the window gets to know


def test_a_few_false_readings_do_not_make_it_forget():
    """(It must not forget its place while nobody touches it.)"""
    rng, cam, world, said = np.random.default_rng(12), camera(), World(), []
    r, got, t = learned(cam, rng, world)
    r.log = said.append
    before = r.view.pos
    for n in range(8):  # a hand whose tracker is somewhere else every time
        world.now, world.off = {7: held(cam, rng)}, rng.normal(0, .12, 3)
        t += 1.0
        for _ in range(6):
            t += .08
            r.look(t, draw(cam, world.now, rng))
    assert r.helps and not any("was moved" in s for s in said) and np.linalg.norm(r.view.pos - before) < .06, (said, r.view.pos - before)
