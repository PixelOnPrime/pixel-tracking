"""Trackers with QR covers: which cover is on which tracker, lining up from
normal movement, both used together, the tracker wandering off or lost."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib
import fusion
import utk_bridge as ub
from test_continuous import EYES, axis_angle, head, wave

NAMES = {"AAA": "marker3", "BBB": "marker4"}


class World:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.t, self.queue, self.out = 5000.0, [], {}
        self.cfg = {"per_tracker_calibration": {}, "roles": {}, "trackers": {"AAA": 20, "BBB": 21}, "osc_port": 9,
                    "osc_host": "127.0.0.1", "vmt_device_type": 7, "vmt_first_index": 20, "smoothing": "medium"}
        vr = SimpleNamespace(find_controller=lambda n: 0 if n == "hmd" else 1 / 0,
                             poses=lambda idx: {0: self.hmd} if 0 in idx else {})
        self.latest = {}
        src = SimpleNamespace(snapshot=lambda: dict(self.latest))
        self.auto = ub.AutoCalibrator(src, self.cfg, SimpleNamespace(get=lambda n: vr, close=lambda: None))
        self.auto.markers = SimpleNamespace(take=self.take)
        self.cont = ub.ContinuousCalibrator(self.cfg, self.auto, self.auto.history, src)
        self.snd = ub.VmtSender(self.cfg)
        self.snd.client = SimpleNamespace(send_message=self.got)
        self.auto.last_good = self.snd.last_good
        self.said = []
        c = self.auto.covers = fusion.Covers(self.cfg, ["marker3", "marker4", "marker5"], str, self.said.append, lambda: None)
        c.learn = self.cont.learn_here
        self.snd.covered, self.snd.room_of = c.out, self.cont.room_ready
        self.snd.follow = c.follow
        self.map = {k: (axis_angle([0, 1, 0], a), np.array(p, float)) for k, a, p in
                    (("AAA", 0.7, [1, 0.5, 0]), ("BBB", -1.9, [-0.4, 0.9, 1.1]))}
        self.slip = {"AAA": np.zeros(3), "BBB": np.zeros(3)}
        self.lost = set()
        self.was, self.steady = {}, {}

    def take(self):
        q, self.queue = self.queue, []
        return q

    def got(self, path, a):
        self.out[{20: "AAA", 21: "BBB"}[a[0]]] = (np.array(a[3:6]), np.array(a[6:10]))

    def true(self, k, where):
        return wave(self.t + (0 if k == "AAA" else 7.3), where + EYES + ([-0.2, -0.3, -0.35] if k == "AAA" else [0.2, -0.3, -0.4]))

    def run(self, seconds, where=lambda t: np.zeros(3), visible=lambda t: True, clock=None):
        off, step, last = {k: [] for k in NAMES}, [], None
        for i in range(int(seconds * 100)):
            self.t += 0.01
            clock[0] = t = self.t
            c = where(t)
            rh, ph = head(t, c + EYES)
            self.hmd = (rh, ph)
            for n, k in enumerate(NAMES):
                r, p = self.true(k, c)
                rm, tm = self.map[k]
                r_raw, p_raw = rm.T @ r, rm.T @ (p - tm) / 0.957 + self.slip[k]
                w, x, y, z = calib.matrix_to_quat_wxyz(r_raw)
                s = ub.PoseSample(k, n, 4 if k in self.lost else 2, p_raw + self.rng.normal(0, .0005, 3) if k not in self.lost
                                  else self.latest[k].position, np.array([w, -x, -y, z]), t + 0.01)
                v = (p_raw - self.slip[k] - self.was.get(k, (p_raw - self.slip[k],))[0]) / 0.01 if self.was.get(k, (0, 0))[1] is self.map[k] else np.zeros(3)
                self.was[k] = (p_raw - self.slip[k], self.map[k])
                s.motion = (v if k not in self.lost else np.zeros(3), np.zeros(4))
                self.steady.setdefault(k, ub.Steady())(s)
                self.latest[k] = s
                self.auto.history.add(s)
                self.snd.head = (t, ph)
                self.snd.send(s)
                off[k].append(np.linalg.norm(self.out[k][0] - p) * 1000)
                if i % 4 == n and visible(t):
                    rc, pc = r @ fusion.MOUNT_ROT, p + r @ fusion.MOUNT_POS
                    noise = ub.calib.quat_wxyz_to_matrix(np.r_[1, self.rng.normal(0, .012, 3)])
                    pos = rh.T @ (pc - ph)
                    pos = pos * (1 + self.rng.normal(0, .012)) + self.rng.normal(0, .0015, 3)
                    self.queue.append((t, SimpleNamespace(id=int(NAMES[k][-1]), err_px=.2, cams=2, corners=None, sure=True,
                                                          rot=rh.T @ rc @ noise, pos=pos)))
            if i % 5 == 0:
                self.auto.tick(t)
                self.cont.tick(t)
        return {k: np.array(v) for k, v in off.items()}


def world(monkeypatch, **kw):
    w, clock = World(**kw), [5000.0]
    monkeypatch.setattr(ub.time, "time", lambda: clock[0])
    monkeypatch.setattr(ub, "mark_dirty", lambda: None)
    return w, lambda *a, **k: w.run(*a, clock=clock, **k)


def test_finds_the_right_cover_and_lines_up_from_normal_movement(monkeypatch):
    w, run = world(monkeypatch)
    run(5)
    assert w.auto.covers.on == NAMES, w.said
    off = run(5)
    assert all(np.median(v) < 8 and np.percentile(v, 95) < 15 for v in off.values()), {k: np.percentile(v, [50, 95]) for k, v in off.items()}


def test_wandering_tracker_is_pulled_back_smoothly(monkeypatch):
    w, run = world(monkeypatch)
    run(6)
    t0 = w.t
    orig = w.slip["BBB"]
    worst = []
    for i in range(20):  # its map slides away 2 cm a second
        w.slip["BBB"] = orig + np.array([0.02 * (w.t - t0), 0, 0])
        worst.append(run(0.5)["BBB"].max())
    assert max(worst) < 30, worst


def test_lost_tracker_is_held_by_the_headset(monkeypatch):
    w, run = world(monkeypatch)
    run(6)
    w.lost.add("BBB")
    off = run(4)["BBB"][50:]
    assert np.median(off) < 40 and np.percentile(off, 95) < 90, np.percentile(off, [50, 95])
    w.lost.clear()
    assert np.median(run(3)["BBB"][150:]) < 12


def test_new_map_and_swapped_covers(monkeypatch):
    w, run = world(monkeypatch)
    run(6)
    w.map["BBB"] = (axis_angle([0, 1, 0], 2.0), np.array([2.0, 0, 1.0]))  # it made a new map of the room
    run(1.5)
    assert np.median(run(3)["BBB"]) < 12, w.said
    NAMES.update(AAA="marker4", BBB="marker3")
    try:
        run(9)
        assert w.auto.covers.on == NAMES, (w.auto.covers.on, w.said)
        assert np.median(run(3)["AAA"]) < 12
    finally:
        NAMES.update(AAA="marker3", BBB="marker4")


def test_lost_tracker_keeps_up_with_the_hand(monkeypatch):
    w, run = world(monkeypatch)
    run(6)
    w.lost.add("BBB")
    off = run(6)["BBB"][100:]
    assert np.median(off) < 15 and np.percentile(off, 95) < 40, np.percentile(off, [50, 95])
    assert w.auto.covers.on == NAMES


def test_found_again_in_the_wrong_place_does_not_fly_away(monkeypatch):
    w, run = world(monkeypatch)
    run(6)
    w.lost.add("BBB")
    run(2)
    w.lost.clear()
    for i in range(6):  # thinks it is metres away, somewhere else every second
        w.map["BBB"] = (axis_angle([0, 1, 0], 1.0 + i), np.array([2.0 - i, 0, 1.0]))
        assert run(1)["BBB"].max() < 130, i
    assert w.auto.covers.on == NAMES, w.said


def test_lost_from_the_start_is_shown_by_its_cover(monkeypatch):
    w, run = world(monkeypatch)
    w.cfg["per_tracker_calibration"]["BBB"] = {
        "device": "marker4", "rotation": np.eye(3).tolist(), "translation": [0, 0, 0]}
    w.latest["BBB"] = SimpleNamespace(position=np.zeros(3), key="BBB", t=0.0, status=4, quat_wxyz=np.array([1.0, 0, 0, 0]))
    w.lost.add("BBB")
    run(2)
    assert np.median(run(3)["BBB"]) < 15, w.said


def test_lost_from_the_start_and_never_seen_before_is_found_by_turning(monkeypatch):
    w, run = world(monkeypatch)
    w.latest["BBB"] = SimpleNamespace(position=np.zeros(3), key="BBB", t=0.0, status=3, quat_wxyz=np.array([1.0, 0, 0, 0]))
    w.lost.add("BBB")
    run(8)
    assert w.auto.covers.on == NAMES, w.said
    assert np.median(run(4)["BBB"]) < 15, w.said


def test_button_lines_it_up_afresh(monkeypatch):
    w, run = world(monkeypatch)
    run(6)
    f = w.auto.covers.fused["BBB"]
    f.set(f.rot, f.pos + [0.12, 0, 0])  # a bit off
    assert w.auto.covers.reset("BBB") and f.anew and not w.auto.covers.reset("nobody")
    run(0.5)
    assert not f.anew and np.median(run(1)["BBB"]) < 15


def test_a_tracker_that_got_its_name_back_gets_its_cover_back(monkeypatch):
    w, run = world(monkeypatch)
    run(5)
    covers = w.auto.covers
    # until its serial number was known, the same tracker went by another name
    covers.on = {"slot#0": covers.on["BBB"], **covers.on}
    covers.forget("BBB")
    covers.doubt.discard("BBB")
    run(3)
    assert covers.on == NAMES, w.said
    assert np.median(run(3)["BBB"]) < 15


def test_a_lost_hand_goes_along_when_you_walk_away(monkeypatch):
    w, run = world(monkeypatch)
    run(6)
    w.lost.add("BBB")
    run(1)
    start = w.t
    off = run(8, where=lambda t: np.array([min(3.0, 0.8 * (t - start)), 0, 0]), visible=lambda t: False)["BBB"]
    assert np.max(off) < 900 and np.median(off) < 450, np.percentile(off, [50, 95, 100])
    w.lost.clear()
    assert np.median(run(3, where=lambda t: np.array([3.0, 0, 0]))["BBB"][150:]) < 15


def test_a_shared_room_needs_no_lining_up(monkeypatch):
    w, run = world(monkeypatch)
    run(6)
    w.lost.add("BBB")
    run(1)
    w.map["BBB"] = w.map["AAA"]  # it got the other one's map
    w.lost.clear()
    w.cont.rooms["BBB"] = w.cont.rooms.pop("AAA", None) or ub.RoomMap()
    assert w.auto.covers.same_room("BBB", "AAA", w.t)
    assert np.median(run(3, visible=lambda t: False)["BBB"][150:]) < 40
    assert np.median(run(3)["BBB"][100:]) < 12


def fused():
    f = fusion.Fused(scale=1.0)
    f.set(np.eye(3), np.zeros(3))
    f.t = f.first = 100.0
    return f


def look(f, t, off):
    r = np.eye(3)
    return f.see(t, r @ f.mount[0], np.array(off, float) + r @ f.mount[1], np.zeros(3), np.eye(3))


def test_one_false_reading_moves_nothing_far():
    f = fused()
    assert look(f, 130.0, [0.34, 0, 0]) == "odd" and np.allclose(f.pos, 0)
    assert look(f, 190.0, [0, 0.4, 0]) == "odd" and np.allclose(f.pos, 0)  # another one a minute later
    assert look(f, 190.1, [0.01, 0, 0]) == "ok" and np.linalg.norm(f.pos) < 0.011


def test_a_nearer_false_one_is_gone_a_moment_later():
    f = fused()
    assert look(f, 130.0, [0.2, 0, 0]) == "moved"
    for i in range(1, 12):
        look(f, 130.0 + 0.03 * i, [0, 0, 0])
    assert np.linalg.norm(f.pos) < 0.03


def test_the_first_look_after_a_while_puts_the_hand_right():
    f = fused()
    assert look(f, 130.0, [0.2, 0, 0]) == "moved" and np.allclose(f.pos, [0.2, 0, 0])
    g = fused()  # (a small error too, all of it, and not a tenth)
    assert look(g, 130.0, [0.02, 0, 0]) == "ok" and np.allclose(g.pos, [0.02, 0, 0], atol=1e-6)
    look(g, 130.03, [0.01, 0, 0])
    assert abs(g.pos[0] - 0.015) < 1e-3  # and then the average of what is seen
    for i in range(60):
        look(g, 130.06 + 0.03 * i, [0.01 + 0.003 * (-1) ** i, 0, 0])
    assert abs(g.pos[0] - 0.01) < 0.002


def test_the_first_look_after_it_was_lost_puts_it_right():
    f = fused()
    r = np.eye(3)
    at = lambda t, off, **k: f.see(t, r @ f.mount[0], np.array(off, float) + r @ f.mount[1], np.zeros(3), np.eye(3), **k)
    assert at(130.0, [0.3, 0, 0], shaky=True) == "moved" and np.allclose(f.pos, [0.3, 0, 0])
    assert at(131.0, [0.31, 0, 0]) == "ok"
    turned = fusion.turn(np.array([0, 0.5, 0]))  # it doesn't even look the right way: not on one picture
    assert f.see(140.0, turned @ f.mount[0], np.array([0.9, 0, 0]), np.zeros(3), np.eye(3), shaky=True) == "odd"
    assert at(150.0, [2.5, 0, 0], shaky=True) == "odd"


def test_one_glimpse_after_it_was_lost_is_enough_for_the_hand(monkeypatch):
    w, run = world(monkeypatch)
    w.auto.covers.whole_since = w.auto.history.whole_since
    run(6)
    w.lost.add("BBB")
    run(1.5, visible=lambda t: False)
    w.map["BBB"] = (w.map["BBB"][0], w.map["BBB"][1] + [0.25, 0, 0.1])  # found again, 27 cm from where it is
    w.lost.clear()
    run(0.3, visible=lambda t: False)
    start = w.t
    run(0.4, visible=lambda t: t - start < 0.05)
    assert np.median(run(1, visible=lambda t: False)["BBB"]) < 40, w.said


def tipped(f, t, deg, off=(0, 0, 0)):
    r = fusion.turn(np.array([np.radians(deg), 0, 0]))
    return f.see(t, r @ f.mount[0], np.array(off, float) + r @ f.mount[1], np.zeros(3), np.eye(3))


def test_a_code_read_as_tipped_the_other_way_is_not_used():
    f = fused()
    assert {tipped(f, 101.0 + 0.04 * i, 70, (0.4, 0, 0)) for i in range(40)} == {"misread"}
    assert np.allclose(f.pos, 0) and np.allclose(f.rot, np.eye(3))
    g = fusion.Fused(scale=1.0)  # (nor to line it up in the first place)
    assert {tipped(g, 1.0 + 0.04 * i, 70) for i in range(40)} == {"misread"} and g.rot is None


def test_glimpses_that_agree_put_the_hand_back():
    f = fused()
    assert [look(f, 130.0 + 1.5 * i, [0.5, 0, 0.1]) for i in range(2)] == ["odd", "moved"]
    assert np.linalg.norm(f.pos - [0.5, 0, 0.1]) < 0.03


def test_glimpses_that_do_not_agree_move_nothing():
    f = fused()
    for i, off in enumerate(([0.5, 0, 0], [0, 0.5, 0], [-0.5, 0, 0], [0, 0, 0.5], [0.4, 0.4, 0])):
        assert look(f, 130.0 + 1.5 * i, off) != "moved", i
    assert np.allclose(f.pos, 0)


def started_again_with_the_covers_swapped(w, anew):
    """The next session: both covers were put on the other tracker meanwhile."""
    covers, per = w.auto.covers, w.cfg["per_tracker_calibration"]
    per["AAA"]["device"], per["BBB"]["device"] = "marker4", "marker3"  # (what it remembers is the other way round from what is worn)
    w.cfg["cover_of"] = {"AAA": "marker4", "BBB": "marker3"}
    if anew:
        w.cfg["covers_anew"] = ["AAA", "BBB"]
    c = w.auto.covers = fusion.Covers(w.cfg, ["marker3", "marker4", "marker5"], str, w.said.append, lambda: None)
    c.learn = w.cont.learn_here
    w.snd.covered, w.snd.follow = c.out, c.follow
    return covers


def test_new_covers_are_matched_by_how_they_move(monkeypatch):
    w, run = world(monkeypatch)
    run(6)
    started_again_with_the_covers_swapped(w, True)
    off = run(6)
    assert w.auto.covers.on == NAMES and w.cfg["covers_anew"] == [], w.said
    assert all(v.max() < 60 for v in off.values()), {k: v.max() for k, v in off.items()}  # no hand jumped to the other side
    assert w.cfg["cover_of"] == NAMES


def test_one_camera_counts_less_for_the_distance_than_for_the_direction():
    ray, r = np.array([0, 0, -1.0]), np.eye(3)
    f, both = fused(), fused()
    for i in range(12):
        for g, flat in ((f, fusion.Fused.flattened(ray)), (both, None)):
            g.see(100.04 + 0.04 * i, r @ g.mount[0], np.array([0.02, 0, 0.02]) + r @ g.mount[1], np.zeros(3), r, flat=flat)
    assert abs(f.pos[0] - both.pos[0]) < 0.004 and f.pos[2] < 0.6 * both.pos[2] and f.pos[2] > 0.001
    for i in range(400):  # but what stays wrong is put right
        f.see(101 + 0.04 * i, r @ f.mount[0], np.array([0.02, 0, 0.02]) + r @ f.mount[1], np.zeros(3), r, flat=fusion.Fused.flattened(ray))
    assert np.allclose(f.pos, [0.02, 0, 0.02], atol=0.003)


def test_a_resting_hand_keeps_its_distance_when_only_one_camera_reads_it():
    """One camera reads the distance 5 cm too long, for as long as the hand rests: seen now and then or all the time."""
    f, ray = fused(), np.array([0, 0, -.6])
    r, p = f.mount[0], f.mount[1]  # (the cover of a tracker that lies at 0, 0, 0)
    f.see(130.0, r, p, np.zeros(3), np.eye(3))
    for i in range(5):
        f.see(136.0 + 6 * i, r, p + [.004, 0, -.05], np.zeros(3), np.eye(3), ray=ray)
        assert abs(f.pos[2]) < .02 and abs(f.pos[0]) < .006, f.pos
    for i in range(150):
        f.see(161.0 + .033 * i, r, p + [.004, 0, -.05], np.zeros(3), np.eye(3), ray=ray)
    assert abs(f.pos[2]) < .02 and abs(f.pos[0] - .004) < .001
    f.see(170.0, r, p + [0, 0, -.2], np.zeros(3), np.eye(3), ray=ray)  # (that far off it is really somewhere else)
    assert f.pos[2] < -.15


def test_after_being_lost_the_old_place_counts_again():
    """Its own last place stands still while it is lost, and the headset says where the hand is. Found again it knows
    the room as before: not what came out meanwhile (else it is half a metre wrong for minutes)."""
    key = "T1"
    from fusion import Covers
    c = Covers({"cover_of": {key: "marker7"}}, ["marker7"], str, lambda *a: None, lambda: None)
    f = c.fused[key] = fused()
    c.on[key] = "marker7"
    c.whole_since = lambda k: whole[0]
    whole, r, p = [0.0], f.mount[0], f.mount[1]
    stuck = np.array([.36, .34, .1])  # (its last place, off in a fast turn)
    whole[0] = 1e18
    for i in range(20):
        c.sight("marker7", 140 + .05 * i, r, p + [0, .02, 0], {key: (stuck, np.eye(3), False)})
    assert np.linalg.norm(f.pos + f.scale * (f.rot @ stuck) - [0, .02, 0]) < .01  # held where the headset sees it
    whole[0] = 142.0
    assert c.found_itself(key, 142.0, np.zeros(3)) and np.linalg.norm(f.pos) < .01
    assert not c.found_itself(key, 142.1, np.zeros(3))  # (once)
    # ... and when it wakes up in another room of its own the hand stays where it was seen
    whole[0] = 1e18
    c.sight("marker7", 150, r, p, {key: (stuck, np.eye(3), False)})
    whole[0] = 151.0
    assert c.found_itself(key, 151.0, np.array([3.0, 0, 0]))
    assert np.linalg.norm(f.pos + f.scale * (f.rot @ [3.0, 0, 0])) < .01
