"""Fine tuning finds how a crookedly stuck cover sits, from slow turning, and
leaves everything alone when it can't be sure."""
import numpy as np
from types import SimpleNamespace as NS

import finetune
import fusion
import utk_bridge as ub
from fusion import MOUNT_POS, MOUNT_ROT, turn
from test_calib import axis_angle


def cover_rows(true_rot, true_pos, seconds=34.0, noise=1.0, seed=0, flat=False, drift=0.002, slip=0.0):
    """Slow turning 35 cm in front of the headset, with real-life errors."""
    rng, out = np.random.default_rng(seed), []
    room_r, room_p = axis_angle([0, 1, 0], 0.7), np.array([1.0, .5, 0])
    for i in range(int(seconds * 25)):
        t = i / 25
        size = np.radians([4 if flat else 38, 40, 4 if flat else 34])
        r = axis_angle([1, 0, 0], size[0] * np.sin(.9 * t)) @ axis_angle([0, 1, 0], size[1] * np.sin(.63 * t + 1)) @ \
            axis_angle([0, 0, 1], size[2] * np.sin(.77 * t + 2)) @ axis_angle([0, 1, 0], .4)
        p = np.array([.05 * np.sin(.4 * t), 1.3 + .04 * np.sin(.5 * t), -.35 + .05 * np.sin(.31 * t)])
        m = true_pos + np.array([0, slip * (t > seconds / 2), 0])
        c, rc = p + r @ m, r @ true_rot
        c = c + noise * (np.array([.0015, .001, .002]) * np.sin(np.array([.8, 1.1, .7]) * t) + rng.normal(0, .001, 3))
        rc = turn(noise * rng.normal(0, .008, 3)) @ rc
        raw_p = room_r.T @ (p - room_p - np.array([drift * t, 0, 0])) / fusion.SCALE + noise * rng.normal(0, .0003, 3)
        out.append((1000 + t, rc, c, room_r.T @ r, raw_p))
    return out


class Covers:
    def __init__(self):
        self.watch, self.head_rot, self.fit = None, np.eye(3), {}

    def mount(self, cover):
        return self.fit.get(cover, (MOUNT_ROT, MOUNT_POS))

    def set_mount(self, cover, rot, pos):
        self.fit[cover] = (rot, pos)


def play(monkeypatch, rows, covers=None):
    clock = [1000.0]
    monkeypatch.setattr(finetune.time, "time", lambda: clock[0])
    covers, said = covers or Covers(), []
    job = finetune.FineTuning(covers, [("T", "marker4")], str, str, lambda m: None, NS(say=lambda m, **k: said.append(m)))
    for t, rc, c, rt, p in rows:
        clock[0] = t + .05
        if covers.watch:
            covers.watch("T", "marker4", t, rc, c, p, rt, True)
        job.tick(None, clock[0])
    for _ in range(200):
        clock[0] += 1
        job.tick(None, clock[0])
    return job, covers, said


TRUE_ROT, TRUE_POS = turn(np.radians([1.5, -2.0, 1.0])) @ MOUNT_ROT, MOUNT_POS + [.003, -.002, .0025]


def test_solver_is_exact_without_noise():
    rows = cover_rows(TRUE_ROT, TRUE_POS, noise=0, drift=0)
    pieces = [tuple(np.array([r[k] for r in rows[i:i + 100]]) for k in (1, 2, 3, 4, 0)) for i in range(0, 800, 100)]
    rot, pos, left = finetune.solve_mount(pieces, MOUNT_ROT, MOUNT_POS)
    assert np.linalg.norm(pos - TRUE_POS) < 1e-5 and np.abs(rot - TRUE_ROT).max() < 1e-5 and left.max() < 1e-5


def test_crooked_cover_is_measured(monkeypatch):
    for seed in range(4):
        job, covers, said = play(monkeypatch, cover_rows(TRUE_ROT, TRUE_POS, seed=seed, seconds=80))
        assert job.phase == "done", (job.message, said)
        rot, pos = covers.fit["marker4"]
        assert np.linalg.norm(pos - TRUE_POS) < .0016, (pos - TRUE_POS) * 1000
        assert np.degrees(np.linalg.norm(fusion.turn_of(rot @ TRUE_ROT.T))) < .6
        assert covers.watch is None


def test_only_turned_one_way_changes_nothing(monkeypatch):
    job, covers, said = play(monkeypatch, cover_rows(TRUE_ROT, TRUE_POS, seconds=100, flat=True))
    assert job.phase == "failed" and not covers.fit and "turned enough" in job.message
    assert any(h in said for h in finetune.FineTuning.HINTS)


def test_never_seen(monkeypatch):
    job, covers, _ = play(monkeypatch, [])
    assert job.phase == "failed" and "wasn't seen" in job.message and not covers.fit


def test_loose_cover_changes_nothing(monkeypatch):
    far = MOUNT_POS + [.03, 0, 0]
    job, covers, _ = play(monkeypatch, cover_rows(TRUE_ROT, far, seconds=80))
    assert job.phase == "failed" and not covers.fit and "Check" in job.message


def test_new_fit_moves_the_tracker_but_not_the_cover():
    cfg = {}
    c = fusion.Covers(cfg, ["marker4"], str, lambda m: None, lambda: None)
    rows = cover_rows(TRUE_ROT, TRUE_POS, noise=0, drift=0)
    for t, rc, p, rt, raw in rows[:400]:
        c.sight("marker4", t, rc, p, {"T": (raw, rt, True)})
    assert c.on == {"T": "marker4"}
    c.set_mount("marker4", TRUE_ROT, TRUE_POS)
    t, rc, p, rt, raw = rows[399]
    here, turned = c.fused["T"].place(raw, rt)
    want_r = rc @ TRUE_ROT.T
    assert np.linalg.norm(here - (p - want_r @ TRUE_POS)) < .004
    assert np.abs(turned - want_r).max() < .06
    assert np.allclose(fusion.Covers(cfg, ["marker4"], str, print, print).mount("marker4")[1], TRUE_POS)  # kept for next time
    c.set_mount("marker4", None)
    assert np.allclose(c.mount("marker4")[1], MOUNT_POS)


def test_damaged_settings_fall_back_to_the_drawing():
    for bad in ({}, {"rotation": [1], "offset": [0, 0, 0]}, {"rotation": np.eye(3).tolist(), "offset": [9, 9, 9]}, "x"):
        c = fusion.Covers({"cover_fit": {"marker4": bad}}, ["marker4"], str, print, print)
        assert np.allclose(c.mount("marker4")[1], MOUNT_POS)


def test_lying_still_is_not_measured(monkeypatch):
    rows = cover_rows(TRUE_ROT, TRUE_POS, seconds=8)
    still = [(rows[-1][0] + .04 * (i + 1), *rows[-1][1:]) for i in range(500)]
    covers = Covers()
    job = finetune.FineTuning(covers, [("T", "marker4")], str, str, lambda m: None)
    job.rows = rows + still
    assert all(np.ptp(p[4]) > 0 and p[4].max() < still[25][0] + 5 for p in job._pieces())


def test_covers_keep_correcting_while_it_runs(monkeypatch):
    """The app pauses the automatic calibration for one by hand, not for this."""
    ran = []

    class Stop(Exception):
        pass

    for job, expected in ((NS(active=True, tick=lambda vr, now: None, with_tracking=True), ["auto", "cont"]),
                          (NS(active=True, tick=lambda vr, now: None), []), (None, ["auto", "cont"])):
        ran.clear()
        e = ub.Engine.__new__(ub.Engine)
        e.link, e.wizard, e.cfg, e.job, e.linger_since = None, None, {}, job, None
        e.source = NS(button_presses=[], snapshot=lambda: {})
        e.auto = NS(tick=lambda now: ran.append("auto"), dev_hist={})
        e.cont = NS(tick=lambda now: ran.append("cont"))

        class Sender:
            @property
            def runaway(self):
                raise Stop
        e.sender = Sender()
        try:
            e.step(1000.0)
        except Stop:
            pass
        assert ran == expected, (job, ran)
