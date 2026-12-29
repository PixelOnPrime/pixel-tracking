"""SlimeVR: the messages, and thigh trackers that slowly turn away being set
straight. (Also tried against the real SlimeVR server 21.1.0.)"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import slimevr_link as sl
from fusion import turn
from slimevr_link import about_up, wrap


def tilt(d, axis=0):
    v = np.zeros(3)
    v[axis] = np.radians(d)
    return turn(v)


def test_messages_read_back():
    h = sl.Table.root(sl.ask_for_reset(7)).tables(1)[0]
    assert h.u8(1) == 3 and h.table(2).u8(0) == sl.YAW and h.table(2).bytes_(1) == bytes([7])
    assert h.table(2).floats(2, 1) == (0.0,)
    f = sl.Table.root(sl.ask_for_data(15)).tables(0)[0].table(1).tables(0)[0]
    assert struct.unpack_from("<H", f.b, f.pos(0))[0] == 15 and f.table(1).u8(1) == 1 and f.table(1).table(0).u8(8) == 1


class FakeSlime(sl.SlimeLink):
    """Behaves like SlimeVR: a yaw reset makes a part point where the head looks."""

    def __init__(self):
        super().__init__(lambda m: None)
        self.fix, self.asked = {6: 0.0, 7: 0.0}, 0

    def reset_yaw(self, part):
        self.fix[part] += sl.looks(self.turned[1][-1][1]) - sl.heading(self.turned[part][-1][1])
        self.asked += 1
        self.resets.append((self.now, sl.YAW, (part,)))
        return True


def play(seconds, rate, noise=0.03, plate=True, slip=0.0):
    rng, link, said = np.random.default_rng(3), FakeSlime(), []
    legs = sl.Legs(link, said.append)
    link.resets.append((1000.0, sl.FULL, ()))
    sits, room, queue, off = tilt(80) @ tilt(20, 1), about_up(70), [], []
    for i in range(int(seconds * 50)):
        t = link.now = 1000.02 + i * 0.02
        s = t - 1000
        head = about_up(35 * np.sin(0.5 * s)) @ tilt(20 + 10 * np.sin(0.3 * s))
        leg = about_up(12 + 15 * np.sin(0.33 * s)) @ tilt(-60 + 25 * np.sin(0.25 * s)) @ tilt(5 * np.sin(0.8 * s), 1)
        link.turned.setdefault(1, sl.deque(maxlen=80)).append((t, head))
        forward = about_up(slip)  # SlimeVR's forward is never exactly right
        shown = about_up(rate * s + link.fix[6]) @ forward @ leg @ forward.T
        link.turned.setdefault(6, sl.deque(maxlen=80)).append((t, shown))
        m = shown @ (forward @ leg @ forward.T).T
        off.append(abs(np.degrees(np.arctan2(m[0, 2] - m[2, 0], m[0, 0] + m[2, 2]))))
        if i % 2 == 0 and plate and s % 20 < 13:
            queue.append((t, room @ leg @ sits @ turn(rng.normal(0, noise, 3)), room @ head))
        while queue and t - queue[0][0] > 0.08:
            a = queue.pop(0)
            legs.sight(0, *a, now=t)
    return np.array(off), link, said


def test_a_leg_that_turns_away_is_set_straight():
    off, link, said = play(300, 0.1)
    assert off[-1] < 10 and np.median(off[len(off) // 3:]) < 6 and link.asked >= 3, (np.median(off), link.asked, said)
    assert 0.1 * 300 > 25  # what it would have been without


def test_also_when_slimevrs_forward_is_a_bit_off():
    off, link, said = play(300, -0.1, slip=9)
    assert np.median(off[len(off) // 3:]) < 7 and link.asked >= 3, (np.median(off), said)


def test_a_steady_leg_is_left_alone():
    off, link, said = play(120, 0.0)
    assert link.asked == 0 and off.max() < 0.01, said


def test_nothing_happens_without_a_reset_of_your_own():
    link, legs = FakeSlime(), None
    legs = sl.Legs(link, print)
    for i in range(300):
        t = link.now = 1000 + i * 0.02
        for part in (1, 6):
            link.turned.setdefault(part, sl.deque(maxlen=80)).append((t, about_up(i * 0.1)))
        legs.sight(0, t, np.eye(3), np.eye(3), now=t)
    assert link.asked == 0 and legs.legs[6].sits is None


def after_a_reset(kind, unseen, moved=0.0, rate=0.05, again=100.0, seconds=700):
    """You reset at `again` seconds, and the plate is not in view for `unseen` seconds after it."""
    rng, link, said = np.random.default_rng(5), FakeSlime(), []
    legs = sl.Legs(link, said.append)
    link.resets.append((1000.0, sl.FULL, ()))
    sits, queue, off, extra = tilt(80) @ tilt(20, 1), [], [], np.eye(3)
    for i in range(int(seconds * 50)):
        t = link.now = 1000.02 + i * 0.02
        s = t - 1000
        head = about_up(35 * np.sin(0.5 * s)) @ tilt(20 + 10 * np.sin(0.3 * s))
        leg = about_up(12 + 15 * np.sin(0.33 * s)) @ tilt(-60 + 25 * np.sin(0.25 * s)) @ tilt(5 * np.sin(0.8 * s), 1)
        if i == int(again * 50):
            link.fix[6] = -rate * s + 2.0  # (nobody stands exactly the same twice)
            sits = sits if not moved else tilt(moved, 1) @ sits
            extra = tilt(3)
            link.resets.append((t, kind, ()))
        link.turned.setdefault(1, sl.deque(maxlen=80)).append((t, head))
        shown = about_up(rate * s + link.fix[6]) @ leg @ extra
        link.turned.setdefault(6, sl.deque(maxlen=80)).append((t, shown))
        off.append(abs(wrap(rate * s + link.fix[6])))
        if i % 2 == 0 and s % 20 < 13 and not again <= s < again + unseen:
            queue.append((t, leg @ sits @ turn(rng.normal(0, 0.03, 3)), head))
        while queue and t - queue[0][0] > 0.08:
            legs.sight(0, *queue[0], now=queue.pop(0)[0] + 0.1)
    return np.array(off), link, said, legs


def test_a_reset_is_soon_followed_when_the_plate_is_seen():
    for kind in (sl.FULL, sl.YAW, sl.MOUNTING):
        off, link, said, legs = after_a_reset(kind, 5)
        assert legs.legs[6].sits is not None and np.median(off[-15000:]) < 6 and off[-15000:].max() < 14, (kind, said)


def test_a_plate_seen_long_after_the_reset_still_helps():
    for kind in (sl.FULL, sl.YAW):
        off, link, said, legs = after_a_reset(kind, 300)
        assert off[390 * 50] > 12  # it had turned away, unseen
        assert legs.legs[6].sits is not None and np.median(off[-12000:]) < 6, (kind, np.median(off[-12000:]), said)


def test_a_plate_that_moved_is_learned_again_even_late():
    off, link, said, legs = after_a_reset(sl.FULL, 5, moved=40)
    assert np.median(off[-15000:]) < 6, (np.median(off[-15000:]), said)
    off, link, said, legs = after_a_reset(sl.FULL, 300, moved=40)
    # it can not know how far it turned before; from then on it stays
    assert "as it stands now" in " ".join(said) and off[-12000:].max() < off[430 * 50] + 12, said


def test_a_lid_takes_over_from_the_plate_and_finds_the_part_in_use():
    link, said = FakeSlime(), []
    kept = {}
    legs = sl.Legs(link, said.append, kept)
    legs._found(legs._leg(sl.LEFT_THIGH, 0), sl.LEFT_THIGH, (np.eye(3), np.eye(3)), "ok")
    assert sl.Legs(link, said.append, kept)._leg(sl.LEFT_THIGH, 0).old is not None
    assert sl.Legs(link, said.append, kept)._leg(sl.LEFT_THIGH, 11).old is None  # sits differently
    for part in (sl.HEAD, sl.UPPER_CHEST, sl.WAIST):
        link.turned[part] = sl.deque([(1000.0, np.eye(3))])
    legs.sight(9, 1000.0, np.eye(3), np.eye(3), 1000.0)
    legs.sight(10, 1000.0, np.eye(3), np.eye(3), 1000.0)
    assert set(legs.legs) == {sl.LEFT_THIGH, sl.UPPER_CHEST, sl.WAIST}
