"""Bad views in a copy of the room: found by numbers, taken out of a second copy, the first one never touched."""
import hashlib
import json
import sqlite3
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fakeroom as fr  # noqa: E402
import roomclean as rc  # noqa: E402
import vault  # noqa: E402

BED = (5.2, 0.9, 0.7)


def prints(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file() and p.name != "room.json"}


def test_a_clean_room_stays_untouched(tmp_path):
    d = fr.build(tmp_path / "a", more=fr.stay(5, 16000, 600_000, BED))
    was = prints(d)
    out = rc.clean(d)
    assert (out["bad"], out["good"], out["cleaned"]) == (0, 74, False) and out["text"] == "All 74 views are good."
    assert prints(d) == was and not (d / "cleaned").exists() and not (d / "cleaned.part").exists()
    assert json.loads((d / "room.json").read_text())["checked"]["good"] == 74


@pytest.mark.parametrize("missing, fits", [(1, True), (5, False)])
def test_a_view_that_is_not_in_the_word_list(tmp_path, missing, fits):
    """The tracker that made the room leaves one view out of it."""
    d = fr.build(tmp_path / "a", more=fr.stay(0, 17000, 700_000, BED), lost=fr.flight(0, 16021, 649_000, (3.0, 2.5, 1.0)))
    for k in sorted(rc.Room(d).good)[-missing:]:
        _sql(d / "general.db", f"DELETE FROM database WHERE keyframe_id={k[1]}")
    out = rc.clean(d)
    assert bool(out["cleaned"]) is fits
    assert not fits or out["bad"] >= 30 and not rc.Room(d / "cleaned").faults()


@pytest.mark.parametrize("dev", [5, 0])  # a tracker with the shared room, and the one that made it
def test_a_flight_is_taken_out(tmp_path, dev):
    lost = fr.flight(dev, 16021, 649_000, (3.0, 2.5, 1.0))
    assert np.linalg.norm(lost[-1][2] - lost[0][2]) > 15
    d = fr.build(tmp_path / "a", more=fr.stay(dev, 17000, 700_000, BED), lost=lost)
    was, before = prints(d), rc.Room(d)
    assert not before.faults()
    out = rc.clean(d)
    new = rc.Room(d / "cleaned")
    gone = set(before.good) - set(new.good)
    # (the first few still see the real room from where they really are: those may stay)
    assert {v[0] for v in lost if np.linalg.norm(v[2] - lost[0][2]) > 1.2} <= gone <= {v[0] for v in lost}
    assert out["bad"] == len(gone) >= 30 and out["good"] + out["bad"] == 113 and out["cleaned"]
    assert prints(d) == was  # the copy itself: not a byte
    assert not new.faults() and not gone & (set(new.views) | new.words | new.pictures)
    assert not any(k in gone for x in new.points.values() for k, _ in x["seen"])
    assert not any(k in gone for names in new.map_lists.values() for k in names)
    assert all(len(x["seen"]) > 2 and x["obs"] == len(x["seen"]) for x in new.points.values() if not x["bad"])
    assert new.about["id"] != before.about["id"] and new.about["room"] == before.about["room"]
    assert not [k for k in before.good if k not in gone and k not in new.views]
    assert {k: p.tolist() for k, p in new.at.items()} == {k: p.tolist() for k, p in before.at.items() if k not in gone}
    assert rc.clean(d / "cleaned")["bad"] == 0  # nothing more to find
    assert rc.best(d) == d / "cleaned"
    top = [k for k in new.good if new.views[k]["parent"] not in new.views]
    assert top == [(0, 2)]
    for k in new.good:  # everybody still hangs on the first view
        steps = 0
        while k != (0, 2):
            k, steps = new.views[k]["parent"], steps + 1
            assert steps < 200
    con = sqlite3.connect(d / "cleaned" / "map_3.db")
    for a, b, order, w in con.execute("SELECT o.deviceId, o.mnId, o.data, w.data FROM KeyFrame_container o JOIN KeyFrame_container w "
                                      "ON o.deviceId=w.deviceId AND o.mnId=w.mnId WHERE o.name='mvpOrderedConnectedKeyFrames' AND w.name='mvOrderedWeights'"):
        named = dict(zip(rc.ids(order), struct.unpack(f"<{len(w or b'') // 4}i", w or b"")))
        (m,), = con.execute("SELECT data FROM KeyFrame_container WHERE deviceId=? AND mnId=? AND name='mConnectedKeyFrameWeights'", (a, b))
        assert named == {k: struct.unpack_from("<i", m, 24 * i + 16)[0] for i, k in enumerate(rc.ids(m, 24))}
    con.close()


def test_the_pictures_are_really_gone(tmp_path):
    d = fr.build(tmp_path / "a", lost=fr.flight(5, 16021, 649_000, (3.0, 2.5, 1.0), n=30), pictures=5000)
    con = sqlite3.connect(d / "kf_3.db")
    one = con.execute("SELECT data FROM KeyFrame_pyramid WHERE deviceId=5 AND mnId=16040").fetchone()[0][:64]
    con.close()
    assert rc.clean(d)["cleaned"]
    assert one in (d / "kf_3.db").read_bytes() and one not in (d / "cleaned" / "kf_3.db").read_bytes()


@pytest.mark.parametrize("seed", range(6))
def test_flights_in_all_directions(tmp_path, seed):
    r = np.random.default_rng(seed)
    way = r.normal(size=3)
    lost = fr.flight(5, 16021, 649_000, r.uniform([1, 1, 0.5], [5, 4, 1.5]), n=int(r.integers(15, 40)), speed=r.uniform(0.8, 3), way=way)
    d = fr.build(tmp_path / "a", more=fr.stay(5, 17000, 700_000, r.uniform([0.5, 0.5, 0.4], [5.5, 4.5, 1.5]), seed=seed + 1), lost=lost, seed=seed)
    gone = rc.lost_views(rc.Room(d))
    far = {v[0] for v in lost if np.linalg.norm(v[2] - lost[0][2]) > 5}
    assert far and far <= set(gone) and set(gone) <= {v[0] for v in lost}


def test_walking_to_the_far_end_of_a_big_room_is_no_flight(tmp_path):
    walk = [((5, 16000 + k), 600_000.0 + 1000 * k, np.array([3.0 - 0.75 * k, 2.5, 1.2]), 0.0, 0.0) for k in range(14)]  # 0.75 m/s, 10 m
    d = fr.build(tmp_path / "a", more=walk)
    assert rc.lost_views(rc.Room(d)) == {}


def test_lying_on_the_floor_and_reaching_up_is_fine(tmp_path):
    d = fr.build(tmp_path / "a", more=fr.stay(5, 16000, 600_000, (2, 2, 0.1)) + fr.stay(5, 17000, 700_000, (2, 2, 2.2), seed=4))
    assert rc.lost_views(rc.Room(d)) == {}


def test_too_much_is_left_alone(tmp_path):
    d = fr.build(tmp_path / "a", lost=fr.flight(5, 16021, 649_000, (3.0, 2.5, 1.0), n=60))
    out = rc.clean(d)
    assert not out["cleaned"] and out["bad"] > 40 and "sweep" in out["text"] and not (d / "cleaned").exists()


def _sql(path, *lines):
    con = sqlite3.connect(path)
    for x in lines:
        con.execute(*x) if isinstance(x, tuple) else con.execute(x)
    con.commit()
    con.close()


@pytest.mark.parametrize("harm", [
    lambda d: _sql(d / "map_3.db", "DELETE FROM KeyFrame_main WHERE mnId=24"),  # the others still name it
    lambda d: _sql(d / "map_3.db", "DELETE FROM MapPoint_main WHERE mnId=82"),
    lambda d: _sql(d / "map_3.db", "DROP TABLE KeyFrame_container"),
    lambda d: _sql(d / "map_3.db", "ALTER TABLE MapPoint_main RENAME COLUMN nObs TO other"),
    lambda d: _sql(d / "map_3.db", "UPDATE KeyFrame_container SET data=x'00' WHERE name='mTcw_0' AND mnId=24"),
    lambda d: _sql(d / "map_3.db", ("UPDATE KeyFrame_container SET data=? WHERE name='mTcw_0' AND mnId=24", (struct.pack("<7f", 0, 0, 0, 1, float("nan"), 0, 0),))),
    lambda d: _sql(d / "kf_3.db", "DELETE FROM KeyFrame_pyramid WHERE mnId=24"),
    lambda d: _sql(d / "general.db", "DELETE FROM multimap_file"),
    lambda d: (d / "kf_3.db").unlink(),
    lambda d: (d / "map_3.db").write_bytes((d / "map_3.db").read_bytes()[:200_000]),  # cut off
    lambda d: (d / "map_3.db").write_bytes(b""),
    lambda d: (d / "general.db").write_bytes(b"not a database at all" * 100),
])
def test_a_broken_copy_is_refused_not_repaired(tmp_path, harm):
    d = fr.build(tmp_path / "a", lost=fr.flight(5, 16021, 649_000, (3.0, 2.5, 1.0), n=30))
    harm(d)
    was = prints(d)
    out = rc.clean(d)
    assert not out["cleaned"] and out["bad"] is None and out["text"], out
    assert prints(d) == was and not (d / "cleaned").exists() and not (d / "cleaned.part").exists()


def test_older_copies_are_checked_once(tmp_path):
    fr.build(tmp_path / "2026 Left", lost=fr.flight(5, 16021, 649_000, (3.0, 2.5, 1.0), n=30))
    logs = []
    rc.unchecked(tmp_path, logs.append)
    rc.unchecked(tmp_path, logs.append)
    assert len(logs) == 1 and (tmp_path / "2026 Left" / "cleaned" / "map_3.db").is_file()
    vault.tidy(tmp_path)
    assert (tmp_path / "2026 Left" / "cleaned").is_dir()
