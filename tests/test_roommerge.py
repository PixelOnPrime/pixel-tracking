"""Several copies of one scan put together."""
import hashlib
import sqlite3
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fakeroom as fr  # noqa: E402
import roomclean as rc  # noqa: E402
import roommerge as rm  # noqa: E402
import vault  # noqa: E402

BED, DESK = (5.2, 0.9, 0.7), (0.8, 4.0, 1.1)


def prints(*folders):
    return [hashlib.sha256(p.read_bytes()).hexdigest() for f in folders for p in sorted(f.iterdir()) if p.is_file()]


def two(tmp_path, **more):
    a = fr.build(tmp_path / "a", more=fr.stay(0, 9000, 600_000, BED, n=8))
    b = fr.build(tmp_path / "b", more=fr.stay(5, 9000, 900_000, DESK, n=8, seed=3), loaded=True, **more)
    return a, b


def test_each_brings_its_places(tmp_path):
    a, b = two(tmp_path)
    was = prints(a, b)
    out = rm.merge([a, b], tmp_path / "m")
    new, one, other = (rc.Room(x) for x in (tmp_path / "m", a, b))
    assert out["views"] == 72 + out["added"] and 6 <= out["added"] <= 8 and not out["skipped"], out
    assert prints(a, b) == was and new.faults() == [] and rc.lost_views(new) == {}
    assert new.about["id"] not in (one.about["id"], other.about["id"]) and new.about["room"] == 3
    at_desk = [k for k in new.good if k[0] == 5]
    assert len(at_desk) == out["added"] and all(np.allclose(new.at[k], other.at[k], atol=1e-6) for k in at_desk)
    links = new.links()
    assert min(links[k] for k in at_desk) >= rc.LINKS
    base_links = (rc.Room(a).links() if len(one.good) else {})
    assert all(links[k] >= base_links[k] for k in one.good)
    for p, x in new.points.items():
        if not x["bad"]:
            assert x["obs"] == len(x["seen"]) == len(set(x["seen"])) > 2
    # neighbours know each other both ways, in order
    con = sqlite3.connect(tmp_path / "m" / "map_3.db")
    near = {(d, i): {k: struct.unpack_from("<i", b_, 24 * n + 16)[0] for n, k in enumerate(rc.ids(b_, 24))}
            for d, i, b_ in con.execute("SELECT deviceId, mnId, data FROM KeyFrame_container WHERE name='mConnectedKeyFrameWeights'")}
    for k in at_desk:
        assert near[k] and all(near[x][k] == w for x, w in near[k].items())
    for d, i, w in con.execute("SELECT deviceId, mnId, data FROM KeyFrame_container WHERE name='mvOrderedWeights'"):
        w = struct.unpack(f"<{len(w or b'') // 4}i", w or b"")
        assert list(w) == sorted(w, reverse=True) and len(w) == len(near[(d, i)])
    con.close()


def test_the_same_number_for_two_things(tmp_path):
    """Both trackers called theirs 9000, 9007 ... and both are kept."""
    a = fr.build(tmp_path / "a", more=fr.stay(5, 9000, 600_000, BED, n=8))
    b = fr.build(tmp_path / "b", more=fr.stay(5, 9000, 900_000, DESK, n=8, seed=3))
    out = rm.merge([a, b], tmp_path / "m")
    new = rc.Room(tmp_path / "m")
    assert out["added"] >= 6 and new.faults() == [] and len([k for k in new.good if k[0] == 5]) == 8 + out["added"]
    con = sqlite3.connect(tmp_path / "m" / "map_3.db")
    assert con.execute("SELECT min(nextId) FROM KeyFrame_main").fetchone()[0] > max(k[1] for k in new.views)
    con.close()


def test_a_copy_that_learned_nothing_new_changes_nothing(tmp_path):
    a = fr.build(tmp_path / "a", more=fr.stay(0, 9000, 600_000, BED, n=8))
    b = fr.build(tmp_path / "b")
    out = rm.merge([a, b], tmp_path / "m")
    assert out["added"] == 0 and rc.Room(tmp_path / "m").about["id"] == rc.Room(a).about["id"]
    assert set(rc.Room(tmp_path / "m").views) == set(rc.Room(a).views)


def test_only_copies_of_the_same_scan(tmp_path):
    a, b = two(tmp_path)
    c = fr.build(tmp_path / "c", seed=9, number=4, more=fr.stay(5, 9000, 900_000, DESK, n=8))
    d = fr.build(tmp_path / "d", seed=9, more=fr.stay(5, 9000, 900_000, DESK, n=8))  # same number and time, other points
    out = rm.merge([a, c, d], tmp_path / "m")
    # (which of a and d is right can't be told from two; what counts is that they aren't mixed)
    assert out["added"] == 0 and out["skipped"].pop("c") == "another scan" and list(out["skipped"].values()) == ["its points lie elsewhere"]


def test_points_that_moved_are_not_trusted(tmp_path):
    a, b = two(tmp_path, wrong_by=0.6)
    assert rm.merge([a, b], tmp_path / "m")["skipped"] == {"b": "its points lie elsewhere"}


def test_bad_views_never_get_in(tmp_path):
    a = fr.build(tmp_path / "a", more=fr.stay(0, 9000, 600_000, BED, n=8))
    b = fr.build(tmp_path / "b", more=fr.stay(5, 9000, 900_000, DESK, n=8, seed=3), lost=fr.flight(5, 17000, 990_000, (3, 2.5, 1.0), n=30))
    with pytest.raises(vault.Refused, match="bad views"):
        rm.merge([a, b], tmp_path / "m")
    assert not (tmp_path / "m").exists() and not (tmp_path / "m.part").exists()
    rc.clean(b)
    rm.merge([a, rc.best(b)], tmp_path / "m")
    new = rc.Room(tmp_path / "m")
    assert rc.lost_views(new) == {} and max(np.linalg.norm(new.at[k]) for k in new.good) < 5


def test_it_stays_small(tmp_path):
    a, b = two(tmp_path)
    out = rm.merge([a, b], tmp_path / "m", views=75, points=700)
    assert out["views"] == 75 and rc.Room(tmp_path / "m").faults() == []
    assert out["points added"] == 0


def test_other_layouts_and_broken_ones_are_refused(tmp_path):
    a, b = two(tmp_path)
    con = sqlite3.connect(b / "map_3.db")
    con.execute("ALTER TABLE KeyFrame_main ADD COLUMN something INT")
    con.commit()
    con.close()
    with pytest.raises(vault.Refused, match="layout"):
        rm.merge([a, b], tmp_path / "m")
    (b / "map_3.db").write_bytes((b / "map_3.db").read_bytes()[:100_000])
    with pytest.raises(vault.Refused):
        rm.merge([a, b], tmp_path / "m")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "b"]


@pytest.mark.parametrize("seed", range(4))
def test_three_trackers_many_places(tmp_path, seed):
    r = np.random.default_rng(seed)
    f = [fr.build(tmp_path / str(i), seed=seed, more=[v for s in range(3) for v in fr.stay(i and 5, 9000 + 1000 * s, 600_000 + 100_000 * (3 * i + s),
         r.uniform([0.7, 0.7, 0.4], [5.3, 4.3, 1.6]), n=6, seed=int(r.integers(1000)))]) for i in range(3)]
    out = rm.merge(f, tmp_path / "m")
    new = rc.Room(tmp_path / "m")
    assert new.faults() == [] and rc.lost_views(new) == {} and out["used"] == 3 and out["added"] > 5
    again = rm.merge([tmp_path / "m", f[1]], tmp_path / "n")  # a second time adds next to nothing
    assert again["added"] <= 2
