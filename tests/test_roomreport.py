"""What the app says about a copy of the room."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fakeroom as fr  # noqa: E402
import roomclean as rc  # noqa: E402
import roomreport as rr  # noqa: E402
import vault  # noqa: E402

BED = np.array([5.2, 0.9, 0.7])


def walked(views, boot=1_798_000_000.0, yaw=0.8, seed=0, noise=0.01):
    """What the sweep kept of the same walk: PC time, the tracker's own numbers (y up, another start and direction)."""
    r = np.random.default_rng(seed)
    c, s = np.cos(yaw), np.sin(yaw)
    out = []
    t0, t1 = views[0][1] / 1000, views[-1][1] / 1000
    ts = np.array([v[1] / 1000 for v in views])
    ps = np.array([v[2] for v in views])
    for t in np.arange(t0, t1, 0.25):
        p = np.array([np.interp(t, ts, ps[:, i]) for i in range(3)]) + r.normal(0, noise, 3)
        bed = bool(np.linalg.norm(p - BED) < 0.8)
        out.append([boot + t, c * p[0] - s * p[1] + 4, p[2] - 1, -(s * p[0] + c * p[1]) - 2, int(bed)])
    return out


def scan_with_bed(n):
    base = fr.scan()
    return base + [((0, 9000 + 9 * k), base[-1][1] + 6000 + 1500 * k, BED + [0.05 * (k % 5), 0.04 * (k % 7), 0.03 * (k % 4)], k * 0.8, 0.5) for k in range(n)]


@pytest.mark.parametrize("n", [3, 24])
def test_the_bed_is_found_and_counted(tmp_path, n):
    views = scan_with_bed(n)
    d = fr.build(tmp_path / "a", scan_views=lambda: views)
    walk = walked(scan_with_bed(24))
    out = rr.report(d, path=walk)
    assert out["bed"]["views"] == n, out["lines"]
    assert out["bed"]["fits to mm"] < 60 and out["bed"]["directions"] == (8 if n > 8 else out["bed"]["directions"])
    assert any(f"At the bed: {n} good views" in x for x in out["lines"])


def test_a_walk_in_another_room_does_not_fit(tmp_path):
    d = fr.build(tmp_path / "a", scan_views=lambda: scan_with_bed(24))
    r = np.random.default_rng(1)
    p, walk = np.zeros(3), []
    for k in range(600):
        p = p * 0.98 + r.normal(0, 0.12, 3)
        walk.append([1_798_000_000.0 + 0.25 * k, *p, int(k > 400)])
    out = rr.report(d, path=walk)
    assert out["bed"] is None and any("can't be found" in x for x in out["lines"])


def test_weak_sides_and_links(tmp_path):
    half = [v for v in fr.scan() if np.cos(v[3]) > 0.5]  # never looked to the sides (the second camera sees what is behind)
    d = fr.build(tmp_path / "a", scan_views=lambda: half)
    out = rr.report(d)
    whole = rr.report(fr.build(tmp_path / "b"))
    assert out["weak sides"] and not whole["weak sides"]
    assert whole["views"]["good"] == 64 and whole["up, level, down"][1] > 0


def test_before_and_after(tmp_path):
    more = fr.stay(5, 16000, 900_000, BED, n=8)
    a = fr.build(tmp_path / "a")
    b = fr.build(tmp_path / "b", more=more, lost=fr.flight(5, 17000, 990_000, (3, 2.5, 1.0), n=30))
    out = rr.report(b, before=a)
    assert out["since"]["new"] >= 8 and out["since"]["gone"] == 0 and out["views"]["bad"] >= 22 and out["since"]["points moved mm"][0] == 0
    rc.clean(b)
    after = rr.report(b / "cleaned", before=b)
    assert after["views"]["bad"] == 0 and after["since"]["new"] == 0 == after["since"]["gone"]
    other = fr.build(tmp_path / "c", seed=3, number=4)
    assert "another scan" in rr.report(b, before=other)["since"]["text"]


def test_all_copies_into_one_file_even_with_a_broken_one(tmp_path):
    home = tmp_path / "room_copies"
    fr.build(home / "1 Left", lost=fr.flight(5, 17000, 990_000, (3, 2.5, 1.0), n=30))
    fr.build(home / "2 Left")
    (home / "2 Left" / "map_3.db").write_bytes(b"x" * 5000)
    fr.build(home / "3 Left")
    rc.unchecked(home)
    rr.write(home, tmp_path / "out.json", tmp_path / "none.json")
    out = json.loads((tmp_path / "out.json").read_text())
    assert list(out) == ["1 Left", "1 Left cleaned", "2 Left", "3 Left"] and out["3 Left"]["views"]["good"] == 64
    assert "can't be read" in out["3 Left"]["since"]["text"] and len(out["2 Left"]["lines"]) == 1
    with pytest.raises(vault.Refused):
        rr.report(home / "2 Left")
