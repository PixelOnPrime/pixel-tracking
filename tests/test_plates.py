"""The flat plates in the covers folder carry the patterns that the app looks for, the right way round and in the right size."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import markers  # noqa: E402

PLATES = {"Plate_0_left_thigh": 0, "Plate_1_right_thigh": 1, "Plate_2_chest": 9, "Plate_3_hip": 10}


@pytest.mark.parametrize("name,body", PLATES.items())
def test_a_painted_plate_is_read_where_it_should_be(name, body):
    b = (ROOT / f"covers/{name}.stl").read_bytes()
    tris = np.frombuffer(b, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)["v"]
    assert len(tris) == int.from_bytes(b[80:84], "little")
    top = tris[..., 2].max()
    s, mid = 10, 400  # picture points for a millimetre, seen from above
    img = np.full((800, 800), 90, np.uint8)
    for tri, tone in [(t, 235) for t in tris if t[:, 2].max() < top - 0.5] + [(t, 25) for t in tris if t[:, 2].min() > top - 0.01]:  # white base, black on top
        cv2.fillConvexPoly(img, np.round(np.c_[mid + s * tri[:, 0], mid - s * tri[:, 1]]).astype(np.int32), int(tone))
    found, ids, _ = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)).detectMarkers(img)
    (want, corners), = markers.BODIES[body].items()
    assert ids is not None and ids.ravel().tolist() == [want]
    x, y = 1000 * corners[:, 0], 1000 * corners[:, 1]
    assert np.abs(found[0][0] - np.c_[mid + s * x, mid - s * y]).max() < 3  # to 0.3 mm
