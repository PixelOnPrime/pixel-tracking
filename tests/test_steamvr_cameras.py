"""Headsets that share their cameras through SteamVR: every picture layout and
lens they use, with SteamVR played by a stand-in."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import markers as M
import steamvr_cameras as S
from test_markers import facing

GL = np.diag([1.0, -1, -1])


def rot(x, y):
    return M._rodrigues(np.array([0, y, 0.0])) @ M._rodrigues(np.array([x, 0.0, 0]))


class FakeVR:
    """kind: 'index' (side by side, fisheye), 'pro' (stacked, plain, picture axes), 'vive' (one camera)."""
    Prop_ModelNumber_String, Prop_CameraFrameLayout_Int32, Prop_CameraDistortionFunction_Int32_Array = 1, 2, 3
    Prop_CameraDistortionCoefficients_Float_Array, Prop_CameraToHeadTransforms_Matrix34_Array = 4, 5
    Prop_CameraToHeadTransform_Matrix34 = 6
    k_unInt32PropertyTag, k_unFloatPropertyTag, k_unHmdMatrix34PropertyTag = 2, 1, 20
    EVRTrackedCameraFrameLayout_Mono, EVRTrackedCameraFrameLayout_Stereo = 1, 2
    EVRTrackedCameraFrameLayout_VerticalLayout = 16
    VRTrackedCameraFrameType_Distorted, VRTrackedCameraFrameType_Undistorted = 0, 1

    def __init__(self, kind):
        import ctypes as C

        class HmdMatrix34_t(C.Structure):
            _fields_ = [("m", (C.c_float * 4) * 3)]

        self.HmdMatrix34_t, self.kind = HmdMatrix34_t, kind
        self.n = 1 if kind == "vive" else 2
        self.w, self.h, self.f = {"index": (960, 960, 430.0), "pro": (640, 480, 280.0), "vive": (612, 460, 300.0)}[kind]
        self.k = [0.05, -0.02, 0.004, -0.001] if kind == "index" else None
        self.poses = [(rot(-.1, .12 * s), np.array([.06 * s, -.02, -.05])) for s in ((-1, 1) if self.n == 2 else (0,))]
        self.seq, self.scene = 0, None
        self.system = NS(getStringTrackedDeviceProperty=lambda d, p: kind, getInt32TrackedDeviceProperty=lambda d, p: {
            "index": 2 | 32, "pro": 2 | 16, "vive": 1}[kind], getArrayTrackedDeviceProperty=self.array,
            getMatrix34TrackedDeviceProperty=lambda d, p: self.matrix(0))
        self.cam = NS(hasCamera=lambda d: True, getCameraFrameSize=self.frame_size, acquireVideoStreamingService=lambda d: 7,
                      releaseVideoStreamingService=lambda h: None, getVideoStreamFrameBuffer=self.picture,
                      getCameraIntrinsics=lambda d, c, t: (NS(v=[self.f, self.f]), NS(v=[self.w / 2 + 3, self.h / 2 - 5])))

    def VRSystem(self):
        return self.system

    def VRTrackedCamera(self):
        return self.cam

    def frame_size(self, d, t):
        w, h = (self.w, self.h * self.n) if self.kind == "pro" else (self.w * self.n, self.h)
        return w, h, w * h * 4

    def matrix(self, i):
        r, p = self.poses[i]
        out = self.HmdMatrix34_t()
        r = r @ GL if self.kind == "pro" else r
        for a in range(3):
            for b in range(4):
                out.m[a][b] = float(r[a, b] if b < 3 else p[a])
        return out

    def array(self, d, prop, tag, buf, size):
        import ctypes as C
        if prop == 3 and self.k:
            vals, kind = [1, 1], 4
        elif prop == 4 and self.k:
            vals, kind = (self.k + [0] * 4) * 2, 8
        elif prop == 5 and self.n == 2:
            vals, kind = [self.matrix(0), self.matrix(1)], 48
        else:
            raise RuntimeError("TrackedProp_ValueNotProvidedByDevice")
        for i, v in enumerate(vals):
            buf[i] = v
        return len(vals) * kind

    def cameras(self):
        return [M.Camera({"size": [self.w, self.h], "focal": [self.f] * 2, "centre": [self.w / 2 + 3, self.h / 2 - 5],
                          "pos": p.tolist(), "quat": S.quat_xyzw(r), "distortion": [1] + self.k if self.k else [0] * 5})
                for r, p in self.poses]

    def picture(self, handle, t, buf, size):
        import time
        self.seq += 1
        r, p = self.scene
        book = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        tex = np.full((600, 600), 190.0)
        tex[60:540, 60:540] = np.where(cv2.aruco.generateImageMarker(book, 1, 480) > 0, 190.0, 25.0)
        ims = []
        for c in self.cameras():
            ss = 2
            u, v = np.meshgrid((np.arange(c.w * ss) + .5) / ss - .5, (np.arange(c.h * ss) + .5) / ss - .5)
            ray = c.rays(np.c_[u.ravel(), v.ravel()])
            den = ray @ r[:, 2]
            s = ((p - c.pos) @ r[:, 2]) / np.where(abs(den) < 1e-9, 1e-9, den)
            loc = (c.pos + ray * s[:, None] - p) @ r
            x, y = 300 + loc[:, 0] * 1e4, 300 - loc[:, 1] * 1e4
            ok = (s > 0) & (x >= 0) & (x < 599) & (y >= 0) & (y < 599)
            im = np.full(len(s), 70.0)
            im[ok] = tex[y[ok].astype(int), x[ok].astype(int)]
            ims.append(cv2.GaussianBlur(im.reshape(c.h, ss, c.w, ss).mean((1, 3)), (0, 0), .6))
        im = (np.vstack if self.kind == "pro" else np.hstack)(ims).astype(np.uint8)
        np.frombuffer(buf, np.uint8)[:] = np.repeat(im[:, :, None], 4, 2).ravel()
        return NS(nFrameSequence=self.seq, ulFrameExposureTime=int((time.perf_counter() - .02) * 1e9))


@pytest.fixture
def running():
    S.connected.set()
    yield
    S.connected.clear()


@pytest.mark.parametrize("kind", ["index", "pro", "vive"])
def test_code_is_found_where_it_is(kind, running, monkeypatch):
    monkeypatch.setattr(S, "_ticks_per_second", lambda: 1e9)
    vr = FakeVR(kind)
    link = S.SteamVRCameras(vr)
    assert link.camera_type() == vr.n
    for pos in ([.05, -.1, -.35], [-.1, -.05, -.45]):
        p = np.array(pos)
        r = facing(p, [.4, .3, .8])
        vr.scene = (r, p)
        code, f = link.frame(0)
        assert code == 0 and 0 <= link.time() - f.t < 1.0
        grey = link.grey(f)
        seen = M.Finder([link.camera_info(i) for i in range(vr.n)]).find(grey, 0)
        assert [s.id for s in seen] == [1] and seen[0].cams == vr.n
        assert np.linalg.norm(seen[0].pos - p) < .012, (kind, seen[0].pos, p)
        assert np.degrees(np.arccos((np.trace(seen[0].rot.T @ r) - 1) / 2)) < 5
    link.close()


def test_nothing_is_read_after_steamvr_closed(running):
    vr = FakeVR("vive")
    vr.scene = (np.eye(3), np.array([0, 0, -.4]))
    link = S.SteamVRCameras(vr)
    S.connected.clear()
    with pytest.raises(RuntimeError):
        link.frame(0)
    link.close()


def test_other_headsets_tuning_is_not_used(running):
    vr = FakeVR("index")
    link = S.SteamVRCameras(vr)
    cams = M.MarkerCameras(make_link=lambda: link, log=lambda m: None, tuning={"headset": "Pimax", "turn": [0, 0, 0], "shift": [0, 0, 0]})
    cams._stop.set()
    cams._watch(link)
    assert cams.tuning is None
