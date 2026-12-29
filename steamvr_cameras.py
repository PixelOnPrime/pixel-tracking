"""The headset's cameras through SteamVR, for headsets that share them
(the ones where SteamVR's Room View works: Valve Index, HTC Vive, Vive Pro).
Read only, and nothing is stored: pictures are looked at and thrown away.

Same calls as pimax_link.PimaxLink, so markers.MarkerCameras can use either."""

from __future__ import annotations

import ctypes as C
import threading
import time

import numpy as np

HMD = 0
PICTURE_AXES = np.diag([1.0, -1.0, -1.0])
# Held around every call, so SteamVR can't be let go of in the middle of one.
LOCK = threading.RLock()
connected = threading.Event()  # set while the app is connected to SteamVR


def _ticks_per_second() -> float:
    try:
        f = C.c_int64()
        C.windll.kernel32.QueryPerformanceFrequency(C.byref(f))
        return float(f.value) or 1e7
    except Exception:
        return 1e9


def quat_xyzw(m: np.ndarray) -> list:
    """Rotation matrix -> quaternion (largest part first, so it is always stable)."""
    u, _, vt = np.linalg.svd(m)
    m = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    k = np.array([[m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0],
                  [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
                  [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
                  [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], np.trace(m)]]) / 3.0
    w, v = np.linalg.eigh(k)  # (uses the lower half)
    return [float(x) for x in v[:, np.argmax(w)]]


class Frame:
    def __init__(self, idx: int, t: float, grey: np.ndarray):
        self.idx, self.t, self.picture = idx, t, grey


class SteamVRCameras:
    USUAL_AGE_S = 0.03  # when a headset doesn't say when a picture was taken

    def __init__(self, ov=None):
        if ov is None:
            import openvr as ov
        if not connected.is_set():
            raise RuntimeError("SteamVR is not running")
        self.ov = ov
        self.handle = None
        with LOCK:
            self.system, self.cam = ov.VRSystem(), ov.VRTrackedCamera()
            has = self.cam.hasCamera(HMD)
            if not bool(getattr(has, "value", has)):
                raise RuntimeError("this headset doesn't share its cameras with SteamVR")
            try:
                self.name = str(self.system.getStringTrackedDeviceProperty(HMD, ov.Prop_ModelNumber_String))
            except Exception:
                self.name = "SteamVR headset"
            self._layout()
            self._lens()
            n = self.bytes
            self.buffer = (C.c_ubyte * n)()
            self.handle = self.cam.acquireVideoStreamingService(HMD)
        self.freq = _ticks_per_second()

    # -- what the headset says about its cameras
    def _layout(self) -> None:
        ov = self.ov
        try:
            layout = int(self.system.getInt32TrackedDeviceProperty(HMD, ov.Prop_CameraFrameLayout_Int32))
        except Exception:
            layout = ov.EVRTrackedCameraFrameLayout_Mono
        self.count = 2 if layout & ov.EVRTrackedCameraFrameLayout_Stereo else 1
        self.stacked = self.count == 2 and bool(layout & ov.EVRTrackedCameraFrameLayout_VerticalLayout)

    def _array(self, prop, tag, kind, n: int) -> list:
        """A list-valued property of the headset ([] = it has none)."""
        buf = (kind * n)()
        got = self.system.getArrayTrackedDeviceProperty(HMD, prop, tag, buf, C.sizeof(buf))
        return list(buf[:min(int(got) // C.sizeof(kind), n)])

    def _lens(self) -> None:
        ov = self.ov
        kinds = coeffs = []
        try:
            kinds = self._array(ov.Prop_CameraDistortionFunction_Int32_Array, ov.k_unInt32PropertyTag, C.c_int32, 4)
            coeffs = self._array(ov.Prop_CameraDistortionCoefficients_Float_Array, ov.k_unFloatPropertyTag, C.c_double, 32)
        except Exception:
            pass
        fisheye = bool(kinds) and all(k in (1, 2) for k in kinds[:self.count]) and len(coeffs) >= 8 * self.count
        self.frame_type = ov.VRTrackedCameraFrameType_Distorted if fisheye else ov.VRTrackedCameraFrameType_Undistorted
        w, h, self.bytes = self.cam.getCameraFrameSize(HMD, self.frame_type)
        if not (0 < w <= 8192 and 0 < h <= 8192 and w * h * 3 <= self.bytes <= w * h * 8):
            raise RuntimeError("the headset gave a picture size that can't be right")
        self.full = (int(w), int(h))
        self.size = [int(w), int(h) // 2] if self.stacked else [int(w) // self.count, int(h)]
        poses = []
        try:
            poses = self._array(ov.Prop_CameraToHeadTransforms_Matrix34_Array, ov.k_unHmdMatrix34PropertyTag,
                                ov.HmdMatrix34_t, self.count)
        except Exception:
            pass
        if len(poses) < self.count:
            if self.count > 1:
                raise RuntimeError("the headset doesn't say where its cameras are")
            poses = [self.system.getMatrix34TrackedDeviceProperty(HMD, ov.Prop_CameraToHeadTransform_Matrix34)]
        self.infos = []
        for n in range(self.count):
            f, c = self.cam.getCameraIntrinsics(HMD, n, self.frame_type)
            m = np.array([[poses[n].m[a][b] for b in range(4)] for a in range(3)], dtype=float)
            turn = m[:, :3] / np.maximum(np.linalg.norm(m[:, :3], axis=0), 1e-6)
            if turn[2, 2] < 0:  # some headsets give the picture's own axes (z ahead)
                turn = turn @ PICTURE_AXES
            k = [1.0] + [float(x) for x in coeffs[8 * n:8 * n + 4]] if fisheye else [0.0] * 5
            self.infos.append({"codes": [0, 0, 0], "size": self.size, "focal": [f.v[0], f.v[1]],
                               "centre": [c.v[0], c.v[1]], "pos": m[:, 3].tolist(), "quat": quat_xyzw(turn),
                               "distortion": k})

    # -- the same calls as PimaxLink
    def camera_type(self) -> int:
        return self.count

    def camera_format(self) -> int:
        return 2

    def camera_info(self, cam: int) -> dict:
        return self.infos[cam]

    def time(self) -> float:
        return time.perf_counter()

    def frame(self, idx: int):
        """The newest picture (SteamVR keeps only that one)."""
        with LOCK:
            if not connected.is_set():
                raise RuntimeError("SteamVR closed")
            try:
                head = self.cam.getVideoStreamFrameBuffer(self.handle, self.frame_type, self.buffer, self.bytes)
            except Exception as exc:
                if "NoFrame" in type(exc).__name__:  # the camera is still starting
                    return 1, None
                raise
        w, h = self.full
        a = np.frombuffer(self.buffer, np.uint8, w * h * 4).reshape(h, w, 4)
        grey = ((a[:, :, 0].astype(np.uint16) * 77 + a[:, :, 1].astype(np.uint16) * 150 +
                 a[:, :, 2].astype(np.uint16) * 29) >> 8).astype(np.uint8)
        if self.stacked:  # one above the other -> side by side
            grey = np.hstack([grey[:self.size[1]], grey[self.size[1]:2 * self.size[1]]])
        now = self.time()
        age = now - head.ulFrameExposureTime / self.freq
        if not 0.0 <= age <= 0.3:
            age = self.USUAL_AGE_S
        return 0, Frame(int(head.nFrameSequence), now - age, grey)

    @staticmethod
    def grey(f: Frame):
        return f.picture

    def close(self) -> None:
        with LOCK:
            if self.handle is not None and connected.is_set():
                self.cam.releaseVideoStreamingService(self.handle)
            self.handle = None


def open_cameras():
    """Whatever this headset offers: Pimax's own interface, else SteamVR's."""
    why = []
    try:
        from pimax_link import PimaxLink

        link = PimaxLink()
        try:
            if link.camera_type() == 2:
                link.name = "Pimax"
                return link
            why.append("Pimax: no pair of cameras")
        except Exception as exc:
            why.append(f"Pimax: {exc}")
        link.close()
    except (OSError, FileNotFoundError):
        pass  # no Pimax software on this PC
    except Exception as exc:
        why.append(f"Pimax: {exc}")
    try:
        return SteamVRCameras()
    except Exception as exc:
        why.append(f"SteamVR: {exc}")
    raise RuntimeError("; ".join(why))
