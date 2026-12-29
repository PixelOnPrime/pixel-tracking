"""Reads hands and passthrough cameras from the Pimax software (read only).

Uses libPVRClient64.dll, which Pimax Play / EVO install. The function table
and structures follow the public PVR SDK headers (PVR 1.32)."""

from __future__ import annotations

import ctypes as C

import numpy as np

INDEX = {'initialise': 0, 'shutdown': 1, 'createHmd': 2, 'destroyHmd': 3, 'getVersionString': 4, 'getTimeSeconds': 5, 'getHmdStatus': 9, 'getTrackingState': 13, 'getConnectedDevices': 52, 'getVSTType': 69, 'getVSTStreamFormat': 70, 'getVSTCameraDistortionParams': 71, 'getVSTCameraIntrinsics': 72, 'getVSTCameraExtrinsics': 73, 'getVSTStreamFrame': 74, 'getHandTrackingSkeletalData': 88, 'getHandTrackingInputState': 92}


class Pose(C.Structure):
    _fields_ = [("q", C.c_float * 4), ("p", C.c_float * 3)]  # quaternion xyzw, metres


class PoseState(C.Structure):
    _fields_ = [("pose", Pose), ("motion", C.c_float * 12), ("t", C.c_double), ("flags", C.c_uint32),
                ("pad", C.c_char * 4)]


class Tracking(C.Structure):
    _fields_ = [("head", PoseState), ("hands", PoseState * 2)]


class Skeleton(C.Structure):
    _fields_ = [("bones", Pose * 32), ("count", C.c_uint32), ("room", C.c_uint32 * 64)]


class HandInput(C.Structure):
    _fields_ = [("t", C.c_double), ("valid", C.c_char * 2), ("pointer", Pose * 2), ("status", C.c_uint32 * 2),
                ("room", C.c_uint32 * 16)]


class Status(C.Structure):
    _fields_ = [("b", C.c_ubyte * 64)]


class Frame(C.Structure):
    _fields_ = [("idx", C.c_uint32), ("t", C.c_double), ("w", C.c_uint32), ("h", C.c_uint32),
                ("stride", C.c_uint32), ("buf", C.c_void_p), ("room", C.c_uint32 * 16)]


class PimaxLink:
    def __init__(self):
        dll = C.CDLL("libPVRClient64.dll")
        dll.getPvrInterface.restype = C.c_void_p
        dll.getPvrInterface.argtypes = [C.c_uint32, C.c_uint32]
        table = dll.getPvrInterface(1, 32)
        if not table:
            raise RuntimeError("this Pimax version doesn't offer interface 1.32")
        self._dll = dll
        self._table = (C.c_void_p * 93).from_address(table)
        r = self._fn("initialise", C.c_int)()
        if r != 0:
            raise RuntimeError(f"Pimax start failed (code {r})")
        self.hmd = C.c_void_p()
        r = self._fn("createHmd", C.c_int, C.POINTER(C.c_void_p))(C.byref(self.hmd))
        if r != 0:
            raise RuntimeError(f"Pimax session failed (code {r})")
        self._time = self._fn("getTimeSeconds", C.c_double)

    def _fn(self, name, res, *args):
        addr = self._table[INDEX[name]]
        if not addr:
            raise RuntimeError(f"{name} is missing in this Pimax version")
        return C.CFUNCTYPE(res, *args)(addr)

    def close(self) -> None:
        self._fn("destroyHmd", None, C.c_void_p)(self.hmd)
        self._fn("shutdown", None)()

    def version(self) -> str:
        return (self._fn("getVersionString", C.c_char_p)() or b"").decode(errors="replace")

    def time(self) -> float:
        return self._time()

    def tracking(self):
        s = Tracking()
        r = self._fn("getTrackingState", C.c_int, C.c_void_p, C.c_double, C.POINTER(Tracking))(
            self.hmd, self.time(), C.byref(s))
        return r, s

    def hand(self, side: int):
        s = Skeleton()
        r = self._fn("getHandTrackingSkeletalData", C.c_int, C.c_void_p, C.c_int, C.c_double, C.POINTER(Skeleton))(
            self.hmd, side, self.time(), C.byref(s))
        return r, s

    def hand_input(self):
        s = HandInput()
        r = self._fn("getHandTrackingInputState", C.c_int, C.c_void_p, C.POINTER(HandInput))(self.hmd, C.byref(s))
        return r, s

    def camera_type(self) -> int:  # 0 none, 1 one camera, 2 two cameras
        return self._fn("getVSTType", C.c_int, C.c_void_p)(self.hmd)

    def camera_format(self) -> int:  # 1 NV12, 2 grey
        return self._fn("getVSTStreamFormat", C.c_int, C.c_void_p)(self.hmd)

    def camera_info(self, cam: int) -> dict:
        w, h = C.c_uint32(), C.c_uint32()
        f, c = (C.c_float * 2)(), (C.c_float * 2)()
        r1 = self._fn("getVSTCameraIntrinsics", C.c_int, C.c_void_p, C.c_uint32, C.c_void_p, C.c_void_p,
                      C.c_void_p, C.c_void_p)(self.hmd, cam, C.byref(w), C.byref(h), f, c)
        pose = Pose()
        r2 = self._fn("getVSTCameraExtrinsics", C.c_int, C.c_void_p, C.c_uint32, C.POINTER(Pose))(
            self.hmd, cam, C.byref(pose))
        kind, k = C.c_int(), (C.c_float * 8)()
        r3 = self._fn("getVSTCameraDistortionParams", C.c_int, C.c_void_p, C.c_uint32, C.c_void_p, C.c_void_p)(
            self.hmd, cam, C.byref(kind), k)
        return {"codes": [r1, r2, r3], "size": [w.value, h.value], "focal": list(f), "centre": list(c),
                "pos": list(pose.p), "quat": list(pose.q), "distortion": [kind.value] + list(k)}

    def frame(self, idx: int):
        s = Frame()
        r = self._fn("getVSTStreamFrame", C.c_int, C.c_void_p, C.c_uint32, C.POINTER(Frame))(
            self.hmd, idx, C.byref(s))
        return r, s

    @staticmethod
    def grey(s: Frame):
        """The brightness picture of a frame (copied), or None."""
        if not s.buf or not (0 < s.w <= 8192 and 0 < s.h <= 8192 and s.w <= s.stride <= 32768):
            return None
        a = np.ctypeslib.as_array(C.cast(s.buf, C.POINTER(C.c_ubyte)), shape=(s.h, s.stride))
        return a[:, :s.w].copy()
