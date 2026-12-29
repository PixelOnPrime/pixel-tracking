"""Small compatibility layer so pyvut runs on Windows.

pyvut was written against the ``hid`` package (apmorton's ctypes binding),
which needs a separately installed hidapi DLL on Windows. The ``hidapi``
package (cython-hidapi) ships its own DLL in the wheel, so we use that and
expose the subset of the ``hid`` API that pyvut calls.
"""

from __future__ import annotations

import hid as _cy  # provided by the "hidapi" pip package

# A read() without timeout blocks forever in hidapi. Use a short timeout so
# the polling loop can notice Ctrl+C and shut down cleanly.
_DEFAULT_READ_TIMEOUT_MS = 100
# Windows hidapi wants a buffer that holds the whole feature report plus the
# report-ID byte. The dongle's feature reports are 64 bytes.
_MIN_FEATURE_LEN = 0x41


def enumerate(vid: int = 0, pid: int = 0):
    return _cy.enumerate(vid, pid)


class Device:
    """Mimics ``hid.Device`` from the ``hid`` package."""

    def __init__(self, vid=None, pid=None, serial=None, path=None):
        self._dev = _cy.device()
        if path is not None:
            self._dev.open_path(path)
        else:
            self._dev.open(vid, pid, serial)

    def read(self, size, timeout=None):
        timeout_ms = _DEFAULT_READ_TIMEOUT_MS if timeout is None else int(timeout)
        data = self._dev.read(size, timeout_ms)
        return bytes(data or [])

    def write(self, data):
        return self._dev.write(bytes(data))

    def send_feature_report(self, data):
        return self._dev.send_feature_report(bytes(data))

    def get_feature_report(self, report_id, size):
        data = self._dev.get_feature_report(report_id, max(int(size), _MIN_FEATURE_LEN))
        return bytes(data or [])

    def close(self):
        try:
            self._dev.close()
        except Exception:
            pass


def device():
    """Mimics the lowercase ``hid.device()`` factory (cython-style API)."""

    return _cy.device()
