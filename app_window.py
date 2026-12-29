"""The app's own window (Windows' built-in WebView2, no browser): its own
taskbar button and icon. Opening it again brings the open one to the front.
Exit code 3 = this PC can't show it, the caller then uses another way."""

import socket
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE / "window"))  # its parts live apart from the app's own packages
PORT = 39577
TITLE = "Pixel Tracking"


def ask_open_window() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=0.5) as c:
            c.sendall(b"show")
            return c.recv(2) == b"ok"
    except OSError:
        return False


def close_open_window() -> None:
    """The app was quit: close its window too."""
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=0.5) as c:
            c.sendall(b"quit")
    except OSError:
        pass


def dress(icon: str) -> None:
    """Our icon in the title bar and taskbar, and a dark title bar."""
    try:
        import ctypes
        from ctypes import wintypes as w

        u = ctypes.windll.user32
        u.FindWindowW.restype = u.LoadImageW.restype = ctypes.c_void_p
        u.SendMessageW.argtypes = [ctypes.c_void_p, w.UINT, ctypes.c_size_t, ctypes.c_void_p]
        hwnd = u.FindWindowW(None, TITLE)
        if not hwnd:
            return
        for big, size in ((0, 16), (1, 32)):
            h = u.LoadImageW(None, icon, 1, size, size, 0x10)
            if h:
                u.SendMessageW(hwnd, 0x80, big, h)
        dark = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(hwnd), 20, ctypes.byref(dark), 4)
    except Exception:
        traceback.print_exc()


def main(url: str) -> int:
    if ask_open_window():
        return 0
    try:
        import webview

        if sys.platform == "win32":
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PixelTracking.App")
        srv = socket.socket()
        srv.bind(("127.0.0.1", PORT))
        srv.listen(2)
    except Exception:
        traceback.print_exc()
        return 3
    win = webview.create_window(TITLE, url, width=1200, height=880, min_size=(720, 560), background_color="#12161c")
    shown = threading.Event()

    def on_shown(*_):
        shown.set()
        dress(str(HERE / "ui" / "icon.ico"))

    def listen():
        while True:
            try:
                c, _ = srv.accept()
                with c:
                    c.settimeout(1.0)
                    if c.recv(8) == b"quit":
                        win.destroy()
                        return
                    win.restore()
                    win.show()
                    win.on_top = True
                    time.sleep(0.2)
                    win.on_top = False
                    c.sendall(b"ok")
            except Exception:
                traceback.print_exc()
                time.sleep(0.2)

    def on_loaded(*_):
        def look():
            time.sleep(2.0)
            try:
                seen = win.evaluate_js("[document.title, document.getElementById('version').textContent,"
                                       " document.body.innerText.length, innerWidth, innerHeight].join(' | ')")
                print(time.strftime("%H:%M:%S"), "showing:", seen, flush=True)
            except Exception:
                traceback.print_exc()
        threading.Thread(target=look, daemon=True).start()

    win.events.shown += on_shown
    win.events.loaded += on_loaded
    threading.Thread(target=listen, daemon=True).start()
    try:
        webview.start(gui="edgechromium" if sys.platform == "win32" else None, private_mode=True)
    except Exception:
        traceback.print_exc()
    return 0 if shown.is_set() else 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:39576/"))
