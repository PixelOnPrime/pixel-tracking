"""The app window: its screens (ui/) are served from 127.0.0.1 and shown in the
app's own window (app_window.py). Only if a PC can't show that, an Edge or
Chrome app window is used instead.

GET  /api/state   -> everything the window shows (JSON)
POST /api/action  -> {"action": "...", ...} queued for the engine
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import subprocess
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UI_DIR = Path(__file__).resolve().parent / "ui"
HOST, PORT = "127.0.0.1", 39576
URL = f"http://{HOST}:{PORT}/"
WINDOW_SIZE = "1180,860"
MADE_BY = "Made by Pixel"  # who made this app; it stays with every copy


def by_its_maker() -> bool:
    """Is the maker's name still there, and is there a window to show it in?"""
    return (hashlib.sha256(MADE_BY.encode()).hexdigest() == "3801ff731282a2cb85483c8993bae43fade980af8d83c46a3f0506eaabf6e5f8"
            and b"</aside>" in (UI_DIR / "index.html").read_bytes())


def _handler(engine):
    class Handler(BaseHTTPRequestHandler):
        server_version = "PixelTracking/1"

        def log_message(self, *args):  # keep the log quiet
            pass

        def _ours(self) -> bool:
            """Only this app's own window may talk to the app. A website can't: it
            would name itself in Host (rebound DNS name) or Origin."""
            good = (f"{HOST}:{PORT}", f"localhost:{PORT}")
            origin = self.headers.get("Origin")
            return self.headers.get("Host", "") in good and (
                not origin or origin.rstrip("/") in [f"http://{g}" for g in good])

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                                        "frame-ancestors 'none'; form-action 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            if not self._ours():
                return self._send(403, b"forbidden", "text/plain")
            path = self.path.split("?", 1)[0]
            if path == "/api/state":
                return self._json(engine.state())
            name = "index.html" if path in ("/", "") else path.lstrip("/")
            f = (UI_DIR / name).resolve()
            if UI_DIR not in f.parents or not f.is_file():
                return self._send(404, b"not found", "text/plain")
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype.endswith("javascript"):
                ctype += "; charset=utf-8"
            page = f.read_bytes()
            if name == "index.html":
                page = page.replace(b"</aside>", f'  <p class="made">{MADE_BY}</p>\n</aside>'.encode(), 1)
            return self._send(200, page, ctype)

        def do_POST(self):
            if self.path.split("?", 1)[0] != "/api/action":
                return self._send(404, b"not found", "text/plain")
            if not self._ours() or not self.headers.get("Content-Type", "").startswith("application/json"):
                return self._json({"ok": False, "error": "forbidden"}, 403)
            try:
                n = max(0, min(int(self.headers.get("Content-Length", "0")), 10_000))
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict) or "action" not in body:
                    raise ValueError("no action")
            except Exception:
                return self._json({"ok": False, "error": "bad request"}, 400)
            engine.request(body)
            return self._json({"ok": True})

    return Handler


def start_server(engine) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((HOST, PORT), _handler(engine))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="ui", daemon=True).start()
    return server


def _edge() -> str:
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"),
                 os.environ.get("LOCALAPPDATA")):
        if base:
            p = Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if p.exists():
                return str(p)
    return ""


def _chrome() -> str:
    """Chrome shows app windows too (for PCs without Edge)."""
    for base in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        f = os.path.join(os.environ.get(base, ""), "Google", "Chrome", "Application", "chrome.exe")
        if os.environ.get(base) and os.path.exists(f):
            return f
    return ""


WINDOW_PARTS = "pywebview==6.2.1"
_busy = threading.Lock()


def _python(name: str) -> str:
    f = Path(sys.executable).with_name(name)
    return str(f) if f.exists() else sys.executable


def _own_window(url: str) -> bool:
    """Show the app's own window; fetch its parts the first time."""
    here = Path(__file__).resolve().parent
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if not (here / "window" / "webview").is_dir():
        if (here / "window_failed.txt").exists():
            return False
        r = subprocess.run([_python("python.exe"), "-m", "pip", "install", "--disable-pip-version-check",
                            "--target", "window", WINDOW_PARTS], cwd=here, timeout=180, creationflags=hidden,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if r.returncode or not (here / "window" / "webview").is_dir():
            print("window parts not installed:", r.stdout.decode(errors="replace")[-1500:], flush=True)
            return False
    with open(here / "window.log", "w", encoding="utf-8") as out:
        p = subprocess.Popen([_python("pythonw.exe"), "app_window.py", url], cwd=here, creationflags=hidden,
                             stdout=out, stderr=out)
    try:
        code = p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        return True  # still open: that is the window
    if code == 0:
        return True  # brought the open one to the front, or closed again
    (here / "window_failed.txt").write_text(f"The app's own window closed with code {code}; see window.log.\n"
                                            "Delete this file to try it again.\n", encoding="utf-8")
    return False


def open_window(url: str = URL) -> None:
    def show():
        if not _busy.acquire(blocking=False):
            return  # already on its way
        try:
            if os.name == "nt":
                try:
                    if _own_window(url):
                        return
                except Exception:
                    traceback.print_exc()
            _browser_window(url)
        finally:
            _busy.release()

    threading.Thread(target=show, name="window", daemon=False).start()


def _browser_window(url: str) -> None:
    """Show the page as an app window (Edge or Chrome --app), or in the browser."""
    for edge in (_edge(), _chrome()):
        if not edge:
            continue
        try:
            subprocess.Popen([edge, f"--app={url}", f"--window-size={WINDOW_SIZE}"],
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return
        except Exception:
            pass
    webbrowser.open(url)
