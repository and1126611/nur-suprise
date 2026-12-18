"""nur-suprise 검증 대시보드.

  python scripts/dashboard.py                      # http://127.0.0.1:8770 (data/runs/ 를 15초마다 다시 읽음)
  python scripts/dashboard.py --port 8771 --no-browser
  python scripts/dashboard.py --snapshot monitoring/dashboard_snapshot.html   # 서버 없이 여는 단일 HTML
  python scripts/dashboard.py --monitor-snapshot monitoring/monitor_snapshot.html  # 단순 모니터 화면 스냅샷

단순 모니터 화면: http://127.0.0.1:8770/monitor (monitoring/monitor.html + monitor.js, 데이터: nursurp/monitor/overview.py)

화면: monitoring/dashboard.html + monitoring/app.js. 데이터: src/nursurp/monitor/collect.py.
읽기 전용이다. data/runs/ 와 data/cache/ 의 파일을 바꾸지 않는다.
예외: 모니터 "검토 화면" 탭의 켜기·끄기 버튼은 미리 정한 검토 스크립트(REVIEW_SCREENS)의 서버만 시작·종료한다 (127.0.0.1 요청만).
"""
import _bootstrap  # noqa: F401

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from nursurp.monitor.collect import collect_reports, IMG_EXT, collect_run, list_runs
from nursurp.monitor.overview import collect_monitor
from nursurp.monitor.surprise_v2 import REVIEW_SCREENS
from nursurp.utils.cfg import load_config, resolve

UI = resolve("monitoring")


class Store:
    """run 별 수집 결과를 산출물 갱신 시각 기준으로 캐시."""

    def __init__(self, runs_root: Path, cache_root: Path, n_clips_min):
        self.runs_root, self.cache_root, self.n_clips_min = runs_root, cache_root, n_clips_min
        self.reports_root = runs_root.parent.parent / "reports"
        self._cache: dict = {}
        self._lock = threading.Lock()

    def runs(self):
        return list_runs(self.runs_root)

    def reports(self):
        return collect_reports(self.reports_root)

    def run(self, name: str) -> dict:
        d = self.runs_root / name
        if not d.is_dir() or d.resolve().parent != self.runs_root.resolve():
            raise FileNotFoundError(name)
        sig = max((f.stat().st_mtime for f in d.iterdir() if f.is_file()), default=0)
        sig = (sig, max((f.stat().st_mtime for f in (self.runs_root / "eval2").glob("*") if f.is_file()), default=0))
        with self._lock:
            hit = self._cache.get(name)
            if hit and hit[0] == sig:
                return hit[1]
        data = collect_run(self.runs_root, self.cache_root, name, self.n_clips_min)
        with self._lock:
            self._cache[name] = (sig, data)
        return data


def page(embed: dict | None = None, html_name: str = "dashboard.html", js_name: str = "app.js") -> str:
    html = (UI / html_name).read_text(encoding="utf-8")
    if embed is None:
        return html.replace("<script>/*__EMBED__*/</script>\n", "")
    js = (UI / js_name).read_text(encoding="utf-8")
    data = json.dumps(embed, ensure_ascii=False).replace("</", "<\\/")
    return (html.replace("<script>/*__EMBED__*/</script>", f"<script>window.__EMBED__ = {data};</script>")
                .replace(f'<script src="{js_name}"></script>', f"<script>\n{js}\n</script>"))


ROOT = Path(__file__).resolve().parents[1]
SERVER_LOGS = ROOT / "data" / "runs" / "review_servers"


def _listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            return True
    except OSError:
        return False


def _screen(port: int) -> dict | None:
    return next((sc for sc in REVIEW_SCREENS if sc["port"] == port), None)


def review_start(port: int) -> dict:
    sc = _screen(port)
    if sc is None:
        return {"ok": False, "msg": f"등록되지 않은 포트 {port}"}
    if _listening(port):
        return {"ok": True, "msg": "이미 켜져 있음"}
    SERVER_LOGS.mkdir(parents=True, exist_ok=True)
    log = open(SERVER_LOGS / f"{port}.log", "a")
    subprocess.Popen([sys.executable, str(ROOT / sc["script"]), "--port", str(port), "--no-browser"], cwd=ROOT,
                     stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    for _ in range(40):
        if _listening(port):
            return {"ok": True, "msg": "켰음"}
        time.sleep(0.25)
    return {"ok": False, "msg": f"10초 안에 응답 없음 (로그: data/runs/review_servers/{port}.log)"}


def review_stop(port: int) -> dict:
    sc = _screen(port)
    if sc is None:
        return {"ok": False, "msg": f"등록되지 않은 포트 {port}"}
    if not _listening(port):
        return {"ok": True, "msg": "이미 꺼져 있음"}
    try:
        pids = subprocess.run(["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"], capture_output=True, text=True, timeout=5).stdout.split()
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "msg": f"프로세스를 찾지 못함: {e}"}
    script = Path(sc["script"]).name
    killed = 0
    for pid in pids:
        cmd = subprocess.run(["ps", "-o", "command=", "-p", pid], capture_output=True, text=True).stdout
        if script in cmd:                       # 등록된 검토 스크립트일 때만 종료
            os.kill(int(pid), signal.SIGTERM); killed += 1
    if not killed:
        return {"ok": False, "msg": f"포트 {port}의 프로세스가 {script}가 아니어서 끄지 않음"}
    for _ in range(20):
        if not _listening(port):
            return {"ok": True, "msg": "껐음"}
        time.sleep(0.25)
    return {"ok": False, "msg": "종료 신호를 보냈지만 아직 응답함"}


def make_handler(store: Store):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            path = unquote(self.path.split("?", 1)[0])
            try:
                if path in ("/", "/index.html"):
                    return self._send(200, page().encode("utf-8"), "text/html; charset=utf-8")
                if path == "/app.js":
                    return self._send(200, (UI / "app.js").read_bytes(), "text/javascript; charset=utf-8")
                if path in ("/monitor", "/monitor.html"):
                    return self._send(200, page(html_name="monitor.html", js_name="monitor.js").encode("utf-8"), "text/html; charset=utf-8")
                if path == "/monitor.js":
                    return self._send(200, (UI / "monitor.js").read_bytes(), "text/javascript; charset=utf-8")
                if path == "/api/monitor":
                    return self._json(collect_monitor(store.runs_root, store.cache_root, store.n_clips_min))
                if path == "/api/runs":
                    return self._json(store.runs())
                if path == "/api/reports":
                    return self._json(store.reports())
                if path.startswith("/api/run/"):
                    return self._json(store.run(path[len("/api/run/"):]))
                if path.startswith("/files/"):
                    run, _, name = path[len("/files/"):].partition("/")
                    f = (store.runs_root / run / name).resolve()
                    if f.parent.parent != store.runs_root.resolve() or f.suffix.lower() not in IMG_EXT or not f.is_file():
                        return self._send(404, b"not found", "text/plain")
                    ctype = "image/svg+xml" if f.suffix == ".svg" else f"image/{f.suffix[1:].replace('jpg', 'jpeg')}"
                    return self._send(200, f.read_bytes(), ctype)
                return self._send(404, b"not found", "text/plain")
            except FileNotFoundError:
                return self._json({"error": "not found"}, 404)
            except Exception as e:   # 화면에 원인을 보여 준다
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def do_POST(self):
            path = unquote(self.path.split("?", 1)[0])
            if path not in ("/api/review/start", "/api/review/stop"):
                return self._send(404, b"not found", "text/plain")
            if self.client_address[0] != "127.0.0.1" or "application/json" not in (self.headers.get("Content-Type") or ""):
                return self._json({"ok": False, "msg": "허용되지 않은 요청"}, 403)
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                port = int(d.get("port", 0))
                return self._json(review_start(port) if path.endswith("start") else review_stop(port))
            except Exception as e:  # noqa: BLE001
                return self._json({"ok": False, "msg": f"{type(e).__name__}: {e}"}, 500)

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--snapshot", help="서버 대신 단일 HTML 파일로 저장")
    ap.add_argument("--runs", nargs="*", help="스냅샷에 넣을 run (기본: main)")
    ap.add_argument("--monitor-snapshot", help="단순 모니터 화면을 단일 HTML 파일로 저장")
    a = ap.parse_args()
    cfg = load_config(resolve(a.config))
    store = Store(resolve(cfg["paths"]["runs_root"]), resolve(cfg["paths"]["cache_root"]), cfg["data"].get("n_clips_min"))

    if a.monitor_snapshot:
        out = Path(a.monitor_snapshot)
        out.write_text(page(collect_monitor(store.runs_root, store.cache_root, store.n_clips_min), "monitor.html", "monitor.js"), encoding="utf-8")
        print(f"모니터 스냅샷 저장: {out} ({out.stat().st_size / 1e6:.2f} MB)")
        return

    if a.snapshot:
        names = a.runs or ["main"]
        runs = [r for r in store.runs() if r["name"] in names]
        data = {r["name"]: collect_run(store.runs_root, store.cache_root, r["name"], store.n_clips_min, embed_images=True) for r in runs}
        out = Path(a.snapshot)
        out.write_text(page({"runs": runs, "run": data, "reports": store.reports()}), encoding="utf-8")
        print(f"스냅샷 저장: {out} ({out.stat().st_size / 1e6:.1f} MB, run {', '.join(data)})")
        return

    srv = ThreadingHTTPServer((a.host, a.port), make_handler(store))
    url = f"http://{a.host}:{a.port}"
    print(f"검증 대시보드: {url}  (종료: Ctrl+C)")
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
