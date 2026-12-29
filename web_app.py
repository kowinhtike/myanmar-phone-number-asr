#!/usr/bin/env python3
# ==============================================================================
# web_app.py — local web interface for testing the fine-tuned digit ASR
#   - microphone recording (MediaRecorder -> POST /api/predict)
#   - audio file upload fallback
#   - zero dependencies (stdlib http.server)
#
# Usage:
#   .venv/bin/python web_app.py                 # http://127.0.0.1:8765
#   .venv/bin/python web_app.py --port 9000
# ==============================================================================
import argparse
import json
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from predict import PhonePredictor, DEFAULT_CKPT

WEB_DIR = ROOT / "web"
UPLOAD_DIR = ROOT / ".cache" / "web_upload"
MAX_BODY = 40 * 1024 * 1024          # 40 MB

EXT_BY_CT = {
    "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav",
    "audio/webm": ".webm", "audio/ogg": ".ogg", "audio/opus": ".opus",
    "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/m4a": ".m4a",
    "audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/flac": ".flac",
}


class Handler(BaseHTTPRequestHandler):
    predictor = None
    server_version = "myanmar-phone-number-asr/1.0"

    # ------------------------------------------------------------------ helpers
    def _send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, ctype: str):
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):  # quieter console
        pass

    # ------------------------------------------------------------------ routes
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send_file(WEB_DIR / "index.html", "text/html; charset=utf-8")
        elif path == "/api/health":
            self._send_json({"status": "ok", "ckpt": str(self.predictor.ckpt),
                             "device": self.predictor.device,
                             "epoch": self.predictor.meta.get("epoch")})
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path != "/api/predict":
            self._send_json({"error": "not found"}, 404)
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0:
                self._send_json({"valid": False, "error": "empty body"}, 400)
                return
            if n > MAX_BODY:
                self._send_json({"valid": False, "error": "audio too large"}, 413)
                return
            body = self.rfile.read(n)
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            ext = EXT_BY_CT.get(ctype, ".webm")
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            tmp = UPLOAD_DIR / f"upload_{uuid.uuid4().hex[:10]}{ext}"
            tmp.write_bytes(body)
            t0 = time.perf_counter()
            res = self.predictor.predict_file(tmp)
            res["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            res["input_type"] = ctype or "unknown"
            res["input_bytes"] = n
            self._send_json(res)
            print(f"[predict] {ctype or '?'} {n / 1024:.1f} KB -> "
                  f"{'VALID ' + str(res['phone']) if res['valid'] else 'invalid'} "
                  f"({res['confidence']:.2f}) {res['total_ms']:.0f} ms", flush=True)
        except Exception as e:  # noqa: BLE001
            self._send_json({"valid": False, "error": f"{type(e).__name__}: {e}"}, 500)


def main():
    ap = argparse.ArgumentParser(description="Local web UI for the Myanmar phone-number ASR")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--lead-pad", type=float, default=0.0)
    args = ap.parse_args()

    print("Loading model ...", flush=True)
    Handler.predictor = PhonePredictor(args.ckpt, args.device, args.lead_pad)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print("=" * 64)
    print(f"  myanmar-phone-number-asr — web test UI")
    print(f"  open:  http://{args.host}:{args.port}/")
    print(f"  ckpt:  {Handler.predictor.ckpt.name} (epoch {Handler.predictor.meta.get('epoch')}) | device: {Handler.predictor.device}")
    print("  Ctrl+C to stop")
    print("=" * 64, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
