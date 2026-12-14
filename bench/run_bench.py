"""Run bench/chat.html in headless Chromium with WebGPU (SwiftShader) enabled.

Usage:
    .venv/bin/python bench/run_bench.py [--out bench/results.json] [--timeout 1800]

Uses a persistent profile so model weights stay in the browser cache across
runs (mirrors 3ptracer's cached-load path).
"""
import argparse
import http.server
import json
import socketserver
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

BENCH_DIR = Path(__file__).parent
PROFILE_DIR = Path("/tmp/opencode/chrome-bench-profile")

FLAGS = [
    "--enable-unsafe-webgpu",
    "--use-angle=swiftshader",
    "--enable-features=Vulkan",
]

PAGE = """<!DOCTYPE html><html><body>ok</body></html>"""


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        body = None
        ctype = "text/html"
        path = self.path.split("?", 1)[0]
        if path in ("/", "/probe.html"):
            body = PAGE.encode()
        elif path == "/chat.html":
            body = (BENCH_DIR / "chat.html").read_bytes()
        elif self.path.startswith("/models/"):
            # vendored weights: bench/models/<org>/<repo>/resolve/main/<file>
            rel = self.path[len("/models/"):]
            candidate = (BENCH_DIR / "models" / rel).resolve()
            models_root = (BENCH_DIR / "models").resolve()
            if not str(candidate).startswith(str(models_root)) or not candidate.is_file():
                self.send_response(404)
                self.end_headers()
                return
            body = candidate.read_bytes()
            ctype = "application/octet-stream"
        elif path.startswith("/ort-opt/"):
            # locally built optimized ORT wasm artifacts
            rel = path[len("/ort-opt/"):]
            candidate = (BENCH_DIR / "ort-opt" / rel).resolve()
            ort_root = (BENCH_DIR / "ort-opt").resolve()
            if not str(candidate).startswith(str(ort_root)) or not candidate.is_file():
                self.send_response(404)
                self.end_headers()
                print(f"[404] {self.path}", file=sys.stderr)
                return
            body = candidate.read_bytes()
            ctype = "text/javascript" if candidate.suffix == ".mjs" else "application/wasm"
        if body is None:
            self.send_response(404)
            self.end_headers()
            print(f"[404] {self.path}", file=sys.stderr)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionResetError, BrokenPipeError):
            pass  # client aborted (navigation/cancel); not a server fault

    def log_message(self, *args):  # silence
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="bench/results.json")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds to wait for DONE")
    parser.add_argument("--model", default=None, help="model id: smollm2-360m | lfm25-350m | minicpm5-1b | sparkx26-1.7b")
    parser.add_argument("--ort-opt", action="store_true", help="use locally built optimized ORT wasm artifacts")
    parser.add_argument("--port", type=int, default=18125, help="local http port (environment reserves served ports)")
    args = parser.parse_args()

    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    console_lines: list[str] = []

    with socketserver.ThreadingTCPServer(("127.0.0.1", args.port), Handler) as server:
        server.allow_reuse_address = True
        threading.Thread(target=server.serve_forever, daemon=True).start()

        with sync_playwright() as p:
            # persistent context: keeps the transformers.js Cache API weights
            context = p.chromium.launch_persistent_context(
                str(PROFILE_DIR),
                channel="chromium",
                headless=True,
                args=FLAGS,
                viewport={"width": 1000, "height": 900},
            )
            page = context.new_page()
            page.on("console", lambda msg: console_lines.append(f"[{msg.type}] {msg.text}"))
            page.on("pageerror", lambda err: console_lines.append(f"[pageerror] {err}"))
            page.on("response", lambda resp: console_lines.append(f"[{resp.status}] {resp.url}") if resp.status >= 400 else None)

            page_params = []
            if args.model:
                page_params.append(f"model={args.model}")
            if args.ort_opt:
                page_params.append("ort=opt")
            url = f"http://127.0.0.1:{args.port}/chat.html" + ("?" + "&".join(page_params) if page_params else "")
            page.goto(url)
            deadline = time.time() + args.timeout
            status = ""
            result = None
            failed = None
            while time.time() < deadline:
                try:
                    status = page.evaluate("document.getElementById('status').textContent")
                    failed = page.evaluate("window.__BENCH_FAILED__ ?? null")
                    if failed:
                        break
                    done = page.evaluate("window.__BENCH_RESULTS__ ? true : false")
                    if done:
                        result = page.evaluate("window.__BENCH_RESULTS__")
                        break
                except Exception as exc:  # noqa: BLE001
                    console_lines.append(f"[runner] {exc}")
                time.sleep(2)

            print(f"final status: {status}")
            if result:
                out = Path(args.out)
                out.write_text(json.dumps(result, indent=2))
                print(f"results -> {out}")
                med = result["median"]
                print(f"dtype={result['dtype']} load={result['loadMs']/1000:.1f}s "
                      f"prefill={med['prefillTps']:.0f} tok/s decode={med['decodeTps']:.1f} tok/s")
            else:
                print("FAILED — failed requests:")
                for line in console_lines:
                    if "] 4" in line or "] 5" in line:
                        print(" ", line)
                print("console tail:")
                for line in console_lines[-15:]:
                    print(" ", line)
                sys.exit(1)

            context.close()
        server.shutdown()


if __name__ == "__main__":
    main()
