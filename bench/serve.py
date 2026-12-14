"""Serve the bench chat page for interactive use in your own browser.

    .venv/bin/python bench/serve.py [--port 18140]

Then open http://127.0.0.1:18140/chat.html (must be this host — WebGPU
requires a secure context and the models are served by this server).

Query params:
    ?model=smollm2-360m     smollm2-360m (default) | lfm25-350m | minicpm5-1b | sparkx26-1.7b
    ?ort=opt                use the locally built optimized ORT wasm (bench/ort-opt)
    ?fast=1                 short prompt/run for quick checks

If WebGPU is missing: use Chrome/Edge 113+; on Linux try launching with
    google-chrome --enable-features=Vulkan
or check chrome://gpu for WebGPU support.
"""
import argparse
import http.server
import socketserver
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).parent


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BENCH_DIR), **kwargs)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s\n" % (fmt % args))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18140)
    args = parser.parse_args()

    with socketserver.ThreadingTCPServer(("127.0.0.1", args.port), Handler) as server:
        server.allow_reuse_address = True
        print(f"serving {BENCH_DIR}")
        print(f"open:  http://127.0.0.1:{args.port}/chat.html")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
