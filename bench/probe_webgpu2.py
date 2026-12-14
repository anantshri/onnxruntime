"""Serve a probe page over http://127.0.0.1 (secure context) and check WebGPU.

Also dumps chrome://version command line so we can see the effective flags.
"""
import http.server
import json
import socketserver
import threading

from playwright.sync_api import sync_playwright

PORT = 18123
PAGE = """<!DOCTYPE html><html><body><script>
window.probe = async () => {
  const secure = window.isSecureContext;
  if (!('gpu' in navigator)) return { secure, has: false };
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return { secure, has: true, adapter: false };
  return {
    secure,
    has: true,
    adapter: true,
    info: adapter.info || {},
    features: Array.from(adapter.features),
  };
};
</script></body></html>"""


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path == "/probe.html":
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):  # silence
        pass


def main() -> None:
    with socketserver.TCPServer(("127.0.0.1", PORT), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()

        flags = [
            "--enable-unsafe-webgpu",
            "--use-angle=swiftshader",
            "--enable-features=Vulkan",
        ]
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chromium", headless=True, args=flags)
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{PORT}/probe.html")
            print("probe:", json.dumps(page.evaluate("window.probe()"), indent=2))

            # Effective command line as Chrome saw it
            client = page.context.new_cdp_session(page)
            try:
                page2 = browser.new_page()
                page2.goto("chrome://version")
                cmdline = page2.evaluate("document.getElementById('command_line').textContent")
                print("command line:", cmdline)
            except Exception as exc:  # noqa: BLE001
                print("version page failed:", exc)
            browser.close()
        server.shutdown()


if __name__ == "__main__":
    main()
