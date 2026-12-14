"""Probe: does headless Chromium expose a WebGPU adapter here?

Tries several flag combos; prints adapter info + features (shader-f16 matters
for q4f16 model builds).
"""
import json
import sys

from playwright.sync_api import sync_playwright

PROBE_JS = """
async () => {
  if (!navigator.gpu) return { ok: false, reason: 'navigator.gpu missing' };
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return { ok: false, reason: 'no adapter' };
  const info = adapter.info ? {
    vendor: adapter.info.vendor,
    architecture: adapter.info.architecture,
    device: adapter.info.device,
    description: adapter.info.description,
  } : {};
  return {
    ok: true,
    info,
    features: Array.from(adapter.features),
    limits: {
      maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    },
  };
}
"""

FLAG_SETS = [
    ["--enable-unsafe-webgpu", "--use-angle=swiftshader"],
    ["--enable-unsafe-webgpu", "--use-angle=swiftshader", "--enable-features=Vulkan"],
    [
        "--enable-unsafe-webgpu",
        "--use-angle=swiftshader",
        "--enable-features=Vulkan",
        "--disable-gpu-sandbox",
    ],
]


def main() -> None:
    with sync_playwright() as p:
        for flags in FLAG_SETS:
            # channel="chromium" forces the full browser (new headless) instead
            # of the stripped headless shell, which has no WebGPU.
            browser = p.chromium.launch(channel="chromium", headless=True, args=flags)
            page = browser.new_page()
            try:
                result = page.evaluate(PROBE_JS)
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "reason": f"evaluate failed: {exc}"}
            label = " ".join(flags)
            print(f"--- flags: {label}")
            print(json.dumps(result, indent=2))
            browser.close()
            if result.get("ok"):
                sys.exit(0)
    print("NO WORKING COMBINATION")
    sys.exit(1)


if __name__ == "__main__":
    main()
