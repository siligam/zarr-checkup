"""Check stores in Chrome and compare each report with one from the command line (JSON files).

uv run --no-project --with playwright python web/compare.py REPORT.json ...
"""

import functools
import json
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

Quiet = type("Quiet", (SimpleHTTPRequestHandler,), {"log_message": lambda *a: None})
server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=Path(__file__).parent))
threading.Thread(target=server.serve_forever, daemon=True).start()
with sync_playwright() as p:
    context = p.chromium.launch(channel="chrome").new_context()

    def wait(page, n, seconds):
        end = time.time() + seconds
        while time.time() < end:
            if page.evaluate("log.length") > n:
                return page.evaluate("log.at(-1)")
            page.wait_for_timeout(100)
        return {"kind": "error", "text": f"nothing after {seconds} s: {page.inner_text('#status')}"}

    for name in ("first visit", "second visit"):
        page = context.new_page()
        size = []
        session = context.new_cdp_session(page)
        page.goto(f"http://127.0.0.1:{server.server_port}/")
        print(name, wait(page, 0, 60), flush=True)
    for file in sys.argv[1:]:
        if not file.endswith(".json"):  # an address that should be refused
            n = page.evaluate("log.length")
            page.fill("#address", file)
            page.click("button")
            print("refused:", file, "->", wait(page, n, 60).get("text"), flush=True)
            continue
        want = json.loads(Path(file).read_text())
        n = page.evaluate("log.length")
        page.fill("#address", want["store"])
        page.click("button")
        got = wait(page, n, 100)
        if got["kind"] != "report":
            print("FAILED", want["store"], got.get("all") or got["text"], flush=True)
            continue
        r = json.loads(got["json"])
        for k in ("seconds", "checked"):
            a, b = r.pop(k), want.pop(k)
            if k == "seconds":
                took = f"browser {a} s, command line {b} s"
        print(
            "same" if r == want else "DIFFERENT",
            took,
            f"{got['memory'] / 1e6:.0f} MB",
            r["objects"],
            "files",
            want["store"],
            flush=True,
        )
        if r != want:
            for x, y in zip(r["arrays"], want["arrays"]):
                if x != y:
                    print("  browser     ", json.dumps(x)[:600], "\n  command line", json.dumps(y)[:600])
            if r["findings"] != want["findings"]:
                print(r["findings"], want["findings"])
