"""Try the page in Chrome. Needs network and web/zarr_checkup.whl, see web/README.md.

    uv run --no-project --with playwright python web/test_page.py same REPORT.json ...
    uv run --no-project --with playwright python web/test_page.py faults

`same` checks the stores of reports from `zarr-checkup --json` and compares. `faults` tries wrong addresses, a broken
listing, Stop, and a browser that is too old. SHOTS=FOLDER saves screenshots.
"""

import functools
import json
import os
import re
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

CMIP = "gs://cmip6/CMIP6/CMIP/MPI-M/MPI-ESM1-2-LR/historical/r1i1p1f1/Amon/pr/gn/v20190710"
REFUSED = {
    "https://s3.us-west-2.amazonaws.com/ncar-cesm-lens/lnd/monthly/cesmLE-20C-H2OSNO.zarr": "CORS",
    "gs://cmip6/CMIP6/nothing-here": "no Zarr metadata",
    "gs://this-bucket-is-not-there-4711/x": "no bucket",
    "not an address": "Use an address",
}
failed = []


def result(ok: bool, *text) -> None:
    print("ok    " if ok else "FAILED", *text, flush=True)
    if not ok:
        failed.append(text)


def check(page, address: str, seconds: int = 100):
    """The report, or None, and the text of the status line."""
    page.fill("#address", address)
    page.click("#go")
    page.wait_for_selector("#go:not([hidden])", timeout=seconds * 1000)
    status = page.inner_text("#status")
    if page.is_hidden("#result"):
        return None, status
    return json.loads(
        page.evaluate("fetch(document.getElementById('download').href).then(r => r.text())")
    ), status


def same(page, files: list[str]) -> None:
    for file in files:
        want = json.loads(Path(file).read_text())
        got, status = check(page, want["store"])
        if got is None:
            result(False, want["store"], status)
            continue
        seconds = got["seconds"], want["seconds"]
        for report in (got, want):
            del report["seconds"], report["checked"]
        result(page.inner_text("#version") == got["version"], "version shown:", got["version"])
        odd = sum(any(f["level"] == "check" for f in a["findings"]) for a in want["arrays"])
        verdict = page.inner_text("#verdict")
        right = verdict.startswith(f"{odd} array") if odd else "to look at" in verdict
        result(
            got == want and right,
            f"browser {seconds[0]} s, command line {seconds[1]} s:",
            verdict,
            want["store"],
        )
        print("      ", page.inner_text("#command"))
        result(page.is_visible("#region") == want["store"].startswith("s3:"), "hint about the region")
        page.click("[data-copy=link]")
        page.wait_for_function("document.querySelector('[data-copy=link]').textContent === 'Copied'")
        link = page.evaluate("navigator.clipboard.readText()")
        again = page.context.new_page()
        again.goto(link)
        result(again.input_value("#address") == want["store"], "the copied link carries the address")
        again.close()
        if folder := os.environ.get("SHOTS"):
            name = f"{folder}/{Path(file).stem}"
            page.screenshot(path=f"{name}-light.png")
            page.emulate_media(color_scheme="dark")
            page.set_viewport_size({"width": 390, "height": 844})
            page.screenshot(path=f"{name}-dark-phone.png")
            wide = page.evaluate("document.documentElement.scrollWidth")
            result(wide <= 390, f"fits on a phone ({wide} pixels)")
            page.emulate_media(color_scheme="light")
            page.set_viewport_size({"width": 1200, "height": 900})


MONTH_EDGE = (
    "the shards with the last time step of the month are smaller than those before and after: 202 of 202, typically by "
    "5.7 % (time 736..751 (2010-01-31 16:00 to 2010-02-01 07:00), 2144..2159 (2010-03-31 08:00 to 2010-03-31 23:00), "
    "and 200 more ranges)"
)


def words(page) -> None:
    """Findings in plain words; a message of an unknown form is shown as it is."""
    explain = "async (f) => (await import('/explain.js')).explain(f)"
    got = page.evaluate(explain, {"kind": "month-edge", "message": MONTH_EDGE})
    right = got["places"] == ["Jan 2010", "Mar 2010"] and got["more"] == 200 and "5.7 %" in got["text"]
    result(right, "month-edge in words:", got["title"])
    section, wrong, rows = "", [], 0
    for line in (Path(__file__).parent.parent / "docs" / "rules.md").read_text().splitlines():
        if line.startswith("## "):
            section = line[3:].lower().replace("`", "").replace(" ", "-")
        elif found := re.match(r"\| `([a-z-]+)` \| (?:CHECK|NOTE)", line):
            rows += 1
            link = page.evaluate("async (k) => (await import('/explain.js')).rule(k)", found[1])
            title = page.evaluate(explain, {"kind": found[1], "message": ""})["title"]
            if not link.endswith(f"#{section}") or title == found[1]:
                wrong.append((found[1], link, title))
    result(rows == 20 and not wrong, f"{rows} kinds have a title and lead to their rule", *wrong)
    got = page.evaluate(explain, {"kind": "new-kind", "message": "something (time odd)"})
    result(got["text"] == "something (time odd)" and not got["places"], "unknown message is kept")


def faults(context, page, url: str) -> None:
    words(page)
    for address, reason in REFUSED.items():
        got, status = check(page, address)
        result(got is None and reason in status, address, "->", status)
        result(page.is_visible("#command") == (reason == "CORS"), "command line offered only where it helps")

    def break_pr(route):
        if "prefix=" in route.request.url and "%2Fpr%2F" in route.request.url.split("v20190710")[-1]:
            route.fulfill(status=503, headers={"Access-Control-Allow-Origin": "*"})
        else:
            route.continue_()

    context.route("**/storage/v1/b/cmip6/**", break_pr)
    got, status = check(page, CMIP)
    kinds = {a["name"]: [f["kind"] for f in a["findings"]] for a in got["arrays"]} if got else status
    result(
        bool(got) and kinds.pop("pr") == ["skipped"] and not any(kinds.values()),
        "broken listing of one array",
        kinds,
    )
    context.unroute("**/storage/v1/b/cmip6/**")

    # No answer, so the check still runs at Stop.
    context.route("**/storage/v1/b/cmip6/**", lambda route: None)
    page.fill("#address", CMIP)
    page.click("#go")
    page.wait_for_timeout(300)
    page.click("#stop")
    stopped = page.inner_text("#status")
    context.unroute("**/storage/v1/b/cmip6/**")
    got, status = check(page, CMIP)
    result(
        stopped == "Stopped." and bool(got) and page.inner_text("#verdict") == "Nothing to look at",
        "Stop, then again:",
        status,
    )

    old = context.new_page()
    old.route(
        "**/worker.js",
        lambda r: r.fulfill(
            content_type="text/javascript",
            body="delete WebAssembly.Suspending;\n" + Path(__file__).with_name("worker.js").read_text(),
        ),
    )
    old.goto(url)
    old.wait_for_selector("#status.error", timeout=30_000)
    result("too old" in old.inner_text("#status"), "browser without JSPI:", old.inner_text("#status"))


def main() -> int:
    quiet = type("Quiet", (SimpleHTTPRequestHandler,), {"log_message": lambda *a: None})
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(quiet, directory=Path(__file__).parent))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/"
    with sync_playwright() as p:
        context = p.chromium.launch(channel="chrome").new_context(viewport={"width": 1200, "height": 900})
        context.grant_permissions(["clipboard-read", "clipboard-write"])
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        start = time.monotonic()
        page.goto(url)
        if sys.argv[1] == "same":
            same(page, sys.argv[2:])
        else:
            faults(context, page, url)
        result(not errors, f"no errors in the page, {time.monotonic() - start:.0f} s", *errors)
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
