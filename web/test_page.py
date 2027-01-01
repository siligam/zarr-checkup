"""Try the page in Chrome. Needs network and web/zarr_checkup.whl, see web/README.md.

    uv run --no-project --with playwright python web/test_page.py same REPORT.json ...
    uv run --no-project --with playwright python web/test_page.py faults

`same` checks the stores of reports from `zarr-checkup --json` and compares. `faults` tries wrong addresses, made-up
stores, a broken listing, a crash, Stop, and a browser that is too old. SHOTS=FOLDER saves screenshots.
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
from urllib.parse import parse_qs, unquote, urlsplit
from xml.sax.saxutils import escape

from playwright.sync_api import sync_playwright

CMIP = "gs://cmip6/CMIP6/CMIP/MPI-M/MPI-ESM1-2-LR/historical/r1i1p1f1/Amon/pr/gn/v20190710"
REFUSED = {
    "https://s3.us-west-2.amazonaws.com/ncar-cesm-lens/lnd/monthly/cesmLE-20C-H2OSNO.zarr": "CORS",
    "https://siligam.github.io/zarr-checkup/x.zarr": "probably no bucket",  # a web page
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


LOST = "40 of 600 chunks missing (6.7 %), they read as the fill value: "
WHOLE = "time 365..394 (2003-01-01 00:00 to 2003-01-30 00:00)"
PART = "time 500 (2003-05-16 00:00), 510..511 (2003-05-26 00:00 to 2003-05-27 00:00), and 7 more ranges"
JANUARY = ["1 Jan 2003 to 30 Jan 2003"]
MAY = ["16 May 2003", "26 May 2003 to 27 May 2003"]
MISSING = {
    LOST + WHOLE: {"When": (JANUARY, 0)},
    LOST + "partly: " + PART: {"When, partly missing": (MAY, 7)},
    LOST + WHOLE + "; partly: " + PART: {
        "When, completely missing": (JANUARY, 0),
        "When, partly missing": (MAY, 7),
    },
}


def words(page) -> None:
    """Findings in plain words; a message of an unknown form is shown as it is."""
    explain = "async (f) => (await import('/explain.js')).explain(f)"
    got = page.evaluate(explain, {"kind": "month-edge", "message": MONTH_EDGE})
    months = [{"label": "Months", "places": ["Jan 2010", "Mar 2010"], "more": 200}]
    right = got["lists"] == months and "5.7 %" in got["text"]
    result(right, "month-edge in words:", got["title"])
    for message, want in MISSING.items():
        got = page.evaluate(explain, {"kind": "missing", "message": message})
        lists = {a["label"]: (a["places"], a["more"]) for a in got["lists"]}
        result(lists == want and got["text"].endswith("fill value"), "missing chunks in words:", lists)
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
    result(got["text"] == "something (time odd)" and not got["lists"], "unknown message is kept")


def array(shape: str) -> str:
    return (
        f'{{"zarr_format": 2, "shape": {shape}, "chunks": [1, 10], "dtype": "<f4", "order": "C", "fill_value": null, '
        '"filters": null, "compressor": {"id": "zlib", "level": 1}}'
    )


def serve(context, base: str, files: dict[str, str]):
    """Answer like a bucket at `base`, in which these files are. Returns a function that ends it."""

    def answer(route):
        u = urlsplit(route.request.url)
        query = {k: v[0] for k, v in parse_qs(u.query).items()}
        status, body = 200, ""
        if "list-type" in query:
            prefix, after = query.get("prefix", ""), query.get("start-after", "")
            for key in sorted(k for k in files if k.startswith(prefix) and k > after):
                if "delimiter" in query and "/" in key[len(prefix) :]:
                    folder = prefix + key[len(prefix) :].split("/")[0] + "/"
                    entry = f"<CommonPrefixes><Prefix>{escape(folder)}</Prefix></CommonPrefixes>"
                    body += "" if entry in body else entry
                else:
                    body += f"<Contents><Key>{escape(key)}</Key><Size>{len(files[key])}</Size></Contents>"
            body = f"<ListBucketResult><IsTruncated>false</IsTruncated>{body}</ListBucketResult>"
        else:
            body = files.get(unquote(route.request.url.removeprefix(base)))
            status = 200 if body is not None else 404
        route.fulfill(status=status, body=body or "", headers={"Access-Control-Allow-Origin": "*"})

    def ours(address):
        return address.startswith(base)

    context.route(ours, answer)
    return lambda: context.unroute(ours)


def made_up(context, page) -> None:
    """Stores that are served by this test."""
    store = {".zgroup": '{"zarr_format": 2}', "a/.zarray": array("[1, 10]"), "a/0.0": "x" * 40}
    east, west = "https://s3.amazonaws.com", "https://s3.us-west-2.amazonaws.com"
    for address, base, folder in [
        (f"{west}/my-bucket/x.zarr", f"{west}/my-bucket/", "x.zarr/"),
        ("https://b.s3.amazonaws.com/a%20b/x.zarr", "https://b.s3.amazonaws.com/", "a b/x.zarr/"),
        ("s3://data.example.org/x.zarr", f"{east}/data.example.org/", "x.zarr/"),
        (
            "https://data.example.org.s3.us-west-2.amazonaws.com/x.zarr",
            f"{west}/data.example.org/",
            "x.zarr/",
        ),
        ("https://s3.example.org/b/x.zarr", "https://s3.example.org/b/", "x.zarr/"),
    ]:
        end = serve(context, base, {folder + k: v for k, v in store.items()})
        got, status = check(page, address)
        end()
        result(bool(got) and [a["present"] for a in got["arrays"]] == [1], address, "->", status)

    for shape in ("[null, 10]", "[NaN, 10]", "[[1], 10]"):
        files = {f"x.zarr/{k}": v for k, v in {**store, "bad/.zarray": array(shape)}.items()}
        end = serve(context, "https://s3.example.org/b/", files)
        got, status = check(page, "https://s3.example.org/b/x.zarr")
        end()
        kinds = {a["name"]: [f["kind"] for f in a["findings"]] for a in got["arrays"]} if got else {}
        result(kinds == {"a": [], "bad": ["skipped"]}, f"an array with the shape {shape}:", kinds or status)


def crash(context, url: str) -> None:
    """After an unexpected error, the next check has to work again."""
    page = context.new_page()
    code = Path(__file__).with_name("worker.js").read_text()
    broken = code.replace('"check(address, tell)"', '"1 / 0"')
    assert broken != code
    page.route("**/worker.js", lambda r: r.fulfill(content_type="text/javascript", body=broken), times=1)
    page.goto(url)
    _, first = check(page, CMIP)
    got, second = check(page, CMIP)
    result("Unexpected error" in first and bool(got), "a crash, then again:", first, "->", second)
    page.close()


def no_cache(page) -> None:
    """Old metadata from the browser's cache would not fit to a new listing."""
    page.wait_for_function("document.getElementById('version').textContent")  # Pyodide is loaded
    page.workers[0].evaluate(
        "() => { const f = fetch; self.modes = []; self.fetch = (u, o) => { modes.push(o?.cache); return f(u, o); }; }"
    )
    got, _ = check(page, CMIP)
    modes = page.workers[0].evaluate("modes")
    result(
        bool(got) and bool(modes) and set(modes) == {"no-store"}, f"{len(modes)} requests without the cache"
    )


def faults(context, page, url: str) -> None:
    words(page)
    no_cache(page)
    made_up(context, page)
    crash(context, url)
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
