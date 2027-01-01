# The web page

Runs the package unchanged in [Pyodide](https://pyodide.org), which the browser loads from a CDN (about 11 MB, kept after
the first visit). `browser.py` stands in for obstore (public buckets, read only) and for threads, which Pyodide lacks.
Needs a browser with JSPI. `--sample` is not offered.

    uv build --wheel -o dist && cp dist/zarr_checkup-*.whl web/zarr_checkup.whl
    python3 -m http.server -d web --bind 127.0.0.1 8000

`test_page.py` compares the page with reports from `zarr-checkup --json`, and tries wrong addresses, a broken listing and Stop.
