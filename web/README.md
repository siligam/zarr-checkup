# zarr-checkup in the browser (trial, 2027-01-01)

Runs the unchanged package in Pyodide. `browser.py` stands in for obstore (public buckets, read only) and for threads.
Needs a browser with JSPI: tried in Chrome and Firefox.

    uv build --wheel -o dist && cp dist/zarr_checkup-*.whl web/zarr_checkup.whl
    python3 -m http.server -d web --bind 127.0.0.1 8000

`compare.py` checks stores in Chrome and compares with reports from `zarr-checkup --json`.
