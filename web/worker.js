// zarr-checkup in Pyodide, in a worker so that the page stays usable.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const t0 = performance.now();
const ready = (async () => {
  if (!("Suspending" in WebAssembly)) throw new Error("This browser lacks JSPI, which the checker needs.");
  const [py, shim, wheel] = await Promise.all([
    loadPyodide({ packages: ["numpy", "zarr", "cftime"] }),
    fetch("browser.py").then((r) => r.text()),
    fetch("zarr_checkup.whl").then((r) => r.arrayBuffer()),
  ]);
  const loaded = performance.now();
  py.unpackArchive(wheel, "wheel");
  py.FS.writeFile("browser.py", shim);
  await py.runPythonAsync(`
import sys
sys.path.insert(0, ".")
import browser
import json
from dataclasses import asdict
from zarr_checkup import checkup, CheckupError
`);
  postMessage({ kind: "ready", download: loaded - t0, total: performance.now() - t0 });
  return py;
})();
ready.catch((e) => postMessage({ kind: "error", text: e.message }));

onmessage = async ({ data }) => {
  const py = await ready;
  py.globals.set("address", data.address);
  py.globals.set("tell", (requests, objects) => postMessage({ kind: "progress", requests, objects }));
  const t = performance.now();
  try {
    const json = await py.runPythonAsync(`
browser.counts.update(requests=0, objects=0)
browser.on_progress = tell
json.dumps(asdict(checkup(address)))
`);
    postMessage({ kind: "report", json, ms: performance.now() - t, memory: py._module.HEAP8.length });
  } catch (e) { postMessage({ kind: "error", text: e.message.trim().split("\n").at(-1), all: e.message }); }
};
