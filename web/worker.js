// zarr-checkup in Pyodide, in a worker: the page stays usable, and Stop can end it at any time.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

async function load(path) {
  const reply = await fetch(path);
  if (!reply.ok) throw new Error(`${path} is missing (${reply.status})`);
  return reply;
}

async function prepare() {
  if (!("Suspending" in WebAssembly)) throw new Error("This browser is too old for this page (it lacks JSPI). A current Chrome, Edge or Firefox works.");
  const [py, stand_in, wheel] = await Promise.all([
    loadPyodide({ packages: ["numpy", "zarr", "cftime"] }),
    load("browser.py").then((r) => r.text()),
    load("zarr_checkup.whl").then((r) => r.arrayBuffer()),
  ]);
  py.unpackArchive(wheel, "wheel");
  py.FS.writeFile("browser.py", stand_in);
  await py.runPythonAsync(`
import sys
sys.path.insert(0, ".")
import browser  # before zarr_checkup
import json
from dataclasses import asdict
from zarr_checkup import CheckupError, checkup

def check(address, tell):
    browser.start(tell)
    try:
        report = checkup(address)
    except CheckupError as e:
        return json.dumps({"error": str(e)})
    # Damaged metadata can hold NaN, which JSON.parse refuses.
    text = json.dumps({"report": asdict(report)})
    return json.dumps(json.loads(text, parse_constant=str)) if "NaN" in text or "Infinity" in text else text
`);
  return py;
}

const ready = prepare();
ready.then((py) => postMessage({ kind: "ready", version: py.runPython("from importlib.metadata import version; version('zarr-checkup')") }), (e) => postMessage({ kind: "broken", text: e.message }));

onmessage = async ({ data }) => {
  let py;
  try { py = await ready; } catch { return; } // the page knows already
  try { // also around `set`: it fails too if Python has crashed
    py.globals.set("address", data.address);
    py.globals.set("tell", (phase, requests, objects, waiting) => postMessage({ kind: "progress", phase, requests, objects, waiting }));
    postMessage({ kind: "answer", ...JSON.parse(await py.runPythonAsync("check(address, tell)")) });
  } catch (e) {
    console.error(e);
    const text = String(e?.message ?? e).trim().split("\n").at(-1);
    postMessage({ kind: "answer", unexpected: true, error: `Unexpected error, probably a fault in this page: ${text}` });
  }
};
