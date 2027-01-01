"""Lets zarr-checkup run in Pyodide: a stand-in for obstore (read only, public buckets) and for threads.

Import this before zarr_checkup. Waiting inside ordinary functions needs JSPI, see `run_sync` in Pyodide.
"""

import asyncio
import concurrent.futures
import json
import re
import sys
import time
import types
from urllib.parse import quote, unquote, urlencode, urlsplit
from xml.etree import ElementTree

import js
from pyodide.ffi import JsException, to_js
from pyodide.ffi import run_sync as _run_sync

GOOGLE = "storage.googleapis.com"
AMAZON = "s3.amazonaws.com"
PAUSES = (0.5, 2)  # seconds before a failed request is sent again
counts = {"requests": 0, "objects": 0}
phase = "metadata"  # then "listing", then "rules"
on_progress = None


def progress(waiting: bool = False) -> None:
    if on_progress:
        on_progress(phase, counts["requests"], counts["objects"], waiting)


def start(tell) -> None:
    global on_progress, phase
    counts.update(requests=0, objects=0)
    on_progress, phase = tell, "metadata"


job = None  # the job of a Pool that is running now


class Need(BaseException):
    """Stops a job until an answer is there. Not an Exception, so that nothing in the job catches it."""


def run_sync(waiting):
    """Wait for an answer. In a job of a Pool: give the answer from its log, or stop the job to get it."""
    if job is None:
        return _run_sync(waiting)
    if job["at"] == len(job["log"]):
        raise Need(waiting)
    if asyncio.iscoroutine(waiting):
        waiting.close()
    ok, answer = job["log"][job["at"]]
    job["at"] += 1
    if ok:
        return answer
    raise answer


class BaseError(Exception):
    pass


class NotFoundError(BaseError, FileNotFoundError):
    pass


class NotSupportedError(BaseError):
    pass


async def fetch(url: str, headers: dict | None = None) -> bytes:
    # Without the browser's cache: metadata from an hour ago would not fit to the chunks that are listed now.
    options = {"credentials": "omit", "cache": "no-store", "headers": headers or {}}
    options = to_js(options, dict_converter=js.Object.fromEntries)
    host = urlsplit(url).netloc
    for pause in (*PAUSES, None):
        try:
            reply = await js.fetch(url, options)
            if reply.ok:
                body = (await reply.arrayBuffer()).to_bytes()
                counts["requests"] += 1
                progress()
                return body
            if reply.status == 404:
                raise NotFoundError(f"not found: {url}")
            error = BaseError(f"{host} answered {reply.status}")
            if reply.status != 429 and reply.status < 500:
                raise error
        except JsException as e:
            error = BaseError(
                f"the browser could not read from {host}, perhaps the bucket doesn't allow web pages (CORS)"
                + (
                    " or is in another region than us-east-1, then try https://s3.REGION.amazonaws.com/BUCKET/PATH"
                    if host == AMAZON
                    else ""
                )
                + f": {e}"
            )
        if pause is None:
            raise error
        progress(waiting=True)
        await asyncio.sleep(pause)


class Store:
    def __init__(self, bucket, prefix=None, endpoint=None, region=None, **_):
        self.bucket, self.prefix = bucket, f"{prefix.strip('/')}/" if prefix else ""
        host = f"s3.{region}.amazonaws.com" if region else AMAZON
        if not endpoint and "." in bucket:  # Amazon's certificate doesn't cover BUCKET.s3... for such a name
            endpoint = f"https://{host}"
        self.base = f"{endpoint}/{bucket}" if endpoint else f"https://{bucket}.{host}"

    def url(self, key):
        return f"{self.base}/{quote(self.prefix + key)}"

    async def page(self, prefix, delimiter, after, token):
        q = {"list-type": "2", "prefix": prefix}
        if delimiter:
            q["delimiter"] = "/"
        if token:
            q["continuation-token"] = token
        elif after:
            q["start-after"] = after
        reply = await fetch(f"{self.base}/?{urlencode(q)}")
        try:
            root = ElementTree.fromstring(reply)
        except ElementTree.ParseError:  # a web page, for example
            host = urlsplit(self.base).netloc
            raise BaseError(
                f"{host} did not answer with a list of files, so this is probably no bucket"
            ) from None
        ns = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
        if root.tag != f"{ns}ListBucketResult":
            raise BaseError(f"not a bucket listing: {root.tag}")
        more = root.findtext(f"{ns}IsTruncated") == "true"
        token = root.findtext(f"{ns}NextContinuationToken")
        if more and not token:
            raise BaseError("the listing has more objects, but no token for them")
        return (
            [(e.findtext(f"{ns}Key"), int(e.findtext(f"{ns}Size"))) for e in root.iterfind(f"{ns}Contents")],
            [e.findtext(f"{ns}Prefix") for e in root.iterfind(f"{ns}CommonPrefixes")],
            token if more else None,
        )


class S3Store(Store):
    pass


class GCSStore(Store):
    def url(self, key):
        return f"https://{GOOGLE}/storage/v1/b/{self.bucket}/o/{quote(self.prefix + key, safe='')}?alt=media"

    async def page(self, prefix, delimiter, after, token):
        q = {"prefix": prefix, "fields": "items(name,size),prefixes,nextPageToken"}
        if delimiter:
            q["delimiter"] = "/"
        if after:
            q["startOffset"] = after  # includes `after` itself
        if token:
            q["pageToken"] = token
        d = json.loads(await fetch(f"https://{GOOGLE}/storage/v1/b/{self.bucket}/o?{urlencode(q)}"))
        items = [(o["name"], int(o["size"])) for o in d.get("items", []) if o["name"] != after]
        return items, d.get("prefixes", []), d.get("nextPageToken")


class LocalStore(Store):
    def __init__(self, path):
        raise ValueError("a web page can't read a folder")


def from_url(url, **options):
    """An address at Amazon: https://BUCKET.s3.REGION.amazonaws.com/PATH or https://s3.REGION.amazonaws.com/BUCKET/PATH"""
    u = urlsplit(url)
    path = unquote(u.path).strip("/")
    found = re.fullmatch(r"(?:(.+)\.)?(s3[.-].*)", u.netloc)
    if not found:
        raise ValueError(f"{u.netloc} is not an address of a bucket")
    bucket, host = found.groups()
    in_host = bucket and "." not in bucket
    if not bucket:
        bucket, _, path = path.partition("/")
    store = S3Store(bucket, prefix=path or None, endpoint=f"https://{host}")
    if in_host:
        store.base = f"https://{u.netloc}"
    return store


async def _page(store, prefix, delimiter, offset, token):
    full = store.prefix + (f"{prefix.strip('/')}/" if prefix else "")
    cut = len(store.prefix)
    try:
        objects, folders, token = await store.page(
            full, delimiter, store.prefix + offset if offset else None, token
        )
    except NotFoundError:
        raise NotFoundError(f"there is no bucket {store.bucket}") from None
    if not delimiter:
        counts["objects"] += len(objects)
        progress()
    return (
        [{"path": k[cut:], "size": n} for k, n in objects if k != full],
        [f[cut:].rstrip("/") for f in folders],
        token,
    )


def list_(store, prefix=None, *, offset=None, chunk_size=None):
    global phase
    phase, token = "listing", None
    while True:
        objects, _, token = run_sync(_page(store, prefix, False, offset, token))
        yield objects
        if not token:
            return


async def list_with_delimiter_async(store, prefix=None):
    found = {"objects": [], "common_prefixes": []}
    token = None
    while True:
        objects, folders, token = await _page(store, prefix, True, None, token)
        found["objects"] += objects
        found["common_prefixes"] += folders
        if not token:
            return found


class Body:
    def __init__(self, data):
        self.data = data

    def bytes(self):
        return self.data

    async def bytes_async(self):
        return self.data


async def get_async(store, key, *, options=None):
    global phase
    if phase == "listing":  # the chunks are listed, so this is a coordinate
        phase = "rules"
    span = (options or {}).get("range")
    if span is None:
        headers = None
    elif "suffix" in span:
        headers = {"Range": f"bytes=-{span['suffix']}"}
    else:
        headers = {"Range": f"bytes={span['offset']}-"}
    return Body(await fetch(store.url(key), headers))


async def get_range_async(store, key, *, start, end=None, length=None):
    return await fetch(store.url(key), {"Range": f"bytes={start}-{(end or start + length) - 1}"})


async def get_ranges_async(store, key, *, starts, ends):
    return await asyncio.gather(*(get_range_async(store, key, start=a, end=b) for a, b in zip(starts, ends)))


class Pool:
    """ThreadPoolExecutor.map without threads. A job that needs an answer from the network is stopped, and run again from its
    start when the answer is there, with all earlier answers from a log. So its requests must not depend on other jobs.

    Pausing several jobs in the middle instead (JSPI) failed: Pyodide then refuses to pause after a while."""

    def __init__(self, workers):
        self.workers = workers

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def map(self, function, *items):
        async def everything():
            room = asyncio.Semaphore(self.workers)

            async def one(args):
                global job
                log = []
                async with room:
                    while True:
                        job = {"log": log, "at": 0}
                        try:
                            return function(*args)
                        except Need as need:
                            waiting = need.args[0]
                        finally:
                            job = None
                        try:
                            log.append((True, await waiting))
                        except Exception as e:  # noqa: BLE001 - the job gets it
                            log.append((False, e))

            return await asyncio.gather(*(one(args) for args in zip(*items)))

        return iter(run_sync(everything()))


def _module(name, **content):
    sys.modules[name] = module = types.ModuleType(name)
    module.__dict__.update(content)
    return module


for _c in (S3Store, GCSStore, LocalStore):
    _c.__module__ = "obstore.store"  # Zarr looks at this
_module(
    "obstore",
    exceptions=_module(
        "obstore.exceptions",
        BaseError=BaseError,
        NotFoundError=NotFoundError,
        NotSupportedError=NotSupportedError,
    ),
    store=_module(
        "obstore.store", S3Store=S3Store, GCSStore=GCSStore, LocalStore=LocalStore, from_url=from_url
    ),
    list=list_,
    get=lambda store, key: run_sync(get_async(store, key)),
    get_async=get_async,
    get_range_async=get_range_async,
    get_ranges_async=get_ranges_async,
    list_with_delimiter=lambda store, prefix=None: run_sync(list_with_delimiter_async(store, prefix)),
    list_with_delimiter_async=list_with_delimiter_async,
)
concurrent.futures.ThreadPoolExecutor = Pool
time.sleep = lambda seconds: run_sync(asyncio.sleep(seconds))
