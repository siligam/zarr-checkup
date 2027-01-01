"""What a checkup returns: findings per array and for the whole store, and their text form."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version

import numpy as np

MAX_EXAMPLES = 100  # positions kept per finding
MANY = 10  # the text report says that sizes were not checked only for arrays with this many chunks


class CheckupError(Exception):
    """The store can't be checked."""


@dataclass
class Finding:
    level: str  # "check": a person should look; "note": usually fine
    kind: str
    message: str
    examples: list[list[int]] = field(default_factory=list)  # chunk positions, spread over the finding
    sample: str | None = None  # what reading the examples showed


@dataclass
class ArrayReport:
    name: str
    shape: list[int]
    chunks: list[int]
    expected: int
    present: int
    sharded: bool = False
    findings: list[Finding] = field(default_factory=list)
    # Every chunk that doesn't exist, as ranges [first, last] of chunk numbers. The numbers count through the chunk
    # grid with the last dimension fastest, like numpy.unravel_index.
    missing: list[list[int]] = field(default_factory=list)
    sizes_not_checked: str = ""  # why the sizes of the chunks say nothing here; empty if they were checked

    def add(self, level, kind, message, idx=()):
        pick = (
            np.unique(np.linspace(0, len(idx) - 1, min(len(idx), MAX_EXAMPLES)).astype(int))
            if len(idx)
            else []
        )
        self.findings.append(Finding(level, kind, message, [idx[i].tolist() for i in pick]))


@dataclass
class Report:
    store: str
    objects: int
    seconds: float
    arrays: list[ArrayReport]
    findings: list[Finding] = field(default_factory=list)
    version: str = field(default_factory=lambda: version("zarr-checkup"))
    # UTC, when the listing was done.
    checked: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    @property
    def needs_look(self) -> bool:
        every = self.findings + [f for a in self.arrays for f in a.findings]
        return any(f.level == "check" for f in every)


def count(n: int, things: str, verb: str = "") -> str:
    """count(2, "chunks", "are") -> "2 chunks are"; count(1, "chunks", "are") -> "1 chunk is" """
    if n == 1:
        things, verb = things.removesuffix("s"), {"are": "is", "have": "has", "lie": "lies"}.get(verb, verb)
    return f"{n} {things} {verb}".rstrip()


def to_text(report: Report, verbose: bool = False) -> str:
    lines = [
        report.store,
        f"{count(len(report.arrays), 'arrays')}, {count(report.objects, 'objects')}, {report.seconds} s",
        "",
    ]
    lines += [f"  {f.level.upper():5} {f.message}" for f in report.findings]
    clean, same = 0, {}
    for a in report.arrays:
        if a.findings or verbose:
            head = f"{a.present}/{a.expected} {'shards' if a.sharded else 'chunks'}"
            body = tuple(
                f"  {f.level.upper():5} {f.message}" + (f"\n        -> {f.sample}" if f.sample else "")
                for f in a.findings
            )
            same.setdefault((head, body), []).append(a.name)
        else:
            clean += 1
    for (head, body), names in same.items():
        lines += [f"{', '.join(names)}  {head}", *body]
    if clean:
        lines.append(f"{count(clean, 'arrays')}: nothing unusual")
    if any(a.sharded for a in report.arrays):
        lines.append("Sharded arrays: only whole shards were checked, not the chunks inside them.")
    unsized: dict[str, list[str]] = {}
    for a in report.arrays:
        if a.sizes_not_checked and a.present >= MANY:
            unsized.setdefault(a.sizes_not_checked, []).append(a.name)
    for why, names in unsized.items():
        lines.append(f"Only missing chunks were checked, not the sizes ({why}): {', '.join(names)}")
    lines += [
        "",
        "Worth a look (CHECK), a person has to decide." if report.needs_look else "Nothing to look at.",
    ]
    return "\n".join(lines)
