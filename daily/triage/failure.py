"""Failure signatures for functional daily issues.

A failed daily test stores ``llm_bench exited with 1`` plus a truncated
``CmdResult`` repr whose tail is machine telemetry, so the real error is only in
the run's raw log. This module cuts the test's section out of the raw log and
reduces it to one comparable signature:

- ``category``: timeout, crash, openvino, infra, python, unknown;
- ``summary``: the most specific error line(s), line numbers normalised;
- ``pattern``: a regex the bisect step can search for in a re-run's log.

Failures with the same signature in one run are one root cause, so they are
triaged (and bisected) once.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

_SECTION_RE = r"^===== TEST {mark}: {nodeid} =====$"
_NOISE = re.compile(r"^\s*(\[monitor\]|\{'|'\w+': )|gpu_throttled_sample_ratio")
_TIMEOUT = re.compile(r"\[cmd_runner\] timeout after \d+s")
_RC = re.compile(r"(?:exited with|returncode[=:])\s*(-?\d+)")
_OV_CHECK = re.compile(r"Check '.*' failed at [\w./\\-]+")
_OV_FROM = re.compile(r"Exception from src[\\/]")
_GPU_API = re.compile(r"\b(CL_[A-Z][A-Z_]{3,}|clFinish error -?\d+|ZE_RESULT_ERROR_\w+|UR_RESULT_ERROR_\w+)")
_PY_EXC = re.compile(r"^(?:\[ \w+ \] )?([A-Za-z_][\w.]*(?:Error|Exception))(?::\s*(.*))?$")
_INFRA = re.compile(
    r"No space left|FileNotFoundError|ModuleNotFoundError|No such file or directory|"
    r"ConnectionError|ConnectTimeout|HTTPError|Max retries exceeded|spawn failed|"
    r"Permission denied|MemoryError", re.IGNORECASE)
# Windows NTSTATUS exit codes (unsigned and signed) and POSIX signals.
CRASH_CODES = {
    3221225477: "0xC0000005 access violation", -1073741819: "0xC0000005 access violation",
    3221226505: "0xC0000409 stack buffer overrun", -1073740791: "0xC0000409 stack buffer overrun",
    3221225725: "0xC00000FD stack overflow", -1073741571: "0xC00000FD stack overflow",
    3221225501: "0xC000001D illegal instruction", -1073741795: "0xC000001D illegal instruction",
    -6: "SIGABRT", 134: "SIGABRT", -11: "SIGSEGV", 139: "SIGSEGV", -9: "SIGKILL", 137: "SIGKILL",
}


@dataclass(frozen=True, slots=True)
class FailureSignature:
    category: str
    summary: str
    pattern: str
    returncode: int | None = None

    @property
    def key(self) -> str:
        return hashlib.sha1(f"{self.category}|{self.summary}".encode()).hexdigest()[:10]

    def as_dict(self) -> dict[str, object]:
        return {"category": self.category, "summary": self.summary, "pattern": self.pattern,
                "returncode": self.returncode, "key": self.key}


def log_section(raw: str, nodeid: str) -> str | None:
    """Text between the TEST START/END banners of ``nodeid`` (``None`` if absent)."""
    node = re.escape(nodeid)
    start = re.search(_SECTION_RE.format(mark="START", nodeid=node), raw, re.MULTILINE)
    if not start:
        return None
    end = re.compile(_SECTION_RE.format(mark="END", nodeid=node), re.MULTILINE).search(raw, start.end())
    return raw[start.end(): end.start() if end else len(raw)]


def _normalise(line: str) -> str:
    line = re.sub(r"0x[0-9a-fA-F]{6,}", "0x?", line.strip())
    return re.sub(r"(\.\w+):\d+", r"\1:N", line)


def _to_pattern(text: str) -> str:
    return re.escape(text).replace(r":N", r":\d+").replace(r"0x\?", r"0x[0-9a-fA-F]+")


def _returncode(text: str) -> int | None:
    codes = [int(m.group(1)) for m in _RC.finditer(text)]
    nonzero = [c for c in codes if c != 0]
    return nonzero[-1] if nonzero else None


def _ov_detail(lines: list[str], idx: int) -> str:
    """The ``Check ... failed`` line plus its message line, if any."""
    check = _OV_CHECK.search(lines[idx])
    head = _normalise(check.group(0) if check else lines[idx])
    for nxt in lines[idx + 1: idx + 3]:
        if nxt.strip() and not _OV_FROM.search(nxt) and not _NOISE.search(nxt):
            return f"{head} | {_normalise(nxt)}"
    return head


def extract(text: str) -> FailureSignature:
    """Reduce a test's log section (or failure message) to one signature."""
    lines = [ln for ln in text.splitlines() if not _NOISE.search(ln)]
    rc = _returncode(text)
    if _TIMEOUT.search(text):
        summary = "subprocess timeout"
        return FailureSignature("timeout", summary, _TIMEOUT.pattern, rc)
    for idx in range(len(lines) - 1, -1, -1):
        if _OV_CHECK.search(lines[idx]):
            summary = _ov_detail(lines, idx)
            pattern = _to_pattern(summary.split(" | ")[-1])
            return FailureSignature("openvino", summary, pattern, rc)
    for line in reversed(lines):
        gpu = _GPU_API.search(line)
        if gpu:
            return FailureSignature("openvino", gpu.group(1), re.escape(gpu.group(1)), rc)
    if rc in CRASH_CODES:
        crash = CRASH_CODES[rc]
        return FailureSignature("crash", crash, rf"(?:exited with|returncode[=:])\s*{rc}\b", rc)
    for line in reversed(lines):
        exc = _PY_EXC.match(line.strip())
        if not exc:
            continue
        summary = _normalise(f"{exc.group(1)}: {(exc.group(2) or '')[:160]}".rstrip(": "))
        category = "infra" if _INFRA.search(line) else ("openvino" if _OV_FROM.search(line) else "python")
        return FailureSignature(category, summary, _to_pattern(summary), rc)
    for line in reversed(lines):
        if _INFRA.search(line):
            summary = _normalise(line)[:200]
            return FailureSignature("infra", summary, _to_pattern(summary), rc)
    # Too weak to tell causes apart: the bisect step then treats any failure as FAIL.
    summary = f"exit code {rc}" if rc is not None else "unknown failure"
    return FailureSignature("unknown", summary, "", rc)


def signature_for(nodeid: str, message: str, raw: str | None) -> FailureSignature:
    """Prefer the raw-log section; the stored message is truncated by pytest."""
    section = log_section(raw, nodeid) if raw else None
    sig = extract(section) if section else None
    if sig is None or sig.category == "unknown":
        from_message = extract(message or "")
        if sig is None or from_message.category != "unknown":
            sig = from_message
    return sig
