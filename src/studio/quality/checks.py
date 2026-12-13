"""Check results. Every check reports pass / warn / fail, the number that decided it,
the threshold it was compared with, and a plain-language reason. No opaque score."""

from dataclasses import dataclass, field
from typing import Any, Literal

Status = Literal["pass", "warn", "fail"]
_ORDER = {"pass": 0, "warn": 1, "fail": 2}


def worst(statuses: list[Status]) -> Status:
    return max(statuses, key=_ORDER.__getitem__, default="pass")


def grade(value: float, warn: float | None, fail: float | None = None) -> Status:
    """Higher is worse: fail if value >= fail, warn if value >= warn, else pass."""
    if fail is not None and value >= fail:
        return "fail"
    if warn is not None and value >= warn:
        return "warn"
    return "pass"


def grade_low(value: float, warn: float | None, fail: float | None = None) -> Status:
    """Lower is worse: fail if value < fail, warn if value < warn, else pass."""
    if fail is not None and value < fail:
        return "fail"
    if warn is not None and value < warn:
        return "warn"
    return "pass"


@dataclass
class Finding:
    """One problem found by a check, usually about one column."""

    status: Status
    message: str
    column: str | None = None
    code: str = ""  # stable machine-readable tag, e.g. "id_like"
    value: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Check:
    id: str
    title: str
    status: Status
    message: str
    value: Any = None  # the measured number (the worst one when there are several)
    threshold: dict[str, Any] | None = None
    findings: list[Finding] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)  # extra facts, not part of the verdict


def from_findings(
    id: str,
    title: str,
    findings: list[Finding],
    *,
    ok_message: str,
    threshold: dict[str, Any] | None = None,
    value: Any = None,
) -> Check:
    """A check whose verdict is the worst of its findings."""
    status = worst([f.status for f in findings])
    if not findings:
        message = ok_message
    elif len(findings) == 1:
        message = findings[0].message
    else:
        names = list(dict.fromkeys(f.column for f in findings if f.column))
        message = f"{len(findings)} issues in {len(names)} column(s): " + ", ".join(names[:5])
        if len(names) > 5:
            message += f" and {len(names) - 5} more"
    return Check(id, title, status, message, value, threshold, findings)


class Skipped(Exception):
    """Raised by a check that doesn't apply; the reason goes into the report."""
