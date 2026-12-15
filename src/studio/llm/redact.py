"""Scrub anything key-shaped from log output, as a last line of defence.

The code never logs a key on purpose; this catches the accident (a library logging a
request, an exception carrying a header)."""

import logging
import re

PATTERNS = [
    re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(
        r"(?i)\b(authorization|x-api-key|api[-_]?key|x-goog-api-key)(['\"]?\s*[:=]\s*['\"]?)[^\s'\",}]{6,}"
    ),
    re.compile(r"\bstudio_[0-9a-f]{32}_[A-Za-z0-9_-]{43}\b"),  # this platform's own keys
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}"),  # Anthropic, OpenAI, OpenRouter
    re.compile(r"\bAIza[A-Za-z0-9_-]{20,}"),  # Google
    re.compile(r"\bxai-[A-Za-z0-9_-]{12,}"),  # xAI
    re.compile(r"\bgsk_[A-Za-z0-9]{12,}"),  # Groq
]
MASK = "[redacted]"


def redact(text: str) -> str:
    text = PATTERNS[0].sub(r"\1 " + MASK, text)
    text = PATTERNS[1].sub(lambda m: f"{m.group(1)}{m.group(2)}{MASK}", text)
    for pattern in PATTERNS[2:]:
        text = pattern.sub(MASK, text)
    return text


def scrub_record(record: logging.LogRecord) -> logging.LogRecord:
    try:
        message = record.getMessage()
    except Exception:  # a malformed log call must not break logging, or hide the line
        return record
    scrubbed = redact(message)
    if scrubbed != message:
        record.msg, record.args = scrubbed, None
    if record.exc_info and record.exc_info[1] is not None:
        shown = str(record.exc_info[1])
        if redact(shown) != shown:
            record.exc_info, record.exc_text = None, redact(shown)
    return record


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        scrub_record(record)
        return True


_installed = False


def install() -> None:
    """Redact every log record as it is created, so no logger or handler can bypass it
    (uvicorn, httpx and our own all go through the record factory). Safe to call twice."""
    global _installed
    if not _installed:
        previous = logging.getLogRecordFactory()

        def factory(*args, **kwargs):
            return scrub_record(previous(*args, **kwargs))

        logging.setLogRecordFactory(factory)
        _installed = True
    logging.getLogger("httpx").setLevel(logging.WARNING)  # it logs every request URL at INFO
