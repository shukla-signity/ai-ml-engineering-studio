"""What a column really holds, as opposed to how it was stored.

CSV ingestion keeps dates as text (see datasets.parse_csv), and a stray "n/a" or "$5"
turns a whole numeric column into text. These helpers find both, and find identifier
columns, so the report can say so and the trainer can handle them.
"""

import re
from dataclasses import dataclass

import polars as pl

from studio.quality.config import Thresholds

# Date layouts, told apart by shape alone (no parsing yet). Day/month order inside the
# slash, dash and dot layouts is decided separately, from the values.
_DMY = r"(\d{1,2})%s(\d{1,2})%s(\d{4})"
DATE_LAYOUTS: dict[str, str] = {
    "iso_date": r"^\d{4}-\d{2}-\d{2}$",
    "iso_datetime": r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?$",
    "slash_ymd": r"^\d{4}/\d{1,2}/\d{1,2}$",
    "slash_dm": "^" + _DMY % ("/", "/") + "$",
    "dash_dm": "^" + _DMY % ("-", "-") + "$",
    "dot_dm": "^" + _DMY % (r"\.", r"\.") + "$",
    "text_month_first": r"^[A-Za-z]{3,9}\.? \d{1,2},? \d{4}$",
    "text_day_first": r"^\d{1,2} [A-Za-z]{3,9}\.?,? \d{4}$",
}
_DM_LAYOUTS = {"slash_dm": "/", "dash_dm": "-", "dot_dm": "."}
_ISO_DATETIME_FORMATS = [
    "%Y-%m-%d %H:%M:%S%.f",
    "%Y-%m-%dT%H:%M:%S%.f",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M",
]
_TEXT_MONTH_FORMATS = ["%b %d %Y", "%B %d %Y", "%d %b %Y", "%d %B %Y"]
_US = pl.Datetime("us")
ID_NAME = re.compile(r"(^|[_\s-])(id|uuid|guid|index|idx)$|^id[_\s-]", re.IGNORECASE)


@dataclass
class DateInfo:
    layouts: dict[str, float]  # share of the non-null values that fits each layout
    parsed: pl.Series  # Datetime(us); null where missing or not a real date
    mixed: bool  # two or more layouts, or both day-first and month-first values
    order: str | None  # day_first | month_first | ambiguous | conflicting | None
    invalid: int  # values that look like a date but are not one (e.g. 2020-13-45)


def _shares(s: pl.Series, patterns: dict[str, str]) -> tuple[dict[str, pl.Series], int]:
    values = s.drop_nulls().str.strip_chars()
    return {name: values.str.contains(p) for name, p in patterns.items()}, len(values)


def _first_of(parts: list[pl.Series]) -> pl.Series:
    """Per row, the first value that isn't null (Series-level pl.coalesce)."""
    return pl.select(pl.coalesce(*parts)).to_series()


def _parse_dm(values: pl.Series, sep: str, month_first: bool) -> pl.Series:
    fmt = f"%m{sep}%d{sep}%Y" if month_first else f"%d{sep}%m{sep}%Y"
    return values.str.to_date(fmt, strict=False).cast(_US)


def detect_dates(s: pl.Series, t: Thresholds) -> DateInfo | None:
    """Return parse results if (almost) every value of a text column is a date, else None."""
    if s.dtype != pl.String:
        return None
    clean = s.str.strip_chars()
    matches, n = _shares(s, DATE_LAYOUTS)
    if n == 0:
        return None
    layouts = {name: float(m.sum()) / n for name, m in matches.items() if m.sum()}
    if sum(layouts.values()) < t.date_text_share:
        return None

    # Day/month order, from values that can only be one or the other (e.g. 25/12 vs 12/25).
    day_first = month_first = 0
    for name in _DM_LAYOUTS:
        if name in layouts:
            parts = clean.drop_nulls().filter(matches[name]).str.extract_groups(DATE_LAYOUTS[name])
            a = parts.struct[0].cast(pl.Int32)
            b = parts.struct[1].cast(pl.Int32)
            day_first += int((a > 12).sum())
            month_first += int((b > 12).sum())
    if not (set(layouts) & set(_DM_LAYOUTS)):
        order = None
    elif day_first and month_first:
        order = "conflicting"
    elif month_first:
        order = "month_first"
    elif day_first:
        order = "day_first"
    else:
        order = "ambiguous"

    # Parse each value with the layout it fits. Rows matching no layout stay null.
    parsed = pl.Series([None] * len(s), dtype=_US)
    cleaned_text = clean.str.replace_all(r"[.,]", "")
    for name in layouts:
        mask = clean.str.contains(DATE_LAYOUTS[name]).fill_null(False)
        sub = clean.filter(mask)
        if name == "iso_date":
            got = sub.str.to_date("%Y-%m-%d", strict=False).cast(_US)
        elif name == "iso_datetime":
            got = _first_of([sub.str.to_datetime(f, strict=False) for f in _ISO_DATETIME_FORMATS])
        elif name == "slash_ymd":
            got = sub.str.to_date("%Y/%m/%d", strict=False).cast(_US)
        elif name in _DM_LAYOUTS:
            sep = _DM_LAYOUTS[name]
            first = _parse_dm(sub, sep, month_first=order == "month_first")
            # In a column with both orders, fall back to the other one per value.
            got = (
                first.fill_null(_parse_dm(sub, sep, month_first=order != "month_first"))
                if order == "conflicting"
                else first
            )
        else:
            text = cleaned_text.filter(mask)
            got = _first_of(
                [text.str.to_date(f, strict=False).cast(_US) for f in _TEXT_MONTH_FORMATS]
            )
        parsed = parsed.scatter(mask.arg_true(), got)

    matched_any = sum(int(m.sum()) for m in matches.values())  # layouts are disjoint
    invalid = max(matched_any - int(parsed.drop_nulls().len()), 0)
    big = [name for name, share in layouts.items() if share >= t.mixed_date_share]
    mixed = len(big) >= 2 or order == "conflicting"
    return DateInfo(layouts, parsed, mixed, order, invalid)


def numeric_text(s: pl.Series, t: Thresholds) -> tuple[float, pl.Series] | None:
    """For a text column that is mostly numbers ("1,234", "$5.50", "12%"): the share of
    values that parse, and the parsed values. None if it isn't mostly numeric."""
    if s.dtype != pl.String:
        return None
    n = s.len() - s.null_count()
    if n == 0:
        return None
    cleaned = s.str.strip_chars().str.replace_all(r"[,\s$€£%]", "")
    num = cleaned.cast(pl.Float64, strict=False)
    ok = num.is_finite().fill_null(False)
    share = float(ok.sum()) / n
    if share < t.numeric_text_share:
        return None
    return share, pl.select(pl.when(ok).then(num).otherwise(None)).to_series()


def is_id_like(s: pl.Series, name: str, t: Thresholds) -> str | None:
    """A reason if the column looks like an identifier (useless, or harmful, as a feature)."""
    n = s.len() - s.null_count()
    if n < t.id_min_rows:
        return None
    n_unique = s.drop_nulls().n_unique()
    if s.dtype == pl.String:
        if n_unique / n > t.id_unique_ratio:
            return (
                "almost every value is different, so it identifies rows instead of describing them"
            )
        return None
    if s.dtype.is_integer() and n_unique == n:
        lo, hi = s.min(), s.max()
        if hi - lo + 1 == n:
            return "consecutive whole numbers, like a row number"
        if ID_NAME.search(name):
            return "every value is different and the name says identifier"
    return None
