"""Loading tabular files into DataFrames.

Separate from the vision agent's extractors on purpose: that agent turns documents into
*text* for retrieval, while this one needs *typed columns* for statistics. Rendering a
spreadsheet as prose would throw away exactly the structure the analysis depends on.

Real-world CSV exports rarely arrive analysis-ready, so loading also includes conservative
type recovery: a column of "1,200" or "45%" strings is numerically useless until it is
converted, and leaving it as text silently reduces a dataset to "no numeric columns".
"""
from __future__ import annotations

import csv
import io
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

TABULAR_EXTENSIONS = frozenset({".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".xls",
                                ".json", ".jsonl", ".ndjson", ".parquet",
                                # Tables inside documents, not the documents' prose.
                                ".docx", ".pdf"})

#: Pages scanned for tables in a PDF. Detection is the expensive part of reading
#: one, and a table past page 40 of a report is not the table somebody means.
_PDF_TABLE_PAGE_LIMIT = 40

_TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")

# Leading currency symbols and trailing unit markers seen in exported spreadsheets.
# The sign is captured, not consumed: a pattern that swallowed it turned
# "-$12.00" into 12.00 and silently flipped every negative amount positive.
_CURRENCY_RE = re.compile(r"^\s*([-+]?)\s*[$£€¥₹]\s*")
_NUMERIC_CLEAN_RE = re.compile(r"[,\s_]")
_PAREN_NEGATIVE_RE = re.compile(r"^\((.*)\)$")


class TabularError(Exception):
    """Raised when a file cannot be loaded as tabular data at all."""

    def __init__(self, message: str, *, reason: str = "UNREADABLE"):
        super().__init__(message)
        self.reason = reason


@dataclass
class TabularLimits:
    max_file_mb: int = 100
    max_rows: int = 1_000_000
    max_columns: int = 2_000
    max_tables: int = 50
    # Fraction of non-null values that must parse before a text column is converted.
    coercion_threshold: float = 0.9


@dataclass
class Table:
    """One rectangular dataset with its origin recorded."""
    name: str
    source: str
    data: Any  # pandas.DataFrame
    warnings: List[str] = field(default_factory=list)
    # Columns whose dtype this loader recovered, and what they became.
    coerced: Dict[str, str] = field(default_factory=dict)

    @property
    def shape(self) -> Tuple[int, int]:
        return (int(self.data.shape[0]), int(self.data.shape[1]))

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "rows": self.shape[0],
            "columns": self.shape[1],
            "column_names": [str(c) for c in self.data.columns],
            "coerced_columns": dict(self.coerced),
            "warnings": list(self.warnings),
        }


def _decode(raw: bytes) -> str:
    for encoding in _TEXT_ENCODINGS:
        try:
            decoded = raw.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
        if "�" not in decoded:
            return decoded
    return raw.decode("utf-8", errors="replace")


def _clean_numeric_token(value: str) -> Optional[str]:
    """Turn a human-formatted number into something float() accepts."""
    text = value.strip()
    if not text:
        return None
    negative = False
    paren = _PAREN_NEGATIVE_RE.match(text)
    if paren:
        # Accounting exports write negatives as (1,234).
        negative, text = True, paren.group(1).strip()
    currency = _CURRENCY_RE.match(text)
    if currency:
        sign = currency.group(1)
        text = text[currency.end():].strip()
        if sign == "-":
            negative = True
    percent = text.endswith("%")
    if percent:
        text = text[:-1]
    text = _NUMERIC_CLEAN_RE.sub("", text)
    if not text or text in {"-", "+", ".", "-.", "+."}:
        return None
    if negative and not text.startswith("-"):
        text = f"-{text}"
    return f"{text}%" if percent else text


def _try_numeric(series, threshold: float):
    """Convert an object column to numbers when nearly all values parse.

    Conservative by design: a column that is mostly text with a few numbers in it is a
    text column, and converting it would turn real values into silent nulls.
    """
    import pandas as pd

    non_null = series.dropna()
    non_null = non_null[non_null.astype(str).str.strip() != ""]
    if non_null.empty:
        return None, None

    percent_hits = 0
    cleaned: List[Optional[str]] = []
    for value in non_null.astype(str):
        token = _clean_numeric_token(value)
        if token is not None and token.endswith("%"):
            percent_hits += 1
            token = token[:-1]
        cleaned.append(token)

    parsed = pd.to_numeric(pd.Series(cleaned, index=non_null.index), errors="coerce")
    success = float(parsed.notna().mean())
    if success < threshold:
        return None, None

    is_percent = percent_hits >= len(cleaned) * 0.9
    if is_percent:
        parsed = parsed / 100.0

    result = pd.to_numeric(
        pd.Series(index=series.index, dtype="float64"), errors="coerce")
    result.loc[parsed.index] = parsed
    label = "numeric (percent -> fraction)" if is_percent else "numeric"
    return result, label


def _try_datetime(series, threshold: float):
    import pandas as pd

    non_null = series.dropna()
    non_null = non_null[non_null.astype(str).str.strip() != ""]
    if non_null.empty or len(non_null) < 3:
        return None, None
    sample = non_null.astype(str)
    # Require date-like punctuation; otherwise bare integers such as 2026 or 1200 get
    # read as timestamps and quietly stop being numbers.
    if not sample.str.contains(r"[-/:]").mean() > 0.9:
        return None, None
    try:
        parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
    except (ValueError, TypeError):
        try:
            parsed = pd.to_datetime(non_null, errors="coerce")
        except Exception:
            return None, None
    if float(parsed.notna().mean()) < threshold:
        return None, None
    result = pd.Series(index=series.index, dtype="datetime64[ns]")
    result.loc[parsed.index] = parsed
    return result, "datetime"


def _is_text_column(series) -> bool:
    """True for a column holding text, across pandas versions.

    pandas 3.0 gives string columns a dedicated ``str`` dtype instead of ``object``
    (PDEP-14), so a check written as ``dtype == object`` silently stops matching and
    every "$38.44" column stays text. Both spellings must be accepted.
    """
    from pandas.api import types as pdt

    return bool(pdt.is_object_dtype(series) or pdt.is_string_dtype(series))


def recover_types(df, limits: TabularLimits) -> Dict[str, str]:
    """Recover numeric and datetime dtypes in-place; report what changed."""
    import pandas as pd

    coerced: Dict[str, str] = {}
    for column in df.columns:
        series = df[column]
        if not _is_text_column(series):
            continue
        converted, label = _try_numeric(series, limits.coercion_threshold)
        if converted is None:
            converted, label = _try_datetime(series, limits.coercion_threshold)
        if converted is not None:
            df[column] = converted
            coerced[str(column)] = label
    return coerced


def _dedupe_columns(df, table_warnings: List[str]) -> None:
    """Make duplicate column labels unique.

    Duplicated names make df[col] return a DataFrame instead of a Series, which breaks
    every per-column statistic downstream.
    """
    seen: Dict[str, int] = {}
    renamed: List[str] = []
    changed = False
    for column in df.columns:
        name = str(column).strip() or "unnamed"
        if name in seen:
            seen[name] += 1
            renamed.append(f"{name}.{seen[name]}")
            changed = True
        else:
            seen[name] = 0
            renamed.append(name)
    if changed:
        table_warnings.append("duplicate column names were made unique")
    df.columns = renamed


def _finalize(df, name: str, source: str, limits: TabularLimits) -> Table:
    import pandas as pd

    warnings: List[str] = []
    if df.shape[1] > limits.max_columns:
        warnings.append(
            f"table has {df.shape[1]} columns; kept the first {limits.max_columns}")
        df = df.iloc[:, : limits.max_columns]
    if df.shape[0] > limits.max_rows:
        warnings.append(f"table has {df.shape[0]} rows; analysed the first "
                        f"{limits.max_rows}")
        df = df.iloc[: limits.max_rows]

    if df.shape[0] == 0:
        raise TabularError(
            f"'{name}' has column headers but no data rows.", reason="EMPTY")

    df = df.copy()
    _dedupe_columns(df, warnings)
    # Columns that are entirely empty carry no information and distort "missing" counts.
    empty = [c for c in df.columns if df[c].isna().all()]
    if empty:
        warnings.append(f"dropped {len(empty)} all-empty column(s): {empty[:10]}")
        df = df.drop(columns=empty)

    coerced = recover_types(df, limits)
    return Table(name=name, source=source, data=df, warnings=warnings, coerced=coerced)


# ------------------------------------------------------------------- format loaders

def _load_delimited(path: Path, limits: TabularLimits) -> List[Table]:
    import pandas as pd

    text = _decode(path.read_bytes())
    if not text.strip():
        raise TabularError(f"{path.name} contains no data.", reason="EMPTY")

    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    try:
        sniffed = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
        delimiter = sniffed.delimiter
    except csv.Error:
        pass

    # Malformed rows are skipped so one broken line cannot fail the whole file, but
    # they are counted and reported: dropping rows from someone's data without saying
    # so changes every total and average in the analysis with no visible sign.
    skipped: List[str] = []

    def record_bad_line(line):
        if len(skipped) < 5:
            skipped.append(delimiter.join(str(field) for field in line)[:120])
        else:
            skipped.append("")
        return None

    try:
        df = pd.read_csv(io.StringIO(text), sep=delimiter, engine="python",
                         on_bad_lines=record_bad_line)
    except TypeError:
        # Older pandas does not accept a callable here.
        skipped.append("")
        df = pd.read_csv(io.StringIO(text), sep=delimiter, engine="python",
                         on_bad_lines="skip")
    except Exception as exc:
        raise TabularError(f"Could not parse {path.name}: {exc}", reason="PARSE_ERROR") from exc

    if df.empty and df.shape[1] <= 1:
        raise TabularError(
            f"{path.name} produced no usable rows (delimiter detected: {delimiter!r}).",
            reason="EMPTY")

    table = _finalize(df, path.stem, str(path), limits)
    if skipped:
        examples = [line for line in skipped[:5] if line]
        note = (f"skipped {len(skipped)} malformed row(s) whose field count did not "
                f"match the header")
        if examples:
            note += f"; first: {examples[0]!r}"
        table.warnings.insert(0, note)
    return [table]


def _load_excel(path: Path, limits: TabularLimits) -> List[Table]:
    import pandas as pd

    try:
        sheets = pd.read_excel(path, sheet_name=None)
    except ImportError as exc:
        raise TabularError(
            "Excel support requires openpyxl. Install with: pip install openpyxl",
            reason="MISSING_DEPENDENCY") from exc
    except Exception as exc:
        raise TabularError(f"Could not open {path.name}: {exc}", reason="PARSE_ERROR") from exc

    tables: List[Table] = []
    for sheet_name, df in list(sheets.items())[: limits.max_tables]:
        if df is None or df.empty:
            continue
        tables.append(_finalize(df, f"{path.stem}:{sheet_name}", str(path), limits))
    if not tables:
        raise TabularError(f"{path.name} contains no non-empty sheets.", reason="EMPTY")
    return tables


def _load_json(path: Path, limits: TabularLimits) -> List[Table]:
    import pandas as pd

    text = _decode(path.read_bytes())
    suffix = path.suffix.lower()

    if suffix in (".jsonl", ".ndjson"):
        records = []
        for number, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise TabularError(
                    f"{path.name} line {number} is not valid JSON: {exc}",
                    reason="PARSE_ERROR") from exc
        payload: Any = records
    else:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise TabularError(f"{path.name} is not valid JSON: {exc}",
                               reason="PARSE_ERROR") from exc

    if isinstance(payload, dict):
        # A record-set is usually the single list-valued property of a wrapper object.
        list_values = [(k, v) for k, v in payload.items() if isinstance(v, list)]
        if len(list_values) == 1:
            payload = list_values[0][1]
        elif not list_values:
            payload = [payload]

    if not isinstance(payload, list) or not payload:
        raise TabularError(f"{path.name} holds no array of records to analyse.",
                           reason="NOT_TABULAR")

    try:
        df = pd.json_normalize(payload)
    except Exception as exc:
        raise TabularError(f"Could not flatten {path.name}: {exc}",
                           reason="PARSE_ERROR") from exc
    if df.empty:
        raise TabularError(f"{path.name} produced no rows.", reason="EMPTY")
    return [_finalize(df, path.stem, str(path), limits)]


def _load_parquet(path: Path, limits: TabularLimits) -> List[Table]:
    import pandas as pd

    try:
        df = pd.read_parquet(path)
    except ImportError as exc:
        raise TabularError(
            "Parquet support requires pyarrow. Install with: pip install pyarrow",
            reason="MISSING_DEPENDENCY") from exc
    except Exception as exc:
        raise TabularError(f"Could not read {path.name}: {exc}",
                           reason="PARSE_ERROR") from exc
    return [_finalize(df, path.stem, str(path), limits)]


def _frame_from_rows(rows: List[List[str]], limits: TabularLimits):
    """A header row plus data rows into a DataFrame, or None if it is not a table.

    Shared by the Word and PDF readers, which both hand back a grid of strings and
    nothing else. Type recovery happens afterwards in ``_finalize``, the same way
    it does for a CSV, so "26.72" read out of a Word cell becomes a number by the
    same route as "26.72" read out of a text file.
    """
    import pandas as pd

    cleaned = [[("" if cell is None else str(cell)).strip() for cell in row]
               for row in rows if row is not None]
    cleaned = [row for row in cleaned if any(cell for cell in row)]
    # Two rows is a header and one observation. One row is a caption.
    if len(cleaned) < 2:
        return None

    width = max(len(row) for row in cleaned)
    if width < 2:
        return None
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]

    header = cleaned[0]
    # A header whose cells are blank or repeated names nothing, so the columns are
    # numbered instead -- better than silently losing the first row of data to a
    # header it was never meant to be.
    if len(set(h for h in header if h)) < width or not all(header):
        body, header = cleaned, [f"column_{i + 1}" for i in range(width)]
    else:
        body = cleaned[1:]
    if not body:
        return None

    frame = pd.DataFrame(body, columns=header)
    if len(frame) > limits.max_rows:
        frame = frame.head(limits.max_rows)
    return frame


def _load_docx_tables(path: Path, limits: TabularLimits) -> List[Table]:
    """Every table in a Word document, as tables rather than as prose.

    The analysis agent used to refuse a .docx outright and point at the vision
    agent, which reads it as *text* -- so a document whose whole point was a table
    of figures could be summarised but never analysed. Nobody keeps their numbers
    in a CSV just because a tool asked them to.
    """
    try:
        from docx import Document
    except ImportError as exc:
        raise TabularError(
            "Reading tables from Word needs python-docx. Install with: "
            "pip install python-docx", reason="MISSING_DEPENDENCY") from exc

    try:
        document = Document(str(path))
    except Exception as exc:  # noqa: BLE001 - python-docx raises many shapes
        raise TabularError(f"Could not open {path.name}: {exc}",
                           reason="PARSE_ERROR") from exc

    tables: List[Table] = []
    for index, table in enumerate(document.tables, start=1):
        if len(tables) >= limits.max_tables:
            break
        rows = [[cell.text for cell in row.cells] for row in table.rows]
        frame = _frame_from_rows(rows, limits)
        if frame is None:
            continue
        name = path.stem if len(document.tables) == 1 else f"{path.stem}:table_{index}"
        tables.append(_finalize(frame, name, str(path), limits))

    if not tables:
        raise TabularError(
            f"{path.name} holds no table this agent can analyse. A Word document "
            f"has to contain a real table (not a tab-aligned paragraph) for its "
            f"figures to be read as data; for the prose, use the vision agent.",
            reason="EMPTY")
    return tables


def _load_pdf_tables(path: Path, limits: TabularLimits) -> List[Table]:
    """Every table PyMuPDF can find in a PDF.

    Table detection in a PDF is genuinely a guess -- a PDF stores glyph positions,
    not rows -- so this is a best effort that says so when it fails rather than
    inventing a grid. It is still far better than refusing: a quarterly report with
    its figures in a table is the single most common thing a person has to hand.
    """
    try:
        import pymupdf
    except ImportError as exc:
        raise TabularError(
            "Reading tables from PDF needs PyMuPDF. Install with: "
            "pip install PyMuPDF", reason="MISSING_DEPENDENCY") from exc

    tables: List[Table] = []
    pages_scanned = 0
    try:
        with pymupdf.open(str(path)) as document:
            for page in document:
                if len(tables) >= limits.max_tables:
                    break
                pages_scanned += 1
                if pages_scanned > _PDF_TABLE_PAGE_LIMIT:
                    break
                try:
                    finder = page.find_tables()
                except Exception:  # noqa: BLE001 - detection is best effort
                    continue
                for found in getattr(finder, "tables", []):
                    if len(tables) >= limits.max_tables:
                        break
                    try:
                        rows = found.extract()
                    except Exception:  # noqa: BLE001
                        continue
                    frame = _frame_from_rows(rows, limits)
                    if frame is None:
                        continue
                    tables.append(_finalize(
                        frame, f"{path.stem}:p{page.number + 1}_table_{len(tables) + 1}",
                        str(path), limits))
    except TabularError:
        raise
    except Exception as exc:  # noqa: BLE001 - a broken PDF is not a crash
        raise TabularError(f"Could not open {path.name}: {exc}",
                           reason="PARSE_ERROR") from exc

    if not tables:
        raise TabularError(
            f"No table could be detected in {path.name}. A PDF stores text "
            f"positions rather than rows, so a table has to be laid out as one to "
            f"be found; a scanned page holds no text at all. For the document's "
            f"prose, or to read a scan, use the vision agent.",
            reason="EMPTY")
    return tables


_LOADERS = {
    ".csv": _load_delimited, ".tsv": _load_delimited, ".txt": _load_delimited,
    ".xlsx": _load_excel, ".xlsm": _load_excel, ".xls": _load_excel,
    ".json": _load_json, ".jsonl": _load_json, ".ndjson": _load_json,
    ".parquet": _load_parquet,
    # Documents whose figures live in a table. The vision agent reads these as
    # prose; this reads the same files as data, which is a different question
    # about the same document and the one a person asking for an average means.
    ".docx": _load_docx_tables,
    ".pdf": _load_pdf_tables,
}


def load_tables(path, limits: Optional[TabularLimits] = None) -> List[Table]:
    """Load one file into tables, or raise TabularError explaining why not."""
    limits = limits or TabularLimits()
    # Resolved, because Table.source is the provenance a downstream task reads: a
    # relative path would resolve against whatever directory that task runs in.
    file_path = Path(str(path)).expanduser()
    try:
        file_path = file_path.resolve()
    except OSError:
        file_path = file_path.absolute()

    if not file_path.exists():
        raise TabularError(f"File not found: {file_path}", reason="NOT_FOUND")
    if file_path.is_dir():
        raise TabularError(f"Path is a directory, not a file: {file_path}",
                           reason="NOT_A_FILE")
    size = file_path.stat().st_size
    if size == 0:
        raise TabularError(f"File is empty: {file_path.name}", reason="EMPTY")
    if size > limits.max_file_mb * 1024 * 1024:
        raise TabularError(
            f"{file_path.name} is {size / 1024 / 1024:.1f} MB, over the "
            f"{limits.max_file_mb} MB limit.", reason="TOO_LARGE")

    loader = _LOADERS.get(file_path.suffix.lower())
    if loader is None:
        raise TabularError(
            f"'{file_path.suffix or '(none)'}' is not a format this agent reads. "
            f"Supported: {', '.join(sorted(TABULAR_EXTENSIONS))}. For an image, or "
            f"for a document's prose rather than its tables, use the vision agent.",
            reason="NOT_TABULAR")

    tables = loader(file_path, limits)
    logger.info("Loaded %s: %d table(s)", file_path.name,
                len(tables))
    return tables
