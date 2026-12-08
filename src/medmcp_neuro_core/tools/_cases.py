"""The scans of a brain-segmentation batch: from a confirmed selection, a table or a list.

Three ways to name the scans, all ending in the same list of :class:`Scan`:

- A **confirmed selection** (medmcp-cohort ``confirm_selection``'s ``*_confirmed.csv``):
  one row per series with ``subject_id`` (``session_id``, ``collection``,
  ``session_index``, ``days_since_first_session`` when present), ``path`` and
  ``role``. The T1 role is found by name (or given); a relative ``path`` is taken
  against the dataset the selection belongs to (the folder holding its ``.medmcp/``).
- A **table** with one row per scan: a subject column, an optional session column and
  an image path column. Relative paths are taken against the table's folder.
- A **list** of ``{"subject_id", "session_id"?, "image"}``.

A scan that cannot run (no image, a role twice, a path outside the workspace) is kept
as a *problem* with the reason; the other scans still run. :func:`by_subject` groups
the scans of each subject in time order for the longitudinal method.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_SAFE = re.compile(r"[^A-Za-z0-9_.\-]+")
SUBJECT_NAMES = ("subject_id", "subject", "participant_id", "patient_id", "patient", "case_id")
SESSION_NAMES = ("session_id", "session", "timepoint", "visit")
IMAGE_NAMES = ("image", "t1", "t1w", "t1_path", "t1w_path", "image_path", "path", "file")
_MAX_ROWS = 20000


@dataclass
class Scan:
    """One scan: who and when it is, and its image."""

    case_id: str
    subject_id: str
    session_id: str = ""
    collection: str = ""
    image: str = ""
    session_index: float | None = None
    days: float | None = None

    def as_dict(self) -> dict[str, Any]:
        """The scan as plain values (for the job request and the records)."""
        return asdict(self)


@dataclass
class Found:
    """The scans, the ones that cannot run (with why), and where they came from."""

    scans: list[Scan] = field(default_factory=lambda: list[Scan]())
    problems: list[dict[str, str]] = field(default_factory=lambda: list[dict[str, str]]())
    source: str = ""


def clean_id(text: str) -> str:
    """An id usable as a folder name."""
    return _SAFE.sub("_", text).strip("_.") or "case"


def case_id_for(subject: str, session: str = "", collection: str = "") -> str:
    """``[collection_]subject[_session]``, cleaned for a folder name."""
    return clean_id("_".join(p for p in (collection, subject, session) if p))


def read_rows(path: Path) -> list[dict[str, str]]:
    """The rows of a CSV or TSV file (delimiter from the extension, else sniffed).

    Raises:
        FileNotFoundError: no such file.
        ValueError: empty, no header, or far too many rows.
    """
    if not path.is_file():
        raise FileNotFoundError(f"cases_path {path} does not exist")
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if not text.strip():
        raise ValueError(f"{path.name} is empty")
    if path.suffix.lower() in {".tsv", ".tab"}:
        delimiter = "\t"
    else:
        try:
            delimiter = csv.Sniffer().sniff(text[:4096], delimiters=",;\t").delimiter
        except csv.Error:
            delimiter = ","
    reader = csv.DictReader(text.splitlines(), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError(f"{path.name} has no header row")
    rows = [{str(k).strip(): (v or "").strip() for k, v in r.items() if k} for r in reader]
    if len(rows) > _MAX_ROWS:
        raise ValueError(f"{path.name} has {len(rows)} rows; at most {_MAX_ROWS} per batch")
    return rows


def dataset_dir(manifest: Path) -> Path:
    """The dataset a selection manifest belongs to (it lives in ``<dataset>/.medmcp/``)."""
    folder = manifest.resolve().parent
    return folder.parent if folder.name == ".medmcp" else folder


def _abs(value: str, base: Path) -> str:
    p = Path(value).expanduser()
    return str(p if p.is_absolute() else (base / p).resolve())


def _number(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _pick_column(columns: list[str], given: str | None, names: tuple[str, ...]) -> str | None:
    if given:
        if given not in columns:
            raise ValueError(f"no column {given!r}; the table has: {', '.join(columns)}")
        return given
    lower = {c.lower(): c for c in columns}
    return next((lower[n] for n in names if n in lower), None)


def _guess_t1_role(roles: list[str]) -> str | None:
    """The one role label that names a plain T1 (or the only role), else None."""
    if len(roles) == 1:
        return roles[0]
    hits = [
        r
        for r in roles
        if re.search(r"t1|mprage", r, re.I)
        # "T1-contrast" is the unenhanced T1; "+contrast", "post", "Gd", "ce" are not.
        and not re.search(r"flair|(?<!-)contrast|\bce\b|\bgd\b|post|\+", r, re.I)
    ]
    return hits[0] if len(hits) == 1 else None


def from_selection(rows: list[dict[str, str]], manifest: Path, *, role: str | None) -> Found:
    """Scans from a confirmed selection (rows with ``subject_id``, ``path``, ``role``).

    Raises:
        ValueError: The T1 role cannot be told apart, or the named role is not in it.
    """
    roles = list(dict.fromkeys(r.get("role", "") for r in rows if r.get("role")))
    label = role or _guess_t1_role(roles)
    if label is None:
        raise ValueError(f"the selection's roles are {roles}; name the T1 role (role=...)")
    if label not in roles:
        raise ValueError(f"role {label!r} is not a role of this selection: {roles}")
    base = dataset_dir(manifest)
    out = Found(source=f"{manifest} (confirmed selection, role {label})")
    units: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        if row.get("role") != label or not row.get("subject_id"):
            continue
        unit = (row.get("collection", ""), row["subject_id"], row.get("session_id", ""))
        units.setdefault(unit, []).append(row)
    for (collection, subject, session), members in units.items():
        cid = case_id_for(subject, session, collection)
        if len(members) > 1:
            out.problems.append(
                {
                    "case_id": cid,
                    "reason": f"{label} {len(members)} times (parts); one image per scan is needed",
                }
            )
            continue
        row = members[0]
        if not row.get("path"):
            out.problems.append({"case_id": cid, "reason": f"no path for {label}"})
            continue
        out.scans.append(
            Scan(
                case_id=cid,
                subject_id=subject,
                session_id=session,
                collection=collection,
                image=_abs(row["path"], base),
                session_index=_number(row.get("session_index", "")),
                days=_number(row.get("days_since_first_session", "")),
            )
        )
    return out


def from_table(
    rows: list[dict[str, str]],
    table: Path,
    *,
    subject_column: str | None,
    session_column: str | None,
    image_column: str | None,
) -> Found:
    """Scans from a table with one row per scan.

    Raises:
        ValueError: A needed column is missing or not found by its usual names.
    """
    columns = list(rows[0]) if rows else []
    subject = _pick_column(columns, subject_column, SUBJECT_NAMES)
    session = _pick_column(columns, session_column, SESSION_NAMES)
    image = _pick_column(columns, image_column, IMAGE_NAMES)
    missing = [n for n, c in (("subject_column", subject), ("image_column", image)) if c is None]
    if missing:
        raise ValueError(
            f"{table.name}: name the column(s) {', '.join(missing)}; the table has: "
            f"{', '.join(columns)}"
        )
    assert subject is not None and image is not None
    out = Found(source=f"{table} (one row per scan)")
    base = table.resolve().parent
    for row in rows:
        sid = row.get(subject, "")
        ses = row.get(session, "") if session else ""
        cid = case_id_for(sid, ses)
        path = row.get(image, "")
        reasons = [why for bad, why in ((not sid, "no subject"), (not path, "no image")) if bad]
        if reasons:
            out.problems.append({"case_id": cid, "reason": "; ".join(reasons)})
            continue
        out.scans.append(
            Scan(
                case_id=cid,
                subject_id=sid,
                session_id=ses,
                image=_abs(path, base),
                session_index=_number(row.get("session_index", "")),
                days=_number(row.get("days_since_first_session", "")),
            )
        )
    return out


def from_list(items: list[dict[str, Any]]) -> Found:
    """Scans from ``[{"subject_id", "session_id"?, "image"}]`` (absolute paths).

    Raises:
        ValueError: An entry with an unknown key or a relative path.
    """
    out = Found(source=f"{len(items)} scan(s) given in the call")
    for i, item in enumerate(items):
        unknown = set(item) - {"subject_id", "session_id", "image"}
        if unknown:
            raise ValueError(
                f"cases[{i}] has unknown key(s) {sorted(unknown)}; use subject_id, "
                "session_id, image"
            )
        sid = str(item.get("subject_id") or "").strip()
        ses = str(item.get("session_id") or "").strip()
        path = str(item.get("image") or "").strip()
        if path and not Path(path).is_absolute():
            raise ValueError(f"cases[{i}]: image must be an absolute path, got {path!r}")
        cid = case_id_for(sid or f"case{i + 1}", ses)
        reasons = [why for bad, why in ((not sid, "no subject_id"), (not path, "no image")) if bad]
        if reasons:
            out.problems.append({"case_id": cid, "reason": "; ".join(reasons)})
            continue
        out.scans.append(Scan(case_id=cid, subject_id=sid, session_id=ses, image=path))
    return out


def find_scans(
    *,
    cases_path: Path | None,
    cases: list[dict[str, Any]] | None,
    role: str | None = None,
    subject_column: str | None = None,
    session_column: str | None = None,
    image_column: str | None = None,
) -> Found:
    """The batch's scans from exactly one of *cases_path* and *cases*.

    Raises:
        ValueError: Neither or both given, unreadable roles or columns, no scan at
            all, or two scans with the same id.
    """
    if (cases_path is None) == (cases is None):
        raise ValueError("give either cases_path (a CSV/TSV) or cases (a list), not both")
    if cases is not None:
        found = from_list(cases)
    else:
        assert cases_path is not None
        rows = read_rows(cases_path)
        lower = {k.lower(): k for k in (rows[0] if rows else {})}
        if {"subject_id", "path", "role"} <= set(lower):
            rows = [{k.lower(): v for k, v in r.items()} for r in rows]
            found = from_selection(rows, cases_path, role=role)
        else:
            found = from_table(
                rows,
                cases_path,
                subject_column=subject_column,
                session_column=session_column,
                image_column=image_column,
            )
    seen: dict[str, int] = {}
    for scan in found.scans:
        seen[scan.case_id] = seen.get(scan.case_id, 0) + 1
    twice = sorted(k for k, n in seen.items() if n > 1)
    if twice:
        raise ValueError(
            f"{len(twice)} scan id(s) appear more than once (e.g. {twice[0]!r}); give a "
            "session column so each subject-session is one scan"
        )
    if not found.scans and not found.problems:
        raise ValueError(f"no scan found in {found.source}")
    return found


def _natural(text: str) -> list[Any]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def session_order(scan: Scan) -> tuple[Any, ...]:
    """Time order of a subject's scans: session_index, then days, then the session name."""
    inf = float("inf")
    return (
        scan.session_index if scan.session_index is not None else inf,
        scan.days if scan.days is not None else inf,
        _natural(scan.session_id),
    )


def by_subject(scans: list[Scan]) -> dict[str, list[Scan]]:
    """Each subject's scans (keyed by ``[collection_]subject``) in time order."""
    groups: dict[str, list[Scan]] = {}
    for scan in scans:
        groups.setdefault(case_id_for(scan.subject_id, "", scan.collection), []).append(scan)
    return {k: sorted(v, key=session_order) for k, v in groups.items()}
