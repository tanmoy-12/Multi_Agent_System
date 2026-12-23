"""Files handed to a run from the dashboard, kept for a day and then deleted.

Why this exists
---------------
Every agent that reads a file took a *path on the machine*. That is fine for the
CLI and wrong for a browser: a person looking at the dashboard has a spreadsheet
in their Downloads folder, not a path they want to type, and a path they do type
is only correct on the machine the server happens to be running on.

So the dashboard takes the bytes. The run then refers to the file by an
``upload_id``, never by a path the browser supplied -- which is also the whole of
this module's security model, described below.

Retention
---------
An upload expires ``UPLOAD_TTL_HOURS`` after it was received -- 24 hours by
default -- and is then deleted along with its directory. The expiry is written
into the upload's own metadata at the moment it arrives, not derived from the
file's mtime:

* mtime changes if anything touches, copies or restores the file, which would
  quietly extend a retention promise;
* an explicit ``expires_at`` can be shown to the person ("expires in 23h") and
  audited afterwards;
* it survives a restart. The sweep runs at startup, before every listing and
  every save, and on a timer while the server is up, so a file is never served
  past its TTL even if the server was switched off for a week and came back.

Deletion is of the upload's whole directory, so a stray sibling file cannot be
left behind pointing at data that was promised gone.

Security
--------
The browser supplies bytes and a name. It never supplies a path, and it is never
given one it could send back:

* each upload gets its own directory named by a random id, so two files called
  ``report.pdf`` cannot collide and no upload can overwrite another;
* the name is sanitised to a single path component -- no separators, no ``..``,
  no control characters, no leading dot -- and then re-checked, so a name that
  sanitises to nothing is rejected rather than defaulted;
* the extension must be one the agents actually read (see ``allowed_extensions``,
  which is read from the agents rather than written out here);
* resolving an ``upload_id`` to a path is done by this module against its own
  listing. A path that does not sit inside the store is refused even if the id
  matched, which closes the one hole an attacker could aim at.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import settings

logger = logging.getLogger(__name__)

#: Written beside each upload. Named so it can never collide with a stored file,
#: whose name always keeps its own extension.
META_NAME = ".upload.json"

#: Characters kept in a stored filename. Everything else becomes an underscore.
#: Parentheses are in the set because "report (1).pdf" is what a browser calls a
#: second download, and mangling it to "report _1_.pdf" helps nobody. Neither
#: character means anything to a path.
_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._ ()-]+")

#: The longest stored filename, before the extension. Windows caps a path at 260
#: characters by default and the store adds a directory of its own.
_MAX_STEM = 96


class UploadError(ValueError):
    """An upload that was refused, with a message meant for the person."""


def allowed_extensions() -> frozenset:
    """Every extension some agent here can actually read.

    Read from the agents, never written out again: an allowlist maintained apart
    from the code that reads the files drifts, and then either refuses a file the
    system handles or accepts one it cannot.

    Imported lazily. ``extractors`` pulls in PyMuPDF and python-pptx, which the
    server does not otherwise need to start.
    """
    from ..agents.analysis.tabular import TABULAR_EXTENSIONS
    from ..agents.vision.extractors import SUPPORTED_EXTENSIONS
    return frozenset(SUPPORTED_EXTENSIONS) | frozenset(TABULAR_EXTENSIONS)


def safe_filename(name: str) -> str:
    """``name`` reduced to one harmless path component, or "" if nothing is left.

    Returning "" rather than a default like ``upload.bin`` is deliberate: a name
    that sanitises to nothing is a name the caller should hear about, and a
    defaulted extension would walk straight past the allowlist.
    """
    # Only the last component, whichever separator was used, and NFC-normalised so
    # two visually identical names cannot become two different files.
    candidate = unicodedata.normalize("NFC", str(name or ""))
    candidate = candidate.replace("\\", "/").split("/")[-1].strip()
    candidate = "".join(ch for ch in candidate if ch.isprintable())
    candidate = _SAFE_CHARS.sub("_", candidate).strip(" .")
    if not candidate or candidate in (".", ".."):
        return ""

    stem, dot, suffix = candidate.rpartition(".")
    if not dot:                      # no extension at all
        return candidate[:_MAX_STEM]
    stem = (stem or "file")[:_MAX_STEM]
    return f"{stem}.{suffix.lower()}"


@dataclass
class Upload:
    """One stored file and what is known about it."""
    upload_id: str
    filename: str
    original_name: str
    size: int
    uploaded_at: float
    expires_at: float
    path: str = ""
    sha256: str = ""
    content_type: str = ""

    @property
    def extension(self) -> str:
        return Path(self.filename).suffix.lower()

    def expired(self, now: Optional[float] = None) -> bool:
        return (now if now is not None else time.time()) >= self.expires_at

    def seconds_left(self, now: Optional[float] = None) -> float:
        return max(0.0, self.expires_at - (now if now is not None else time.time()))

    def as_dict(self) -> Dict[str, Any]:
        """What the dashboard is told. Deliberately no filesystem path.

        A path here would be a path the browser could send back, and the whole
        point of the ``upload_id`` is that it cannot.
        """
        return {
            "upload_id": self.upload_id,
            "filename": self.filename,
            "original_name": self.original_name,
            "size": self.size,
            "extension": self.extension,
            "uploaded_at": self.uploaded_at,
            "expires_at": self.expires_at,
            "seconds_left": round(self.seconds_left()),
            "sha256": self.sha256,
        }

    def to_meta(self) -> Dict[str, Any]:
        data = self.as_dict()
        data.pop("seconds_left", None)
        data["content_type"] = self.content_type
        return data


class UploadStore:
    """The upload directory, its retention rule, and nothing else.

    Knows how to accept bytes, list what is live, resolve an id to a path, and
    delete what has expired. It does not know what an agent does with a file.
    """

    def __init__(self, base_dir: Optional[str] = None,
                 ttl_hours: Optional[float] = None,
                 max_mb: Optional[float] = None,
                 max_files: Optional[int] = None) -> None:
        self.base_dir = Path(base_dir or settings.UPLOAD_DIR).resolve()
        self.ttl_hours = float(settings.UPLOAD_TTL_HOURS if ttl_hours is None
                               else ttl_hours)
        self.max_bytes = int((settings.UPLOAD_MAX_MB if max_mb is None
                              else max_mb) * 1024 * 1024)
        self.max_files = int(settings.UPLOAD_MAX_FILES if max_files is None
                             else max_files)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        # Anything whose day ran out while the server was down goes now, before a
        # single listing can offer it.
        self.purge_expired()

    # ---- reading ----------------------------------------------------------

    def _read_meta(self, directory: Path) -> Optional[Upload]:
        meta_path = directory / META_NAME
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        try:
            upload = Upload(
                upload_id=str(raw["upload_id"]),
                filename=str(raw["filename"]),
                original_name=str(raw.get("original_name") or raw["filename"]),
                size=int(raw.get("size") or 0),
                uploaded_at=float(raw["uploaded_at"]),
                expires_at=float(raw["expires_at"]),
                sha256=str(raw.get("sha256") or ""),
                content_type=str(raw.get("content_type") or ""),
            )
        except (KeyError, TypeError, ValueError):
            return None
        stored = directory / upload.filename
        if not stored.is_file():
            return None
        upload.path = str(stored)
        return upload

    def all_records(self) -> List[Upload]:
        """Every readable record, expired ones included. Newest first."""
        records: List[Upload] = []
        if not self.base_dir.is_dir():
            return records
        for directory in self.base_dir.iterdir():
            if not directory.is_dir():
                continue
            upload = self._read_meta(directory)
            if upload is not None:
                records.append(upload)
        records.sort(key=lambda u: u.uploaded_at, reverse=True)
        return records

    def list(self) -> List[Upload]:
        """The live uploads, newest first. Sweeps first, so none is expired."""
        self.purge_expired()
        now = time.time()
        return [u for u in self.all_records() if not u.expired(now)]

    def get(self, upload_id: str) -> Optional[Upload]:
        """One live upload by id, or None. Never raises on a bad id."""
        wanted = str(upload_id or "").strip()
        if not wanted:
            return None
        for upload in self.list():
            if upload.upload_id == wanted:
                return upload
        return None

    def resolve(self, upload_ids) -> List[str]:
        """Paths for these ids, skipping any that is unknown or expired.

        The last line of defence on paths: a resolved path is returned only when
        it really sits inside the store. An id that matched but pointed outside is
        refused and logged, because that can only be tampering or a bug, and in
        either case handing the path to an agent would be the actual harm.
        """
        paths: List[str] = []
        for upload_id in upload_ids or []:
            upload = self.get(upload_id)
            if upload is None:
                logger.info("upload %r is unknown or has expired", upload_id)
                continue
            resolved = Path(upload.path).resolve()
            try:
                resolved.relative_to(self.base_dir)
            except ValueError:
                logger.warning("refusing upload %r: %s is outside the upload "
                               "directory", upload_id, resolved)
                continue
            paths.append(str(resolved))
        return paths

    # ---- writing ----------------------------------------------------------

    def save(self, filename: str, data: bytes,
             content_type: str = "") -> Upload:
        """Store these bytes. Raises :class:`UploadError` with a readable reason.

        Checked in the order a person would want to hear about: the name, then
        the type, then the size, then whether there is room.
        """
        safe = safe_filename(filename)
        if not safe:
            raise UploadError(
                f"{filename!r} is not a usable file name. Rename the file and "
                f"try again.")

        extension = Path(safe).suffix.lower()
        permitted = allowed_extensions()
        if extension not in permitted:
            raise UploadError(
                f"{safe}: '{extension or 'no extension'}' is not a file type any "
                f"agent here reads. Accepted: "
                f"{', '.join(sorted(permitted))}.")

        if not data:
            raise UploadError(f"{safe} is empty.")
        if len(data) > self.max_bytes:
            raise UploadError(
                f"{safe} is {_megabytes(len(data))} MB; the limit is "
                f"{_megabytes(self.max_bytes)} MB.")

        self.purge_expired()
        live = self.list()
        if len(live) >= self.max_files:
            raise UploadError(
                f"{len(live)} files are already held, which is the limit. Remove "
                f"one, or wait for the oldest to expire.")

        upload_id = uuid.uuid4().hex[:16]
        directory = self.base_dir / upload_id
        directory.mkdir(parents=True, exist_ok=False)
        target = directory / safe

        now = time.time()
        upload = Upload(
            upload_id=upload_id,
            filename=safe,
            original_name=str(filename or safe),
            size=len(data),
            uploaded_at=now,
            expires_at=now + self.ttl_hours * 3600.0,
            path=str(target),
            sha256=_sha256(data),
            content_type=str(content_type or ""),
        )
        try:
            target.write_bytes(data)
            (directory / META_NAME).write_text(
                json.dumps(upload.to_meta(), indent=2), encoding="utf-8")
        except OSError as exc:
            # A half-written upload must not survive to be listed as if it were
            # whole: the directory goes, and the caller hears why.
            shutil.rmtree(directory, ignore_errors=True)
            raise UploadError(f"could not store {safe}: {exc}") from exc

        logger.info("stored upload %s (%s, %d bytes), expires in %.0fh",
                    upload_id, safe, upload.size, self.ttl_hours)
        return upload

    # ---- deleting ---------------------------------------------------------

    def delete(self, upload_id: str) -> bool:
        """Remove one upload now. True if there was one to remove."""
        wanted = str(upload_id or "").strip()
        if not wanted or wanted != safe_filename(wanted):
            # An id is a hex string. Anything else cannot name a directory here,
            # and must not be allowed to try.
            return False
        directory = (self.base_dir / wanted).resolve()
        try:
            directory.relative_to(self.base_dir)
        except ValueError:
            logger.warning("refusing to delete %s: outside the upload directory",
                           directory)
            return False
        if not directory.is_dir():
            return False
        shutil.rmtree(directory, ignore_errors=True)
        logger.info("deleted upload %s", wanted)
        return not directory.exists()

    def purge_expired(self) -> List[str]:
        """Delete every upload whose day has run out. Returns the ids removed."""
        removed: List[str] = []
        now = time.time()
        for upload in self.all_records():
            if upload.expired(now):
                if self.delete(upload.upload_id):
                    removed.append(upload.upload_id)
        # A directory with no readable metadata is not an upload: it is debris
        # from an interrupted write, and keeping it forever helps nobody.
        for directory in self.base_dir.iterdir() if self.base_dir.is_dir() else []:
            if not directory.is_dir() or (directory / META_NAME).is_file():
                continue
            try:
                age = now - directory.stat().st_mtime
            except OSError:
                continue
            if age > 3600:
                shutil.rmtree(directory, ignore_errors=True)
                logger.info("removed %s: no upload metadata", directory.name)
        if removed:
            logger.info("purged %d expired upload(s)", len(removed))
        return removed

    # ---- describing -------------------------------------------------------

    def describe(self) -> Dict[str, Any]:
        """What the dashboard needs to explain the rules to a person."""
        live = self.list()
        return {
            "uploads": [u.as_dict() for u in live],
            "count": len(live),
            "max_files": self.max_files,
            "max_mb": round(self.max_bytes / (1024 * 1024), 1),
            "ttl_hours": self.ttl_hours,
            "extensions": sorted(allowed_extensions()),
        }


def _sha256(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def _megabytes(size: int) -> str:
    return f"{size / (1024 * 1024):.1f}"
