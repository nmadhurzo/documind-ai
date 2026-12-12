"""Original-file storage on local disk.

Paths are built ONLY from UUIDs: <owner_id>/<document_id><extension>.
A user-supplied filename like "../../etc/passwd" can therefore never influence
where a file is written or read.
"""

import uuid
from pathlib import Path


class FileStorage:
    def __init__(self, root: Path) -> None:
        self.root = root

    def relative_path(self, owner_id: uuid.UUID, document_id: uuid.UUID, extension: str) -> str:
        if extension not in {".pdf", ".docx", ".txt"}:
            raise ValueError(f"Unexpected extension {extension!r}")
        return f"{owner_id}/{document_id}{extension}"

    def _absolute(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root.resolve()):  # defence in depth
            raise ValueError("Path escapes the storage directory")
        return path

    def save(self, relative: str, data: bytes) -> None:
        path = self._absolute(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def read(self, relative: str) -> bytes:
        return self._absolute(relative).read_bytes()

    def delete(self, relative: str) -> None:
        self._absolute(relative).unlink(missing_ok=True)
