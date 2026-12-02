"""Package code and pinned old environment sources; exclude local environments/logs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

from bootstrap import DEFAULT_SOURCE


def main():
    task_root = Path(__file__).resolve().parent
    parent = task_root.parent
    output = parent / "m20_single_teacher_server.zip"
    files = []
    excluded = {".git", ".verify-venv", "__pycache__", ".pytest_cache", "logs", ".venv"}
    for root in (task_root, DEFAULT_SOURCE):
        for path in sorted(root.rglob("*")):
            if path.is_file() and not any(part in excluded for part in path.relative_to(root).parts):
                files.append(path)
    manifest = {}
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            relative = path.relative_to(parent).as_posix()
            archive.write(path, relative)
            manifest[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        archive.writestr("CODE_MANIFEST_SHA256.json", json.dumps(manifest, indent=2))
    with zipfile.ZipFile(output) as archive:
        corrupt = archive.testzip()
        if corrupt:
            raise RuntimeError(f"Corrupt zip entry: {corrupt}")
    print(json.dumps({"file": str(output), "source_files": len(files), "bytes": output.stat().st_size,
                      "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
