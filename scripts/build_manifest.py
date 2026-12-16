from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "artifacts" / "manifest.json"
INCLUDED_ROOTS = (
    ROOT / "artifacts" / "prototypes",
    ROOT / "artifacts" / "demo",
    ROOT / "data" / "demo",
    ROOT / "checkpoints",
)
EXCLUDED_PARTS = {"smoke_logs", "eval", "outputs"}


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def files() -> list[Path]:
    output = []
    for root in INCLUDED_ROOTS:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and not EXCLUDED_PARTS.intersection(path.parts):
                output.append(path)
    return sorted(set(output))


def build() -> dict:
    entries = []
    for path in files():
        entries.append(
            {
                "path": path.relative_to(ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            }
        )
    return {"schema_version": 1, "files": entries, "total_bytes": sum(item["bytes"] for item in entries)}


def verify() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    errors = []
    for item in manifest["files"]:
        path = ROOT / item["path"]
        if not path.exists():
            errors.append(f"missing: {item['path']}")
        elif path.stat().st_size != item["bytes"]:
            errors.append(f"size mismatch: {item['path']}")
        elif digest(path) != item["sha256"]:
            errors.append(f"hash mismatch: {item['path']}")
    if errors:
        raise RuntimeError("Artifact verification failed:\n" + "\n".join(errors))
    print(f"Verified {len(manifest['files'])} artifacts ({manifest['total_bytes']} bytes).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or verify the portable ScaleMatch artifact manifest.")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify()
        return
    manifest = build()
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH} with {len(manifest['files'])} files.")


if __name__ == "__main__":
    main()
