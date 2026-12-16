from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ARTIFACTS = {
    "dataset": Path("data/mbd"),
    "cache": Path("artifacts/cache/mbd_mini_5fold"),
    "semantic_cache": Path("artifacts/prototypes/mbd_mini_5fold"),
    "checkpoints": Path("checkpoints"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export or restore large non-Git ScaleMatch artifacts.")
    parser.add_argument("action", choices=("export", "restore"))
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--items", nargs="+", choices=tuple(ARTIFACTS), default=list(ARTIFACTS))
    return parser.parse_args()


def copy_tree(source: Path, destination: Path) -> None:
    if not source.exists():
        print(f"Skip missing artifact: {source}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination, dirs_exist_ok=True)
    print(f"Copied {source} -> {destination}")


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    bundle_root = args.bundle_dir.resolve()
    for item in args.items:
        relative = ARTIFACTS[item]
        if args.action == "export":
            copy_tree(project_root / relative, bundle_root / relative)
        else:
            copy_tree(bundle_root / relative, project_root / relative)


if __name__ == "__main__":
    main()
