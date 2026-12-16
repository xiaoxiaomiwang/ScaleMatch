from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download


FILES = ("client_split.tar.gz", "targets.tar.gz", "detail.tar.gz")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and extract the public MBD dataset.")
    parser.add_argument("--variant", choices=("mini", "full"), default="mini")
    parser.add_argument("--output-dir", type=Path, default=Path("data/mbd"))
    parser.add_argument("--download-only", action="store_true")
    return parser.parse_args()


def _safe_extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle.getmembers():
            member_path = (destination / member.name).resolve()
            if destination not in member_path.parents and member_path != destination:
                raise RuntimeError(f"Unsafe archive member: {member.name}")
        handle.extractall(destination)


def main() -> None:
    args = parse_args()
    repo_id = "ai-lab/MBD-mini" if args.variant == "mini" else "ai-lab/MBD"
    output_dir = args.output_dir.resolve()
    archives_dir = output_dir / "archives"
    extracted_dir = output_dir / "extracted"
    archives_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        downloaded = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                local_dir=archives_dir,
            )
        )
        print(f"Downloaded {downloaded}", flush=True)
        if not args.download_only:
            _safe_extract(downloaded, extracted_dir)
            print(f"Extracted {downloaded.name} to {extracted_dir}", flush=True)

    print(f"MBD data root: {output_dir}")


if __name__ == "__main__":
    main()
