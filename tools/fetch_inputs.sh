#!/usr/bin/env bash
# Run from the E3 code checkout. The decryption passphrase is never passed as an argument.
set -euo pipefail
umask 077
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
target=${SM_DATA:-"$root/inputs"}
store=${E3_TRANSFER_CACHE:-"$root/.e3-download"}
remote=https://github.com/xiaoxiaomiwang/ScaleMatch.git
ref=data/e3-inputs
expected=f74d059657d1dc7731a3be0f9d51ad5e92403ff2
if (( $# > 1 )); then
  echo 'Usage: bash tools/fetch_inputs.sh [path/to/private-key-file]' >&2
  exit 2
fi
for cmd in git tar zstd gpg python3 sha256sum; do
  command -v "$cmd" >/dev/null || { echo "Install $cmd first" >&2; exit 2; }
done
git lfs version >/dev/null || { echo 'Please install Git LFS first.' >&2; exit 2; }
if [[ ! -e "$store" ]]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --depth 1 -b "$ref" "$remote" "$store"
fi
if [[ ! -d "$store/.git" || $(git -C "$store" rev-parse HEAD) != "$expected" ]]; then
  echo "Unexpected data commit. Use a fresh E3_TRANSFER_CACHE directory." >&2
  exit 1
fi
for f in unpack.sh SHA256SUMS E3-files.sha256; do
  git -C "$store" show "HEAD:$f" | cmp - "$store/$f"
done
if [[ ! -d "$target/synerise" ]]; then
  git -C "$store" lfs pull --include='ScaleMatch-E3-inputs.tar.zst.gpg' origin
fi
bash "$store/unpack.sh" "$target" "$@"
python3 -B "$root/tools/data.py" verify --data "$target" --groups e3
