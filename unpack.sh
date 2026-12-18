#!/usr/bin/env bash
# Decrypt to a private temporary folder, verify all files and move into place.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: bash unpack.sh /path/to/ScaleMatch-E3/inputs [private-passphrase-file]" >&2
  exit 2
fi
for dep in gpg tar zstd sha256sum; do
  command -v "$dep" >/dev/null || { echo "Missing: $dep" >&2; exit 1; }
done
mkdir -p -- "$1"
dest=$(cd -- "$1" && pwd)
if [[ -e "$dest/synerise" || -L "$dest/synerise" ]]; then
  echo 'The destination already contains synerise. Verifying it without changing files.' >&2
  (cd -- "$dest"; sha256sum --quiet -c "$here/E3-files.sha256")
  echo 'OK. All 56 files verified.'
  exit 0
fi
pkg="$here/ScaleMatch-E3-inputs.tar.zst.gpg"
if [[ ! -f "$pkg" || $(stat -c %s "$pkg") -lt 1024 ]]; then
  echo "Missing Git LFS data. From the data checkout run: git lfs pull" >&2
  exit 1
fi
(cd -- "$here"; sha256sum -c SHA256SUMS)
stage=$(mktemp -d "$dest/.e3-check-XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
home=$(mktemp -d)
trap 'rm -rf -- "$stage" "$home"' EXIT
if [[ $# == 2 ]]; then
  [[ -r "$2" ]] || { echo "Cannot read the key file." >&2; exit 2; }
  exec 3< "$2"
else
  read -r -s -p "Enter the E3 passphrase (hidden): " pw
  printf '\n'
  exec 3<<<"$pw"
  unset pw
fi
gpg --homedir "$home" --batch --no-autostart --no-symkey-cache --pinentry-mode loopback \
    --passphrase-fd 3 --decrypt --output "$stage/payload.tar.zst" "$pkg"
exec 3<&-
tar --zstd --no-same-owner --no-same-permissions -xf "$stage/payload.tar.zst" -C "$stage"
(cd -- "$stage"; sha256sum --quiet -c "$here/E3-files.sha256")
[[ $(find "$stage/synerise" -type f | wc -l) == 56 && -z $(find "$stage/synerise" -type l -print -quit) ]]
mv -T -n -- "$stage/synerise" "$dest/synerise"
[[ ! -e "$stage/synerise" ]] || { echo 'Destination changed during extraction.' >&2; exit 1; }
printf 'All 56 files verified in %s/synerise\n' "$dest"
