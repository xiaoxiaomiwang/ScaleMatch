#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
if [[ $# -lt 1 || "$1" == -* ]]; then
  echo 'Usage: bash setup.sh user@lab:/absolute/path/transfer_data [e3|e1|e950|all|code] ...' >&2
  exit 2
fi
peer=${1%/}
shift
case "$peer" in
  /*|*:/*) ;;
  *) echo 'Use an absolute local directory or SSH_HOST:/absolute/directory' >&2; exit 2 ;;
esac
if [[ $# -eq 0 ]]; then set -- e3; fi
case "$1" in
  all) set -- e3 e950 e1 ;;
  code) set -- ;;
esac
for group in "$@"; do
  case "$group" in e3|e1|e950) ;; *) echo "Unknown group: $group" >&2; exit 2 ;; esac
done
sha256sum --check SHA256SUMS
id=$(sha256sum transfer.tar.gz.gpg | cut -d' ' -f1)
if [[ -e suite ]]; then
  if [[ ! -f suite/.package-id || "$(cat suite/.package-id)" != "$id" ]]; then
    echo 'suite/ already exists with a different package. Use a new checkout.' >&2
    exit 1
  fi
else
  temp=$(mktemp -d "$PWD/.stage-XXXXXXXX")
  trap 'rm -rf -- "$temp"' EXIT
  mkdir -m 700 "$temp/gnupg" "$temp/suite"
  if [[ -n "${SM_KEY_FILE:-}" ]]; then
    key=$SM_KEY_FILE
  else
    [[ "$peer" == *_data ]] || { echo 'Supply SM_KEY_FILE, or use the original *_data path.' >&2; exit 2; }
    key="$temp/key"
    rsync -ts --chmod=F600 -- "${peer%_data}_private/transfer-v1.key" "$key"
  fi
  gpg --homedir "$temp/gnupg" --batch --no-autostart --no-symkey-cache --pinentry-mode loopback \
      --passphrase-file "$key" --output "$temp/archive.tar.gz" --decrypt transfer.tar.gz.gpg
  tar -xzf "$temp/archive.tar.gz" -C "$temp/suite" --no-same-owner
  printf '%s\n' "$id" > "$temp/suite/.package-id"
  mv -T "$temp/suite" suite
  rm -rf -- "$temp"
  trap - EXIT
fi
if [[ $# -gt 0 ]]; then
  extra=()
  if [[ -n "${SM_E950_MODELS:-}" ]]; then extra+=(--skip-models); fi
  python3 -B suite/tools/data.py pull --peer "$peer" --groups "$@" "${extra[@]}"
fi
echo 'Ready. Read suite/README.md, install the environment, then run the selected checks.'
