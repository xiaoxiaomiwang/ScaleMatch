#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
if [[ -e suite || -L suite ]]; then
  echo 'suite/ exists. Use python -B suite/run.py check to verify the existing installation.' >&2
  exit 1
fi
sha256sum --check SHA256SUMS
work=$(mktemp -d .e950.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
mkdir -m 700 "$work/gnupg"
if [[ $# == 0 ]]; then
    read -rs -p 'E9-50 key: ' pass
    echo
    printf '%s\n' "$pass" > "$work/key"
    unset pass
    key="$work/key"
else
    key="$1"
fi
gpg --homedir "$work/gnupg" --batch --no-autostart --no-symkey-cache --pinentry-mode loopback --passphrase-file "$key" --output "$work/code.tar.gz" --decrypt e950.tar.gz.gpg
mkdir "$work/suite"
tar -xzf "$work/code.tar.gz" --no-same-owner --no-same-permissions -C "$work/suite"
(cd "$work/suite" && sha256sum --quiet -c CONTENTS.sha256)
mv -T -- "$work/suite" suite
echo 'Verified. See suite/README.md.'
