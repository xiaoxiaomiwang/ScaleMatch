#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ -e "$here/suite" || -L "$here/suite" ]]; then
    echo 'Existing suite/ preserved. See suite/README.md.' >&2
    exit 1
fi
(cd "$here" && sha256sum -c SHA256SUMS)
tmp=$(mktemp -d "$here/.e1.XXXXXXXX")
home=$(mktemp -d)
trap 'rm -rf -- "$tmp" "$home"' EXIT
if [[ $# == 0 ]]; then
    read -rs -p 'ScaleMatch transfer key: ' pass; echo
    printf '%s\n' "$pass" > "$tmp/key"
    unset pass
    key="$tmp/key"
else
    key="$1"
fi
mkdir -p "$tmp/suite/inputs"
for which in code extra; do
    dest="$tmp/suite"
    if [[ "$which" == extra ]]; then dest="$dest/inputs"; fi
    gpg --homedir "$home" --batch --no-autostart --no-symkey-cache --pinentry-mode loopback \
        --passphrase-file "$key" --output "$tmp/$which.tar" --decrypt "$here/$which.tar.gpg"
    tar xf "$tmp/$which.tar" -C "$dest" --no-same-owner --no-same-permissions
done
(cd "$tmp/suite" && sha256sum --quiet -c CONTENTS.sha256)
mv -T -n -- "$tmp/suite" "$here/suite"
[[ ! -e "$tmp/suite" ]] || exit 1
echo "Verified all 648 E1-specific inputs and code. See suite/README.md."
