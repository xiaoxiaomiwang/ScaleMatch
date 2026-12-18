#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd)
dest="$here/compact"
if [[ $# -gt 1 ]]; then echo "Usage: bash unpack.sh [path/to/key]" >&2; exit 2; fi
if [[ -e "$dest" || -L "$dest" ]]; then
    echo "Already extracted. Checking existing files."
    (cd "$dest"; sha256sum --quiet -c "$here/FILES.sha256")
    exit 0
fi
(cd "$here"; sha256sum -c SHA256SUMS) || { echo 'Check git lfs pull before retrying.' >&2; exit 1; }
work=$(mktemp -d "$here/.unpack.XXXXXXXX")
tmp=$(mktemp -d)
trap 'rm -rf -- "$work" "$tmp"' EXIT
mkdir -m 700 "$tmp/gnupg" "$work/compact"
if [[ $# == 0 ]]; then
    read -rs -p 'E9-50 key: ' pass; echo
    printf '%s\n' "$pass" > "$tmp/key"
    unset pass
    key="$tmp/key"
else
    key="$1"
fi
for part in features-{00..04}.tar.gpg metadata.tar.gpg; do
    echo "Decrypt $part"
    gpg --homedir "$tmp/gnupg" --batch --no-autostart --no-symkey-cache --pinentry-mode loopback \
        --passphrase-file "$key" --output "$work/payload.tar" --decrypt "$here/$part"
    tar --no-same-owner --no-same-permissions --extract --file="$work/payload.tar" --directory="$work/compact"
    rm -- "$work/payload.tar"
done
(cd "$work/compact"; sha256sum --quiet -c "$here/FILES.sha256")
[[ $(find "$work/compact" -type f | wc -l) == 705 && -z $(find "$work/compact" -type l -print -quit) ]]
mv -T -n -- "$work/compact" "$dest"
[[ ! -d "$work/compact" ]] || { echo 'Destination changed during extraction' >&2; exit 1; }
echo "OK. Verified encrypted inputs. Run the code branch's job.sh restore to reconstruct the 1,672 originals."
