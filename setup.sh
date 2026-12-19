#!/usr/bin/env bash
# Restore the encrypted code, selected inputs, and the E8 reference models.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
if (( $# < 1 || $# > 2 )); then
    echo 'bash setup.sh /secure/path/E950-decryption.key [both|e5|e8|code]' >&2
    exit 2
fi
key=$(realpath -- "$1")
[[ -s "$key" && -f "$key" ]] || { echo 'Missing private key file' >&2; exit 1; }
mode=${2:-both}
case "$mode" in both|e5|e8|code) ;; *) exit 2 ;; esac
tmp=$(mktemp -d "$PWD/.stage.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/gnupg"
unpack() {
    local input=$1 parent=$2
    mkdir -p "$parent"
    gpg --homedir "$tmp/gnupg" --batch --no-autostart --no-symkey-cache --pinentry-mode loopback \
        --passphrase-file "$key" --output "$tmp/block.tar" --decrypt "$input"
    tar --extract --file="$tmp/block.tar" --directory="$parent" --no-same-owner --no-same-permissions
    rm -- "$tmp/block.tar"
}
grep '  suite.tar.gpg$' SHA256SUMS | sha256sum -c -
if [[ ! -e suite && ! -L suite ]]; then
    unpack suite.tar.gpg "$tmp/suite"
    (cd "$tmp/suite" && sha256sum --quiet -c CONTENTS.sha256)
    mv -Tn "$tmp/suite" suite
    [[ ! -d "$tmp/suite" ]]
fi
[[ -d suite && ! -L suite ]]
(cd suite && sha256sum --quiet -c CONTENTS.sha256)
echo "Verified suite/"
if [[ "$mode" == code ]]; then exit 0; fi
export SM_DATA=${SM_DATA:-"$PWD/suite/inputs"}
[[ "$SM_DATA" = /* ]] || { echo 'Use an absolute SM_DATA path.' >&2; exit 1; }
mkdir -p "$SM_DATA"
if [[ "$mode" != e5 ]]; then
    if [[ ! -d "$SM_DATA/e8" ]]; then
        if [[ ! -s checkpoints.tar.gpg || $(stat -c %s checkpoints.tar.gpg) -lt 1000 ]]; then
            git lfs pull --include=checkpoints.tar.gpg --exclude=""
        fi
        grep '  checkpoints.tar.gpg$' SHA256SUMS | sha256sum -c -
        unpack checkpoints.tar.gpg "$tmp/models"
        (cd "$tmp/models" && sha256sum --quiet -c "$OLDPWD/suite/E8.sha256")
        mv -Tn "$tmp/models/e8" "$SM_DATA/e8"
        [[ ! -d "$tmp/models/e8" ]]
    fi
    (cd "$SM_DATA" && sha256sum --quiet -c "$OLDPWD/suite/E8.sha256")
    echo 'Verified 20 E8 checkpoints and references.'
fi
opts=()
if [[ "$mode" == e8 ]]; then opts+=(--test-only); fi
if [[ "${SM_USE_EXISTING:-0}" == 1 ]]; then
    python -B suite/restore/restore.py --verify-only --deep "${opts[@]}"
    exit 0
fi
repo=${SM_REPO:-https://github.com/xiaoxiaomiwang/ScaleMatch.git}
checkout() {
    local dir=$1 branch=$2 head=$3
    mkdir -p "$PWD/cache"
    if [[ ! -d "$dir/.git" ]]; then
        GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --depth 1 -b "$branch" "$repo" "$dir"
    fi
    [[ "$(git -C "$dir" rev-parse HEAD)" = "$head" ]] || { echo "Unexpected revision in $dir"; exit 1; }
    git -C "$dir" lfs pull
    (cd "$dir"; sha256sum -c SHA256SUMS)
}
if [[ -z "${SM_EXTRA:-}" ]]; then
    checkout cache/E1 experiments/e1 c8afa76b1e93daf2f5713fcf93d08d6397ceaf15
    if [[ ! -d cache/E1/suite ]]; then bash cache/E1/unpack.sh "$key"; fi
    SM_EXTRA="$PWD/cache/E1/suite/inputs"
fi
if [[ -z "${SM_COMPACT:-}" ]]; then
    checkout cache/data data/e950-inputs 747e92596ba99eadaa9d1ad5bc092e50d700d6da
    bash cache/data/unpack.sh "$key"
    SM_COMPACT="$PWD/cache/data/compact"
fi
python -B suite/restore/restore.py --compact "$SM_COMPACT" --extra "$SM_EXTRA" \
    --workers "${RESTORE_WORKERS:-3}" "${opts[@]}"
echo 'Inputs ready. See README.md for CPU checks and GPU workers.'
