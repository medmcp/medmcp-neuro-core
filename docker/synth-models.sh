#!/bin/sh
# Download the model files listed in a manifest from FreeSurfer's git-annex store and
# check each one's size and SHA-256 against its key.
#   synth-models.sh <manifest> <models dir>
set -eu
manifest=$1
dest=$2
base=${SYNTH_ANNEX_URL:-https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/repo/annex.git/annex/objects}
mkdir -p "$dest"
grep -v -e '^#' -e '^[[:space:]]*$' "$manifest" | while read -r name key; do
    sha=${key#*--}
    sha=${sha%%.*}
    size=${key#SHA256E-s}
    size=${size%%--*}
    # git-annex's hashdirlower: the first 3 and next 3 hex digits of the key's MD5.
    h=$(printf %s "$key" | md5sum | cut -c1-6)
    dir=$(echo "$h" | cut -c1-3)/$(echo "$h" | cut -c4-6)
    curl -fsSL --retry 5 --retry-all-errors --retry-delay 15 \
        -o "$dest/$name" "$base/$dir/$key/$key"
    test "$(stat -c %s "$dest/$name")" = "$size"
    echo "$sha  $dest/$name" | sha256sum -c --quiet
    echo "ok $name"
done
