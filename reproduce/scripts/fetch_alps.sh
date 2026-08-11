#!/usr/bin/env bash
# Fetch ALPS (Tran et al. 2016, Sci Rep srep31730) from the citable source.
#
# ALPS.jar carries no software licence and the weighted-de-Bruijn algorithm
# is under patent US10309968B2 (Bioinformatics Solutions, expires
# 2037-11-17). It is fetched at run time and invoked as a binary; it is
# deliberately NOT vendored into this repository, a conda recipe or a
# container, and the algorithm is not reimplemented in borgonovo.
#
# Usage: bash fetch_alps.sh <destination_dir>
set -euo pipefail

DEST="${1:?usage: fetch_alps.sh <destination_dir>}"
URL="https://static-content.springer.com/esm/art%3A10.1038%2Fsrep31730/MediaObjects/41598_2016_BFsrep31730_MOESM2_ESM.zip"
EXPECTED_MD5="6e1062c08236723a9185f1c773976b84"

mkdir -p "$DEST"
cd "$DEST"

if [ ! -f supp.zip ]; then
    echo "fetching $URL"
    curl -sSL -m 300 -o supp.zip "$URL"
fi
unzip -o -q supp.zip

JAR="$DEST/ALPS_Data/ALPS.jar"
if [ ! -f "$JAR" ]; then
    echo "ERROR: ALPS.jar not found at $JAR" >&2
    exit 1
fi

GOT_MD5=$(md5sum "$JAR" | awk '{print $1}')
if [ "$GOT_MD5" != "$EXPECTED_MD5" ]; then
    echo "ERROR: ALPS.jar md5 mismatch" >&2
    echo "  expected $EXPECTED_MD5" >&2
    echo "  got      $GOT_MD5" >&2
    exit 1
fi

echo "ALPS.jar verified: md5 $GOT_MD5"
echo "jar:  $JAR"
echo "data: $DEST/ALPS_Data"
java -version 2>&1 | head -1
