#!/bin/sh
set -eu

unset MISE_SHELL __MISE_DIFF __MISE_SESSION __MISE_ORIG_PATH 2>/dev/null || true
export PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
MOZC_DIR="$ROOT_DIR/data/upstream/mozc"
SCOWL_DIR="$ROOT_DIR/data/upstream/scowl"
MOZC_COMMIT="a8e9db8d507b46a852ae043b49594e2d2b12a259"
MOZC_BASE="https://raw.githubusercontent.com/google/mozc/${MOZC_COMMIT}/src/data/dictionary_oss"
SCOWL_COMMIT="7e99edab8e32f9f9ea2b15f249ca8d4d67237410"

mkdir -p "$MOZC_DIR"

expected_sha256() {
    case "$1" in
        README.txt) echo "6b1de66bc6fa30e0b45dc45b8c8f6c57bd78aff923c261a3efffac8eb86f7bac" ;;
        connection_single_column.txt) echo "07aa59453223ecbff74739b5219da7bfdc6a3691a6f8a13a56fc2d4d509432c5" ;;
        dictionary00.txt) echo "5b81c3daccdb4cd61606d61f136ed1f553df64ffde3f3ebcb586e389fb298f83" ;;
        dictionary01.txt) echo "1cc98c17fb138adacfa380074519923b3509fa6b153eb2bb71ca0889e090c80a" ;;
        dictionary02.txt) echo "5541d559213a80dfd63c81b1e6976f20d5321342103cdb1e3b8aeb727fb4f99f" ;;
        dictionary03.txt) echo "2f40116c3fc09edea0989f2856f556a34d25f1cc239b56e7243e175c30290a8f" ;;
        dictionary04.txt) echo "1b08889c527afc3dad403f89452d1fc60187fed8131eb1101ffadb0ecb82bc9a" ;;
        dictionary05.txt) echo "614b4b8246173e68d80bfaae897dfb4990eac3ee9c8bb2eedc3c1f2a3d681d00" ;;
        dictionary06.txt) echo "f22dd6184e46e49ec302b42746626af3d4e0ecd269b3b96316e57343af777c34" ;;
        dictionary07.txt) echo "d05ecfb3d4e4ae721637dba56ff63057255ebb8e350b0e2996796df9323a5755" ;;
        dictionary08.txt) echo "b5446c22b68efed2f8b070abd8b127d352a74c21398e59ab40dbf5b4f8ae8906" ;;
        dictionary09.txt) echo "1258bf824c44186917a6501884f336b7c04aad1983e7d7e60573800ef39aa886" ;;
        id.def) echo "07a05a268c3783b7e02b36e4aa591555a2dd19a1f3c93891576740761c154f2d" ;;
        reading_correction.tsv) echo "08066c2af7e6d3eba0ff7b1a9e10d876436b639d036680d1f7f91a8306ec22d7" ;;
        en_35.txt) echo "84eb9c9958e4e586f6364f72b1e62a3ac841822b39ca1d28c0bc94d4e4ec7f47" ;;
        en_50.txt) echo "3e5040e26f94ded6517f591ef36a917bb47f05f4212105c6755a2a55b998800d" ;;
        en_60.txt) echo "879d3028283d7b5b37fdb6056c7eaacd1ccc0a931de4ac32fd292108fa142726" ;;
        *) return 1 ;;
    esac
}

verify_sha256() {
    name="$1"
    path="$2"
    want="$(expected_sha256 "$name")"
    got="$(/usr/bin/shasum -a 256 "$path" | /usr/bin/awk '{print $1}')"
    if [ "$got" != "$want" ]; then
        echo "Error: SHA-256 mismatch for $name (got $got, expected $want)" >&2
        return 1
    fi
}

MOZC_FILES="
README.txt
id.def
connection_single_column.txt
reading_correction.tsv
dictionary00.txt
dictionary01.txt
dictionary02.txt
dictionary03.txt
dictionary04.txt
dictionary05.txt
dictionary06.txt
dictionary07.txt
dictionary08.txt
dictionary09.txt
"

echo "==> Fetching pinned Mozc dictionary_oss ($MOZC_COMMIT) into $MOZC_DIR"
pids=""
for f in $MOZC_FILES; do
    dest="$MOZC_DIR/$f"
    if [ -s "$dest" ] && verify_sha256 "$f" "$dest" 2>/dev/null; then
        continue
    fi
    (
        /usr/bin/curl -fsSL --retry 3 --retry-delay 2 "$MOZC_BASE/$f" -o "${dest}.tmp"
        verify_sha256 "$f" "${dest}.tmp"
        mv "${dest}.tmp" "$dest"
        echo "  downloaded and verified $f"
    ) &
    pids="$pids $!"
done

fail=0
for pid in $pids; do
    if ! wait "$pid"; then
        fail=1
    fi
done
if [ "$fail" -ne 0 ]; then
    echo "Error: failed downloading or verifying one or more Mozc files" >&2
    exit 1
fi

for f in $MOZC_FILES; do
    verify_sha256 "$f" "$MOZC_DIR/$f"
done

echo "==> Preparing SCOWL / ESDB (rel-2026.02.25 @ $SCOWL_COMMIT) in $SCOWL_DIR"
if [ ! -d "$SCOWL_DIR/.git" ]; then
    rm -rf "$SCOWL_DIR"
    git clone --depth 1 --branch rel-2026.02.25 https://github.com/en-wl/wordlist.git "$SCOWL_DIR"
fi
scowl_head="$(git -C "$SCOWL_DIR" rev-parse HEAD)"
if [ "$scowl_head" != "$SCOWL_COMMIT" ]; then
    echo "Error: SCOWL HEAD mismatch (got $scowl_head, expected $SCOWL_COMMIT)" >&2
    exit 1
fi

if [ ! -s "$SCOWL_DIR/scowl.db" ]; then
    (cd "$SCOWL_DIR" && /usr/bin/make)
fi

for size in 35 50 60; do
    fname="en_${size}.txt"
    out="$SCOWL_DIR/$fname"
    if [ ! -s "$out" ]; then
        echo "  extracting $fname (size=$size, spellings=A,B, variant=1, deaccent)"
        (cd "$SCOWL_DIR" && ./scowl --db scowl.db word-list "$size" A,B 1 --deaccent > "${out}.tmp")
        mv "${out}.tmp" "$out"
    fi
    verify_sha256 "$fname" "$out"
done

echo "==> Upstream dictionary sources ready."
