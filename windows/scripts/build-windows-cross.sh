#!/usr/bin/env bash
set -euo pipefail

unset MISE_SHELL __MISE_DIFF __MISE_SESSION __MISE_ORIG_PATH || true
CLEAN_PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -v 'mise/shims' | paste -sd: -)" || true
export PATH="/opt/homebrew/opt/lld/bin:/opt/homebrew/opt/llvm/bin:$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:${CLEAN_PATH}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WIN_ROOT="${REPO_ROOT}/windows"
OUT_DIR="${1:-${REPO_ROOT}/build/win-release}"
case "${OUT_DIR}" in
  /*) ;;
  *) OUT_DIR="${REPO_ROOT}/${OUT_DIR}" ;;
esac

YAIME_VERSION="${YAIME_VERSION:-0.6.0}"
YAIME_BUILD_NUMBER="${YAIME_BUILD_NUMBER:-$(git -C "${REPO_ROOT}" rev-list --count HEAD 2>/dev/null || echo 1)}"
TARGET_TRIPLE="x86_64-pc-windows-msvc"
STAGE_DIR="${REPO_ROOT}/build/win-stage"
PORTABLE_DIR="${REPO_ROOT}/build/win-portable"

if ! command -v cargo-xwin >/dev/null 2>&1; then
  echo "error: cargo-xwin is required on PATH" >&2
  exit 1
fi
if ! command -v makensis >/dev/null 2>&1; then
  echo "error: makensis (NSIS) is required on PATH" >&2
  exit 1
fi

cd "${REPO_ROOT}"
if [ ! -s "${REPO_ROOT}/build/yaime.dict" ]; then
  make dicts
fi

echo "==> Building Windows x64 binaries (${TARGET_TRIPLE}) via cargo-xwin"
cd "${WIN_ROOT}"
RUSTFLAGS="-C target-feature=+crt-static --remap-path-prefix=${REPO_ROOT}=/src --remap-path-prefix=${HOME}=/build" \
  cargo xwin build --release --target "${TARGET_TRIPLE}" -p yaime-tsf -p yaime-settings

DLL_PATH="${WIN_ROOT}/target/${TARGET_TRIPLE}/release/yaime_tsf.dll"
EXE_PATH="${WIN_ROOT}/target/${TARGET_TRIPLE}/release/yaime-settings.exe"

echo "==> Verifying PE32+ headers, TSF COM exports, and path redaction"
/usr/bin/python3 - "${DLL_PATH}" "${EXE_PATH}" "${HOME}" << 'PY'
import struct, sys
from pathlib import Path

dll_path, exe_path, home_dir = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
required_exports = {"DllGetClassObject", "DllCanUnloadNow", "DllRegisterServer", "DllUnregisterServer"}

def parse_pe(data: bytes):
    assert data[:2] == b"MZ", "missing MZ header"
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    assert data[pe_off:pe_off+4] == b"PE\x00\x00", "missing PE signature"
    machine, num_sections, _, _, _, opt_size, _ = struct.unpack_from("<HHIIIHH", data, pe_off + 4)
    assert machine == 0x8664, f"expected AMD64 (0x8664), got 0x{machine:04x}"
    opt_off = pe_off + 24
    opt_magic = struct.unpack_from("<H", data, opt_off)[0]
    assert opt_magic == 0x20B, f"expected PE32+ (0x20B), got 0x{opt_magic:04x}"

    sec_off = opt_off + opt_size
    sections = []
    for i in range(num_sections):
        s_off = sec_off + i * 40
        vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", data, s_off + 8)
        sections.append((vaddr, max(vsize, rsize), rptr))

    def rva_to_off(rva: int) -> int:
        for va, span, raw in sections:
            if va <= rva < va + span:
                return raw + (rva - va)
        raise ValueError(f"RVA 0x{rva:x} not mapped to any section")

    # PE32+ DataDirectory[0] (Export Table) sits at opt_off + 112
    exp_rva, exp_size = struct.unpack_from("<II", data, opt_off + 112)
    exports = set()
    if exp_rva and exp_size:
        exp_off = rva_to_off(exp_rva)
        num_names = struct.unpack_from("<I", data, exp_off + 24)[0]
        names_rva = struct.unpack_from("<I", data, exp_off + 32)[0]
        names_off = rva_to_off(names_rva)
        for i in range(num_names):
            str_rva = struct.unpack_from("<I", data, names_off + i * 4)[0]
            str_off = rva_to_off(str_rva)
            end = data.index(b"\x00", str_off)
            exports.add(data[str_off:end].decode("ascii", errors="replace"))

    # PE32+ DataDirectory[1] (Import Table) sits at opt_off + 120
    imp_rva, imp_size = struct.unpack_from("<II", data, opt_off + 120)
    imports = set()
    if imp_rva and imp_size:
        imp_off = rva_to_off(imp_rva)
        pos = imp_off
        while pos + 20 <= len(data):
            desc = struct.unpack_from("<IIIII", data, pos)
            if not any(desc):
                break
            name_rva = desc[3]
            if name_rva:
                str_off = rva_to_off(name_rva)
                end = data.index(b"\x00", str_off)
                imports.add(data[str_off:end].decode("ascii", errors="replace").lower())
            pos += 20
    return exports, sorted(imports)

for p in (dll_path, exe_path):
    assert p.is_file(), f"missing binary: {p}"
    raw = p.read_bytes()
    exps, imps = parse_pe(raw)
    banned = [d for d in imps if d.startswith("vcruntime") or d.startswith("msvcp")]
    assert not banned, f"{p.name} dynamically imports MSVC CRT: {banned} (all={imps})"
    assert home_dir.encode("utf-8") not in raw, f"HOME path leaked in {p.name}"
    assert b"/Users/" not in raw, f"/Users/ path leaked in {p.name}"
    if p == dll_path:
        missing = required_exports - exps
        assert not missing, f"{p.name} missing required COM exports: {sorted(missing)} (found: {sorted(exps)})"
        print(f"OK {p.name}: PE32+ x64, exports={sorted(exps)}, imports={imps}")
    else:
        print(f"OK {p.name}: PE32+ x64, {len(raw)} bytes, clean paths, imports={imps}")
PY

rm -rf "${STAGE_DIR}" "${PORTABLE_DIR}"
mkdir -p "${STAGE_DIR}" "${PORTABLE_DIR}" "${OUT_DIR}"

cp "${DLL_PATH}" "${STAGE_DIR}/yaime_tsf.dll"
cp "${EXE_PATH}" "${STAGE_DIR}/yaime-settings.exe"
cp "${REPO_ROOT}/build/yaime.dict" "${STAGE_DIR}/yaime.dict"
cp "${WIN_ROOT}/assets/yaime.ico" "${STAGE_DIR}/yaime.ico"
cp "${REPO_ROOT}/LICENSE" "${STAGE_DIR}/LICENSE"
cp "${REPO_ROOT}/NOTICE" "${STAGE_DIR}/NOTICE"
cp "${REPO_ROOT}/THIRD_PARTY_LICENSES.md" "${STAGE_DIR}/THIRD_PARTY_LICENSES.md"

INSTALLER_NAME="YAIME-${YAIME_VERSION}-x64-setup.exe"
INSTALLER_PATH="${OUT_DIR}/${INSTALLER_NAME}"
echo "==> Building NSIS installer: ${INSTALLER_PATH}"
makensis \
  "-INPUTCHARSET" "UTF8" \
  "-DYAIME_VERSION=${YAIME_VERSION}" \
  "-DSTAGE_DIR=${STAGE_DIR}" \
  "-DOUT_FILE=${INSTALLER_PATH}" \
  "${WIN_ROOT}/packaging/yaime.nsi"

echo "==> Verifying NSIS installer UTF-16LE Japanese strings (no mojibake)"
/usr/bin/python3 - "${INSTALLER_PATH}" << 'PY'
import lzma, struct, sys
from pathlib import Path

exe_path = Path(sys.argv[1])
data = exe_path.read_bytes()

pe_off = struct.unpack_from("<I", data, 0x3C)[0]
num_sec = struct.unpack_from("<H", data, pe_off + 6)[0]
opt_size = struct.unpack_from("<H", data, pe_off + 20)[0]
sec_off = pe_off + 24 + opt_size
rsrc = b""
for i in range(num_sec):
    s = sec_off + i * 40
    name = data[s:s+8].rstrip(b"\x00")
    _, _, rsize, rptr = struct.unpack_from("<IIII", data, s + 8)
    if name == b".rsrc":
        rsrc = data[rptr:rptr + rsize]
        break
assert rsrc, "Missing .rsrc section in installer"

sig = b"\xef\xbe\xad\xdeNullsoftInst"
idx = data.find(sig)
assert idx != -1, "Missing NSIS header signature"
flags, _, hdr_size, _ = struct.unpack_from("<I16sII", data, idx - 4)
pos = idx - 4 + 28
props = data[pos:pos + 5]
dec = lzma.LZMADecompressor(format=lzma.FORMAT_ALONE)
hdr = dec.decompress(
    props + struct.pack("<Q", 0xFFFFFFFFFFFFFFFF) + data[pos + 5:pos + 5 + max(hdr_size * 2, 262144)],
    max_length=hdr_size + 4096,
)
blob = rsrc + b"\x00\x00" + hdr

required = [
    "YAIME 日本語・英語自動切り替え IME セットアップ",
    "YAIME — 日英自動切り替え IME",
    "YAIME 設定.lnk",
    "アンインストール.lnk",
    "YAIME 設定・辞書常駐マネージャを起動する",
]
forbidden = [
    "æ—¥",
    "ãƒ»",
    "è¨\xad",
    "â€”",
]
for s in required:
    assert s.encode("utf-16le") in blob, f"Missing expected UTF-16LE string in installer: {s!r}"
for s in forbidden:
    assert s.encode("utf-16le") not in blob, f"Found mojibake UTF-16LE string in installer: {s!r}"
print(f"OK {exe_path.name}: {len(required)} required JP UTF-16LE strings verified, {len(forbidden)} mojibake markers absent")
PY

PORTABLE_NAME="YAIME-${YAIME_VERSION}-x64-portable.zip"
PORTABLE_PATH="${OUT_DIR}/${PORTABLE_NAME}"
cp "${STAGE_DIR}/yaime_tsf.dll" "${PORTABLE_DIR}/"
cp "${STAGE_DIR}/yaime-settings.exe" "${PORTABLE_DIR}/"
cp "${STAGE_DIR}/yaime.dict" "${PORTABLE_DIR}/"
cp "${STAGE_DIR}/yaime.ico" "${PORTABLE_DIR}/"
cp "${STAGE_DIR}/LICENSE" "${PORTABLE_DIR}/"
cp "${STAGE_DIR}/NOTICE" "${PORTABLE_DIR}/"
cp "${STAGE_DIR}/THIRD_PARTY_LICENSES.md" "${PORTABLE_DIR}/"

printf '@echo off\r\nregsvr32 /s "%%~dp0yaime_tsf.dll"\r\nstart "" "%%~dp0yaime-settings.exe" --tray\r\necho YAIME TSF registered.\r\n' > "${PORTABLE_DIR}/install-tsf.cmd"
printf '@echo off\r\ntaskkill /IM yaime-settings.exe /F >nul 2>&1\r\nregsvr32 /u /s "%%~dp0yaime_tsf.dll"\r\necho YAIME TSF unregistered.\r\n' > "${PORTABLE_DIR}/uninstall-tsf.cmd"
cat > "${PORTABLE_DIR}/README-Windows.txt" << 'EOF'
YAIME for Windows (Portable)
===========================
1. Run install-tsf.cmd as Administrator to register yaime_tsf.dll with Windows Text Services Framework.
2. Select YAIME with Win+Space (toggle Japanese/English with Alt+` or Half/Full-width key).
3. To remove, run uninstall-tsf.cmd as Administrator.
EOF

rm -f "${PORTABLE_PATH}"
(cd "${PORTABLE_DIR}" && /usr/bin/zip -9 -r "${PORTABLE_PATH}" .)

cd "${OUT_DIR}"
shasum -a 256 "${INSTALLER_NAME}" "${PORTABLE_NAME}" > SHA256SUMS.txt
INSTALLER_SHA="$(shasum -a 256 "${INSTALLER_NAME}" | awk '{print $1}')"
PORTABLE_SHA="$(shasum -a 256 "${PORTABLE_NAME}" | awk '{print $1}')"
PUBLISHED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

cat > "${OUT_DIR}/latest.json" << EOF
{
  "version": "${YAIME_VERSION}",
  "build": ${YAIME_BUILD_NUMBER},
  "min_os": "10.0",
  "download_url": "https://yaime.caprer.co.jp/downloads/windows/${INSTALLER_NAME}",
  "installer_url": "https://yaime.caprer.co.jp/downloads/windows/${INSTALLER_NAME}",
  "portable_url": "https://yaime.caprer.co.jp/downloads/windows/${PORTABLE_NAME}",
  "sha256": "${INSTALLER_SHA}",
  "portable_sha256": "${PORTABLE_SHA}",
  "release_notes": "YAIME v${YAIME_VERSION} for Windows 10/11 x64 (TSF IME + Settings + local Nazuna Apache-2.0 AI reranker support).",
  "published_at": "${PUBLISHED_AT}"
}
EOF

echo "==> Windows cross-build artifacts ready in ${OUT_DIR}"
ls -lh "${OUT_DIR}"
cat "${OUT_DIR}/SHA256SUMS.txt"
