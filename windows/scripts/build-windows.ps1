param(
    [string]$OutDir = "build\win-release",
    [string]$Version = $(if ($env:YAIME_VERSION) { $env:YAIME_VERSION } else { "0.7.0" }),
    [string]$BuildNumber = $(if ($env:YAIME_BUILD_NUMBER) { $env:YAIME_BUILD_NUMBER } else { "1" }),
    [string]$DictPath = ""
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$WinRoot = Split-Path -Parent $ScriptDir
$RepoRoot = Split-Path -Parent $WinRoot
$OutPath = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $RepoRoot $OutDir }

if ([string]::IsNullOrWhiteSpace($DictPath)) {
    $DictPath = Join-Path $RepoRoot "build\yaime.dict"
} elseif (-not [System.IO.Path]::IsPathRooted($DictPath)) {
    $DictPath = Join-Path $RepoRoot $DictPath
}
if (-not (Test-Path $DictPath)) {
    throw "Missing $DictPath. Build dictionaries first with yaime-dict-builder."
}

$Env:RUSTFLAGS = "-C target-feature=+crt-static --remap-path-prefix=$RepoRoot=/src --remap-path-prefix=$HOME=/build"
Push-Location $WinRoot
try {
    cargo build --release --target x86_64-pc-windows-msvc --locked -p yaime-tsf -p yaime-settings
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
} finally {
    Pop-Location
}

$DllPath = Join-Path $WinRoot "target\x86_64-pc-windows-msvc\release\yaime_tsf.dll"
$ExePath = Join-Path $WinRoot "target\x86_64-pc-windows-msvc\release\yaime-settings.exe"

# Verify TSF COM exports and PE32+ static CRT imports cleanly
$VerifyScript = @'
import struct, sys
from pathlib import Path
req = {"DllGetClassObject", "DllCanUnloadNow", "DllRegisterServer", "DllUnregisterServer"}
dll_path, exe_path = Path(sys.argv[1]), Path(sys.argv[2])

def parse_pe(data: bytes):
    assert data[:2] == b"MZ", "missing MZ header"
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    assert data[pe_off:pe_off+4] == b"PE\x00\x00", "missing PE signature"
    machine, nsec, _, _, _, opt_sz, _ = struct.unpack_from("<HHIIIHH", data, pe_off + 4)
    assert machine == 0x8664, f"expected AMD64, got 0x{machine:04x}"
    opt_off = pe_off + 24
    opt_magic = struct.unpack_from("<H", data, opt_off)[0]
    assert opt_magic == 0x20B, f"expected PE32+, got 0x{opt_magic:04x}"
    secs = [struct.unpack_from("<IIII", data, opt_off + opt_sz + i * 40 + 8) for i in range(nsec)]
    sections = [(va, max(vs, rsize), rptr) for (vs, va, rsize, rptr) in secs]
    def rva2off(rva):
        for va, sp, rp in sections:
            if va <= rva < va + sp:
                return rp + (rva - va)
        raise ValueError(f"RVA 0x{rva:x} not mapped")

    exports = set()
    exp_rva, exp_sz = struct.unpack_from("<II", data, opt_off + 112)
    if exp_rva and exp_sz:
        exp_off = rva2off(exp_rva)
        nnames = struct.unpack_from("<I", data, exp_off + 24)[0]
        nrva = struct.unpack_from("<I", data, exp_off + 32)[0]
        noff = rva2off(nrva)
        for i in range(nnames):
            so = rva2off(struct.unpack_from("<I", data, noff + i * 4)[0])
            exports.add(data[so:data.index(0, so)].decode("ascii"))

    imports = set()
    imp_rva, imp_sz = struct.unpack_from("<II", data, opt_off + 120)
    if imp_rva and imp_sz:
        imp_off = rva2off(imp_rva)
        pos = imp_off
        while pos + 20 <= len(data):
            desc = struct.unpack_from("<IIIII", data, pos)
            if not any(desc):
                break
            name_rva = desc[3]
            if name_rva:
                no = rva2off(name_rva)
                imports.add(data[no:data.index(0, no)].decode("ascii", errors="replace").lower())
            pos += 20
    return exports, sorted(imports)

for p in (dll_path, exe_path):
    exps, imps = parse_pe(p.read_bytes())
    banned = [d for d in imps if d.startswith("vcruntime") or d.startswith("msvcp")]
    assert not banned, f"{p.name} dynamically imports MSVC CRT: {banned} (all={imps})"
    if p == dll_path:
        missing = req - exps
        assert not missing, f"Missing TSF exports: {missing}"
        print(f"Verified {p.name}: exports={sorted(exps)} imports={imps}")
    else:
        print(f"Verified {p.name}: imports={imps}")
'@
$TmpPy = [System.IO.Path]::GetTempFileName() + ".py"
Set-Content -Path $TmpPy -Value $VerifyScript -Encoding UTF8
try {
    python $TmpPy $DllPath $ExePath
    if ($LASTEXITCODE -ne 0) { throw "PE export/import verification failed" }
} finally {
    Remove-Item -Force $TmpPy -ErrorAction SilentlyContinue
}

$StageDir = Join-Path $RepoRoot "build\win-stage"
$PortableDir = Join-Path $RepoRoot "build\win-portable"
Remove-Item -Recurse -Force $StageDir, $PortableDir -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $StageDir, $PortableDir, $OutPath | Out-Null

Copy-Item $DllPath (Join-Path $StageDir "yaime_tsf.dll")
Copy-Item $ExePath (Join-Path $StageDir "yaime-settings.exe")
Copy-Item $DictPath (Join-Path $StageDir "yaime.dict")
Copy-Item (Join-Path $WinRoot "assets\yaime.ico") (Join-Path $StageDir "yaime.ico")
Copy-Item (Join-Path $RepoRoot "LICENSE") (Join-Path $StageDir "LICENSE")
Copy-Item (Join-Path $RepoRoot "NOTICE") (Join-Path $StageDir "NOTICE")
Copy-Item (Join-Path $RepoRoot "THIRD_PARTY_LICENSES.md") (Join-Path $StageDir "THIRD_PARTY_LICENSES.md")
Copy-Item (Join-Path $RepoRoot "models\ATTRIBUTION.md") (Join-Path $StageDir "ATTRIBUTION.md")
Copy-Item (Join-Path $RepoRoot "models\LICENSE-CC-BY-SA-4.0.txt") (Join-Path $StageDir "LICENSE-CC-BY-SA-4.0.txt")

$InstallerName = "YAIME-$Version-x64-setup.exe"
$InstallerPath = Join-Path $OutPath $InstallerName
makensis "/INPUTCHARSET" "UTF8" "/DYAIME_VERSION=$Version" "/DSTAGE_DIR=$StageDir" "/DOUT_FILE=$InstallerPath" (Join-Path $WinRoot "packaging\yaime.nsi")
if ($LASTEXITCODE -ne 0) { throw "makensis failed" }

# Verify UTF-16LE installer strings contain valid Japanese and no CP1252 mojibake
$VerifyNsisScript = @'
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
print(f"Verified NSIS UTF-16LE strings OK ({len(required)} required, {len(forbidden)} forbidden absent)")
'@
$TmpNsisPy = [System.IO.Path]::GetTempFileName() + ".py"
Set-Content -Path $TmpNsisPy -Value $VerifyNsisScript -Encoding UTF8
try {
    python $TmpNsisPy $InstallerPath
    if ($LASTEXITCODE -ne 0) { throw "NSIS UTF-16LE verification failed" }
} finally {
    Remove-Item -Force $TmpNsisPy -ErrorAction SilentlyContinue
}

$PortableName = "YAIME-$Version-x64-portable.zip"
$PortablePath = Join-Path $OutPath $PortableName
Copy-Item "$StageDir\*" $PortableDir
Set-Content -Path (Join-Path $PortableDir "install-tsf.cmd") -Encoding Ascii -Value "@echo off`r`nregsvr32 /s `"%~dp0yaime_tsf.dll`"`r`nstart `"`" `"%~dp0yaime-settings.exe`" --tray`r`necho YAIME TSF registered.`r`n"
Set-Content -Path (Join-Path $PortableDir "uninstall-tsf.cmd") -Encoding Ascii -Value "@echo off`r`ntaskkill /IM yaime-settings.exe /F >nul 2>&1`r`nregsvr32 /u /s `"%~dp0yaime_tsf.dll`"`r`necho YAIME TSF unregistered.`r`n"
Set-Content -Path (Join-Path $PortableDir "README-Windows.txt") -Encoding UTF8 -Value "YAIME for Windows (Portable)`nRun install-tsf.cmd as Administrator to register yaime_tsf.dll."
if (Test-Path $PortablePath) { Remove-Item -Force $PortablePath }
Compress-Archive -Path "$PortableDir\*" -DestinationPath $PortablePath -CompressionLevel Optimal

$InstSha = (Get-FileHash -Path $InstallerPath -Algorithm SHA256).Hash.ToLower()
$PortSha = (Get-FileHash -Path $PortablePath -Algorithm SHA256).Hash.ToLower()
[System.IO.File]::WriteAllText((Join-Path $OutPath "SHA256SUMS.txt"), "$InstSha  $InstallerName`n$PortSha  $PortableName`n", [System.Text.UTF8Encoding]::new($false))

$SignScript = Join-Path $RepoRoot "scripts\sign-app-manifest.mjs"
$LatestPath = Join-Path $OutPath "latest.json"
$SigDir = Join-Path $OutPath "updates-sigs"
$SignArgs = @(
    $SignScript,
    "--platform", "windows",
    "--version", $Version,
    "--build", $BuildNumber,
    "--min-os", "10.0",
    "--artifact", "exe:/downloads/windows/${InstallerName}:${InstallerPath}",
    "--artifact", "portable_zip:/downloads/windows/${PortableName}:${PortablePath}",
    "--release-notes", "YAIME v$Version for Windows 10/11 x64 (TSF IME + Settings + local AI converter support).",
    "--out-manifest", $LatestPath,
    "--out-sig-dir", $SigDir
)
if (-not [string]::IsNullOrWhiteSpace($env:YAIME_APP_UPDATE_SIGNING_PRIVATE_KEY)) {
    $SignArgs += "--require-signature"
}
node @SignArgs
if ($LASTEXITCODE -ne 0) { throw "sign-app-manifest.mjs failed" }
Get-ChildItem $OutPath
