param(
    [Parameter(Mandatory = $true)]
    [string]$InstallerPath,
    [string]$Version = "0.7.1",
    [string]$WinRoot = ""
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $InstallerPath)) {
    throw "Installer not found: $InstallerPath"
}
if ([string]::IsNullOrWhiteSpace($WinRoot)) {
    $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    $WinRoot = Split-Path -Parent $ScriptDir
}

$InstallDir = Join-Path $env:ProgramFiles "YAIME"
$UninstallKey = "HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\YAIME"
$StartMenuDir = Join-Path ([Environment]::GetFolderPath("Programs")) "YAIME"
$ExpectedDisplayName = "YAIME — 日英自動切り替え IME"
$ExpectedLinks = @("YAIME 設定.lnk", "アンインストール.lnk") | Sort-Object

Write-Host "==> Step A: Fresh silent install ($InstallerPath /S)"
$pInstall = Start-Process -FilePath $InstallerPath -ArgumentList "/S" -Wait -PassThru
if ($pInstall.ExitCode -ne 0) {
    throw "Silent install failed with exit code $($pInstall.ExitCode)"
}

Write-Host "==> Step B: Verify installed files, Registry DisplayName, Start Menu links, and OS TSF profile"
$RequiredFiles = @(
    "yaime_tsf.dll",
    "yaime-settings.exe",
    "yaime.dict",
    "yaime.ico",
    "LICENSE",
    "NOTICE",
    "THIRD_PARTY_LICENSES.md",
    "ATTRIBUTION.md",
    "LICENSE-CC-BY-SA-4.0.txt",
    "Uninstall.exe"
)
foreach ($f in $RequiredFiles) {
    $fp = Join-Path $InstallDir $f
    if (-not (Test-Path $fp)) {
        throw "Missing installed file: $fp"
    }
}

$reg = Get-ItemProperty -Path $UninstallKey
if ($reg.DisplayName -ne $ExpectedDisplayName) {
    throw "Unexpected DisplayName: '$($reg.DisplayName)' (expected '$ExpectedDisplayName')"
}
if ($reg.DisplayVersion -ne $Version) {
    throw "Unexpected DisplayVersion: '$($reg.DisplayVersion)' (expected '$Version')"
}

$actualLinks = @(Get-ChildItem -Path $StartMenuDir -Filter "*.lnk" | Select-Object -ExpandProperty Name | Sort-Object)
if (($actualLinks -join "|") -ne ($ExpectedLinks -join "|")) {
    throw "Unexpected Start Menu shortcuts: $($actualLinks -join ', ') (expected $($ExpectedLinks -join ', '))"
}

Push-Location $WinRoot
try {
    $env:YAIME_VERIFY_INSTALLED_TSF = "1"
    cargo test --locked -p yaime-tsf --test com_tsf_smoke test_installed_tsf_profile_readback -- --exact --nocapture
    if ($LASTEXITCODE -ne 0) {
        throw "TSF profile description readback verification failed"
    }
} finally {
    Remove-Item Env:YAIME_VERIFY_INSTALLED_TSF -ErrorAction SilentlyContinue
    Pop-Location
}

Write-Host "==> Step C: Verify /S /UPDATE while yaime_tsf.dll is loaded via LoadLibraryW + stale garbled .lnk cleanup"
$GarbledLink = Join-Path $StartMenuDir "YAIME è¨­å®š.lnk"
Set-Content -Path $GarbledLink -Value "stale" -Encoding UTF8

$DllToLock = Join-Path $InstallDir "yaime_tsf.dll"
$LockerCode = @"
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class WinDllLock {
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern IntPtr LoadLibraryW(string lpLibFileName);
}
'@
`$h = [WinDllLock]::LoadLibraryW('$($DllToLock.Replace("'", "''"))')
if (`$h -eq [IntPtr]::Zero) {
    throw "Failed to LoadLibraryW($DllToLock)"
}
Write-Output "LOCKED"
[Console]::In.ReadLine() | Out-Null
"@

$LockerScript = [System.IO.Path]::GetTempFileName() + ".ps1"
Set-Content -Path $LockerScript -Value $LockerCode -Encoding UTF8
$psi = [System.Diagnostics.ProcessStartInfo]::new("pwsh", "-NoProfile -File `"$LockerScript`"")
$psi.RedirectStandardInput = $true
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.UseShellExecute = $false
$lockerProc = [System.Diagnostics.Process]::Start($psi)
try {
    $readyLine = $lockerProc.StandardOutput.ReadLine()
    if ($readyLine -ne "LOCKED") {
        $errOut = $lockerProc.StandardError.ReadToEnd()
        throw "Locker process did not confirm LoadLibraryW lock (got '$readyLine', err='$errOut')"
    }

    $pUpdate = Start-Process -FilePath $InstallerPath -ArgumentList "/S /UPDATE" -Wait -PassThru
    if ($pUpdate.ExitCode -ne 0) {
        throw "Silent /UPDATE over locked DLL failed with exit code $($pUpdate.ExitCode)"
    }
} finally {
    try {
        $lockerProc.StandardInput.WriteLine("UNLOCK")
        $lockerProc.StandardInput.Flush()
        if (-not $lockerProc.WaitForExit(5000)) {
            $lockerProc.Kill()
        }
    } catch {
        try { $lockerProc.Kill() } catch {}
    }
    $lockerProc.Dispose()
    Remove-Item -Force $LockerScript -ErrorAction SilentlyContinue
}

if (Test-Path $GarbledLink) {
    throw "Stale garbled shortcut was not cleaned up by /UPDATE: $GarbledLink"
}
$postUpdateLinks = @(Get-ChildItem -Path $StartMenuDir -Filter "*.lnk" | Select-Object -ExpandProperty Name | Sort-Object)
if (($postUpdateLinks -join "|") -ne ($ExpectedLinks -join "|")) {
    throw "Unexpected Start Menu shortcuts after /UPDATE: $($postUpdateLinks -join ', ')"
}
$regAfter = Get-ItemProperty -Path $UninstallKey
if ($regAfter.DisplayName -ne $ExpectedDisplayName) {
    throw "DisplayName drifted after /UPDATE: '$($regAfter.DisplayName)'"
}

Write-Host "==> Step D: Silent uninstall (Uninstall.exe /S _?=$InstallDir)"
$Uninstaller = Join-Path $InstallDir "Uninstall.exe"
$pUninstall = Start-Process -FilePath $Uninstaller -ArgumentList "/S _?=$InstallDir" -Wait -PassThru
if ($pUninstall.ExitCode -ne 0) {
    throw "Silent uninstall failed with exit code $($pUninstall.ExitCode)"
}

if (Test-Path $UninstallKey) {
    throw "Uninstall registry key still present after uninstall: $UninstallKey"
}
if (Test-Path $StartMenuDir) {
    $leftover = @(Get-ChildItem -Path $StartMenuDir -Filter "*.lnk" -ErrorAction SilentlyContinue)
    if ($leftover.Count -gt 0) {
        throw "Start Menu shortcuts still present after uninstall: $($leftover.Name -join ', ')"
    }
}
if (Test-Path (Join-Path $InstallDir "yaime_tsf.dll")) {
    throw "yaime_tsf.dll still present after uninstall"
}
Remove-Item -Recurse -Force $InstallDir -ErrorAction SilentlyContinue

Write-Host "OK: Windows install, DisplayName, Start Menu links, TSF profile readback, locked /UPDATE, and uninstall all verified."
