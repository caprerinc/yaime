Unicode True
!include "MUI2.nsh"
!include "x64.nsh"
!include "FileFunc.nsh"
!include "LogicLib.nsh"

!ifndef YAIME_VERSION
  !define YAIME_VERSION "0.7.2"
!endif
!ifndef STAGE_DIR
  !define STAGE_DIR "build\win-stage"
!endif
!ifndef OUT_FILE
  !define OUT_FILE "build\win-release\YAIME-${YAIME_VERSION}-x64-setup.exe"
!endif

Name "YAIME"
OutFile "${OUT_FILE}"
InstallDir "$PROGRAMFILES64\YAIME"
InstallDirRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YAIME" "InstallLocation"
RequestExecutionLevel admin
SetCompressor /SOLID lzma
AllowSkipFiles off
ShowInstDetails show
ShowUninstDetails show

Var IsUpdateMode
Var UseSafeReplace
Var BackupSuffix

!define MUI_ABORTWARNING
!define MUI_ICON "${STAGE_DIR}\yaime.ico"
!define MUI_UNICON "${STAGE_DIR}\yaime.ico"
!define MUI_FINISHPAGE_RUN "$INSTDIR\yaime-settings.exe"
!define MUI_FINISHPAGE_RUN_PARAMETERS "--tray"
!define MUI_FINISHPAGE_RUN_TEXT "YAIME 設定・辞書常駐マネージャを起動する"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "${STAGE_DIR}\LICENSE"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "Japanese"
!insertmacro MUI_LANGUAGE "English"

VIProductVersion "${YAIME_VERSION}.0"
VIAddVersionKey /LANG=${LANG_JAPANESE} "ProductName" "YAIME"
VIAddVersionKey /LANG=${LANG_JAPANESE} "CompanyName" "Caprer Inc."
VIAddVersionKey /LANG=${LANG_JAPANESE} "FileDescription" "YAIME 日本語・英語自動切り替え IME セットアップ"
VIAddVersionKey /LANG=${LANG_JAPANESE} "FileVersion" "${YAIME_VERSION}.0"
VIAddVersionKey /LANG=${LANG_JAPANESE} "ProductVersion" "${YAIME_VERSION}.0"
VIAddVersionKey /LANG=${LANG_JAPANESE} "LegalCopyright" "Copyright 2026 Caprer Inc. Licensed under Apache-2.0"

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_OK|MB_ICONSTOP "YAIME は 64-bit (x64) Windows 10 / 11 のみ対応しています。"
    Abort
  ${EndIf}
  SetRegView 64
  StrCpy $IsUpdateMode "0"
  ${GetParameters} $0
  ClearErrors
  ${GetOptions} $0 "/UPDATE" $1
  ${IfNot} ${Errors}
    StrCpy $IsUpdateMode "1"
    ; Lock update target to the previously recorded HKLM InstallLocation when present.
    ReadRegStr $2 HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YAIME" "InstallLocation"
    ${If} $2 != ""
      StrCpy $INSTDIR $2
    ${EndIf}
  ${EndIf}
FunctionEnd

Function un.onInit
  SetRegView 64
FunctionEnd

Section "YAIME Core & Windows TSF" SecCore
  SectionIn RO
  SetRegView 64

  ; Best-effort cleanup of stale .old files from prior in-place updates
  Delete "$INSTDIR\*.old"

  StrCpy $UseSafeReplace "$IsUpdateMode"
  ${If} ${FileExists} "$INSTDIR\yaime_tsf.dll"
    StrCpy $UseSafeReplace "1"
  ${EndIf}

  ${If} $UseSafeReplace == "1"
    ; Transactional in-place upgrade/reinstall: never taskkill settings and never call regsvr32 /u.
    System::Call 'kernel32::GetTickCount() i .r3'
    StrCpy $BackupSuffix "${YAIME_VERSION}.$3.old"
    RMDir /r "$INSTDIR\.staging-${YAIME_VERSION}"
    ClearErrors
    SetOutPath "$INSTDIR\.staging-${YAIME_VERSION}"
    File "${STAGE_DIR}\yaime_tsf.dll"
    File "${STAGE_DIR}\yaime-settings.exe"
    File "${STAGE_DIR}\yaime.dict"
    File "${STAGE_DIR}\yaime.ico"
    File "${STAGE_DIR}\LICENSE"
    File "${STAGE_DIR}\NOTICE"
    File "${STAGE_DIR}\THIRD_PARTY_LICENSES.md"
    File "${STAGE_DIR}\ATTRIBUTION.md"
    File "${STAGE_DIR}\LICENSE-CC-BY-SA-4.0.txt"
    ${If} ${Errors}
      RMDir /r "$INSTDIR\.staging-${YAIME_VERSION}"
      SetErrorLevel 1
      Abort "ステージング展開に失敗しました。"
    ${EndIf}

    ; Rename existing (possibly in-use/mmapped) files to .old on the same volume
    ClearErrors
    IfFileExists "$INSTDIR\yaime_tsf.dll" 0 +2
      Rename "$INSTDIR\yaime_tsf.dll" "$INSTDIR\yaime_tsf.dll.$BackupSuffix"
    IfFileExists "$INSTDIR\yaime-settings.exe" 0 +2
      Rename "$INSTDIR\yaime-settings.exe" "$INSTDIR\yaime-settings.exe.$BackupSuffix"
    IfFileExists "$INSTDIR\yaime.dict" 0 +2
      Rename "$INSTDIR\yaime.dict" "$INSTDIR\yaime.dict.$BackupSuffix"
    IfFileExists "$INSTDIR\yaime.ico" 0 +2
      Rename "$INSTDIR\yaime.ico" "$INSTDIR\yaime.ico.$BackupSuffix"
    IfFileExists "$INSTDIR\LICENSE" 0 +2
      Rename "$INSTDIR\LICENSE" "$INSTDIR\LICENSE.$BackupSuffix"
    IfFileExists "$INSTDIR\NOTICE" 0 +2
      Rename "$INSTDIR\NOTICE" "$INSTDIR\NOTICE.$BackupSuffix"
    IfFileExists "$INSTDIR\THIRD_PARTY_LICENSES.md" 0 +2
      Rename "$INSTDIR\THIRD_PARTY_LICENSES.md" "$INSTDIR\THIRD_PARTY_LICENSES.md.$BackupSuffix"
    IfFileExists "$INSTDIR\ATTRIBUTION.md" 0 +2
      Rename "$INSTDIR\ATTRIBUTION.md" "$INSTDIR\ATTRIBUTION.md.$BackupSuffix"
    IfFileExists "$INSTDIR\LICENSE-CC-BY-SA-4.0.txt" 0 +2
      Rename "$INSTDIR\LICENSE-CC-BY-SA-4.0.txt" "$INSTDIR\LICENSE-CC-BY-SA-4.0.txt.$BackupSuffix"
    ${If} ${Errors}
      Goto rollback_update
    ${EndIf}

    ClearErrors
    Rename "$INSTDIR\.staging-${YAIME_VERSION}\yaime_tsf.dll" "$INSTDIR\yaime_tsf.dll"
    Rename "$INSTDIR\.staging-${YAIME_VERSION}\yaime-settings.exe" "$INSTDIR\yaime-settings.exe"
    Rename "$INSTDIR\.staging-${YAIME_VERSION}\yaime.dict" "$INSTDIR\yaime.dict"
    Rename "$INSTDIR\.staging-${YAIME_VERSION}\yaime.ico" "$INSTDIR\yaime.ico"
    Rename "$INSTDIR\.staging-${YAIME_VERSION}\LICENSE" "$INSTDIR\LICENSE"
    Rename "$INSTDIR\.staging-${YAIME_VERSION}\NOTICE" "$INSTDIR\NOTICE"
    Rename "$INSTDIR\.staging-${YAIME_VERSION}\THIRD_PARTY_LICENSES.md" "$INSTDIR\THIRD_PARTY_LICENSES.md"
    Rename "$INSTDIR\.staging-${YAIME_VERSION}\ATTRIBUTION.md" "$INSTDIR\ATTRIBUTION.md"
    Rename "$INSTDIR\.staging-${YAIME_VERSION}\LICENSE-CC-BY-SA-4.0.txt" "$INSTDIR\LICENSE-CC-BY-SA-4.0.txt"
    ${If} ${Errors}
      Goto rollback_update
    ${EndIf}

    ExecWait '"$SYSDIR\regsvr32.exe" /s "$INSTDIR\yaime_tsf.dll"' $0
    ${If} $0 != 0
      DetailPrint "regsvr32 failed with code $0, rolling back"
      Goto rollback_update
    ${EndIf}

    ; Schedule reboot-time cleanup for any locked .old backups
    Delete /REBOOTOK "$INSTDIR\yaime_tsf.dll.$BackupSuffix"
    Delete /REBOOTOK "$INSTDIR\yaime-settings.exe.$BackupSuffix"
    Delete /REBOOTOK "$INSTDIR\yaime.dict.$BackupSuffix"
    Delete /REBOOTOK "$INSTDIR\yaime.ico.$BackupSuffix"
    Delete /REBOOTOK "$INSTDIR\LICENSE.$BackupSuffix"
    Delete /REBOOTOK "$INSTDIR\NOTICE.$BackupSuffix"
    Delete /REBOOTOK "$INSTDIR\THIRD_PARTY_LICENSES.md.$BackupSuffix"
    Delete /REBOOTOK "$INSTDIR\ATTRIBUTION.md.$BackupSuffix"
    Delete /REBOOTOK "$INSTDIR\LICENSE-CC-BY-SA-4.0.txt.$BackupSuffix"
    RMDir /r "$INSTDIR\.staging-${YAIME_VERSION}"
    Goto write_metadata

  rollback_update:
    ; Restore original files before aborting with non-zero exit status
    IfFileExists "$INSTDIR\yaime_tsf.dll.$BackupSuffix" 0 +3
      Delete /REBOOTOK "$INSTDIR\yaime_tsf.dll"
      Rename "$INSTDIR\yaime_tsf.dll.$BackupSuffix" "$INSTDIR\yaime_tsf.dll"
    IfFileExists "$INSTDIR\yaime-settings.exe.$BackupSuffix" 0 +3
      Delete /REBOOTOK "$INSTDIR\yaime-settings.exe"
      Rename "$INSTDIR\yaime-settings.exe.$BackupSuffix" "$INSTDIR\yaime-settings.exe"
    IfFileExists "$INSTDIR\yaime.dict.$BackupSuffix" 0 +3
      Delete /REBOOTOK "$INSTDIR\yaime.dict"
      Rename "$INSTDIR\yaime.dict.$BackupSuffix" "$INSTDIR\yaime.dict"
    IfFileExists "$INSTDIR\yaime.ico.$BackupSuffix" 0 +3
      Delete "$INSTDIR\yaime.ico"
      Rename "$INSTDIR\yaime.ico.$BackupSuffix" "$INSTDIR\yaime.ico"
    IfFileExists "$INSTDIR\LICENSE.$BackupSuffix" 0 +3
      Delete "$INSTDIR\LICENSE"
      Rename "$INSTDIR\LICENSE.$BackupSuffix" "$INSTDIR\LICENSE"
    IfFileExists "$INSTDIR\NOTICE.$BackupSuffix" 0 +3
      Delete "$INSTDIR\NOTICE"
      Rename "$INSTDIR\NOTICE.$BackupSuffix" "$INSTDIR\NOTICE"
    IfFileExists "$INSTDIR\THIRD_PARTY_LICENSES.md.$BackupSuffix" 0 +3
      Delete "$INSTDIR\THIRD_PARTY_LICENSES.md"
      Rename "$INSTDIR\THIRD_PARTY_LICENSES.md.$BackupSuffix" "$INSTDIR\THIRD_PARTY_LICENSES.md"
    IfFileExists "$INSTDIR\ATTRIBUTION.md.$BackupSuffix" 0 +3
      Delete "$INSTDIR\ATTRIBUTION.md"
      Rename "$INSTDIR\ATTRIBUTION.md.$BackupSuffix" "$INSTDIR\ATTRIBUTION.md"
    IfFileExists "$INSTDIR\LICENSE-CC-BY-SA-4.0.txt.$BackupSuffix" 0 +3
      Delete "$INSTDIR\LICENSE-CC-BY-SA-4.0.txt"
      Rename "$INSTDIR\LICENSE-CC-BY-SA-4.0.txt.$BackupSuffix" "$INSTDIR\LICENSE-CC-BY-SA-4.0.txt"
    RMDir /r "$INSTDIR\.staging-${YAIME_VERSION}"
    SetErrorLevel 1
    Abort "更新に失敗したため旧バージョンにロールバックしました。"
  ${Else}
    ; Fresh install path (do NOT call regsvr32 /u on existing installations; /s is idempotent)
    SetOutPath "$INSTDIR"
    ClearErrors
    File "${STAGE_DIR}\yaime_tsf.dll"
    File "${STAGE_DIR}\yaime-settings.exe"
    File "${STAGE_DIR}\yaime.dict"
    File "${STAGE_DIR}\yaime.ico"
    File "${STAGE_DIR}\LICENSE"
    File "${STAGE_DIR}\NOTICE"
    File "${STAGE_DIR}\THIRD_PARTY_LICENSES.md"
    File "${STAGE_DIR}\ATTRIBUTION.md"
    File "${STAGE_DIR}\LICENSE-CC-BY-SA-4.0.txt"
    ${If} ${Errors}
      SetErrorLevel 1
      Abort "ファイルの展開に失敗しました。"
    ${EndIf}

    ExecWait '"$SYSDIR\regsvr32.exe" /s "$INSTDIR\yaime_tsf.dll"' $0
    ${If} $0 != 0
      DetailPrint "regsvr32 exited with code $0"
      SetErrorLevel 1
      Abort "YAIME TSF DLL の登録に失敗しました。"
    ${EndIf}
  ${EndIf}

  write_metadata:
    ; Start Menu & Add/Remove Programs (always refresh to clean up stale/garbled shortcuts and DisplayName)
    CreateDirectory "$SMPROGRAMS\YAIME"
    Delete "$SMPROGRAMS\YAIME\*.lnk"
    CreateShortCut "$SMPROGRAMS\YAIME\YAIME 設定.lnk" "$INSTDIR\yaime-settings.exe" "" "$INSTDIR\yaime.ico" 0
    CreateShortCut "$SMPROGRAMS\YAIME\アンインストール.lnk" "$INSTDIR\Uninstall.exe" "" "$INSTDIR\yaime.ico" 0

    WriteUninstaller "$INSTDIR\Uninstall.exe"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YAIME" "DisplayName" "YAIME — 日英自動切り替え IME"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YAIME" "DisplayVersion" "${YAIME_VERSION}"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YAIME" "Publisher" "Caprer Inc."
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YAIME" "DisplayIcon" "$INSTDIR\yaime.ico"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YAIME" "InstallLocation" "$INSTDIR"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YAIME" "URLInfoAbout" "https://yaime.caprer.co.jp/"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YAIME" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    WriteRegDWORD HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YAIME" "NoModify" 1
    WriteRegDWORD HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YAIME" "NoRepair" 1
SectionEnd

Section "Uninstall"
  SetRegView 64
  nsExec::Exec '"$SYSDIR\taskkill.exe" /IM yaime-settings.exe /F'

  IfFileExists "$INSTDIR\yaime_tsf.dll" 0 +2
    ExecWait '"$SYSDIR\regsvr32.exe" /u /s "$INSTDIR\yaime_tsf.dll"'

  DeleteRegValue HKCU "Software\Microsoft\Windows\CurrentVersion\Run" "YAIME"
  DeleteRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YAIME"

  Delete "$SMPROGRAMS\YAIME\*.lnk"
  RMDir "$SMPROGRAMS\YAIME"

  Delete /REBOOTOK "$INSTDIR\*.old"
  Delete /REBOOTOK "$INSTDIR\yaime_tsf.dll"
  Delete /REBOOTOK "$INSTDIR\yaime-settings.exe"
  Delete /REBOOTOK "$INSTDIR\yaime.dict"
  Delete "$INSTDIR\yaime.ico"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\NOTICE"
  Delete "$INSTDIR\THIRD_PARTY_LICENSES.md"
  Delete "$INSTDIR\ATTRIBUTION.md"
  Delete "$INSTDIR\LICENSE-CC-BY-SA-4.0.txt"
  Delete /REBOOTOK "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd
