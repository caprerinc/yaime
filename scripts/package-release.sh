#!/bin/sh
# Packages a built YAIME.app bundle into a macOS installer .pkg, distributable .dmg,
# SHA256SUMS.txt, and /updates/macos/latest.json metadata.
#
# Usage:
#   ./scripts/package-release.sh build/YAIME.app build/release
#
# Environment variables (optional):
#   YAIME_CODESIGN_IDENTITY    "Developer ID Application: ..." identity for .dmg & bundle check
#   YAIME_INSTALLER_IDENTITY   "Developer ID Installer: ..." identity for .pkg signing
#   YAIME_KEYCHAIN             Optional keychain path for codesign / productbuild / notarytool
#   YAIME_NOTARY_PROFILE       xcrun notarytool keychain profile name
#   YAIME_RELEASE_NOTES        Release notes included in latest.json
set -eu

app=${1:?usage: package-release.sh <YAIME.app> <output_dir>}
out_dir=${2:?usage: package-release.sh <YAIME.app> <output_dir>}

if [ ! -d "$app/Contents" ] || [ ! -x "$app/Contents/MacOS/YAIME" ]; then
  echo "FAILED: valid YAIME.app bundle not found at $app" >&2
  exit 1
fi
for required in \
  "$app/Contents/Info.plist" \
  "$app/Contents/Resources/YAIMEIcon.pdf" \
  "$app/Contents/Resources/YAIME.icns" \
  "$app/Contents/Resources/yaime.dict" \
  "$app/Contents/Resources/LICENSE" \
  "$app/Contents/Resources/NOTICE" \
  "$app/Contents/Resources/THIRD_PARTY_LICENSES.md" \
  "$app/Contents/Resources/models/ATTRIBUTION.md" \
  "$app/Contents/Resources/models/LICENSE-CC-BY-SA-4.0.txt"
do
  if [ ! -s "$required" ]; then
    echo "FAILED: required bundle resource missing or empty: $required" >&2
    exit 1
  fi
done

echo "== verify app bundle signature"
/usr/bin/codesign --verify --deep --strict "$app"
/usr/bin/plutil -lint "$app/Contents/Info.plist"

codesign_id=${YAIME_CODESIGN_IDENTITY:-}
if [ "$codesign_id" = "-" ]; then
  codesign_id=""
fi
installer_id=${YAIME_INSTALLER_IDENTITY:-}
notary_profile=${YAIME_NOTARY_PROFILE:-}
keychain_path=${YAIME_KEYCHAIN:-}

if [ -n "$codesign_id" ]; then
  info=$(/usr/bin/codesign -dvv "$app" 2>&1 || true)
  if printf '%s\n' "$info" | grep -q 'Signature=adhoc'; then
    echo "FAILED: release build must use Developer ID Application, not ad-hoc signing" >&2
    exit 1
  fi
  if ! printf '%s\n' "$info" | grep -q 'Authority=Developer ID Application:'; then
    echo "FAILED: release build requires Developer ID Application authority" >&2
    exit 1
  fi
  if ! printf '%s\n' "$info" | grep -qE 'flags=.*\b(runtime)\b'; then
    echo "FAILED: release build requires Hardened Runtime enabled" >&2
    exit 1
  fi
fi

here=$(cd "$(dirname "$0")" && pwd)
version=$(/usr/libexec/PlistBuddy -c "Print :CFBundleShortVersionString" "$app/Contents/Info.plist")
build_number=$(/usr/libexec/PlistBuddy -c "Print :CFBundleVersion" "$app/Contents/Info.plist")
pkg_version="${version}.${build_number}"

mkdir -p "$out_dir"
work=$(mktemp -d "${TMPDIR:-/tmp}/yaime-pkg.XXXXXX")
trap 'rm -rf "$work"' EXIT INT TERM

export COPYFILE_DISABLE=1

set_non_relocatable() {
  plist=$1
  if /usr/libexec/PlistBuddy -c "Print :0:BundleIsRelocatable" "$plist" >/dev/null 2>&1; then
    /usr/libexec/PlistBuddy -c "Set :0:BundleIsRelocatable false" "$plist"
  else
    /usr/libexec/PlistBuddy -c "Add :0:BundleIsRelocatable bool false" "$plist"
  fi
}

notarize_and_staple() {
  artifact=$1
  profile=$2
  echo "== notarize & staple: $(basename "$artifact")"
  if [ -n "$keychain_path" ]; then
    json_out=$(/usr/bin/xcrun notarytool submit "$artifact" --keychain-profile "$profile" --keychain "$keychain_path" --wait --output-format json)
  else
    json_out=$(/usr/bin/xcrun notarytool submit "$artifact" --keychain-profile "$profile" --wait --output-format json)
  fi
  status_and_id=$(/usr/bin/python3 -c '
import json, sys
data = json.loads(sys.argv[1])
print(data.get("status", ""))
print(data.get("id", ""))
' "$json_out")
  status=$(printf '%s\n' "$status_and_id" | /usr/bin/sed -n '1p')
  sub_id=$(printf '%s\n' "$status_and_id" | /usr/bin/sed -n '2p')
  if [ "$status" != "Accepted" ]; then
    echo "FAILED: notarytool status=$status (id=$sub_id)" >&2
    if [ -n "$sub_id" ]; then
      if [ -n "$keychain_path" ]; then
        /usr/bin/xcrun notarytool log "$sub_id" --keychain-profile "$profile" --keychain "$keychain_path" >&2 || true
      else
        /usr/bin/xcrun notarytool log "$sub_id" --keychain-profile "$profile" >&2 || true
      fi
    fi
    exit 1
  fi
  /usr/bin/xcrun stapler staple "$artifact"
  /usr/bin/xcrun stapler validate "$artifact"
}

mkdir -p "$work/root/Library/Input Methods" "$work/scripts"
/usr/bin/ditto --norsrc "$app" "$work/root/Library/Input Methods/YAIME.app"
/usr/bin/xattr -cr "$work/root"
/usr/bin/pkgbuild --analyze --root "$work/root" "$work/components.plist" >/dev/null
set_non_relocatable "$work/components.plist"

cat > "$work/scripts/postinstall" <<'POSTINSTALL'
#!/bin/sh
set -eu
dst="/Library/Input Methods/YAIME.app"
if [ -d "$dst" ]; then
  /usr/sbin/chown -R root:wheel "$dst"
  /bin/chmod -R a+rX "$dst"
fi
console_user=$(/usr/bin/stat -f '%Su' /dev/console 2>/dev/null || true)
if [ -n "$console_user" ] && [ "$console_user" != "root" ]; then
  user_home=$(/usr/bin/dscl . -read "/Users/$console_user" NFSHomeDirectory 2>/dev/null | /usr/bin/awk '{print $2}' || true)
  if [ -n "$user_home" ] && [ -d "$user_home/Library/Input Methods/YAIME.app" ]; then
    /usr/bin/logger -t yaime-pkg "WARNING: $user_home/Library/Input Methods/YAIME.app exists alongside $dst; remove the user copy to avoid version shadowing."
    echo "WARNING: $user_home/Library/Input Methods/YAIME.app が残っているため旧版が優先される場合があります。不要な場合は Uninstall-YAIME.command 等で整理してください。"
  fi
fi

# Stop existing YAIME process by exact process name (never pkill -f inside installer scripts).
/usr/bin/pkill -x YAIME >/dev/null 2>&1 || true

lsreg="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
if [ -x "$lsreg" ]; then
  "$lsreg" -f "$dst" >/dev/null 2>&1 || true
fi

if [ -n "$console_user" ] && [ "$console_user" != "root" ] && [ "$console_user" != "loginwindow" ]; then
  console_uid=$(/usr/bin/id -u "$console_user" 2>/dev/null || true)
  if [ -n "$console_uid" ]; then
    if [ -x "$lsreg" ]; then
      /bin/launchctl asuser "$console_uid" /usr/bin/sudo -u "$console_user" "$lsreg" -f "$dst" >/dev/null 2>&1 || true
    fi
    if [ -x "$dst/Contents/MacOS/YAIME" ]; then
      /bin/launchctl asuser "$console_uid" /usr/bin/sudo -u "$console_user" "$dst/Contents/MacOS/YAIME" --register-input-source >/dev/null 2>&1 || true
    fi
    # Bounce TextInputMenuAgent so macOS reloads the upgraded input source without requiring logout.
    /bin/launchctl asuser "$console_uid" /usr/bin/killall TextInputMenuAgent >/dev/null 2>&1 || true
  fi
fi
exit 0
POSTINSTALL
chmod 755 "$work/scripts/postinstall"

/usr/bin/pkgbuild \
  --root "$work/root" \
  --component-plist "$work/components.plist" \
  --scripts "$work/scripts" \
  --identifier "dev.yaime.inputmethod.YAIME.pkg" \
  --version "$pkg_version" \
  --install-location "/" \
  "$work/YAIME-Component.pkg" >/dev/null

cat > "$work/distribution.xml" <<DIST
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
  <title>YAIME</title>
  <options customize="never" require-scripts="false" hostArchitectures="arm64"/>
  <allowed-os-versions>
    <os-version min="14.0"/>
  </allowed-os-versions>
  <domains enable_anywhere="false" enable_currentUserHome="false" enable_localSystem="true"/>
  <choices-outline>
    <line choice="ime"/>
  </choices-outline>
  <choice id="ime" title="YAIME（日英自動・逐次変換 IME）">
    <pkg-ref id="dev.yaime.inputmethod.YAIME.pkg"/>
  </choice>
  <pkg-ref id="dev.yaime.inputmethod.YAIME.pkg" version="${pkg_version}" onConclusion="none">YAIME-Component.pkg</pkg-ref>
</installer-gui-script>
DIST

pkg_name="YAIME-${version}-${build_number}-arm64.pkg"
app_zip_name="YAIME-${version}-${build_number}-arm64.app.zip"
out_pkg="$out_dir/$pkg_name"
out_app_zip="$out_dir/$app_zip_name"
rm -f "$out_pkg" "$out_app_zip"
pkg_signed=0
pkg_notarized=0

echo "== build app bundle zip (for passwordless user-domain updates): $out_app_zip"
/usr/bin/ditto -c -k --sequesterRsrc --keepParent "$app" "$out_app_zip"

if [ -n "$installer_id" ]; then
  echo "== sign installer .pkg: $out_pkg"
  if [ -n "$keychain_path" ]; then
    /usr/bin/productbuild \
      --distribution "$work/distribution.xml" \
      --package-path "$work" \
      --keychain "$keychain_path" \
      --sign "$installer_id" \
      --timestamp \
      "$out_pkg"
  else
    /usr/bin/productbuild \
      --distribution "$work/distribution.xml" \
      --package-path "$work" \
      --sign "$installer_id" \
      --timestamp \
      "$out_pkg"
  fi
  /usr/sbin/pkgutil --check-signature "$out_pkg"
  pkg_signed=1
  if [ -n "$notary_profile" ]; then
    notarize_and_staple "$out_pkg" "$notary_profile"
    pkg_notarized=1
  fi
else
  echo "== build unsigned dry-run .pkg: $out_pkg"
  /usr/bin/productbuild \
    --distribution "$work/distribution.xml" \
    --package-path "$work" \
    "$out_pkg"
fi

echo "== verify .pkg contents"
/usr/sbin/pkgutil --expand "$out_pkg" "$work/expanded"
/usr/bin/lsbom -s "$work/expanded/YAIME-Component.pkg/Bom" | grep -qE '^(\./)?Library/Input Methods/YAIME\.app/Contents/MacOS/YAIME$'
/usr/bin/lsbom -s "$work/expanded/YAIME-Component.pkg/Bom" | grep -qE '^(\./)?Library/Input Methods/YAIME\.app/Contents/Resources/yaime\.dict$'
/usr/bin/lsbom -s "$work/expanded/YAIME-Component.pkg/Bom" | grep -qE '^(\./)?Library/Input Methods/YAIME\.app/Contents/Resources/NOTICE$'
/usr/bin/lsbom -s "$work/expanded/YAIME-Component.pkg/Bom" | grep -qE '^(\./)?Library/Input Methods/YAIME\.app/Contents/Resources/THIRD_PARTY_LICENSES\.md$'

cp "$here/uninstall-yaime.sh" "$out_dir/Uninstall-YAIME.command"
chmod 755 "$out_dir/Uninstall-YAIME.command"
cp "$app/Contents/Resources/NOTICE" "$out_dir/NOTICE"
cp "$app/Contents/Resources/THIRD_PARTY_LICENSES.md" "$out_dir/THIRD_PARTY_LICENSES.md"

echo "== build distributable .dmg"
dmg_stage="$work/dmg-stage"
mkdir -p "$dmg_stage"
cp "$out_dir/Uninstall-YAIME.command" "$dmg_stage/Uninstall-YAIME.command"
cp "$app/Contents/Resources/NOTICE" "$dmg_stage/NOTICE"
cp "$app/Contents/Resources/THIRD_PARTY_LICENSES.md" "$dmg_stage/THIRD_PARTY_LICENSES.md"

if [ "$pkg_signed" -eq 1 ]; then
  cp "$out_pkg" "$dmg_stage/$pkg_name"
  cat > "$dmg_stage/README-Install.txt" <<README
YAIME for macOS v${version} (${build_number})
======================================

インストール手順:
  1. ${pkg_name} をダブルクリックしてインストールします。
     (/Library/Input Methods/YAIME.app に配置されます)
  2. 初回のみ macOS からログアウト -> 再ログイン後、
     システム設定 > キーボード > 入力ソース から「YAIME（日英自動）」を追加してください。

アンインストール手順:
  Uninstall-YAIME.command を実行します（ユーザー辞書・設定は既定で保持されます）。
README
elif [ -n "$codesign_id" ]; then
  # Signed .dmg with signed YAIME.app directly (never wrap an unsigned .pkg inside a signed .dmg)
  /usr/bin/ditto --norsrc "$app" "$dmg_stage/YAIME.app"
  cat > "$dmg_stage/Install-YAIME.command" <<'INSTALLER'
#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
dst_dir="$HOME/Library/Input Methods"
dst_app="$dst_dir/YAIME.app"
/bin/mkdir -p "$dst_dir"
/usr/bin/killall YAIME >/dev/null 2>&1 || true
/bin/rm -rf "$dst_app"
/usr/bin/ditto "$here/YAIME.app" "$dst_app"
/usr/bin/killall YAIME >/dev/null 2>&1 || true
echo "Installed YAIME.app to $dst_app"
echo "初回のみログアウト -> 再ログイン後、システム設定 > キーボード > 入力ソース から「YAIME（日英自動）」を追加してください。"
INSTALLER
  chmod 755 "$dmg_stage/Install-YAIME.command"
  cat > "$dmg_stage/README-Install.txt" <<README
YAIME for macOS v${version} (${build_number})
======================================

インストール手順:
  1. Install-YAIME.command を実行する（または YAIME.app を ~/Library/Input Methods/ にコピーします）。
  2. 初回のみ macOS からログアウト -> 再ログイン後、
     システム設定 > キーボード > 入力ソース から「YAIME（日英自動）」を追加してください。

アンインストール手順:
  Uninstall-YAIME.command を実行します（ユーザー辞書・設定は既定で保持されます）。
README
else
  cp "$out_pkg" "$dmg_stage/$pkg_name"
  cat > "$dmg_stage/README-Install.txt" <<README
YAIME for macOS v${version} (${build_number}) [Dry-Run Unsigned]
==============================================================

開発ビルド用（未署名ドライラン）です。
1. ${pkg_name} でインストール、または make reload で開発版をインストールできます。
2. Uninstall-YAIME.command で削除できます。
README
fi

dmg_name="YAIME-${version}-${build_number}-arm64.dmg"
out_dmg="$out_dir/$dmg_name"
rm -f "$out_dmg"
/usr/bin/hdiutil create \
  -volname "YAIME ${version}" \
  -srcfolder "$dmg_stage" \
  -ov \
  -format UDZO \
  "$out_dmg" >/dev/null
/usr/bin/hdiutil verify "$out_dmg" >/dev/null

dmg_notarized=0
if [ -n "$codesign_id" ]; then
  echo "== sign distributable .dmg: $out_dmg"
  if [ -n "$keychain_path" ]; then
    /usr/bin/codesign --force --keychain "$keychain_path" --sign "$codesign_id" --timestamp "$out_dmg"
  else
    /usr/bin/codesign --force --sign "$codesign_id" --timestamp "$out_dmg"
  fi
  /usr/bin/codesign --verify --strict "$out_dmg"
  if [ -n "$notary_profile" ]; then
    notarize_and_staple "$out_dmg" "$notary_profile"
    dmg_notarized=1
  fi
fi

(
  cd "$out_dir"
  if [ "$pkg_signed" -eq 1 ]; then
    /usr/bin/shasum -a 256 "$dmg_name" "$pkg_name" "$app_zip_name" > SHA256SUMS.txt
  else
    /usr/bin/shasum -a 256 "$dmg_name" "$app_zip_name" > SHA256SUMS.txt
  fi
)

dmg_sha=$(/usr/bin/shasum -a 256 "$out_dmg" | awk '{print $1}')
pkg_sha=$(/usr/bin/shasum -a 256 "$out_pkg" | awk '{print $1}')
app_zip_sha=$(/usr/bin/shasum -a 256 "$out_app_zip" | awk '{print $1}')
app_zip_bytes=$(/usr/bin/stat -f '%z' "$out_app_zip")
pkg_bytes=$(/usr/bin/stat -f '%z' "$out_pkg")
all_notarized=0
if [ "$pkg_signed" -eq 1 ]; then
  if [ "$pkg_notarized" -eq 1 ] && [ "$dmg_notarized" -eq 1 ]; then
    all_notarized=1
  fi
elif [ "$dmg_notarized" -eq 1 ]; then
  all_notarized=1
fi

OUT_DIR="$out_dir" \
VERSION="$version" \
BUILD_NUMBER="$build_number" \
DMG_NAME="$dmg_name" \
PKG_NAME="$pkg_name" \
APP_ZIP_NAME="$app_zip_name" \
DMG_SHA="$dmg_sha" \
PKG_SHA="$pkg_sha" \
APP_ZIP_SHA="$app_zip_sha" \
PKG_BYTES="$pkg_bytes" \
APP_ZIP_BYTES="$app_zip_bytes" \
PKG_SIGNED="$pkg_signed" \
NOTARIZED="$all_notarized" \
RELEASE_NOTES="${YAIME_RELEASE_NOTES:-YAIME v${version}: 日英モードレス逐次変換・誤字補正・文脈最適化・OTA辞書配信}" \
/usr/bin/python3 - <<'PY'
import datetime, json, os, time
from pathlib import Path

out_dir = Path(os.environ["OUT_DIR"])
ver = os.environ["VERSION"]
build = int(os.environ["BUILD_NUMBER"])
dmg_name = os.environ["DMG_NAME"]
pkg_name = os.environ["PKG_NAME"]
app_zip_name = os.environ["APP_ZIP_NAME"]
dmg_sha = os.environ["DMG_SHA"]
pkg_sha = os.environ["PKG_SHA"]
app_zip_sha = os.environ["APP_ZIP_SHA"]
pkg_bytes = int(os.environ["PKG_BYTES"])
app_zip_bytes = int(os.environ["APP_ZIP_BYTES"])
pkg_signed = os.environ["PKG_SIGNED"] == "1"
notarized = os.environ["NOTARIZED"] == "1"

now_dt = datetime.datetime.now(datetime.timezone.utc)
now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
exp_iso = (now_dt + datetime.timedelta(days=90)).strftime("%Y-%m-%dT%H:%M:%SZ")
base_dl = "https://yaime.caprer.co.jp/downloads/macos"
dmg_url = f"{base_dl}/{dmg_name}"
pkg_url = f"{base_dl}/{pkg_name}" if pkg_signed else None
app_zip_url = f"{base_dl}/{app_zip_name}"

artifacts = {
    "app_zip": {
        "url": f"/downloads/macos/{app_zip_name}",
        "sha256": app_zip_sha,
        "bytes": app_zip_bytes,
    }
}
if pkg_signed:
    artifacts["pkg"] = {
        "url": f"/downloads/macos/{pkg_name}",
        "sha256": pkg_sha,
        "bytes": pkg_bytes,
    }

payload = {
    "schema_version": 2,
    "kind": "app-update",
    "platform": "macos",
    "seq": int(time.time()),
    "generated_at": now_iso,
    "expires_at": exp_iso,
    "version": ver,
    "build": build,
    "min_os": "14.0",
    "requires_relogin": False,
    "artifacts": artifacts,
    "download_url": pkg_url if pkg_url else dmg_url,
    "dmg_url": dmg_url,
    "pkg_url": pkg_url,
    "sha256": pkg_sha if pkg_signed else dmg_sha,
    "dmg_sha256": dmg_sha,
    "pkg_sha256": pkg_sha if pkg_signed else None,
    "notarized": notarized,
    "release_notes": os.environ["RELEASE_NOTES"],
    "published_at": now_iso,
}
(out_dir / "latest.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY

if [ -n "${YAIME_APP_UPDATE_SIGNING_PRIVATE_KEY:-}" ]; then
  echo "== sign macOS v2 app-update manifest"
  mkdir -p "$out_dir/updates-sigs"
  node "$here/sign-app-manifest.mjs" \
    --manifest "$out_dir/latest.json" \
    --out-manifest "$out_dir/latest.json" \
    --out-sig-dir "$out_dir/updates-sigs" \
    --platform macos \
    --version "$version" \
    --build "$build_number" \
    --require-signature
fi

echo "OK: packaged $out_dmg + $out_pkg + $out_app_zip + $out_dir/latest.json + $out_dir/SHA256SUMS.txt"
