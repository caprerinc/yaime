#!/bin/sh
# Removes YAIME.app from /Library/Input Methods and ~/Library/Input Methods
# and stops any running YAIME input method process.
#
# User dictionary, learning data, and preferences under ~/Library/Application Support/YAIME
# are preserved by default so reinstalling keeps your data. Pass --purge-user-data to erase them.
#
# Flags:
#   --purge-user-data   Also delete ~/Library/Application Support/YAIME and plist preferences
#   --yes, -y           Skip confirmation prompt
set -eu

purge_user_data=0
assume_yes=0
for arg in "$@"; do
  case "$arg" in
    --purge-user-data) purge_user_data=1 ;;
    --yes|-y) assume_yes=1 ;;
    --help|-h)
      echo "Usage: $0 [--purge-user-data] [--yes]"
      exit 0
      ;;
    *)
      echo "Usage: $0 [--purge-user-data] [--yes]" >&2
      exit 2
      ;;
  esac
done

sys_app="/Library/Input Methods/YAIME.app"
user_app="$HOME/Library/Input Methods/YAIME.app"
support_dir="$HOME/Library/Application Support/YAIME"
plist_file="$HOME/Library/Preferences/dev.yaime.inputmethod.YAIME.plist"

if [ "$assume_yes" != "1" ]; then
  echo "This will remove YAIME.app from Input Methods."
  if [ "$purge_user_data" = "1" ]; then
    echo "WARNING: --purge-user-data will delete saved user dictionaries, learning data, and settings."
  else
    echo "Your user dictionaries and learning data under $support_dir will be preserved."
  fi
  printf "Continue? [y/N] "
  read -r reply || exit 1
  case "$reply" in
    y|Y|yes|YES) ;;
    *)
      echo "Cancelled."
      exit 1
      ;;
  esac
fi

run_priv() {
  if [ "$(id -u)" -eq 0 ]; then
    "$@"
  else
    sudo "$@"
  fi
}

/usr/bin/killall YAIME >/dev/null 2>&1 || true

if [ -e "$user_app" ]; then
  /bin/rm -rf "$user_app"
  echo "Removed $user_app"
fi

if [ -e "$sys_app" ]; then
  run_priv /bin/rm -rf "$sys_app"
  echo "Removed $sys_app"
fi

if /usr/sbin/pkgutil --pkg-info dev.yaime.inputmethod.YAIME.pkg >/dev/null 2>&1; then
  run_priv /usr/sbin/pkgutil --forget dev.yaime.inputmethod.YAIME.pkg >/dev/null
  echo "Forgot installer receipt dev.yaime.inputmethod.YAIME.pkg"
fi

if [ "$purge_user_data" = "1" ]; then
  /bin/rm -rf "$support_dir" "$plist_file"
  echo "Removed user data under $support_dir"
else
  echo "Preserved user dictionary and settings under $support_dir"
fi

echo "YAIME uninstall complete."
