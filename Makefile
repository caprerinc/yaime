APP_NAME := YAIME
BUNDLE_DIR := build/$(APP_NAME).app
CONTENTS_DIR := $(BUNDLE_DIR)/Contents
MACOS_BIN_DIR := $(CONTENTS_DIR)/MacOS
RESOURCES_DIR := $(CONTENTS_DIR)/Resources
INSTALL_DIR := $(HOME)/Library/Input Methods

CARGO := $(shell if [ -x "$(HOME)/.cargo/bin/cargo" ]; then echo "$(HOME)/.cargo/bin/cargo"; elif [ -x "/opt/homebrew/opt/rustup/bin/cargo" ]; then echo "/opt/homebrew/opt/rustup/bin/cargo"; else command -v cargo; fi)
SWIFTC := /usr/bin/swiftc
CODESIGN := /usr/bin/codesign

ARCH := $(shell /usr/bin/uname -m)
ifeq ($(ARCH),arm64)
	RUST_TARGET := aarch64-apple-darwin
	SWIFT_TARGET := arm64-apple-macosx14.0
else
	RUST_TARGET := x86_64-apple-darwin
	SWIFT_TARGET := x86_64-apple-macosx14.0
endif

RUST_STATICLIB := target/$(RUST_TARGET)/release/libyaime_ffi.a
SAFE_IMK_OBJ := build/YaimeSafeIMK.o
CLANG := /usr/bin/clang
DICT_BIN := build/yaime.dict
SWIFT_SOURCES := $(wildcard macos/Sources/*.swift)
YAIME_CODESIGN_IDENTITY ?= auto
YAIME_KEYCHAIN ?=
YAIME_DICT_PUBLIC_KEY ?= WDs3poG0L4giFvtnpIQ2VeyOicgcscWQrLAXgnv7ANg=
YAIME_DICT_MANIFEST_URL ?= https://yaime.caprer.co.jp/v1/dict/manifest.json
YAIME_APP_UPDATE_URL ?= https://yaime.caprer.co.jp/updates/macos/latest.json
YAIME_APP_UPDATE_PUBLIC_KEY ?= T3a0yVVoXzy01RNUBjv24Jia2UE+SqWz6oJEpoVFTKQ=
YAIME_BASE_DICT_VERSION ?= $(shell tr -d '[:space:]' < data/base_dict_version.txt)

.PHONY: all dicts rust bundle install reload package test bench eval repl clean

all: bundle

dicts: $(DICT_BIN)

$(DICT_BIN): data/dev_glossary.tsv data/kana_typos.tsv
	@if [ ! -s data/upstream/mozc/id.def ] || [ ! -s data/upstream/scowl/en_60.txt ]; then \
		./scripts/fetch-dicts.sh; \
	fi
	"$(CARGO)" run --release -p yaime-dict --bin yaime-dict-builder -- \
		--mozc-dir data/upstream/mozc \
		--scowl-dir data/upstream/scowl \
		--dev-glossary data/dev_glossary.tsv \
		--kana-typos data/kana_typos.tsv \
		--out "$(DICT_BIN)"

rust:
	RUSTFLAGS="--remap-path-prefix=$(CURDIR)=/src --remap-path-prefix=$(HOME)=/build" \
		"$(CARGO)" build --release --target $(RUST_TARGET) -p yaime-ffi

$(SAFE_IMK_OBJ): macos/Sources/YaimeSafeIMK.m macos/Sources/YaimeSafeIMK.h
	@mkdir -p build
	"$(CLANG)" -fobjc-arc -O2 -target $(SWIFT_TARGET) -fmodules -c macos/Sources/YaimeSafeIMK.m -o "$(SAFE_IMK_OBJ)"

bundle: rust $(SAFE_IMK_OBJ) $(DICT_BIN) $(SWIFT_SOURCES) macos/Sources/YaimeBridging.h data/base_dict_version.txt macos/Resources/Info.plist macos/Resources/YAIME.entitlements macos/Resources/YAIMEIcon.pdf macos/Resources/YAIME.icns macos/Resources/YAIME.icon/icon.json macos/Resources/YAIME.icon/Assets/yaime-glyph.svg macos/Resources/ja.lproj/InfoPlist.strings models/ATTRIBUTION.md models/LICENSE-CC-BY-SA-4.0.txt
	@mkdir -p "$(MACOS_BIN_DIR)" "$(RESOURCES_DIR)/ja.lproj" "$(RESOURCES_DIR)/models"
	"$(SWIFTC)" \
		-O \
		-swift-version 5 \
		-target $(SWIFT_TARGET) \
		-import-objc-header macos/Sources/YaimeBridging.h \
		$(SWIFT_SOURCES) \
		"$(SAFE_IMK_OBJ)" \
		"$(RUST_STATICLIB)" \
		-framework Cocoa \
		-framework Carbon \
		-framework InputMethodKit \
		-framework SwiftUI \
		-framework CryptoKit \
		-framework Security \
		-lz \
		-o "$(MACOS_BIN_DIR)/$(APP_NAME)"
	cp macos/Resources/Info.plist "$(CONTENTS_DIR)/Info.plist"
	@if [ -f .env.local ]; then set -a; . ./.env.local; set +a; fi; \
	PLIST="$(CONTENTS_DIR)/Info.plist"; \
	MANIFEST_URL="$${YAIME_DICT_MANIFEST_URL:-$(YAIME_DICT_MANIFEST_URL)}"; \
	APP_UPDATE_URL="$${YAIME_APP_UPDATE_URL:-$(YAIME_APP_UPDATE_URL)}"; \
	DICT_PUBLIC_KEY="$${YAIME_DICT_PUBLIC_KEY:-$(YAIME_DICT_PUBLIC_KEY)}"; \
	APP_UPDATE_PUBLIC_KEY="$${YAIME_APP_UPDATE_PUBLIC_KEY:-$(YAIME_APP_UPDATE_PUBLIC_KEY)}"; \
	BASE_DICT_VERSION="$${YAIME_BASE_DICT_VERSION:-$(YAIME_BASE_DICT_VERSION)}"; \
	if [ -n "$(YAIME_VERSION)" ]; then \
		/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $(YAIME_VERSION)" "$$PLIST"; \
	fi; \
	if [ -n "$(YAIME_BUILD_NUMBER)" ]; then \
		/usr/libexec/PlistBuddy -c "Set :CFBundleVersion $(YAIME_BUILD_NUMBER)" "$$PLIST"; \
	fi; \
	/usr/libexec/PlistBuddy -c "Delete :YAIMEPostHogAPIKey" "$$PLIST" 2>/dev/null || true; \
	/usr/libexec/PlistBuddy -c "Delete :YAIMEDictManifestURL" "$$PLIST" 2>/dev/null || true; \
	/usr/libexec/PlistBuddy -c "Delete :YAIMEDictPublicKey" "$$PLIST" 2>/dev/null || true; \
	/usr/libexec/PlistBuddy -c "Delete :YAIMEAppUpdateURL" "$$PLIST" 2>/dev/null || true; \
	/usr/libexec/PlistBuddy -c "Delete :YAIMEAppUpdatePublicKey" "$$PLIST" 2>/dev/null || true; \
	/usr/libexec/PlistBuddy -c "Delete :YAIMEBundledBaseDictVersion" "$$PLIST" 2>/dev/null || true; \
	if [ -n "$$YAIME_POSTHOG_API_KEY" ]; then \
		/usr/libexec/PlistBuddy -c "Add :YAIMEPostHogAPIKey string $$YAIME_POSTHOG_API_KEY" "$$PLIST"; \
	fi; \
	if [ -n "$$MANIFEST_URL" ]; then \
		/usr/libexec/PlistBuddy -c "Add :YAIMEDictManifestURL string $$MANIFEST_URL" "$$PLIST"; \
	fi; \
	if [ -n "$$APP_UPDATE_URL" ]; then \
		/usr/libexec/PlistBuddy -c "Add :YAIMEAppUpdateURL string $$APP_UPDATE_URL" "$$PLIST"; \
	fi; \
	if [ -n "$$DICT_PUBLIC_KEY" ]; then \
		/usr/libexec/PlistBuddy -c "Add :YAIMEDictPublicKey string $$DICT_PUBLIC_KEY" "$$PLIST"; \
	fi; \
	if [ -n "$$APP_UPDATE_PUBLIC_KEY" ]; then \
		/usr/libexec/PlistBuddy -c "Add :YAIMEAppUpdatePublicKey string $$APP_UPDATE_PUBLIC_KEY" "$$PLIST"; \
	fi; \
	if [ -n "$$BASE_DICT_VERSION" ]; then \
		/usr/libexec/PlistBuddy -c "Add :YAIMEBundledBaseDictVersion string $$BASE_DICT_VERSION" "$$PLIST"; \
	fi
	cp macos/Resources/ja.lproj/InfoPlist.strings "$(RESOURCES_DIR)/ja.lproj/InfoPlist.strings"
	cp macos/Resources/YAIMEIcon.pdf "$(RESOURCES_DIR)/YAIMEIcon.pdf"
	@if /usr/bin/xcrun actool macos/Resources/YAIME.icon \
		--compile "$(RESOURCES_DIR)" \
		--platform macosx \
		--minimum-deployment-target 14.0 \
		--app-icon YAIME \
		--output-partial-info-plist build/actool-partial.plist >/dev/null 2>&1; then \
		echo "Compiled macos/Resources/YAIME.icon -> Assets.car + YAIME.icns"; \
	else \
		cp macos/Resources/YAIME.icns "$(RESOURCES_DIR)/YAIME.icns"; \
	fi
	cp "$(DICT_BIN)" "$(RESOURCES_DIR)/yaime.dict"
	cp LICENSE "$(RESOURCES_DIR)/LICENSE"
	cp NOTICE "$(RESOURCES_DIR)/NOTICE"
	cp THIRD_PARTY_LICENSES.md "$(RESOURCES_DIR)/THIRD_PARTY_LICENSES.md"
	cp models/ATTRIBUTION.md "$(RESOURCES_DIR)/models/ATTRIBUTION.md"
	cp models/LICENSE-CC-BY-SA-4.0.txt "$(RESOURCES_DIR)/models/LICENSE-CC-BY-SA-4.0.txt"
	@SIGN_ID="$(YAIME_CODESIGN_IDENTITY)"; \
	AUTO_SIGN=0; \
	if [ -z "$$SIGN_ID" ] || [ "$$SIGN_ID" = "auto" ]; then \
		if [ -n "$$CI" ]; then \
			SIGN_ID="-"; \
		else \
			SIGN_ID="$$(/usr/bin/security find-identity -v -p codesigning 2>/dev/null | /usr/bin/awk '/Developer ID Application:/ {print $$2; exit}')"; \
			if [ -n "$$SIGN_ID" ]; then \
				AUTO_SIGN=1; \
			else \
				SIGN_ID="-"; \
			fi; \
		fi; \
	fi; \
	if [ "$$SIGN_ID" = "-" ]; then \
		"$(CODESIGN)" --force --deep --sign - "$(BUNDLE_DIR)"; \
	elif [ "$$AUTO_SIGN" = "1" ]; then \
		echo "Auto-signing $(BUNDLE_DIR) with Developer ID identity $$SIGN_ID"; \
		if ! "$(CODESIGN)" --force --deep --options runtime --timestamp \
			--entitlements macos/Resources/YAIME.entitlements \
			--sign "$$SIGN_ID" "$(BUNDLE_DIR)"; then \
			echo "Warning: timestamped Developer ID signing failed; retrying without timestamp..." >&2; \
			if ! "$(CODESIGN)" --force --deep --options runtime --timestamp=none \
				--entitlements macos/Resources/YAIME.entitlements \
				--sign "$$SIGN_ID" "$(BUNDLE_DIR)"; then \
				echo "Warning: Developer ID auto-signing failed; falling back to ad-hoc signing." >&2; \
				"$(CODESIGN)" --force --deep --sign - "$(BUNDLE_DIR)"; \
			fi; \
		fi; \
	elif [ -n "$(YAIME_KEYCHAIN)" ]; then \
		"$(CODESIGN)" --force --deep --options runtime --timestamp \
			--keychain "$(YAIME_KEYCHAIN)" \
			--entitlements macos/Resources/YAIME.entitlements \
			--sign "$$SIGN_ID" "$(BUNDLE_DIR)"; \
	else \
		"$(CODESIGN)" --force --deep --options runtime --timestamp \
			--entitlements macos/Resources/YAIME.entitlements \
			--sign "$$SIGN_ID" "$(BUNDLE_DIR)"; \
	fi
	@echo "Built $(BUNDLE_DIR) successfully."

install: bundle
	@if [ -d "/Library/Input Methods/$(APP_NAME).app" ]; then \
		echo "WARNING: /Library/Input Methods/$(APP_NAME).app も存在するため、システム版が優先される場合があります。不要な場合は Uninstall-YAIME.command 等で整理してください。"; \
	fi
	@mkdir -p "$(INSTALL_DIR)/$(APP_NAME).app"
	/usr/bin/rsync -a --delete "$(BUNDLE_DIR)/" "$(INSTALL_DIR)/$(APP_NAME).app/"
	-/usr/bin/pkill -x $(APP_NAME) 2>/dev/null || true
	-/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$(INSTALL_DIR)/$(APP_NAME).app" 2>/dev/null || true
	-"$(INSTALL_DIR)/$(APP_NAME).app/Contents/MacOS/$(APP_NAME)" --register-input-source 2>/dev/null || true
	-/usr/bin/killall TextInputMenuAgent 2>/dev/null || true
	@echo "Installed to $(INSTALL_DIR)/$(APP_NAME).app"
	@echo "初回のみログアウト→再ログイン後、システム設定 > キーボード > 入力ソース から『YAIME（日英自動）』を追加してください。"

reload: install

package: bundle
	./scripts/package-release.sh "$(BUNDLE_DIR)" build/release

test:
	"$(CARGO)" test --workspace

bench: $(DICT_BIN)
	"$(CARGO)" run --release -p yaime-cli -- bench --dict "$(DICT_BIN)" --corpus data/eval_corpus.tsv

eval: $(DICT_BIN)
	"$(CARGO)" run --release -p yaime-cli -- bench --dict "$(DICT_BIN)" --corpus data/heldout_eval.tsv --allow-fail

repl: $(DICT_BIN)
	"$(CARGO)" run --release -p yaime-cli -- repl --dict "$(DICT_BIN)"

clean:
	"$(CARGO)" clean
	rm -rf build
