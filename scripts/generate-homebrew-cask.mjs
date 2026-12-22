#!/usr/bin/env node
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";

function parseArgs(argv) {
  const opts = {
    latest: "build/release/latest.json",
    out: "packaging/homebrew/yaime.rb",
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === "--latest" && i + 1 < argv.length) {
      opts.latest = argv[++i];
    } else if (a === "--out" && i + 1 < argv.length) {
      opts.out = argv[++i];
    } else if (a === "-h" || a === "--help") {
      console.log(
        "Usage: node scripts/generate-homebrew-cask.mjs [--latest PATH] [--out PATH]"
      );
      process.exit(0);
    } else {
      console.error(`Unknown argument: ${a}`);
      process.exit(2);
    }
  }
  return opts;
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  const latestPath = resolve(opts.latest);
  const raw = JSON.parse(readFileSync(latestPath, "utf8"));

  if (!raw.version || !raw.sha256) {
    throw new Error(`Invalid latest.json at ${latestPath}`);
  }

  const version = String(raw.version).replace(/[^0-9A-Za-z._-]/g, "");
  const pkgMode = Boolean(raw.pkg_url && raw.pkg_sha256);
  const sha = String(pkgMode ? raw.pkg_sha256 : raw.dmg_sha256 || raw.sha256);
  const extractFile = (rawUrl, fallback) => {
    if (!rawUrl) return fallback;
    try {
      const name = new URL(String(rawUrl)).pathname.split("/").pop();
      return name || fallback;
    } catch {
      return fallback;
    }
  };
  const pkgFile = extractFile(raw.pkg_url, `YAIME-${version}-arm64.pkg`);
  const dmgFile = extractFile(raw.dmg_url, `YAIME-${version}-arm64.dmg`);
  const pkgTemplated = version && pkgFile.includes(version) ? pkgFile.replace(version, "#{version}") : pkgFile;
  const dmgTemplated = version && dmgFile.includes(version) ? dmgFile.replace(version, "#{version}") : dmgFile;
  const urlLine = pkgMode
    ? `  url "https://yaime.caprer.co.jp/downloads/macos/${pkgTemplated}"`
    : `  url "https://yaime.caprer.co.jp/downloads/macos/${dmgTemplated}"`;

  const caveatsBlock = `  caveats <<~EOS
    YAIME を使うには、初回のみログアウト・再ログイン後に
    システム設定 > キーボード > 入力ソース から「YAIME（日英自動）」を追加してください。
    2 回目以降の brew upgrade はログアウト不要で自動再登録されます（主要バージョン更新時に入力モードが出ない場合のみ入力ソース切替または再ログインをお試しください）。
  EOS`;

  const artifactBlock = pkgMode
    ? `  pkg "${pkgTemplated}"\n\n  uninstall signal:  ["TERM", "dev.yaime.inputmethod.YAIME"],\n            pkgutil: "dev.yaime.inputmethod.YAIME.pkg"`
    : '  input_method "YAIME.app"';

  const cask = `cask "yaime" do
  version "${version}"
  sha256 "${sha}"

${urlLine}
  name "YAIME"
  desc "Mode-less Japanese and English incremental-conversion IME"
  homepage "https://yaime.caprer.co.jp/"

  livecheck do
    url "https://yaime.caprer.co.jp/updates/macos/latest.json"
    strategy :json do |json|
      json["version"]
    end
  end

  depends_on arch: :arm64
  depends_on macos: :sonoma

${artifactBlock}

  zap trash: [
    "~/Library/Application Support/YAIME",
    "~/Library/Preferences/dev.yaime.inputmethod.YAIME.plist",
  ]

${caveatsBlock}
end
`;

  const outPath = resolve(opts.out);
  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, cask, "utf8");
  console.log(`Generated Homebrew Cask: ${outPath} (mode=${pkgMode ? "pkg" : "dmg"})`);
}

main();
