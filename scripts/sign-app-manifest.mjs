#!/usr/bin/env node
import {
  createHash,
  createPrivateKey,
  generateKeyPairSync,
  sign as cryptoSign,
} from "node:crypto";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const DEFAULT_EXPIRES_DAYS = 90;
const BASE_DOWNLOAD_ORIGIN = "https://yaime.caprer.co.jp";

function parseArgs(argv) {
  const opts = {
    keygen: false,
    outPrivate: "",
    manifest: "",
    outManifest: "",
    outSigDir: "",
    platform: "",
    version: "",
    build: 0,
    minOs: "",
    requiresRelogin: false,
    releaseNotes: "",
    expiresDays: DEFAULT_EXPIRES_DAYS,
    seq: 0,
    signKeyEnv: "YAIME_APP_UPDATE_SIGNING_PRIVATE_KEY",
    requireSignature: false,
    artifacts: [],
  };

  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === "--keygen") {
      opts.keygen = true;
    } else if (a === "--out-private" && i + 1 < argv.length) {
      opts.outPrivate = argv[++i];
    } else if (a === "--manifest" && i + 1 < argv.length) {
      opts.manifest = argv[++i];
    } else if (a === "--out-manifest" && i + 1 < argv.length) {
      opts.outManifest = argv[++i];
    } else if (a === "--out-sig-dir" && i + 1 < argv.length) {
      opts.outSigDir = argv[++i];
    } else if (a === "--platform" && i + 1 < argv.length) {
      opts.platform = argv[++i];
    } else if (a === "--version" && i + 1 < argv.length) {
      opts.version = argv[++i];
    } else if (a === "--build" && i + 1 < argv.length) {
      opts.build = Number.parseInt(argv[++i], 10);
    } else if (a === "--min-os" && i + 1 < argv.length) {
      opts.minOs = argv[++i];
    } else if (a === "--requires-relogin" && i + 1 < argv.length) {
      const v = argv[++i].toLowerCase();
      opts.requiresRelogin = v === "true" || v === "1" || v === "yes";
    } else if (a === "--release-notes" && i + 1 < argv.length) {
      opts.releaseNotes = argv[++i];
    } else if (a === "--expires-days" && i + 1 < argv.length) {
      opts.expiresDays = Number.parseInt(argv[++i], 10);
    } else if (a === "--seq" && i + 1 < argv.length) {
      opts.seq = Number.parseInt(argv[++i], 10);
    } else if (a === "--sign-key-env" && i + 1 < argv.length) {
      opts.signKeyEnv = argv[++i];
    } else if (a === "--require-signature") {
      opts.requireSignature = true;
    } else if (a === "--artifact" && i + 1 < argv.length) {
      opts.artifacts.push(argv[++i]);
    } else if (a === "--help" || a === "-h") {
      console.log(
        [
          "Usage:",
          "  node scripts/sign-app-manifest.mjs --keygen [--out-private PATH]",
          "  node scripts/sign-app-manifest.mjs --platform macos|windows --version VER --build N",
          "    [--min-os STR] [--requires-relogin true|false] [--release-notes TEXT]",
          "    [--artifact kind:url:filePath] [--manifest existing.json]",
          "    --out-manifest PATH [--out-sig-dir DIR] [--expires-days 90]",
          "    [--seq UNIX_SECONDS] [--sign-key-env VAR] [--require-signature]",
        ].join("\n")
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }
  return opts;
}

function sha256Hex(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

function loadPrivateKeyFromEnv(raw) {
  const normalized =
    raw.includes("\\n") && !raw.includes("\n") ? raw.replace(/\\n/g, "\n").trim() : raw.trim();
  if (normalized.startsWith("-----BEGIN")) {
    return createPrivateKey(normalized);
  }
  // Support raw 32-byte Ed25519 seed encoded in Base64 by wrapping in PKCS#8 DER prefix.
  const seed = Buffer.from(normalized, "base64");
  if (seed.length === 32) {
    const pkcs8Prefix = Buffer.from("302e020100300506032b657004220420", "hex");
    return createPrivateKey({
      key: Buffer.concat([pkcs8Prefix, seed]),
      format: "der",
      type: "pkcs8",
    });
  }
  throw new Error(
    "Unsupported private key format (expected PKCS#8 PEM or 32-byte base64 Ed25519 seed)"
  );
}

function runKeygen(outPrivate) {
  const { publicKey, privateKey } = generateKeyPairSync("ed25519");
  const spkiDer = publicKey.export({ format: "der", type: "spki" });
  const rawPub = spkiDer.subarray(spkiDer.length - 32);
  const pubB64 = rawPub.toString("base64");
  const privPem = privateKey.export({ format: "pem", type: "pkcs8" });

  console.log("# Dedicated Ed25519 App Update Keypair (DO NOT share with dictionary signing key)");
  console.log(`YAIME_APP_UPDATE_PUBLIC_KEY=${pubB64}`);
  if (outPrivate) {
    const target = resolve(outPrivate);
    writeFileSync(target, privPem, { encoding: "utf8", mode: 0o600 });
    console.log(`Wrote PKCS#8 private key (mode 0600) to: ${target}`);
  } else {
    console.log("# Store the private key below ONLY in protected GitHub Environment secrets:");
    console.log(privPem.trim());
  }
}

export function splitArtifactSpec(spec) {
  const firstColon = spec.indexOf(":");
  if (firstColon <= 0) {
    throw new Error(`Invalid --artifact spec (expected kind:url:path): ${spec}`);
  }
  const kind = spec.slice(0, firstColon).trim();
  const rest = spec.slice(firstColon + 1);
  // Match Windows drive-letter paths (e.g. D:\a\... or C:/...) before falling back to lastIndexOf(":").
  let url = "";
  let rawPath = "";
  const winMatch = rest.match(/^(.*):([A-Za-z]:[\\/].*)$/);
  if (winMatch) {
    url = winMatch[1].trim();
    rawPath = winMatch[2].trim();
  } else {
    const lastColon = rest.lastIndexOf(":");
    if (lastColon <= 0) {
      throw new Error(`Invalid --artifact spec (expected kind:url:path): ${spec}`);
    }
    url = rest.slice(0, lastColon).trim();
    rawPath = rest.slice(lastColon + 1).trim();
  }
  if (!/^[a-z0-9_]+$/.test(kind)) {
    throw new Error(`Invalid artifact kind: ${kind}`);
  }
  if (!(url.startsWith("/downloads/") || url.startsWith(`${BASE_DOWNLOAD_ORIGIN}/downloads/`))) {
    throw new Error(`Artifact URL must be pinned under /downloads/: ${url}`);
  }
  const urlPath = url.startsWith(BASE_DOWNLOAD_ORIGIN) ? url.slice(BASE_DOWNLOAD_ORIGIN.length) : url;
  if (!/^\/downloads\/[A-Za-z0-9._/-]+$/.test(urlPath) || urlPath.includes("..")) {
    throw new Error(`Invalid artifact URL path: ${url}`);
  }
  if (!rawPath) {
    throw new Error(`Artifact file path is empty: ${spec}`);
  }
  return { kind, url, rawPath };
}

function parseArtifactSpec(spec) {
  const { kind, url, rawPath } = splitArtifactSpec(spec);
  const filePath = resolve(rawPath);
  if (!existsSync(filePath)) {
    throw new Error(`Artifact file not found: ${filePath}`);
  }
  const data = readFileSync(filePath);
  const bytes = statSync(filePath).size;
  const sha256 = sha256Hex(data);
  return [kind, { url, sha256, bytes }];
}

function toAbsoluteDownloadUrl(raw) {
  if (raw.startsWith("/downloads/")) {
    return `${BASE_DOWNLOAD_ORIGIN}${raw}`;
  }
  return raw;
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.keygen) {
    runKeygen(opts.outPrivate);
    return;
  }

  let base = {};
  if (opts.manifest) {
    base = JSON.parse(readFileSync(resolve(opts.manifest), "utf8"));
  }

  const platform = (opts.platform || base.platform || "").trim().toLowerCase();
  if (platform !== "macos" && platform !== "windows") {
    throw new Error(`--platform must be 'macos' or 'windows' (got '${platform}')`);
  }
  const version = (opts.version || base.version || "").trim();
  if (!/^\d+\.\d+\.\d+$/.test(version)) {
    throw new Error(`--version must be strict numeric semver X.Y.Z (got '${version}')`);
  }
  const build = opts.build > 0 ? opts.build : Number.parseInt(String(base.build || 0), 10);
  if (!Number.isInteger(build) || build < 1) {
    throw new Error(`--build must be a positive integer (got '${build}')`);
  }

  const artifacts = { ...(base.artifacts && typeof base.artifacts === "object" ? base.artifacts : {}) };
  for (const spec of opts.artifacts) {
    const [kind, entry] = parseArtifactSpec(spec);
    artifacts[kind] = entry;
  }
  if (Object.keys(artifacts).length === 0) {
    throw new Error("At least one artifact must be provided via --artifact or --manifest");
  }

  const primaryArtifact =
    platform === "macos"
      ? artifacts.pkg || artifacts.app_zip || Object.values(artifacts)[0]
      : artifacts.exe || Object.values(artifacts)[0];

  const nowMs = Date.now();
  const nowSec = Math.floor(nowMs / 1000);
  const seq = opts.seq > 0 ? opts.seq : nowSec;
  const generatedAt = new Date(nowMs).toISOString().replace(/\.\d{3}Z$/, "Z");
  const expiresDays = Number.isInteger(opts.expiresDays) && opts.expiresDays > 0 ? opts.expiresDays : DEFAULT_EXPIRES_DAYS;
  const expiresAt = new Date(nowMs + expiresDays * 86400 * 1000).toISOString().replace(/\.\d{3}Z$/, "Z");

  const manifest = {
    schema_version: 2,
    kind: "app-update",
    platform,
    seq,
    generated_at: generatedAt,
    expires_at: expiresAt,
    version,
    build,
    min_os: opts.minOs || base.min_os || (platform === "macos" ? "14.0" : "10.0"),
    requires_relogin: Boolean(opts.requiresRelogin || base.requires_relogin || false),
    artifacts,
    // Backwards-compatible fields for pre-v2 clients (<=0.6.0)
    download_url: toAbsoluteDownloadUrl(primaryArtifact.url),
    sha256: primaryArtifact.sha256,
    release_notes: opts.releaseNotes || base.release_notes || `YAIME v${version}`,
    published_at: generatedAt,
  };

  if (platform === "macos") {
    if (base.dmg_url) manifest.dmg_url = base.dmg_url;
    if (base.dmg_sha256) manifest.dmg_sha256 = base.dmg_sha256;
    if (artifacts.pkg) {
      manifest.pkg_url = toAbsoluteDownloadUrl(artifacts.pkg.url);
      manifest.pkg_sha256 = artifacts.pkg.sha256;
    } else if (base.pkg_url !== undefined) {
      manifest.pkg_url = base.pkg_url;
    }
    if (typeof base.notarized === "boolean") manifest.notarized = base.notarized;
  } else {
    manifest.installer_url = toAbsoluteDownloadUrl(primaryArtifact.url);
    if (artifacts.portable_zip) {
      manifest.portable_url = toAbsoluteDownloadUrl(artifacts.portable_zip.url);
      manifest.portable_sha256 = artifacts.portable_zip.sha256;
    } else {
      if (base.portable_url) manifest.portable_url = base.portable_url;
      if (base.portable_sha256) manifest.portable_sha256 = base.portable_sha256;
    }
  }

  const manifestBytes = Buffer.from(JSON.stringify(manifest, null, 2) + "\n", "utf8");
  const manifestSha = sha256Hex(manifestBytes);

  if (!opts.outManifest) {
    throw new Error("--out-manifest is required");
  }
  const outManifestPath = resolve(opts.outManifest);
  writeFileSync(outManifestPath, manifestBytes);
  console.log(`Wrote v2 app-update manifest (${platform} v${version} build ${build}, sha256=${manifestSha.slice(0, 12)}...) -> ${outManifestPath}`);

  const rawKey = opts.signKeyEnv ? process.env[opts.signKeyEnv] || "" : "";
  if (rawKey.trim()) {
    const keyObj = loadPrivateKeyFromEnv(rawKey);
    const sig = cryptoSign(null, manifestBytes, keyObj);
    const sigB64 = sig.toString("base64");
    const sidecarPath = `${outManifestPath}.sig`;
    writeFileSync(sidecarPath, `${sigB64}\n`, "utf8");
    console.log(`Wrote Ed25519 signature -> ${sidecarPath} (${sig.length} bytes)`);
    if (opts.outSigDir) {
      const sigDir = resolve(opts.outSigDir);
      mkdirSync(sigDir, { recursive: true });
      const caPath = join(sigDir, `${manifestSha}.sig`);
      writeFileSync(caPath, `${sigB64}\n`, "utf8");
      console.log(`Wrote content-addressed signature -> ${caPath}`);
    }
  } else if (opts.requireSignature) {
    throw new Error(`Signing key env ${opts.signKeyEnv} is required (--require-signature)`);
  } else {
    console.log(`Note: ${opts.signKeyEnv} not set; manifest written unsigned.`);
  }
}

const isMain =
  Boolean(process.argv[1]) &&
  (process.platform === "win32"
    ? resolve(process.argv[1]).toLowerCase() === resolve(fileURLToPath(import.meta.url)).toLowerCase()
    : resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url)));
if (isMain) {
  main();
}
