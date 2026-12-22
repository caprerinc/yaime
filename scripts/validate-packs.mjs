#!/usr/bin/env node
/**
 * L0 + L1 (+ optional L2) validator and bundle builder for YAIME Community Dictionary Packs.
 */
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { dirname, join, resolve } from "node:path";

const MAX_PACK_BUNDLE_BYTES = 8 * 1024 * 1024;
const MAX_PACKS_IN_BUNDLE = 64;
const MAX_PACK_ENTRIES = 2000;
const MAX_PACK_JA_PER_READING = 3;
const MAX_PR_ADDED_ENTRIES = 50;
const ALLOWED_PACK_TOP_KEYS = new Set([
  "schema_version",
  "slug",
  "title",
  "title_en",
  "category",
  "description",
  "license",
  "maintainers",
  "version",
  "ja",
  "en",
]);
const ALLOWED_JA_KEYS = new Set(["reading", "surface", "source_note"]);
const ALLOWED_EN_KEYS = new Set(["key", "surface", "source_note"]);

function parseArgs(argv) {
  const opts = {
    packsDir: "packs",
    outBundle: "",
    verifyCli: "",
    dict: "",
    corpora: [],
    prDiff: "",
    revoked: [],
    bundleVersion: "",
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === "--packs-dir" && i + 1 < argv.length) opts.packsDir = argv[++i];
    else if (a === "--out-bundle" && i + 1 < argv.length) opts.outBundle = argv[++i];
    else if (a === "--verify-cli" && i + 1 < argv.length) opts.verifyCli = argv[++i];
    else if (a === "--dict" && i + 1 < argv.length) opts.dict = argv[++i];
    else if (a === "--corpus" && i + 1 < argv.length) opts.corpora.push(argv[++i]);
    else if (a === "--pr-diff" && i + 1 < argv.length) opts.prDiff = argv[++i];
    else if (a === "--revoked" && i + 1 < argv.length) {
      opts.revoked.push(
        ...argv[++i]
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean)
      );
    } else if (a === "--version" && i + 1 < argv.length) opts.bundleVersion = argv[++i];
    else if (a === "--help" || a === "-h") {
      console.log(
        "Usage: node scripts/validate-packs.mjs [--packs-dir packs] [--out-bundle PATH] [--verify-cli PATH --dict PATH --corpus TSV...] [--pr-diff REF]"
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }
  return opts;
}

function codepointLength(s) {
  return [...s].length;
}

function isValidSlug(s) {
  return typeof s === "string" && /^[a-z0-9](?:[a-z0-9-]{0,46}[a-z0-9])?$/.test(s) && !s.includes("--");
}

function isValidLicense(s) {
  return s === "CC0-1.0" || s === "MIT";
}

function isValidReading(s) {
  if (typeof s !== "string") return false;
  const len = codepointLength(s);
  if (len < 3 || len > 12) return false;
  for (const ch of s) {
    const cp = ch.codePointAt(0);
    if (!((cp >= 0x3041 && cp <= 0x3096) || cp === 0x30fc)) return false;
  }
  return true;
}

function isAllowedSurfaceChar(ch) {
  const cp = ch.codePointAt(0);
  return (
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    cp === 0x3005 ||
    cp === 0x3006 ||
    cp === 0x3007 ||
    cp === 0x30f6 ||
    (cp >= 0x3041 && cp <= 0x3096) ||
    (cp >= 0x30a1 && cp <= 0x30fa) ||
    cp === 0x30fc ||
    cp === 0x30fb ||
    (cp >= 0x30 && cp <= 0x39) ||
    (cp >= 0x41 && cp <= 0x5a) ||
    (cp >= 0x61 && cp <= 0x7a) ||
    "-_ .+#&'/".includes(ch)
  );
}

function isKanaOrChoon(ch) {
  const cp = ch.codePointAt(0);
  return (cp >= 0x3041 && cp <= 0x3096) || (cp >= 0x30a1 && cp <= 0x30fa) || cp === 0x30fc;
}

function katakanaToHiragana(s) {
  let out = "";
  for (const ch of s) {
    const cp = ch.codePointAt(0);
    if (cp >= 0x30a1 && cp <= 0x30f6) {
      out += String.fromCodePoint(cp - 0x60);
    } else {
      out += ch;
    }
  }
  return out;
}

function luhnValid(digits) {
  if (digits.length < 13 || digits.length > 19 || !/^\d+$/.test(digits)) return false;
  let sum = 0;
  let dbl = false;
  for (let i = digits.length - 1; i >= 0; i -= 1) {
    let d = digits.charCodeAt(i) - 48;
    if (dbl) {
      d *= 2;
      if (d > 9) d -= 9;
    }
    sum += d;
    dbl = !dbl;
  }
  return sum % 10 === 0;
}

export function containsPiiOrSpam(s) {
  const trimmed = String(s || "").trim();
  if (!trimmed) return false;
  const lower = trimmed.toLowerCase();
  if (
    lower.includes("http://") ||
    lower.includes("https://") ||
    lower.includes("javascript:") ||
    lower.includes("file://") ||
    lower.includes("data:") ||
    lower.includes("www.")
  ) {
    return true;
  }
  if (/\.[a-z]{2,}\b/.test(lower)) {
    const tldHits = lower.match(
      /[a-z0-9]\.(com|net|org|jp|co|info|biz|xyz|ru|cn|onion)(?![a-z0-9])/
    );
    if (tldHits) return true;
  }
  if (trimmed.startsWith("@")) return true;
  if (/[^@\s]+@[^@\s]+\.[^@\s]+/.test(trimmed)) return true;
  if (trimmed.includes("+81")) return true;
  if (/(^|[^a-zA-Z0-9])\d{3}-\d{4}([^a-zA-Z0-9]|$)/.test(trimmed)) return true;
  if (/(^|[^a-zA-Z0-9])0\d{1,4}-\d{1,4}-\d{3,4}([^a-zA-Z0-9]|$)/.test(trimmed)) return true;
  const ipv4 = trimmed.match(/(^|[^0-9])(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})([^0-9]|$)/);
  if (ipv4 && ipv4[2].split(".").every((n) => Number(n) <= 255)) return true;
  if (/\d{7,}/.test(trimmed)) return true;
  const runs = trimmed.match(/(?:\d[\d -]*){13,}/g) || [];
  for (const r of runs) {
    const digits = r.replace(/[- ]/g, "");
    if (luhnValid(digits)) return true;
  }
  return false;
}

export function isCleanRomajiSyllables(lower) {
  if (!/^[a-z]+$/.test(lower)) return false;
  const vowels = new Set(["a", "i", "u", "e", "o"]);
  const digraphs = new Set([
    "sh", "ch", "ts", "ky", "gy", "sy", "zy", "ty", "ny", "hy", "by", "py", "my", "ry",
  ]);
  const sokuonCons = new Set(["k", "s", "t", "p", "g", "z", "d", "b", "h", "f", "j", "r", "w", "m"]);
  const cvCons = new Set(["k", "g", "s", "z", "j", "t", "d", "n", "h", "f", "b", "p", "m", "y", "r", "w", "v"]);
  let i = 0;
  const n = lower.length;
  while (i < n) {
    const c = lower[i];
    if (vowels.has(c)) {
      i += 1;
      continue;
    }
    if (c === "n") {
      if (i + 1 >= n) {
        i += 1;
        continue;
      }
      const next = lower[i + 1];
      if (!vowels.has(next) && next !== "y" && next !== "n") {
        i += 1;
        continue;
      }
      if (next === "n") {
        i += 2;
        continue;
      }
    }
    if (i + 1 < n && lower[i + 1] === c && sokuonCons.has(c)) {
      i += 1;
      continue;
    }
    if (i + 2 < n && vowels.has(lower[i + 2]) && digraphs.has(lower.slice(i, i + 2))) {
      i += 3;
      continue;
    }
    if (i + 1 < n && cvCons.has(c) && vowels.has(lower[i + 1])) {
      i += 2;
      continue;
    }
    return false;
  }
  return true;
}

function validateSurface(s) {
  if (typeof s !== "string") return false;
  const trimmed = s.trim();
  const len = codepointLength(trimmed);
  if (trimmed !== s || len < 1 || len > 24) return false;
  for (const ch of trimmed) {
    if (!isAllowedSurfaceChar(ch)) return false;
  }
  return !containsPiiOrSpam(trimmed);
}

function validateEnKey(k) {
  if (typeof k !== "string") return false;
  const trimmed = k.trim();
  if (
    trimmed !== k ||
    k.length < 4 ||
    k.length > 32 ||
    !/^[a-z0-9._+#-]+$/.test(k) ||
    /^[._-]|[._-]$/.test(k) ||
    containsPiiOrSpam(k)
  ) {
    return false;
  }
  return !isCleanRomajiSyllables(k);
}

export function validateAndNormalizePack(rawObj, fileHint = "pack.json") {
  if (!rawObj || typeof rawObj !== "object" || Array.isArray(rawObj)) {
    throw new Error(`${fileHint}: pack root must be a JSON object`);
  }
  for (const k of Object.keys(rawObj)) {
    if (!ALLOWED_PACK_TOP_KEYS.has(k)) {
      throw new Error(`${fileHint}: forbidden L0 field '${k}'`);
    }
  }
  if (rawObj.schema_version !== 1) {
    throw new Error(`${fileHint}: unsupported schema_version ${rawObj.schema_version}`);
  }
  const slug = String(rawObj.slug || "").trim();
  if (!isValidSlug(slug)) throw new Error(`${fileHint}: invalid slug '${slug}'`);
  const license = String(rawObj.license || "").trim();
  if (!isValidLicense(license)) {
    throw new Error(`${fileHint}: license must be CC0-1.0 or MIT (got '${license}')`);
  }
  const version = String(rawObj.version || "").trim();
  if (!version || version.length > 64 || !/^[A-Za-z0-9._-]+$/.test(version)) {
    throw new Error(`${fileHint}: invalid version '${version}'`);
  }
  const title = String(rawObj.title || "").trim();
  if (!validateSurface(title) || codepointLength(title) > 48) {
    throw new Error(`${fileHint}: invalid title`);
  }
  const titleEn = String(rawObj.title_en || "").trim();
  if (titleEn && (!validateSurface(titleEn) || codepointLength(titleEn) > 64)) {
    throw new Error(`${fileHint}: invalid title_en`);
  }
  const description = String(rawObj.description || "").trim();
  if (
    !description ||
    codepointLength(description) > 200 ||
    /[\x00-\x1F\x7F\u200B-\u200F\u202A-\u202E\u2060-\u2069\uFEFF]/.test(description) ||
    containsPiiOrSpam(description)
  ) {
    throw new Error(`${fileHint}: invalid description`);
  }

  const ja = Array.isArray(rawObj.ja) ? rawObj.ja : [];
  const en = Array.isArray(rawObj.en) ? rawObj.en : [];
  if (ja.length + en.length > MAX_PACK_ENTRIES) {
    throw new Error(`${fileHint}: total entries exceed ${MAX_PACK_ENTRIES}`);
  }

  const jaGroups = new Map();
  const errors = [];
  for (const e of ja) {
    if (!e || typeof e !== "object" || Array.isArray(e)) {
      errors.push(`non-object JA entry`);
      continue;
    }
    for (const k of Object.keys(e)) {
      if (!ALLOWED_JA_KEYS.has(k)) {
        throw new Error(`${fileHint}: forbidden L0 JA entry field '${k}'`);
      }
    }
    const reading = String(e.reading || "").trim();
    const surface = String(e.surface || "").trim();
    const kanaOnly = [...surface].every(isKanaOrChoon);
    const kanaMatch = !kanaOnly || katakanaToHiragana(surface) === reading;
    if (!isValidReading(reading) || !validateSurface(surface) || !kanaMatch || containsPiiOrSpam(reading)) {
      errors.push(`invalid JA entry ${reading} -> ${surface}`);
      continue;
    }
    const list = jaGroups.get(reading) || [];
    if (!list.some((x) => x.surface === surface)) {
      if (list.length >= MAX_PACK_JA_PER_READING) {
        errors.push(`reading '${reading}' exceeds ${MAX_PACK_JA_PER_READING} entries`);
        continue;
      }
      list.push({ reading, surface, source_note: String(e.source_note || "").trim().slice(0, 80) });
      jaGroups.set(reading, list);
    }
  }

  const enSeen = new Set();
  const enOut = [];
  for (const e of en) {
    if (!e || typeof e !== "object" || Array.isArray(e)) {
      errors.push(`non-object EN entry`);
      continue;
    }
    for (const k of Object.keys(e)) {
      if (!ALLOWED_EN_KEYS.has(k)) {
        throw new Error(`${fileHint}: forbidden L0 EN entry field '${k}'`);
      }
    }
    const key = String(e.key || "").trim().toLowerCase();
    const surface = String(e.surface || "").trim();
    if (!validateEnKey(key) || !validateSurface(surface)) {
      errors.push(`invalid EN entry ${key} -> ${surface}`);
      continue;
    }
    if (!enSeen.has(key)) {
      enSeen.add(key);
      enOut.push({ key, surface, source_note: String(e.source_note || "").trim().slice(0, 80) });
    }
  }

  if (errors.length > 0) {
    throw new Error(`${fileHint} L1 errors (${errors.length}): ${errors.slice(0, 5).join("; ")}`);
  }

  const jaOut = [];
  for (const r of [...jaGroups.keys()].sort()) {
    jaOut.push(...jaGroups.get(r));
  }
  enOut.sort((a, b) => a.key.localeCompare(b.key));

  return {
    schema_version: 1,
    slug,
    title,
    title_en: titleEn,
    category: String(rawObj.category || "").trim(),
    description,
    license,
    maintainers: Array.isArray(rawObj.maintainers)
      ? rawObj.maintainers.map((m) => String(m).trim()).filter(Boolean)
      : [],
    version,
    ja: jaOut,
    en: enOut,
  };
}

export function loadPacksBundleFromDir(packsDir, bundleVersion = "", revoked = []) {
  const absDir = resolve(packsDir);
  if (!existsSync(absDir)) {
    throw new Error(`Packs directory not found: ${absDir}`);
  }
  const subdirs = readdirSync(absDir)
    .filter((name) => {
      const p = join(absDir, name);
      return statSync(p).isDirectory() && existsSync(join(p, "pack.json"));
    })
    .sort();

  const packs = [];
  const seen = new Set();
  for (const dirName of subdirs) {
    const packPath = join(absDir, dirName, "pack.json");
    const raw = JSON.parse(readFileSync(packPath, "utf8"));
    const norm = validateAndNormalizePack(raw, packPath);
    if (norm.slug !== dirName) {
      throw new Error(`${packPath}: folder name '${dirName}' must match slug '${norm.slug}'`);
    }
    if (seen.has(norm.slug)) {
      throw new Error(`Duplicate pack slug: ${norm.slug}`);
    }
    seen.add(norm.slug);
    packs.push(norm);
  }
  if (packs.length > MAX_PACKS_IN_BUNDLE) {
    throw new Error(`Too many packs: ${packs.length} > ${MAX_PACKS_IN_BUNDLE}`);
  }

  const resolvedVersion =
    bundleVersion ||
    packs
      .map((p) => p.version)
      .sort()
      .at(-1) ||
    "2026.12.17-1";

  const bundle = {
    schema_version: 1,
    version: resolvedVersion,
    packs,
    revoked: [...new Set(revoked.map((s) => s.trim()).filter(isValidSlug))].sort(),
  };
  const bytes = Buffer.from(JSON.stringify(bundle, null, 2) + "\n", "utf8");
  if (bytes.length > MAX_PACK_BUNDLE_BYTES) {
    throw new Error(`Bundle exceeds ${MAX_PACK_BUNDLE_BYTES} bytes`);
  }
  const sha256 = createHash("sha256").update(bytes).digest("hex");
  return { bundle, bytes, sha256, packPaths: subdirs.map((d) => join(absDir, d, "pack.json")) };
}

function checkPrDiffLimit(baseRef, packsDir) {
  const diffFiles = execFileSync(
    "git",
    ["diff", "--name-only", `${baseRef}...HEAD`, "--", packsDir],
    { encoding: "utf8" }
  )
    .split("\n")
    .map((s) => s.trim())
    .filter((s) => s.endsWith("/pack.json"));

  let addedTotal = 0;
  for (const rel of diffFiles) {
    let prev = { ja: [], en: [] };
    try {
      const prevRaw = execFileSync("git", ["show", `${baseRef}:${rel}`], { encoding: "utf8" });
      prev = JSON.parse(prevRaw);
    } catch {
      // Newly added pack file
    }
    const curr = JSON.parse(readFileSync(rel, "utf8"));
    const prevJa = new Set((prev.ja || []).map((e) => `${e.reading}\t${e.surface}`));
    const prevEn = new Set((prev.en || []).map((e) => `${String(e.key || "").toLowerCase()}\t${e.surface}`));
    for (const e of curr.ja || []) {
      if (!prevJa.has(`${e.reading}\t${e.surface}`)) addedTotal += 1;
    }
    for (const e of curr.en || []) {
      if (!prevEn.has(`${String(e.key || "").toLowerCase()}\t${e.surface}`)) addedTotal += 1;
    }
  }
  if (addedTotal > MAX_PR_ADDED_ENTRIES) {
    throw new Error(`PR adds ${addedTotal} pack entries (> limit ${MAX_PR_ADDED_ENTRIES})`);
  }
  console.log(`PR pack diff check OK: added=${addedTotal}/${MAX_PR_ADDED_ENTRIES}`);
}

const isMain = process.argv[1] && resolve(process.argv[1]) === resolve(new URL(import.meta.url).pathname);
if (isMain) {
  try {
    const opts = parseArgs(process.argv.slice(2));
    if (opts.prDiff) {
      checkPrDiffLimit(opts.prDiff, opts.packsDir);
    }
    const { bundle, bytes, sha256, packPaths } = loadPacksBundleFromDir(
      opts.packsDir,
      opts.bundleVersion,
      opts.revoked
    );
    console.log(
      `Validated ${bundle.packs.length} pack(s), bundle v${bundle.version}, bytes=${bytes.length}, sha256=${sha256.slice(0, 12)}...`
    );
    for (const p of bundle.packs) {
      console.log(`  - ${p.slug} (${p.license}, v${p.version}): ja=${p.ja.length}, en=${p.en.length}`);
    }

    if (opts.verifyCli) {
      const corpusArgs = opts.corpora.flatMap((c) => ["--corpus", c]);
      const dictArgs = opts.dict ? ["--dict", opts.dict] : [];
      for (const packPath of packPaths) {
        execFileSync(opts.verifyCli, ["verify-pack", ...dictArgs, "--pack", packPath, ...corpusArgs], {
          stdio: "inherit",
        });
      }
    }

    if (opts.outBundle) {
      const absOut = resolve(opts.outBundle);
      mkdirSync(dirname(absOut), { recursive: true });
      writeFileSync(absOut, bytes);
      console.log(`Wrote packs bundle to ${absOut}`);
    }
  } catch (err) {
    console.error(`Pack validation failed: ${err.message}`);
    process.exit(1);
  }
}
