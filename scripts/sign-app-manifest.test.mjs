import assert from "node:assert/strict";
import test from "node:test";
import { splitArtifactSpec } from "./sign-app-manifest.mjs";

test("splits Windows backslash absolute path without leaking drive letter into URL", () => {
  const res = splitArtifactSpec(
    "exe:/downloads/windows/YAIME-0.7.0-x64-setup.exe:D:\\a\\yaime\\out\\YAIME-0.7.0-x64-setup.exe"
  );
  assert.deepEqual(res, {
    kind: "exe",
    url: "/downloads/windows/YAIME-0.7.0-x64-setup.exe",
    rawPath: "D:\\a\\yaime\\out\\YAIME-0.7.0-x64-setup.exe",
  });
});

test("splits Windows forward-slash absolute path with full HTTPS origin URL", () => {
  const res = splitArtifactSpec(
    "portable_zip:https://yaime.caprer.co.jp/downloads/windows/YAIME-0.7.0-x64-portable.zip:C:/Users/runner/YAIME.zip"
  );
  assert.deepEqual(res, {
    kind: "portable_zip",
    url: "https://yaime.caprer.co.jp/downloads/windows/YAIME-0.7.0-x64-portable.zip",
    rawPath: "C:/Users/runner/YAIME.zip",
  });
});

test("splits POSIX macOS absolute path cleanly", () => {
  const res = splitArtifactSpec(
    "pkg:/downloads/macos/YAIME-0.7.0-17-arm64.pkg:/tmp/YAIME-0.7.0-17-arm64.pkg"
  );
  assert.deepEqual(res, {
    kind: "pkg",
    url: "/downloads/macos/YAIME-0.7.0-17-arm64.pkg",
    rawPath: "/tmp/YAIME-0.7.0-17-arm64.pkg",
  });
});

test("rejects URL with stray drive suffix or path traversal", () => {
  assert.throws(
    () => splitArtifactSpec("exe:/downloads/windows/YAIME.exe:D:D:\\a\\YAIME.exe"),
    /Invalid artifact URL path/
  );
  assert.throws(
    () => splitArtifactSpec("exe:/downloads/windows/YAIME.exe:bad:/tmp/YAIME.exe"),
    /Invalid artifact URL path/
  );
  assert.throws(
    () => splitArtifactSpec("exe:/downloads/../secret.exe:/tmp/secret.exe"),
    /Invalid artifact URL path/
  );
});
