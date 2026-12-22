import CryptoKit
import Foundation
import zlib

private enum DictUpdateError: LocalizedError {
    case invalidManifestURL
    case missingPublicKey
    case invalidResponse
    case tooLarge
    case badStatus(Int)
    case signatureMissingOrInvalid
    case manifestExpired
    case downgradeRejected
    case checksumMismatch
    case invalidArchive
    case decompressionFailed
    case engineRejected(String)

    var reasonCode: String {
        switch self {
        case .invalidManifestURL: return "invalid_manifest_url"
        case .missingPublicKey: return "missing_public_key"
        case .invalidResponse: return "invalid_response"
        case .tooLarge: return "too_large"
        case .badStatus(let code): return "http_\(code)"
        case .signatureMissingOrInvalid: return "bad_signature"
        case .manifestExpired: return "manifest_expired"
        case .downgradeRejected: return "downgrade_rejected"
        case .checksumMismatch: return "checksum_mismatch"
        case .invalidArchive: return "invalid_archive"
        case .decompressionFailed: return "gunzip_failed"
        case .engineRejected(let kind): return "engine_rejected_\(kind)"
        }
    }

    var errorDescription: String? {
        switch self {
        case .invalidManifestURL: return "配信 URL が不正です"
        case .missingPublicKey: return "署名検証用の公開鍵が未設定です"
        case .invalidResponse: return "サーバーからの応答が不正です"
        case .tooLarge: return "辞書サイズが上限を超えています"
        case .badStatus(let code): return "HTTP エラー (\(code))"
        case .signatureMissingOrInvalid: return "署名の検証に失敗しました"
        case .manifestExpired: return "配信マニフェストの有効期限が切れています"
        case .downgradeRejected: return "古い辞書バージョンへのダウングレードを拒否しました"
        case .checksumMismatch: return "SHA-256 チェックサムが一致しません"
        case .invalidArchive: return "アーカイブが破損しています"
        case .decompressionFailed: return "辞書の展開に失敗しました"
        case .engineRejected: return "辞書データの検証に失敗しました"
        }
    }
}

private struct DictManifest: Codable {
    let schema_version: Int
    let seq: Int?
    let generated_at: String?
    let expires_at: String?
    let overlay: OverlayEntry?
    let base: BaseEntry?
    let reranker: RerankerEntry?
    let converter: RerankerEntry?
    let converter_v2: RerankerEntry?
    let packs: PacksSection?

    struct PacksBundleEntry: Codable {
        let version: String
        let url: String
        let sha256: String
        let bytes: Int?
        let pack_count: Int?
    }

    struct PacksSection: Codable {
        let bundle: PacksBundleEntry?
        let revoked: [String]?
    }

    struct RerankerEntry: Codable {
        let version: String
        let url: String
        let sha256: String
        let bytes: Int?
        let license: String?
    }

    struct OverlayEntry: Codable {
        let version: String
        let url: String
        let sha256: String
        let bytes: Int?
        let counts: OverlayCounts?
    }

    struct OverlayCounts: Codable {
        let ja: Int?
        let en: Int?
        let corrections: Int?
    }

    struct BaseEntry: Codable {
        let version: String
        let format_version: Int
        let compression: String?
        let url: String
        let sha256: String
        let compressed_sha256: String?
        let uncompressed_bytes: Int?
        let compressed_bytes: Int?
    }
}

private struct ActiveDictCacheState: Codable {
    var last_manifest_seq: Int?
    var base_version: String?
    var base_file: String?
    var base_sha256: String?
    var overlay_version: String?
    var overlay_file: String?
    var overlay_sha256: String?
    var reranker_version: String?
    var reranker_file: String?
    var reranker_sha256: String?
    var packs_version: String?
    var packs_file: String?
    var packs_sha256: String?
    var revoked_packs: [String]?
    var manifest_etag: String?
    var last_checked_at: String?
}

@MainActor
final class DictionaryUpdateStatus: ObservableObject {
    static let shared = DictionaryUpdateStatus()

    @Published var isChecking: Bool = false
    @Published var baseVersion: String = "bundled"
    @Published var overlayVersion: String = "なし"
    @Published var overlayCountsSummary: String = "0 語"
    @Published var packsSummary: String = "未取得"
    @Published var rerankerStatus: String = "未適用（基本辞書で動作）"
    @Published var lastCheckedAt: String = "未確認"
    @Published var statusMessage: String = ""

    private init() {}

    func refreshFromEngine(lastChecked: String? = nil, statusMessage: String? = nil) {
        let info = YaimeSharedEngine.shared.getDictInfo()
        let bundledVer = DictionaryUpdater.bundledBaseVersionString
        if info.base_version == "bundled" && !bundledVer.isEmpty {
            self.baseVersion = "\(bundledVer) (同梱)"
        } else {
            self.baseVersion = info.base_version
        }
        if let ov = info.overlay_version, !ov.isEmpty {
            self.overlayVersion = ov
            self.overlayCountsSummary = "日 \(info.overlay_ja_count) / 英 \(info.overlay_en_count) / 補正 \(info.overlay_correction_count)"
        } else {
            self.overlayVersion = "なし"
            self.overlayCountsSummary = "未適用"
        }
        if let pv = info.packs_version, !pv.isEmpty {
            let count = YaimeSharedEngine.shared.listPacks().count
            let active = info.enabled_packs_count ?? 0
            self.packsSummary = "\(pv)（利用可能 \(count) / 有効 \(active)）"
        } else {
            self.packsSummary = "未取得"
        }
        let rr = YaimeSharedEngine.shared.getRerankerInfo()
        if rr.ready {
            let name = rr.model_name ?? "Nazuna"
            let quant = rr.quant_type ?? "GGUF"
            self.rerankerStatus = "\(name) (\(quant) / \(rr.layers)L)"
        } else {
            self.rerankerStatus = "未適用（署名付き配信で自動導入）"
        }
        if let lc = lastChecked, !lc.isEmpty {
            self.lastCheckedAt = lc
        }
        if let msg = statusMessage {
            self.statusMessage = msg
        }
    }
}

/// Downloads and hot-swaps 2-tier dictionary updates (overlay JSON + gzipped base dict)
/// and optional Nazuna neural reranker models into Application Support using versioned filenames
/// so active mmap files are never overwritten.
final class DictionaryUpdater: @unchecked Sendable {
    static let shared = DictionaryUpdater()

    private static let defaultManifestURL = "https://yaime.caprer.co.jp/v1/dict/manifest.json"
    private static let maxManifestBytes = 256 * 1024
    private static let maxOverlayBytes = 10 * 1024 * 1024
    private static let maxPacksBytes = 8 * 1024 * 1024
    private static let maxRerankerBytes = 128 * 1024 * 1024
    private static let maxCompressedBaseBytes = 80 * 1024 * 1024
    private static let maxUncompressedBaseBytes = 150_000_000
    private static let checkIntervalSeconds: TimeInterval = 6 * 3600

    static var bundledBaseVersionString: String {
        (Bundle.main.infoDictionary?["YAIMEBundledBaseDictVersion"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
    }

    private let cacheDirectory: URL
    private let modelsDirectory: URL
    private let stateURL: URL
    private let manifestURL: URL?
    private let publicKeyBase64: String
    private let updateQueue = DispatchQueue(label: "dev.yaime.inputmethod.YAIME.dictUpdater", qos: .utility)
    private let isoFormatter: ISO8601DateFormatter
    private var schedulerTimer: DispatchSourceTimer?
    private var schedulerStarted = false
    private var isChecking = false

    private init() {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let yaimeDir = appSupport.appendingPathComponent("YAIME", isDirectory: true)
        self.cacheDirectory = yaimeDir.appendingPathComponent("dict_cache", isDirectory: true)
        self.modelsDirectory = yaimeDir.appendingPathComponent("models", isDirectory: true)
        self.stateURL = cacheDirectory.appendingPathComponent("active.json")
        try? FileManager.default.createDirectory(at: cacheDirectory, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: modelsDirectory, withIntermediateDirectories: true)

        let infoManifest = (Bundle.main.infoDictionary?["YAIMEDictManifestURL"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let envManifest = ProcessInfo.processInfo.environment["YAIME_DICT_MANIFEST_URL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let rawManifest = !infoManifest.isEmpty ? infoManifest : (!envManifest.isEmpty ? envManifest : Self.defaultManifestURL)
        self.manifestURL = URL(string: rawManifest)

        let infoPubKey = (Bundle.main.infoDictionary?["YAIMEDictPublicKey"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let envPubKey = ProcessInfo.processInfo.environment["YAIME_DICT_PUBLIC_KEY"]?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        self.publicKeyBase64 = !infoPubKey.isEmpty ? infoPubKey : envPubKey

        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withInternetDateTime]
        self.isoFormatter = fmt
    }

    func applyCachedDictionaries(using engine: YaimeSharedEngine) {
        try? FileManager.default.createDirectory(at: cacheDirectory, withIntermediateDirectories: true)
        var state = loadState()
        var dirty = false
        let bundledBase = Self.bundledBaseVersionString

        if let baseFile = state.base_file, !baseFile.isEmpty {
            let cachedIsNewerThanBundled = bundledBase.isEmpty
                || compareVersion(remote: state.base_version ?? "", current: bundledBase) == .newer
            let url = cacheDirectory.appendingPathComponent(safeBasename(baseFile))
            let shaOk = state.base_sha256.map { expected in
                expected.isEmpty || sha256HexFile(url: url)?.caseInsensitiveCompare(expected) == .orderedSame
            } ?? true
            if cachedIsNewerThanBundled, FileManager.default.fileExists(atPath: url.path), shaOk {
                let ok = engine.reloadBaseDict(path: url.path, version: state.base_version)
                if !ok {
                    try? FileManager.default.removeItem(at: url)
                    state.base_file = nil
                    state.base_version = nil
                    state.base_sha256 = nil
                    state.manifest_etag = nil
                    dirty = true
                }
            } else {
                try? FileManager.default.removeItem(at: url)
                state.base_file = nil
                state.base_version = nil
                state.base_sha256 = nil
                state.manifest_etag = nil
                dirty = true
            }
        }

        if let overlayFile = state.overlay_file, !overlayFile.isEmpty {
            let url = cacheDirectory.appendingPathComponent(safeBasename(overlayFile))
            let shaOk = state.overlay_sha256.map { expected in
                expected.isEmpty || sha256HexFile(url: url)?.caseInsensitiveCompare(expected) == .orderedSame
            } ?? true
            if FileManager.default.fileExists(atPath: url.path), shaOk {
                let ok = engine.reloadOverlayDict(path: url.path)
                if !ok {
                    try? FileManager.default.removeItem(at: url)
                    state.overlay_file = nil
                    state.overlay_version = nil
                    state.overlay_sha256 = nil
                    state.manifest_etag = nil
                    dirty = true
                }
            } else {
                try? FileManager.default.removeItem(at: url)
                state.overlay_file = nil
                state.overlay_version = nil
                state.overlay_sha256 = nil
                state.manifest_etag = nil
                dirty = true
            }
        }

        if let packsFile = state.packs_file, !packsFile.isEmpty {
            let url = cacheDirectory.appendingPathComponent(safeBasename(packsFile))
            let shaOk = state.packs_sha256.map { expected in
                expected.isEmpty || sha256HexFile(url: url)?.caseInsensitiveCompare(expected) == .orderedSame
            } ?? true
            if FileManager.default.fileExists(atPath: url.path), shaOk {
                let ok = engine.reloadPacksBundle(path: url.path, revoked: state.revoked_packs ?? [])
                if !ok {
                    try? FileManager.default.removeItem(at: url)
                    state.packs_file = nil
                    state.packs_version = nil
                    state.packs_sha256 = nil
                    state.manifest_etag = nil
                    dirty = true
                }
            } else {
                try? FileManager.default.removeItem(at: url)
                state.packs_file = nil
                state.packs_version = nil
                state.packs_sha256 = nil
                state.manifest_etag = nil
                dirty = true
            }
        }

        if let rrFile = state.reranker_file, !rrFile.isEmpty {
            let url = modelsDirectory.appendingPathComponent(safeBasename(rrFile))
            let shaOk = state.reranker_sha256.map { expected in
                expected.isEmpty || sha256HexFile(url: url)?.caseInsensitiveCompare(expected) == .orderedSame
            } ?? true
            if FileManager.default.fileExists(atPath: url.path), shaOk {
                let ok = engine.loadReranker(path: url.path)
                if !ok {
                    try? FileManager.default.removeItem(at: url)
                    state.reranker_file = nil
                    state.reranker_version = nil
                    state.reranker_sha256 = nil
                    state.manifest_etag = nil
                    dirty = true
                }
            } else {
                try? FileManager.default.removeItem(at: url)
                state.reranker_file = nil
                state.reranker_version = nil
                state.reranker_sha256 = nil
                state.manifest_etag = nil
                dirty = true
            }
        }

        if dirty {
            saveState(state)
        }
        cleanupOrphans(keeping: state)

        let checkedLabel = state.last_checked_at
        DispatchQueue.main.async {
            DictionaryUpdateStatus.shared.refreshFromEngine(lastChecked: checkedLabel)
        }
    }

    func startBackgroundScheduler() {
        updateQueue.async { [weak self] in
            guard let self = self, !self.schedulerStarted else { return }
            self.schedulerStarted = true

            self.updateQueue.asyncAfter(deadline: .now() + 10) { [weak self] in
                self?.checkForUpdates(force: false)
            }

            let timer = DispatchSource.makeTimerSource(queue: self.updateQueue)
            timer.schedule(
                deadline: .now() + Self.checkIntervalSeconds,
                repeating: Self.checkIntervalSeconds,
                leeway: .seconds(300)
            )
            timer.setEventHandler { [weak self] in
                self?.checkForUpdates(force: false)
            }
            timer.resume()
            self.schedulerTimer = timer
        }
    }

    func checkForUpdates(force: Bool = false) {
        updateQueue.async { [weak self] in
            guard let self = self else { return }
            if self.isChecking {
                return
            }
            if !force && !YaimeSharedEngine.shared.getConfig().auto_dict_update {
                return
            }
            guard let manifestURL = self.manifestURL,
                  manifestURL.scheme == "https",
                  let expectedHost = manifestURL.host, !expectedHost.isEmpty else {
                self.publishStatus(checking: false, lastChecked: nil, message: "配信 URL が無効です")
                return
            }

            self.isChecking = true
            self.publishStatus(checking: true, lastChecked: nil, message: "辞書の更新を確認中…")
            defer { self.isChecking = false }

            do {
                var state = self.loadState()
                let nowIso = self.isoFormatter.string(from: Date())
                var manifestHeaders: [String: String] = ["Accept": "application/json"]
                if !force, let etag = state.manifest_etag, !etag.isEmpty {
                    manifestHeaders["If-None-Match"] = etag
                }

                let manifestResp = try self.downloadSync(
                    url: manifestURL,
                    expectedHost: expectedHost,
                    maxBytes: Self.maxManifestBytes,
                    headers: manifestHeaders,
                    allowNotModified: true
                )

                if manifestResp.statusCode == 304 {
                    state.last_checked_at = nowIso
                    self.saveState(state)
                    self.publishStatus(checking: false, lastChecked: nowIso, message: "最新の辞書を利用中です")
                    AnalyticsManager.shared.sendImmediate("dict_update_checked", properties: [
                        "status": "not_modified",
                        "force": force,
                    ])
                    return
                }

                try self.verifySignature(
                    data: manifestResp.data,
                    signatureHeader: manifestResp.signatureHeader
                )

                let manifest = try JSONDecoder().decode(DictManifest.self, from: manifestResp.data)
                guard manifest.schema_version == 1 else {
                    throw DictUpdateError.invalidResponse
                }
                guard let expStr = manifest.expires_at?.trimmingCharacters(in: .whitespacesAndNewlines),
                      !expStr.isEmpty,
                      let expDate = self.parseIsoDate(expStr),
                      expDate >= Date()
                else {
                    throw DictUpdateError.manifestExpired
                }
                guard let seq = manifest.seq, seq >= 1 else {
                    throw DictUpdateError.downgradeRejected
                }
                if let lastSeq = state.last_manifest_seq, seq < lastSeq {
                    throw DictUpdateError.downgradeRejected
                }
                state.last_manifest_seq = max(state.last_manifest_seq ?? 0, seq)

                var updatedOverlay = false
                var updatedBase = false
                var updatedReranker = false
                var updatedPacks = false

                // Layer 1: Overlay JSON
                if let ov = manifest.overlay, !ov.version.isEmpty {
                    let order = self.compareVersion(remote: ov.version, current: state.overlay_version)
                    if order == .newer {
                        guard ov.sha256.count == 64 else {
                            throw DictUpdateError.invalidResponse
                        }
                        let ovURL = try self.resolveDownloadURL(ov.url, relativeTo: manifestURL, expectedHost: expectedHost)
                        let ovResp = try self.downloadSync(
                            url: ovURL,
                            expectedHost: expectedHost,
                            maxBytes: Self.maxOverlayBytes
                        )
                        let actualSha = self.sha256Hex(ovResp.data)
                        guard actualSha.caseInsensitiveCompare(ov.sha256) == .orderedSame else {
                            throw DictUpdateError.checksumMismatch
                        }

                        let filename = "overlay-\(self.safeSlug(ov.version))-\(String(actualSha.prefix(8))).json"
                        let targetURL = self.cacheDirectory.appendingPathComponent(filename)
                        try self.atomicWrite(ovResp.data, to: targetURL)

                        guard YaimeSharedEngine.shared.reloadOverlayDict(path: targetURL.path) else {
                            try? FileManager.default.removeItem(at: targetURL)
                            throw DictUpdateError.engineRejected("overlay")
                        }

                        let prevFile = state.overlay_file
                        state.overlay_version = ov.version
                        state.overlay_file = filename
                        state.overlay_sha256 = actualSha
                        self.saveState(state)
                        if let prev = prevFile, prev != filename {
                            try? FileManager.default.removeItem(
                                at: self.cacheDirectory.appendingPathComponent(self.safeBasename(prev))
                            )
                        }
                        updatedOverlay = true
                        AnalyticsManager.shared.sendImmediate("dict_overlay_updated", properties: [
                            "version": ov.version,
                            "bytes": ovResp.data.count,
                            "force": force,
                        ])
                    }
                } else if state.overlay_file != nil || state.overlay_version != nil {
                    YaimeSharedEngine.shared.clearOverlayDict()
                    if let prev = state.overlay_file {
                        try? FileManager.default.removeItem(
                            at: self.cacheDirectory.appendingPathComponent(self.safeBasename(prev))
                        )
                    }
                    state.overlay_version = nil
                    state.overlay_file = nil
                    state.overlay_sha256 = nil
                    self.saveState(state)
                    updatedOverlay = true
                }

                // Layer 2: Base Dict (.dict.gz)
                if let base = manifest.base,
                   base.format_version == 1,
                   !base.version.isEmpty,
                   (base.compression == nil || base.compression == "gzip") {
                    let bundledBase = Self.bundledBaseVersionString
                    let effectiveCurrentBase = state.base_version ?? (bundledBase.isEmpty ? nil : bundledBase)
                    let order = self.compareVersion(remote: base.version, current: effectiveCurrentBase)
                    if order == .newer {
                        guard base.sha256.count == 64 else {
                            throw DictUpdateError.invalidResponse
                        }
                        let baseURL = try self.resolveDownloadURL(base.url, relativeTo: manifestURL, expectedHost: expectedHost)
                        let baseResp = try self.downloadSync(
                            url: baseURL,
                            expectedHost: expectedHost,
                            maxBytes: Self.maxCompressedBaseBytes
                        )
                        if let compSha = base.compressed_sha256, !compSha.isEmpty {
                            let actualCompSha = self.sha256Hex(baseResp.data)
                            guard actualCompSha.caseInsensitiveCompare(compSha) == .orderedSame else {
                                throw DictUpdateError.checksumMismatch
                            }
                        }

                        let stagingName = ".base-\(UUID().uuidString.lowercased()).tmp"
                        let stagingURL = self.cacheDirectory.appendingPathComponent(stagingName)
                        defer { try? FileManager.default.removeItem(at: stagingURL) }

                        let uncompSha = try self.gunzipToFile(
                            compressedData: baseResp.data,
                            destinationURL: stagingURL,
                            maxOutputBytes: Self.maxUncompressedBaseBytes
                        )
                        guard uncompSha.caseInsensitiveCompare(base.sha256) == .orderedSame else {
                            throw DictUpdateError.checksumMismatch
                        }

                        let filename = "base-\(self.safeSlug(base.version))-\(String(uncompSha.prefix(8))).dict"
                        let targetURL = self.cacheDirectory.appendingPathComponent(filename)
                        if FileManager.default.fileExists(atPath: targetURL.path) {
                            try? FileManager.default.removeItem(at: targetURL)
                        }
                        try FileManager.default.moveItem(at: stagingURL, to: targetURL)

                        guard YaimeSharedEngine.shared.reloadBaseDict(path: targetURL.path, version: base.version) else {
                            try? FileManager.default.removeItem(at: targetURL)
                            throw DictUpdateError.engineRejected("base")
                        }

                        let prevFile = state.base_file
                        state.base_version = base.version
                        state.base_file = filename
                        state.base_sha256 = uncompSha
                        self.saveState(state)
                        if let prev = prevFile, prev != filename {
                            try? FileManager.default.removeItem(
                                at: self.cacheDirectory.appendingPathComponent(self.safeBasename(prev))
                            )
                        }
                        updatedBase = true
                        AnalyticsManager.shared.sendImmediate("dict_base_updated", properties: [
                            "version": base.version,
                            "compressed_bytes": baseResp.data.count,
                            "force": force,
                        ])
                    }
                }

                // Layer 3: Neural Converter / Reranker (.gguf)
                // v0.7.0+ prefers `converter_v2` (char_kana + fusion metadata) while keeping
                // legacy `converter` intact for v0.6.0 clients.
                let desiredModel: DictManifest.RerankerEntry? =
                    (manifest.converter_v2.flatMap { !$0.version.isEmpty ? $0 : nil })
                    ?? (manifest.converter.flatMap { !$0.version.isEmpty ? $0 : nil })
                    ?? (manifest.reranker.flatMap { !$0.version.isEmpty ? $0 : nil })
                if let rr = desiredModel {
                    let order = self.compareVersion(remote: rr.version, current: state.reranker_version)
                    if order == .newer {
                        guard rr.sha256.count == 64 else {
                            throw DictUpdateError.invalidResponse
                        }
                        let rrURL = try self.resolveDownloadURL(rr.url, relativeTo: manifestURL, expectedHost: expectedHost)
                        let rrResp = try self.downloadSync(
                            url: rrURL,
                            expectedHost: expectedHost,
                            maxBytes: Self.maxRerankerBytes
                        )
                        let actualSha = self.sha256Hex(rrResp.data)
                        guard actualSha.caseInsensitiveCompare(rr.sha256) == .orderedSame else {
                            throw DictUpdateError.checksumMismatch
                        }

                        let filename = "reranker-\(self.safeSlug(rr.version))-\(String(actualSha.prefix(8))).gguf"
                        let targetURL = self.modelsDirectory.appendingPathComponent(filename)
                        try self.atomicWrite(rrResp.data, to: targetURL)

                        guard YaimeSharedEngine.shared.loadReranker(path: targetURL.path) else {
                            try? FileManager.default.removeItem(at: targetURL)
                            throw DictUpdateError.engineRejected("reranker")
                        }

                        let prevFile = state.reranker_file
                        state.reranker_version = rr.version
                        state.reranker_file = filename
                        state.reranker_sha256 = actualSha
                        self.saveState(state)
                        if let prev = prevFile, prev != filename {
                            try? FileManager.default.removeItem(
                                at: self.modelsDirectory.appendingPathComponent(self.safeBasename(prev))
                            )
                        }
                        updatedReranker = true
                    }
                }

                // Layer 4: Community Dictionary Packs Single-Bundle Sync + Revocation (L5/L6/L7)
                if let packs = manifest.packs, let pBundle = packs.bundle, !pBundle.version.isEmpty {
                    let remoteRevoked = (packs.revoked ?? []).sorted()
                    let order = self.compareVersion(remote: pBundle.version, current: state.packs_version)
                    if order == .newer {
                        guard pBundle.sha256.count == 64 else {
                            throw DictUpdateError.invalidResponse
                        }
                        let pkURL = try self.resolveDownloadURL(
                            pBundle.url,
                            relativeTo: manifestURL,
                            expectedHost: expectedHost
                        )
                        let pkResp = try self.downloadSync(
                            url: pkURL,
                            expectedHost: expectedHost,
                            maxBytes: Self.maxPacksBytes
                        )
                        let actualSha = self.sha256Hex(pkResp.data)
                        guard actualSha.caseInsensitiveCompare(pBundle.sha256) == .orderedSame else {
                            throw DictUpdateError.checksumMismatch
                        }

                        let filename = "packs-\(self.safeSlug(pBundle.version))-\(String(actualSha.prefix(8))).json"
                        let targetURL = self.cacheDirectory.appendingPathComponent(filename)
                        try self.atomicWrite(pkResp.data, to: targetURL)

                        guard YaimeSharedEngine.shared.reloadPacksBundle(
                            path: targetURL.path,
                            revoked: remoteRevoked
                        ) else {
                            try? FileManager.default.removeItem(at: targetURL)
                            throw DictUpdateError.engineRejected("packs")
                        }

                        let prevFile = state.packs_file
                        state.packs_version = pBundle.version
                        state.packs_file = filename
                        state.packs_sha256 = actualSha
                        state.revoked_packs = remoteRevoked
                        self.saveState(state)
                        if let prev = prevFile, prev != filename {
                            try? FileManager.default.removeItem(
                                at: self.cacheDirectory.appendingPathComponent(self.safeBasename(prev))
                            )
                        }
                        updatedPacks = true
                    } else if (state.revoked_packs ?? []).sorted() != remoteRevoked,
                              let existingFile = state.packs_file, !existingFile.isEmpty {
                        let targetURL = self.cacheDirectory.appendingPathComponent(self.safeBasename(existingFile))
                        _ = YaimeSharedEngine.shared.reloadPacksBundle(path: targetURL.path, revoked: remoteRevoked)
                        state.revoked_packs = remoteRevoked
                        self.saveState(state)
                        updatedPacks = true
                    }
                } else if state.packs_file != nil || state.packs_version != nil {
                    YaimeSharedEngine.shared.clearPacksBundle()
                    if let prev = state.packs_file {
                        try? FileManager.default.removeItem(
                            at: self.cacheDirectory.appendingPathComponent(self.safeBasename(prev))
                        )
                    }
                    state.packs_version = nil
                    state.packs_file = nil
                    state.packs_sha256 = nil
                    state.revoked_packs = nil
                    self.saveState(state)
                    updatedPacks = true
                }

                state.manifest_etag = manifestResp.etag
                state.last_checked_at = nowIso
                self.saveState(state)
                self.cleanupOrphans(keeping: state)

                let summary: String
                if updatedBase || updatedOverlay || updatedReranker || updatedPacks {
                    var parts: [String] = []
                    if updatedBase { parts.append("ベース辞書") }
                    if updatedOverlay { parts.append("追加辞書") }
                    if updatedPacks { parts.append("共有辞書パック") }
                    if updatedReranker { parts.append("AIモデル") }
                    summary = "\(parts.joined(separator: "・"))を更新しました"
                } else {
                    summary = "最新の辞書を利用中です"
                }
                self.publishStatus(checking: false, lastChecked: nowIso, message: summary)
                AnalyticsManager.shared.sendImmediate("dict_update_checked", properties: [
                    "status": (updatedBase || updatedOverlay) ? "updated" : "up_to_date",
                    "updated_overlay": updatedOverlay,
                    "updated_base": updatedBase,
                    "force": force,
                ])
            } catch let err as DictUpdateError {
                self.publishStatus(
                    checking: false,
                    lastChecked: nil,
                    message: "更新失敗: \(err.localizedDescription)"
                )
                AnalyticsManager.shared.sendImmediate("dict_update_failed", properties: [
                    "reason": err.reasonCode,
                    "force": force,
                ])
            } catch {
                self.publishStatus(
                    checking: false,
                    lastChecked: nil,
                    message: "更新失敗: 通信エラー"
                )
                AnalyticsManager.shared.sendImmediate("dict_update_failed", properties: [
                    "reason": "network_or_io_error",
                    "force": force,
                ])
            }
        }
    }

    private func resolveDownloadURL(_ raw: String, relativeTo manifestURL: URL, expectedHost: String) throws -> URL {
        guard let url = URL(string: raw, relativeTo: manifestURL)?.absoluteURL,
              url.scheme == "https",
              url.host == expectedHost else {
            throw DictUpdateError.invalidResponse
        }
        return url
    }

    private enum VersionOrder {
        case newer
        case same
        case older
    }

    private func compareVersion(remote: String, current: String?) -> VersionOrder {
        guard let currentRaw = current?.trimmingCharacters(in: .whitespacesAndNewlines),
              !currentRaw.isEmpty,
              currentRaw != "bundled" else {
            return .newer
        }
        let stripV: (String) -> String = { s in
            let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.hasPrefix("v") || trimmed.hasPrefix("V") {
                return String(trimmed.dropFirst())
            }
            return trimmed
        }
        let r = stripV(remote)
        let c = stripV(currentRaw)
        if r == c {
            return .same
        }
        let splitParts: (String) -> [String] = { s in
            s.split { $0 == "." || $0 == "-" || $0 == "_" }.map(String.init)
        }
        let rParts = splitParts(r)
        let cParts = splitParts(c)
        let count = max(rParts.count, cParts.count)
        for i in 0..<count {
            let rp = i < rParts.count ? rParts[i] : "0"
            let cp = i < cParts.count ? cParts[i] : "0"
            if let ri = Int(rp), let ci = Int(cp) {
                if ri != ci { return ri > ci ? .newer : .older }
            } else if rp != cp {
                let cmp = rp.compare(cp, options: .numeric)
                return cmp == .orderedDescending ? .newer : .older
            }
        }
        return .same
    }

    private func verifySignature(data: Data, signatureHeader: String?) throws {
        // Fail closed if public key is absent; supports comma/whitespace-separated key rotation.
        let keyTokens = publicKeyBase64
            .components(separatedBy: CharacterSet(charactersIn: ", \t\r\n"))
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !keyTokens.isEmpty else {
            throw DictUpdateError.missingPublicKey
        }
        guard let sigStr = signatureHeader?.trimmingCharacters(in: .whitespacesAndNewlines),
              let sigData = Data(base64Encoded: sigStr) else {
            throw DictUpdateError.signatureMissingOrInvalid
        }
        for keyB64 in keyTokens {
            guard let pubData = Data(base64Encoded: keyB64),
                  let pubKey = try? Curve25519.Signing.PublicKey(rawRepresentation: pubData) else {
                continue
            }
            if pubKey.isValidSignature(sigData, for: data) {
                return
            }
        }
        throw DictUpdateError.signatureMissingOrInvalid
    }

    private func parseIsoDate(_ raw: String) -> Date? {
        if let d = isoFormatter.date(from: raw) {
            return d
        }
        let frac = ISO8601DateFormatter()
        frac.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return frac.date(from: raw)
    }

    private func sha256HexFile(url: URL) -> String? {
        guard let handle = try? FileHandle(forReadingFrom: url) else {
            return nil
        }
        defer { try? handle.close() }
        var hasher = SHA256()
        while true {
            let chunk = (try? handle.read(upToCount: 64 * 1024)) ?? Data()
            if chunk.isEmpty {
                break
            }
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private struct DownloadResult {
        let statusCode: Int
        let etag: String?
        let signatureHeader: String?
        let data: Data
    }

    private func downloadSync(
        url: URL,
        expectedHost: String,
        maxBytes: Int,
        headers: [String: String] = [:],
        allowNotModified: Bool = false
    ) throws -> DownloadResult {
        var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData)
        req.timeoutInterval = 30
        for (k, v) in headers {
            req.setValue(v, forHTTPHeaderField: k)
        }

        let sem = DispatchSemaphore(value: 0)
        var outcome: Result<DownloadResult, Error>?

        let delegate = BoundedDownloader(
            expectedHost: expectedHost,
            maxBytes: maxBytes,
            allowNotModified: allowNotModified
        ) { result in
            outcome = result
            sem.signal()
        }
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 30
        cfg.timeoutIntervalForResource = 120
        let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
        session.dataTask(with: req).resume()
        _ = sem.wait(timeout: .now() + 125)

        switch outcome {
        case .success(let res):
            return res
        case .failure(let err):
            throw err
        case nil:
            session.invalidateAndCancel()
            throw DictUpdateError.invalidResponse
        }
    }

    private func gunzipToFile(
        compressedData: Data,
        destinationURL: URL,
        maxOutputBytes: Int
    ) throws -> String {
        guard !compressedData.isEmpty else {
            throw DictUpdateError.invalidArchive
        }
        FileManager.default.createFile(atPath: destinationURL.path, contents: nil)
        let handle = try FileHandle(forWritingTo: destinationURL)
        defer { try? handle.close() }

        var stream = z_stream()
        let initRc = inflateInit2_(&stream, 15 + 16, ZLIB_VERSION, Int32(MemoryLayout<z_stream>.size))
        guard initRc == Z_OK else {
            throw DictUpdateError.decompressionFailed
        }
        defer { inflateEnd(&stream) }

        var hasher = SHA256()
        var totalOut = 0
        let chunkLen = 64 * 1024
        var outBuf = [UInt8](repeating: 0, count: chunkLen)

        try compressedData.withUnsafeBytes { rawIn in
            guard let basePtr = rawIn.bindMemory(to: Bytef.self).baseAddress else {
                throw DictUpdateError.invalidArchive
            }
            stream.next_in = UnsafeMutablePointer(mutating: basePtr)
            stream.avail_in = uInt(compressedData.count)

            while true {
                var produced = 0
                let rc: Int32 = outBuf.withUnsafeMutableBufferPointer { rawOut in
                    stream.next_out = rawOut.baseAddress
                    stream.avail_out = uInt(chunkLen)
                    let stepRc = inflate(&stream, Z_NO_FLUSH)
                    produced = chunkLen - Int(stream.avail_out)
                    return stepRc
                }

                if produced > 0 {
                    if totalOut + produced > maxOutputBytes {
                        throw DictUpdateError.tooLarge
                    }
                    totalOut += produced
                    let slice = Data(outBuf[0..<produced])
                    hasher.update(data: slice)
                    try handle.write(contentsOf: slice)
                }

                if rc == Z_STREAM_END {
                    break
                }
                if rc != Z_OK {
                    throw DictUpdateError.decompressionFailed
                }
                if produced == 0 && stream.avail_in == 0 {
                    throw DictUpdateError.decompressionFailed
                }
            }
        }

        guard totalOut > 0 else {
            throw DictUpdateError.invalidArchive
        }
        try handle.synchronize()
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private func safeSlug(_ raw: String) -> String {
        let allowed = CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-")
        var cleaned = String(raw.unicodeScalars.map { allowed.contains($0) ? Character($0) : "_" })
        while cleaned.contains("..") {
            cleaned = cleaned.replacingOccurrences(of: "..", with: "_")
        }
        cleaned = String(cleaned.trimmingCharacters(in: CharacterSet(charactersIn: ".")).prefix(48))
        return cleaned.isEmpty ? "v" : cleaned
    }

    private func safeBasename(_ name: String) -> String {
        URL(fileURLWithPath: name).lastPathComponent
    }

    private func loadState() -> ActiveDictCacheState {
        guard let data = try? Data(contentsOf: stateURL),
              let state = try? JSONDecoder().decode(ActiveDictCacheState.self, from: data) else {
            return ActiveDictCacheState()
        }
        return state
    }

    private func saveState(_ state: ActiveDictCacheState) {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? enc.encode(state) else { return }
        try? atomicWrite(data, to: stateURL)
    }

    private func atomicWrite(_ data: Data, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let tmp = url.deletingLastPathComponent().appendingPathComponent(".\(url.lastPathComponent).tmp.\(ProcessInfo.processInfo.processIdentifier)")
        try data.write(to: tmp, options: [])
        _ = try FileManager.default.replaceItemAt(url, withItemAt: tmp)
    }

    private func cleanupOrphans(keeping state: ActiveDictCacheState) {
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: cacheDirectory,
            includingPropertiesForKeys: nil
        ) else {
            return
        }
        let keepBase = state.base_file.map { safeBasename($0) }
        let keepOverlay = state.overlay_file.map { safeBasename($0) }
        let keepPacks = state.packs_file.map { safeBasename($0) }
        for url in entries {
            let name = url.lastPathComponent
            if name == "active.json" || name == keepBase || name == keepOverlay || name == keepPacks {
                continue
            }
            if name.hasPrefix("base-") || name.hasPrefix("overlay-") || name.hasPrefix("packs-") || name.hasPrefix(".") {
                try? FileManager.default.removeItem(at: url)
            }
        }
        if let modelEntries = try? FileManager.default.contentsOfDirectory(
            at: modelsDirectory,
            includingPropertiesForKeys: nil
        ) {
            let keepReranker = state.reranker_file.map { safeBasename($0) }
            for url in modelEntries {
                let name = url.lastPathComponent
                if name == "active_reranker.gguf" || name == keepReranker {
                    continue
                }
                if name.hasPrefix("reranker-") || name.hasPrefix(".") {
                    try? FileManager.default.removeItem(at: url)
                }
            }
        }
    }

    private func publishStatus(checking: Bool, lastChecked: String?, message: String) {
        DispatchQueue.main.async {
            DictionaryUpdateStatus.shared.isChecking = checking
            DictionaryUpdateStatus.shared.refreshFromEngine(lastChecked: lastChecked, statusMessage: message)
        }
    }

    private final class BoundedDownloader: NSObject, URLSessionDataDelegate, @unchecked Sendable {
        private let expectedHost: String
        private let maxBytes: Int
        private let allowNotModified: Bool
        private let completion: (Result<DownloadResult, Error>) -> Void

        private var data = Data()
        private var statusCode = 0
        private var etag: String?
        private var signatureHeader: String?
        private var failure: Error?
        private var finished = false

        init(
            expectedHost: String,
            maxBytes: Int,
            allowNotModified: Bool,
            completion: @escaping (Result<DownloadResult, Error>) -> Void
        ) {
            self.expectedHost = expectedHost
            self.maxBytes = maxBytes
            self.allowNotModified = allowNotModified
            self.completion = completion
        }

        func urlSession(
            _ session: URLSession,
            task: URLSessionTask,
            willPerformHTTPRedirection response: HTTPURLResponse,
            newRequest request: URLRequest,
            completionHandler: @escaping (URLRequest?) -> Void
        ) {
            guard request.url?.scheme == "https", request.url?.host == expectedHost else {
                failure = DictUpdateError.invalidResponse
                completionHandler(nil)
                return
            }
            completionHandler(request)
        }

        func urlSession(
            _ session: URLSession,
            dataTask: URLSessionDataTask,
            didReceive response: URLResponse,
            completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
        ) {
            guard let http = response as? HTTPURLResponse,
                  http.url?.scheme == "https",
                  http.url?.host == expectedHost else {
                failure = DictUpdateError.invalidResponse
                completionHandler(.cancel)
                return
            }
            if allowNotModified && http.statusCode == 304 {
                self.statusCode = 304
                self.etag = http.value(forHTTPHeaderField: "ETag")
                completionHandler(.allow)
                return
            }
            guard http.statusCode == 200 else {
                failure = DictUpdateError.badStatus(http.statusCode)
                completionHandler(.cancel)
                return
            }
            if http.expectedContentLength > 0 && http.expectedContentLength > Int64(maxBytes) {
                failure = DictUpdateError.tooLarge
                completionHandler(.cancel)
                return
            }
            self.statusCode = http.statusCode
            self.etag = http.value(forHTTPHeaderField: "ETag")
            self.signatureHeader = http.value(forHTTPHeaderField: "X-YAIME-Signature")
            completionHandler(.allow)
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive chunk: Data) {
            guard data.count + chunk.count <= maxBytes else {
                failure = DictUpdateError.tooLarge
                dataTask.cancel()
                return
            }
            data.append(chunk)
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            if !finished {
                finished = true
                if let err = failure ?? error {
                    completion(.failure(err))
                } else {
                    completion(.success(DownloadResult(
                        statusCode: statusCode,
                        etag: etag,
                        signatureHeader: signatureHeader,
                        data: data
                    )))
                }
            }
            session.finishTasksAndInvalidate()
        }
    }
}
