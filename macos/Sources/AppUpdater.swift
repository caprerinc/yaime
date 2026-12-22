import Cocoa
import CryptoKit
import Foundation

private enum AppUpdateError: LocalizedError {
    case invalidURL
    case invalidResponse
    case tooLarge
    case badStatus(Int)
    case missingPublicKey
    case badSignature
    case manifestExpired
    case rollbackRejected
    case schemaMismatch

    var reasonCode: String {
        switch self {
        case .invalidURL: return "invalid_url"
        case .invalidResponse: return "invalid_response"
        case .tooLarge: return "too_large"
        case .badStatus(let code): return "http_\(code)"
        case .missingPublicKey: return "missing_public_key"
        case .badSignature: return "bad_signature"
        case .manifestExpired: return "manifest_expired"
        case .rollbackRejected: return "rollback_rejected"
        case .schemaMismatch: return "schema_mismatch"
        }
    }

    var errorDescription: String? {
        switch self {
        case .invalidURL: return "更新確認 URL が不正です"
        case .invalidResponse: return "サーバー応答が不正です"
        case .tooLarge: return "更新情報サイズが上限を超えています"
        case .badStatus(let code): return "HTTP エラー (\(code))"
        case .missingPublicKey: return "アプリ更新用の公開鍵が未設定です"
        case .badSignature: return "更新情報の Ed25519 署名検証に失敗しました"
        case .manifestExpired: return "更新情報の有効期限が切れています"
        case .rollbackRejected: return "古い更新情報 (seq 逆行) を拒否しました"
        case .schemaMismatch: return "更新情報の形式・対象OSが一致しません"
        }
    }
}

struct AppUpdateArtifact: Codable, Equatable {
    let url: String
    let sha256: String
    let bytes: UInt64
}

struct AppUpdateArtifacts: Codable, Equatable {
    let pkg: AppUpdateArtifact?
    let app_zip: AppUpdateArtifact?
}

private struct AppUpdateManifest: Codable {
    let schema_version: Int?
    let kind: String?
    let platform: String?
    let seq: UInt64?
    let generated_at: String?
    let expires_at: String?
    let version: String
    let build: Int?
    let min_os: String?
    let requires_relogin: Bool?
    let artifacts: AppUpdateArtifacts?
    let download_url: String
    let dmg_url: String?
    let pkg_url: String?
    let sha256: String?
    let release_notes: String?
    let published_at: String?
}

private struct AppUpdatePersistedState: Codable {
    var last_manifest_seq: UInt64 = 0
}

struct VerifiedAppUpdateInfo: Equatable {
    let version: String
    let build: Int
    let requiresRelogin: Bool
    let releaseNotes: String
    let expectedHost: String
    let pkgArtifact: AppUpdateArtifact?
    let appZipArtifact: AppUpdateArtifact?
}

enum AppUpdateInstallMode: Equatable {
    case homebrewCask
    case userDomainAtomic
    case systemDomainPkg

    static func detect(bundleURL: URL = Bundle.main.bundleURL) -> AppUpdateInstallMode {
        let fm = FileManager.default
        if fm.fileExists(atPath: "/opt/homebrew/Caskroom/yaime")
            || fm.fileExists(atPath: "/usr/local/Caskroom/yaime")
        {
            return .homebrewCask
        }
        let userInputMethods = fm.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Input Methods/YAIME.app", isDirectory: true)
            .standardizedFileURL
            .path
        let currentPath = bundleURL.standardizedFileURL.path
        let systemExists = fm.fileExists(atPath: "/Library/Input Methods/YAIME.app")
        if currentPath == userInputMethods && !systemExists {
            return .userDomainAtomic
        }
        return .systemDomainPkg
    }
}

@MainActor
final class AppUpdateStatus: ObservableObject {
    static let shared = AppUpdateStatus()

    @Published var isChecking: Bool = false
    @Published var isInstalling: Bool = false
    @Published var currentVersion: String
    @Published var currentBuild: Int
    @Published var latestVersion: String = ""
    @Published var updateAvailable: Bool = false
    @Published var verifiedForInAppInstall: Bool = false
    @Published var requiresRelogin: Bool = false
    @Published var releaseNotes: String = ""
    @Published var downloadURL: URL? = URL(string: "https://yaime.caprer.co.jp/#download")
    @Published var lastCheckedAt: String = "未確認"
    @Published var statusMessage: String = ""
    @Published var installMode: AppUpdateInstallMode = AppUpdateInstallMode.detect()

    var pendingVerifiedUpdate: VerifiedAppUpdateInfo?

    private init() {
        let ver = (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "0.1.0"
        let bld = Int((Bundle.main.infoDictionary?["CFBundleVersion"] as? String) ?? "1") ?? 1
        self.currentVersion = ver
        self.currentBuild = bld
    }
}

/// Checks https://yaime.caprer.co.jp/updates/macos/latest.json with dedicated Ed25519 verification.
final class AppUpdater: @unchecked Sendable {
    static let shared = AppUpdater()

    static let defaultUpdateURL = "https://yaime.caprer.co.jp/updates/macos/latest.json"
    static let fallbackManualURL = URL(string: "https://yaime.caprer.co.jp/#download")!
    private static let maxManifestBytes = 64 * 1024
    private static let checkIntervalSeconds: TimeInterval = 12 * 3600

    private let updateURL: URL?
    private let publicKeyBase64: String
    private let stateURL: URL
    private let checkQueue = DispatchQueue(label: "dev.yaime.inputmethod.YAIME.appUpdater", qos: .utility)
    private let isoFormatter: ISO8601DateFormatter
    private var schedulerTimer: DispatchSourceTimer?
    private var schedulerStarted = false
    private var isChecking = false

    private init() {
        let infoURL = (Bundle.main.infoDictionary?["YAIMEAppUpdateURL"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let infoKey = (Bundle.main.infoDictionary?["YAIMEAppUpdatePublicKey"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        #if DEBUG
        let envURL = ProcessInfo.processInfo.environment["YAIME_APP_UPDATE_URL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let envKey = ProcessInfo.processInfo.environment["YAIME_APP_UPDATE_PUBLIC_KEY"]?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let rawURL = !envURL.isEmpty ? envURL : (!infoURL.isEmpty ? infoURL : Self.defaultUpdateURL)
        self.publicKeyBase64 = !envKey.isEmpty ? envKey : infoKey
        #else
        // Release builds disallow env-var overrides of update URL or signing key.
        let rawURL = !infoURL.isEmpty ? infoURL : Self.defaultUpdateURL
        self.publicKeyBase64 = infoKey
        #endif
        self.updateURL = URL(string: rawURL)

        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support", isDirectory: true)
        self.stateURL = appSupport
            .appendingPathComponent("YAIME", isDirectory: true)
            .appendingPathComponent("app_update_state.json")

        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withInternetDateTime]
        self.isoFormatter = fmt
    }

    func startBackgroundScheduler() {
        checkQueue.async { [weak self] in
            guard let self = self, !self.schedulerStarted else { return }
            self.schedulerStarted = true

            self.checkQueue.asyncAfter(deadline: .now() + 15) { [weak self] in
                self?.checkForUpdates(force: false)
            }

            let timer = DispatchSource.makeTimerSource(queue: self.checkQueue)
            timer.schedule(
                deadline: .now() + Self.checkIntervalSeconds,
                repeating: Self.checkIntervalSeconds,
                leeway: .seconds(600)
            )
            timer.setEventHandler { [weak self] in
                self?.checkForUpdates(force: false)
            }
            timer.resume()
            self.schedulerTimer = timer
        }
    }

    func checkForUpdates(force: Bool = false) {
        checkQueue.async { [weak self] in
            guard let self = self, !self.isChecking else { return }
            guard let updateURL = self.updateURL,
                  updateURL.scheme == "https",
                  let expectedHost = updateURL.host, !expectedHost.isEmpty
            else {
                self.publishError("更新 URL が無効です")
                return
            }

            self.isChecking = true
            DispatchQueue.main.async {
                AppUpdateStatus.shared.isChecking = true
                AppUpdateStatus.shared.statusMessage = "更新を確認中…"
                AppUpdateStatus.shared.installMode = AppUpdateInstallMode.detect()
            }
            defer { self.isChecking = false }

            do {
                let (data, sigHeader) = try self.fetchSync(url: updateURL, expectedHost: expectedHost)
                try self.verifySignature(data: data, signatureHeader: sigHeader)

                let manifest = try JSONDecoder().decode(AppUpdateManifest.self, from: data)
                guard manifest.schema_version == 2,
                      manifest.kind == "app-update",
                      manifest.platform == "macos"
                else {
                    throw AppUpdateError.schemaMismatch
                }
                guard let expRaw = manifest.expires_at?.trimmingCharacters(in: .whitespacesAndNewlines),
                      let expDate = self.parseIsoDate(expRaw),
                      expDate >= Date()
                else {
                    throw AppUpdateError.manifestExpired
                }
                var state = self.loadState()
                guard let seq = manifest.seq, seq >= 1, seq >= state.last_manifest_seq else {
                    throw AppUpdateError.rollbackRejected
                }

                let curVer = (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "0.1.0"
                let curBuild = Int((Bundle.main.infoDictionary?["CFBundleVersion"] as? String) ?? "1") ?? 1
                guard let isNewer = Self.isRemoteNewerStrict(
                    remoteVersion: manifest.version,
                    remoteBuild: manifest.build ?? 0,
                    currentVersion: curVer,
                    currentBuild: curBuild
                ) else {
                    throw AppUpdateError.invalidResponse
                }

                let validPkg = Self.validateArtifact(manifest.artifacts?.pkg, expectedHost: expectedHost)
                let validAppZip = Self.validateArtifact(manifest.artifacts?.app_zip, expectedHost: expectedHost)

                let resolvedDownload = Self.resolveDownloadURL(
                    manifest.download_url,
                    relativeTo: updateURL,
                    expectedHost: expectedHost
                )
                if seq > state.last_manifest_seq {
                    state.last_manifest_seq = seq
                    self.saveState(state)
                }

                let verifiedInfo = VerifiedAppUpdateInfo(
                    version: manifest.version,
                    build: manifest.build ?? 0,
                    requiresRelogin: manifest.requires_relogin ?? false,
                    releaseNotes: manifest.release_notes ?? "",
                    expectedHost: expectedHost,
                    pkgArtifact: validPkg,
                    appZipArtifact: validAppZip
                )

                let mode = AppUpdateInstallMode.detect()
                let canInAppInstall: Bool
                switch mode {
                case .homebrewCask:
                    canInAppInstall = false
                case .userDomainAtomic:
                    canInAppInstall = isNewer && (validAppZip != nil || validPkg != nil)
                case .systemDomainPkg:
                    canInAppInstall = isNewer && (validPkg != nil)
                }

                let nowIso = self.isoFormatter.string(from: Date())
                let msg: String
                if isNewer {
                    if mode == .homebrewCask {
                        msg = "v\(manifest.version) が利用可能です（brew upgrade --cask yaime で更新）"
                    } else if manifest.version == curVer {
                        msg = "v\(manifest.version) の新しいビルド (build \(manifest.build ?? 0)) が利用可能です"
                    } else {
                        msg = "新しいバージョン v\(manifest.version) が利用可能です"
                    }
                } else {
                    msg = "最新バージョン (v\(curVer)) です"
                }

                DispatchQueue.main.async {
                    let s = AppUpdateStatus.shared
                    s.isChecking = false
                    s.currentVersion = curVer
                    s.currentBuild = curBuild
                    s.latestVersion = manifest.version
                    s.updateAvailable = isNewer
                    s.verifiedForInAppInstall = canInAppInstall
                    s.requiresRelogin = manifest.requires_relogin ?? false
                    s.releaseNotes = manifest.release_notes ?? ""
                    s.downloadURL = resolvedDownload
                    s.pendingVerifiedUpdate = canInAppInstall ? verifiedInfo : nil
                    s.installMode = mode
                    s.lastCheckedAt = nowIso
                    s.statusMessage = msg
                }

                AnalyticsManager.shared.sendImmediate("app_update_checked", properties: [
                    "update_available": isNewer,
                    "manual": force,
                ])
            } catch let err as AppUpdateError {
                if case .badStatus(404) = err, !force {
                    self.publishUpToDate(message: "")
                    return
                }
                self.publishError("確認失敗: \(err.localizedDescription)")
                AnalyticsManager.shared.sendImmediate("app_update_failed", properties: [
                    "reason": err.reasonCode,
                    "manual": force,
                ])
            } catch {
                self.publishError("確認失敗: 通信エラー")
                AnalyticsManager.shared.sendImmediate("app_update_failed", properties: [
                    "reason": "network_or_io_error",
                    "manual": force,
                ])
            }
        }
    }

    private func verifySignature(data: Data, signatureHeader: String?) throws {
        let keyTokens = publicKeyBase64
            .components(separatedBy: CharacterSet(charactersIn: ", \t\r\n"))
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !keyTokens.isEmpty else {
            throw AppUpdateError.missingPublicKey
        }
        guard let sigStr = signatureHeader?.trimmingCharacters(in: .whitespacesAndNewlines),
              let sigData = Data(base64Encoded: sigStr)
        else {
            throw AppUpdateError.badSignature
        }
        for keyB64 in keyTokens {
            guard let pubData = Data(base64Encoded: keyB64),
                  let pubKey = try? Curve25519.Signing.PublicKey(rawRepresentation: pubData)
            else {
                continue
            }
            if pubKey.isValidSignature(sigData, for: data) {
                return
            }
        }
        throw AppUpdateError.badSignature
    }

    private func loadState() -> AppUpdatePersistedState {
        guard let data = try? Data(contentsOf: stateURL),
              let decoded = try? JSONDecoder().decode(AppUpdatePersistedState.self, from: data)
        else {
            return AppUpdatePersistedState()
        }
        return decoded
    }

    private func saveState(_ state: AppUpdatePersistedState) {
        let dir = stateURL.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        if let data = try? JSONEncoder().encode(state) {
            try? data.write(to: stateURL, options: .atomic)
        }
    }

    private func parseIsoDate(_ raw: String) -> Date? {
        if let d = isoFormatter.date(from: raw) {
            return d
        }
        let frac = ISO8601DateFormatter()
        frac.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return frac.date(from: raw)
    }

    private static func validateArtifact(_ art: AppUpdateArtifact?, expectedHost: String) -> AppUpdateArtifact? {
        guard let art = art else { return nil }
        guard art.sha256.count == 64,
              art.sha256.allSatisfy({ $0.isHexDigit }),
              art.bytes > 0,
              art.bytes <= 256 * 1024 * 1024
        else {
            return nil
        }
        guard let u = resolveArtifactURL(art.url, expectedHost: expectedHost) else {
            return nil
        }
        return AppUpdateArtifact(url: u.absoluteString, sha256: art.sha256.lowercased(), bytes: art.bytes)
    }

    static func resolveArtifactURL(_ raw: String, expectedHost: String) -> URL? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let base = URL(string: "https://\(expectedHost)"),
              let u = URL(string: trimmed, relativeTo: base)?.absoluteURL,
              u.scheme == "https",
              u.host?.caseInsensitiveCompare(expectedHost) == .orderedSame,
              u.path.hasPrefix("/downloads/macos/"),
              !u.path.contains("..")
        else {
            return nil
        }
        return u
    }

    private func publishUpToDate(message: String) {
        let nowIso = self.isoFormatter.string(from: Date())
        DispatchQueue.main.async {
            let s = AppUpdateStatus.shared
            s.isChecking = false
            s.updateAvailable = false
            s.verifiedForInAppInstall = false
            s.pendingVerifiedUpdate = nil
            s.lastCheckedAt = nowIso
            s.statusMessage = message
        }
    }

    private func publishError(_ message: String) {
        DispatchQueue.main.async {
            let s = AppUpdateStatus.shared
            s.isChecking = false
            s.verifiedForInAppInstall = false
            s.pendingVerifiedUpdate = nil
            s.statusMessage = message
        }
    }

    private static func resolveDownloadURL(_ raw: String, relativeTo baseURL: URL, expectedHost: String) -> URL {
        if let u = URL(string: raw, relativeTo: baseURL)?.absoluteURL,
           u.scheme == "https",
           u.host?.caseInsensitiveCompare(expectedHost) == .orderedSame,
           u.path.hasPrefix("/downloads/macos/"),
           !u.path.contains("..")
        {
            return u
        }
        return fallbackManualURL
    }

    /// Strict numeric X.Y.Z semver + build comparator (rejects non-numeric/pre-release tags safely).
    static func parseStrictSemver(_ raw: String) -> [Int]? {
        let clean = raw.trimmingCharacters(in: CharacterSet(charactersIn: "vV "))
        let parts = clean.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 3 else { return nil }
        var nums: [Int] = []
        for p in parts {
            guard !p.isEmpty, p.allSatisfy({ $0.isASCII && $0.isNumber }), let v = Int(p) else {
                return nil
            }
            nums.append(v)
        }
        return nums
    }

    static func isRemoteNewerStrict(
        remoteVersion: String,
        remoteBuild: Int,
        currentVersion: String,
        currentBuild: Int
    ) -> Bool? {
        guard let rParts = parseStrictSemver(remoteVersion),
              let cParts = parseStrictSemver(currentVersion)
        else {
            return nil
        }
        for i in 0..<3 {
            if rParts[i] != cParts[i] {
                return rParts[i] > cParts[i]
            }
        }
        return remoteBuild > currentBuild
    }

    private func fetchSync(url: URL, expectedHost: String) throws -> (Data, String?) {
        var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData)
        req.timeoutInterval = 20
        req.setValue("application/json", forHTTPHeaderField: "Accept")

        let sem = DispatchSemaphore(value: 0)
        let lock = NSLock()
        var outcome: Result<(Data, String?), Error>?
        let delegate = HostPinnedDownloader(expectedHost: expectedHost, maxBytes: Self.maxManifestBytes) { res in
            lock.lock()
            if outcome == nil {
                outcome = res
            }
            lock.unlock()
            sem.signal()
        }
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 20
        cfg.timeoutIntervalForResource = 30
        let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
        session.dataTask(with: req).resume()
        let waitRes = sem.wait(timeout: .now() + 32)
        if waitRes == .timedOut {
            session.invalidateAndCancel()
        }

        lock.lock()
        let finalOutcome = outcome
        lock.unlock()
        switch finalOutcome {
        case .success(let pair): return pair
        case .failure(let e): throw e
        case nil: throw AppUpdateError.invalidResponse
        }
    }

    private final class HostPinnedDownloader: NSObject, URLSessionDataDelegate, @unchecked Sendable {
        private let expectedHost: String
        private let maxBytes: Int
        private let completion: (Result<(Data, String?), Error>) -> Void

        private var data = Data()
        private var signatureHeader: String?
        private var failure: Error?
        private var finished = false

        init(
            expectedHost: String,
            maxBytes: Int,
            completion: @escaping (Result<(Data, String?), Error>) -> Void
        ) {
            self.expectedHost = expectedHost
            self.maxBytes = maxBytes
            self.completion = completion
        }

        func urlSession(
            _ session: URLSession,
            task: URLSessionTask,
            willPerformHTTPRedirection response: HTTPURLResponse,
            newRequest request: URLRequest,
            completionHandler: @escaping (URLRequest?) -> Void
        ) {
            guard request.url?.scheme == "https",
                  request.url?.host?.caseInsensitiveCompare(expectedHost) == .orderedSame
            else {
                failure = AppUpdateError.invalidResponse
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
                  http.url?.host?.caseInsensitiveCompare(expectedHost) == .orderedSame
            else {
                failure = AppUpdateError.invalidResponse
                completionHandler(.cancel)
                return
            }
            guard http.statusCode == 200 else {
                failure = AppUpdateError.badStatus(http.statusCode)
                completionHandler(.cancel)
                return
            }
            if http.expectedContentLength > 0 && http.expectedContentLength > Int64(maxBytes) {
                failure = AppUpdateError.tooLarge
                completionHandler(.cancel)
                return
            }
            signatureHeader = http.value(forHTTPHeaderField: "X-YAIME-Signature")
            completionHandler(.allow)
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive chunk: Data) {
            guard data.count + chunk.count <= maxBytes else {
                failure = AppUpdateError.tooLarge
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
                    completion(.success((data, signatureHeader)))
                }
            }
            session.finishTasksAndInvalidate()
        }
    }
}
