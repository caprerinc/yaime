import Cocoa
import CryptoKit
import Darwin
import Foundation
import Security

private enum AppInstallError: LocalizedError {
    case invalidArtifact
    case downloadFailed(String)
    case checksumMismatch
    case sizeMismatch
    case signatureInvalid(String)
    case versionMismatch
    case selfTestFailed
    case swapFailed(String)
    case userBusyComposing

    var errorDescription: String? {
        switch self {
        case .invalidArtifact: return "更新ファイルの情報が不正です"
        case .downloadFailed(let msg): return "ダウンロードに失敗しました (\(msg))"
        case .checksumMismatch: return "SHA-256 ハッシュが一致しませんでした"
        case .sizeMismatch: return "ダウンロードサイズが一致しませんでした"
        case .signatureInvalid(let msg): return "Apple 署名検証に失敗しました (\(msg))"
        case .versionMismatch: return "展開後のバージョン情報がマニフェストと一致しません"
        case .selfTestFailed: return "新バージョンの起動前セルフテストに失敗しました"
        case .swapFailed(let msg): return "アプリ置換に失敗しました (\(msg))"
        case .userBusyComposing: return "変換確定後に再度アップデートを実行してください"
        }
    }
}

private struct SwapState: Codable {
    var pending_version: String
    var pending_build: Int
    var rollback_path: String
    var failed_attempts: Int
}

/// Phase 1 macOS updater: zero custom root code.
/// - System domain (`/Library/Input Methods`): verified background download -> `pkgutil` Team ID + Notarization check -> `Installer.app`
/// - User domain (`~/Library/Input Methods`): verified background download -> `SecStaticCodeCheckValidity` -> `--self-test` -> `renamex_np(RENAME_SWAP)` -> restart on next keystroke
final class AppUpdateInstaller: @unchecked Sendable {
    static let shared = AppUpdateInstaller()

    static let expectedTeamID = "84Q22Z2426"
    static let expectedBundleID = "dev.yaime.inputmethod.YAIME"
    static let appDesignatedRequirement =
        "identifier \"dev.yaime.inputmethod.YAIME\" and anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] and certificate leaf[field.1.2.840.113635.100.6.1.13] and certificate leaf[subject.OU] = \"84Q22Z2426\""

    private let workQueue = DispatchQueue(label: "dev.yaime.inputmethod.YAIME.appInstaller", qos: .userInitiated)
    private let stateLock = NSLock()
    private var preeditActive = false
    private var diskWatcher: DispatchSourceTimer?
    private let runningVersion: String
    private let runningBuild: Int

    private init() {
        self.runningVersion = (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "0.1.0"
        self.runningBuild = Int((Bundle.main.infoDictionary?["CFBundleVersion"] as? String) ?? "1") ?? 1
    }

    private static var updatesRoot: URL {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support", isDirectory: true)
        return appSupport
            .appendingPathComponent("YAIME", isDirectory: true)
            .appendingPathComponent("updates", isDirectory: true)
    }

    private static var swapStateURL: URL {
        updatesRoot.appendingPathComponent("swap_state.json")
    }

    func setPreeditActive(_ active: Bool) {
        stateLock.lock()
        preeditActive = active
        stateLock.unlock()
    }

    private func isPreeditActive() -> Bool {
        stateLock.lock()
        let v = preeditActive
        stateLock.unlock()
        return v
    }

    /// Reconciles an interrupted/pending atomic user-domain swap at process launch.
    static func reconcilePendingSwapOnStartup() {
        let fm = FileManager.default
        guard let data = try? Data(contentsOf: swapStateURL),
              let state = try? JSONDecoder().decode(SwapState.self, from: data)
        else {
            return
        }
        let curVer = (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? ""
        let curBuild = Int((Bundle.main.infoDictionary?["CFBundleVersion"] as? String) ?? "0") ?? 0
        if curVer == state.pending_version && curBuild == state.pending_build {
            // New version launched cleanly; remove swap state and stale rollback copy.
            try? fm.removeItem(at: swapStateURL)
            if !state.rollback_path.isEmpty {
                try? fm.removeItem(atPath: state.rollback_path)
            }
            NSLog("[YAIME] Verified atomic update to v%@ (build %d)", curVer, curBuild)
            return
        }

        var next = state
        next.failed_attempts += 1
        if next.failed_attempts >= 3 && fm.fileExists(atPath: next.rollback_path) {
            let targetPath = Bundle.main.bundleURL.standardizedFileURL.path
            _ = renamex_np(next.rollback_path, targetPath, UInt32(RENAME_SWAP))
            try? fm.removeItem(at: swapStateURL)
            NSLog("[YAIME] Rolled back failed atomic update after %d attempts", next.failed_attempts)
        } else if let encoded = try? JSONEncoder().encode(next) {
            try? encoded.write(to: swapStateURL, options: .atomic)
        }
    }

    /// Periodically exits cleanly when an on-disk upgrade has replaced this bundle while idle.
    func startDiskVersionWatcher() {
        guard diskWatcher == nil else { return }
        let timer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .utility))
        timer.schedule(deadline: .now() + 60, repeating: 60, leeway: .seconds(15))
        timer.setEventHandler { [weak self] in
            guard let self = self, !self.isPreeditActive() else { return }
            let plistURL = Bundle.main.bundleURL.appendingPathComponent("Contents/Info.plist")
            guard let plistData = try? Data(contentsOf: plistURL),
                  let dict = (try? PropertyListSerialization.propertyList(from: plistData, format: nil)) as? [String: Any],
                  let diskVer = dict["CFBundleShortVersionString"] as? String,
                  let diskBuildStr = dict["CFBundleVersion"] as? String,
                  let diskBuild = Int(diskBuildStr)
            else {
                return
            }
            if diskVer != self.runningVersion || diskBuild != self.runningBuild {
                NSLog(
                    "[YAIME] Disk version v%@ (%d) != running v%@ (%d); exiting cleanly while idle",
                    diskVer, diskBuild, self.runningVersion, self.runningBuild
                )
                DispatchQueue.main.async {
                    NSApp.terminate(nil)
                }
            }
        }
        timer.resume()
        self.diskWatcher = timer
    }

    func installVerifiedUpdate(_ info: VerifiedAppUpdateInfo) {
        let mode = AppUpdateInstallMode.detect()
        if mode == .homebrewCask {
            return
        }
        workQueue.async { [weak self] in
            guard let self = self else { return }
            DispatchQueue.main.async {
                AppUpdateStatus.shared.isInstalling = true
                AppUpdateStatus.shared.statusMessage = "v\(info.version) をダウンロード・検証しています…"
            }

            let fm = FileManager.default
            let stagingDir = Self.updatesRoot.appendingPathComponent(UUID().uuidString, isDirectory: true)
            do {
                try Self.createPrivateDirectory(stagingDir)
                defer { try? fm.removeItem(at: stagingDir) }

                switch mode {
                case .userDomainAtomic:
                    if let zipArt = info.appZipArtifact {
                        try self.performUserDomainAtomicSwap(info: info, artifact: zipArt, stagingDir: stagingDir)
                    } else if let pkgArt = info.pkgArtifact {
                        try self.performPkgHandoff(info: info, artifact: pkgArt, stagingDir: stagingDir, keepAfterOpen: true)
                    } else {
                        throw AppInstallError.invalidArtifact
                    }
                case .systemDomainPkg:
                    guard let pkgArt = info.pkgArtifact else {
                        throw AppInstallError.invalidArtifact
                    }
                    try self.performPkgHandoff(info: info, artifact: pkgArt, stagingDir: stagingDir, keepAfterOpen: true)
                case .homebrewCask:
                    return
                }
            } catch {
                let msg = error.localizedDescription
                DispatchQueue.main.async {
                    AppUpdateStatus.shared.isInstalling = false
                    AppUpdateStatus.shared.statusMessage = "更新失敗: \(msg)（手動ダウンロードを利用できます）"
                }
            }
        }
    }

    private func performPkgHandoff(
        info: VerifiedAppUpdateInfo,
        artifact: AppUpdateArtifact,
        stagingDir: URL,
        keepAfterOpen: Bool
    ) throws {
        guard let url = AppUpdater.resolveArtifactURL(artifact.url, expectedHost: info.expectedHost) else {
            throw AppInstallError.invalidArtifact
        }
        let pkgURL = stagingDir.appendingPathComponent("YAIME-\(info.version)-\(info.build)-arm64.pkg")
        try downloadAndVerifySHA256(url: url, expectedHost: info.expectedHost, expectedBytes: artifact.bytes, expectedSha256: artifact.sha256, destURL: pkgURL)
        try verifyPkgSignature(pkgURL: pkgURL)

        let openURL: URL
        if keepAfterOpen {
            // Move out of transient deferred-deletion staging dir into a persistent handoff folder.
            let handoffDir = Self.updatesRoot.appendingPathComponent("installer-handoff", isDirectory: true)
            try? FileManager.default.removeItem(at: handoffDir)
            try Self.createPrivateDirectory(handoffDir)
            let dst = handoffDir.appendingPathComponent(pkgURL.lastPathComponent)
            try FileManager.default.moveItem(at: pkgURL, to: dst)
            openURL = dst
        } else {
            openURL = pkgURL
        }

        DispatchQueue.main.async {
            let opened = NSWorkspace.shared.open(openURL)
            AppUpdateStatus.shared.isInstalling = false
            AppUpdateStatus.shared.statusMessage = opened
                ? "検証済みインストーラを起動しました。案内に従って完了してください。"
                : "インストーラを開けませんでした（手動ダウンロードを利用してください）"
        }
    }

    private func performUserDomainAtomicSwap(
        info: VerifiedAppUpdateInfo,
        artifact: AppUpdateArtifact,
        stagingDir: URL
    ) throws {
        guard !isPreeditActive() else {
            throw AppInstallError.userBusyComposing
        }
        guard let url = AppUpdater.resolveArtifactURL(artifact.url, expectedHost: info.expectedHost) else {
            throw AppInstallError.invalidArtifact
        }
        let zipURL = stagingDir.appendingPathComponent("update.app.zip")
        try downloadAndVerifySHA256(url: url, expectedHost: info.expectedHost, expectedBytes: artifact.bytes, expectedSha256: artifact.sha256, destURL: zipURL)

        let extractDir = stagingDir.appendingPathComponent("extracted", isDirectory: true)
        try Self.createPrivateDirectory(extractDir)
        let dittoStatus = runTool("/usr/bin/ditto", ["-x", "-k", zipURL.path, extractDir.path]).status
        guard dittoStatus == 0 else {
            throw AppInstallError.swapFailed("展開エラー (\(dittoStatus))")
        }

        let stagedApp = extractDir.appendingPathComponent("YAIME.app", isDirectory: true)
        guard FileManager.default.fileExists(atPath: stagedApp.path) else {
            throw AppInstallError.swapFailed("YAIME.app が見つかりません")
        }

        try verifyAppBundleSignature(appURL: stagedApp)

        guard let stagedBundle = Bundle(url: stagedApp),
              let stagedVer = stagedBundle.infoDictionary?["CFBundleShortVersionString"] as? String,
              let stagedBuildStr = stagedBundle.infoDictionary?["CFBundleVersion"] as? String,
              let stagedBuild = Int(stagedBuildStr),
              stagedVer == info.version,
              stagedBuild == info.build,
              AppUpdater.isRemoteNewerStrict(
                remoteVersion: stagedVer,
                remoteBuild: stagedBuild,
                currentVersion: runningVersion,
                currentBuild: runningBuild
              ) == true
        else {
            throw AppInstallError.versionMismatch
        }

        let stagedBin = stagedApp.appendingPathComponent("Contents/MacOS/YAIME")
        let selfTest = runTool(stagedBin.path, ["--self-test"])
        guard selfTest.status == 0 else {
            throw AppInstallError.selfTestFailed
        }

        guard !isPreeditActive() else {
            throw AppInstallError.userBusyComposing
        }

        let targetApp = Bundle.main.bundleURL.standardizedFileURL
        let rollbackDir = Self.updatesRoot.appendingPathComponent("rollback", isDirectory: true)
        try Self.createPrivateDirectory(rollbackDir)
        let rollbackSlot = rollbackDir.appendingPathComponent("YAIME-\(runningVersion)-\(runningBuild).app", isDirectory: true)
        try? FileManager.default.removeItem(at: rollbackSlot)

        let swapState = SwapState(
            pending_version: info.version,
            pending_build: info.build,
            rollback_path: rollbackSlot.path,
            failed_attempts: 0
        )
        let encoded = try JSONEncoder().encode(swapState)
        try encoded.write(to: Self.swapStateURL, options: .atomic)

        // Atomically swap staged app into place on APFS.
        let rc = renamex_np(stagedApp.path, targetApp.path, UInt32(RENAME_SWAP))
        guard rc == 0 else {
            try? FileManager.default.removeItem(at: Self.swapStateURL)
            throw AppInstallError.swapFailed("renamex_np errno=\(errno)")
        }
        // Now `stagedApp` holds the previous bundle; move it to rollback slot.
        try? FileManager.default.moveItem(at: stagedApp, to: rollbackSlot)

        let lsreg = "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
        _ = runTool(lsreg, ["-f", targetApp.path])
        let targetBin = targetApp.appendingPathComponent("Contents/MacOS/YAIME")
        _ = runTool(targetBin.path, ["--register-input-source"])

        DispatchQueue.main.async {
            AppUpdateStatus.shared.isInstalling = false
            AppUpdateStatus.shared.statusMessage = "v\(info.version) へ更新しました。再起動しています…"
        }
        usleep(250_000)
        _exit(0)
    }

    private func verifyPkgSignature(pkgURL: URL) throws {
        let res = runTool("/usr/sbin/pkgutil", ["--check-signature", pkgURL.path])
        let out = res.stdout + "\n" + res.stderr
        guard res.status == 0 else {
            throw AppInstallError.signatureInvalid("pkgutil exit \(res.status)")
        }
        guard out.contains("Status: signed by a developer certificate issued by Apple for distribution") else {
            throw AppInstallError.signatureInvalid("Developer ID Installer status missing")
        }
        guard out.contains("Notarization: trusted by the Apple notary service") else {
            throw AppInstallError.signatureInvalid("Notarization missing")
        }
        let pattern = #"^\s+1\. Developer ID Installer: .+ \(84Q22Z2426\)$"#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.anchorsMatchLines]),
              regex.firstMatch(in: out, range: NSRange(out.startIndex..., in: out)) != nil
        else {
            throw AppInstallError.signatureInvalid("Team ID mismatch")
        }
    }

    private func verifyAppBundleSignature(appURL: URL) throws {
        var staticCode: SecStaticCode?
        let createStatus = SecStaticCodeCreateWithPath(appURL as CFURL, [], &staticCode)
        guard createStatus == errSecSuccess, let code = staticCode else {
            throw AppInstallError.signatureInvalid("SecStaticCodeCreate \(createStatus)")
        }
        var requirement: SecRequirement?
        let reqStatus = SecRequirementCreateWithString(
            Self.appDesignatedRequirement as CFString,
            [],
            &requirement
        )
        guard reqStatus == errSecSuccess, let req = requirement else {
            throw AppInstallError.signatureInvalid("SecRequirementCreate \(reqStatus)")
        }
        let flags = SecCSFlags(rawValue:
            kSecCSStrictValidate
            | kSecCSCheckAllArchitectures
            | kSecCSCheckNestedCode
        )
        var cfErr: Unmanaged<CFError>?
        let checkStatus = SecStaticCodeCheckValidityWithErrors(code, flags, req, &cfErr)
        guard checkStatus == errSecSuccess else {
            let desc = cfErr?.takeRetainedValue().localizedDescription ?? "status \(checkStatus)"
            throw AppInstallError.signatureInvalid(desc)
        }
    }

    private func downloadAndVerifySHA256(
        url: URL,
        expectedHost: String,
        expectedBytes: UInt64,
        expectedSha256: String,
        destURL: URL
    ) throws {
        var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData)
        req.timeoutInterval = 30
        let sem = DispatchSemaphore(value: 0)
        let lock = NSLock()
        var result: Result<Void, Error>?

        let delegate = StreamingFileDownloader(
            expectedHost: expectedHost,
            expectedBytes: expectedBytes,
            destURL: destURL
        ) { res in
            lock.lock()
            if result == nil {
                result = res
            }
            lock.unlock()
            sem.signal()
        }
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 30
        cfg.timeoutIntervalForResource = 300
        let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
        session.dataTask(with: req).resume()
        let waited = sem.wait(timeout: .now() + 310)
        if waited == .timedOut {
            session.invalidateAndCancel()
        }
        lock.lock()
        let finalRes = result
        lock.unlock()
        switch finalRes {
        case .success:
            break
        case .failure(let err):
            throw err
        case nil:
            throw AppInstallError.downloadFailed("timeout")
        }

        let actualSize = (try? FileManager.default.attributesOfItem(atPath: destURL.path)[.size] as? UInt64) ?? 0
        guard actualSize == expectedBytes else {
            throw AppInstallError.sizeMismatch
        }
        guard let actualSha = Self.sha256HexFile(url: destURL),
              actualSha.caseInsensitiveCompare(expectedSha256) == .orderedSame
        else {
            throw AppInstallError.checksumMismatch
        }
    }

    private static func createPrivateDirectory(_ url: URL) throws {
        try FileManager.default.createDirectory(
            at: url,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: url.path)
    }

    private static func sha256HexFile(url: URL) -> String? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        var hasher = SHA256()
        while autoreleasepool(invoking: {
            let chunk = handle.readData(ofLength: 64 * 1024)
            if chunk.isEmpty { return false }
            hasher.update(data: chunk)
            return true
        }) {}
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private func runTool(_ launchPath: String, _ args: [String]) -> (status: Int32, stdout: String, stderr: String) {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: launchPath)
        proc.arguments = args
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        do {
            try proc.run()
            proc.waitUntilExit()
        } catch {
            return (-1, "", error.localizedDescription)
        }
        let out = String(data: outPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        let err = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        return (proc.terminationStatus, out, err)
    }

    private final class StreamingFileDownloader: NSObject, URLSessionDataDelegate, @unchecked Sendable {
        private let expectedHost: String
        private let expectedBytes: UInt64
        private let destURL: URL
        private let completion: (Result<Void, Error>) -> Void

        private var handle: FileHandle?
        private var received: UInt64 = 0
        private var failure: Error?
        private var finished = false

        init(expectedHost: String, expectedBytes: UInt64, destURL: URL, completion: @escaping (Result<Void, Error>) -> Void) {
            self.expectedHost = expectedHost
            self.expectedBytes = expectedBytes
            self.destURL = destURL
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
                failure = AppInstallError.downloadFailed("redirect rejected")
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
                  http.url?.host?.caseInsensitiveCompare(expectedHost) == .orderedSame,
                  http.statusCode == 200
            else {
                failure = AppInstallError.downloadFailed("bad response")
                completionHandler(.cancel)
                return
            }
            if http.expectedContentLength > 0 && UInt64(http.expectedContentLength) > expectedBytes {
                failure = AppInstallError.sizeMismatch
                completionHandler(.cancel)
                return
            }
            FileManager.default.createFile(atPath: destURL.path, contents: nil, attributes: [.posixPermissions: 0o600])
            guard let fh = try? FileHandle(forWritingTo: destURL) else {
                failure = AppInstallError.downloadFailed("open temp file failed")
                completionHandler(.cancel)
                return
            }
            handle = fh
            completionHandler(.allow)
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive chunk: Data) {
            received += UInt64(chunk.count)
            guard received <= expectedBytes else {
                failure = AppInstallError.sizeMismatch
                dataTask.cancel()
                return
            }
            handle?.write(chunk)
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            try? handle?.close()
            handle = nil
            if !finished {
                finished = true
                if let err = failure ?? error {
                    completion(.failure(err))
                } else {
                    completion(.success(()))
                }
            }
            session.finishTasksAndInvalidate()
        }
    }
}
