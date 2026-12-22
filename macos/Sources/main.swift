import Carbon
import Cocoa
import InputMethodKit

private func registerInputSourceAndRefreshIfConfigured() -> Int32 {
    let bundleURL = Bundle.main.bundleURL as CFURL
    let bundleId = Bundle.main.bundleIdentifier ?? "dev.yaime.inputmethod.YAIME"

    // Check com.apple.inputsources (modern macOS third-party IME list), com.apple.HIToolbox
    // keys, and live enabled TIS entries before re-registering: during upgrades, macOS can
    // drop one store while preserving another.
    var previouslyKnownModes = Set<String>()
    let preferenceStores: [(suiteName: String, keys: [String])] = [
        ("com.apple.inputsources", ["AppleEnabledThirdPartyInputSources"]),
        ("com.apple.HIToolbox", ["AppleEnabledInputSources", "AppleInputSourceHistory", "AppleSelectedInputSources"]),
    ]
    for store in preferenceStores {
        let defaults = UserDefaults(suiteName: store.suiteName)
        for key in store.keys {
            let entries = defaults?.array(forKey: key) as? [[String: Any]] ?? []
            for entry in entries {
                guard let entryBundleId = entry["Bundle ID"] as? String, entryBundleId == bundleId else {
                    continue
                }
                previouslyKnownModes.insert(entryBundleId)
                if let mode = entry["Input Mode"] as? String, !mode.isEmpty {
                    previouslyKnownModes.insert(mode)
                }
            }
        }
    }

    let filter = [kTISPropertyBundleID as String: bundleId] as CFDictionary
    let liveEnabled = (TISCreateInputSourceList(filter, false)?.takeRetainedValue() as? [TISInputSource]) ?? []
    for source in liveEnabled {
        if let idPtr = TISGetInputSourceProperty(source, kTISPropertyInputSourceID) {
            let sourceId = Unmanaged<CFString>.fromOpaque(idPtr).takeUnretainedValue() as String
            previouslyKnownModes.insert(sourceId)
        }
    }

    let wasAlreadyConfigured = !previouslyKnownModes.isEmpty
        || CommandLine.arguments.contains("--enable-input-source")

    let regStatus = TISRegisterInputSource(bundleURL)

    var refreshedCount = 0
    var enableErrors: [String] = []
    if wasAlreadyConfigured {
        var sources = (TISCreateInputSourceList(filter, true)?.takeRetainedValue() as? [TISInputSource]) ?? []
        if sources.isEmpty {
            usleep(150_000)
            sources = (TISCreateInputSourceList(filter, true)?.takeRetainedValue() as? [TISInputSource]) ?? []
        }

        // macOS requires enabling the parent input method (`bundleId`) before child input modes.
        let sourcePairs: [(id: String, source: TISInputSource)] = sources.compactMap { source in
            guard let idPtr = TISGetInputSourceProperty(source, kTISPropertyInputSourceID) else {
                return nil
            }
            let sourceId = Unmanaged<CFString>.fromOpaque(idPtr).takeUnretainedValue() as String
            return (sourceId, source)
        }.sorted { lhs, rhs in
            if lhs.id == bundleId && rhs.id != bundleId { return true }
            if rhs.id == bundleId && lhs.id != bundleId { return false }
            return lhs.id < rhs.id
        }

        for (sourceId, source) in sourcePairs {
            let shouldEnable = sourceId == bundleId
                || sourceId == "\(bundleId).Japanese"
                || previouslyKnownModes.contains(sourceId)
            if !shouldEnable {
                continue
            }
            let isEnabled = (TISGetInputSourceProperty(source, kTISPropertyInputSourceIsEnabled)
                .map { Unmanaged<CFBoolean>.fromOpaque($0).takeUnretainedValue() }
                .map { CFBooleanGetValue($0) }) ?? false
            if isEnabled {
                refreshedCount += 1
            } else {
                let enableStatus = TISEnableInputSource(source)
                if enableStatus == noErr {
                    refreshedCount += 1
                } else {
                    enableErrors.append("\(sourceId)=\(enableStatus)")
                }
            }
        }
    }

    let errSuffix = enableErrors.isEmpty ? "" : " enableErrors=[\(enableErrors.joined(separator: ","))]"
    print("[YAIME] TISRegisterInputSource status=\(regStatus) upgraded=\(wasAlreadyConfigured) refreshed=\(refreshedCount)\(errSuffix)")
    return regStatus == noErr ? 0 : 1
}

if CommandLine.arguments.contains("--register-input-source") {
    exit(registerInputSourceAndRefreshIfConfigured())
}

if CommandLine.arguments.contains("--self-test") {
    let dictPath = Bundle.main.resourceURL?.appendingPathComponent("yaime.dict").path ?? ""
    guard !dictPath.isEmpty, FileManager.default.fileExists(atPath: dictPath) else {
        fputs("[YAIME] self-test failed: bundled yaime.dict missing\n", stderr)
        exit(1)
    }
    let tmpDir = FileManager.default.temporaryDirectory
        .appendingPathComponent("yaime-self-test-\(UUID().uuidString)", isDirectory: true)
    try? FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpDir) }
    let ok = dictPath.withCString { cDict in
        tmpDir.path.withCString { cDir -> Bool in
            guard let h = yaime_engine_new(cDict, cDir) else { return false }
            yaime_engine_free(h)
            return true
        }
    }
    if ok {
        print("[YAIME] self-test OK")
        exit(0)
    } else {
        fputs("[YAIME] self-test failed: yaime_engine_new returned nil\n", stderr)
        exit(1)
    }
}

AppUpdateInstaller.reconcilePendingSwapOnStartup()

final class AppDelegate: NSObject, NSApplicationDelegate {
    var server: IMKServer?

    func applicationDidFinishLaunching(_ notification: Notification) {
        let bundleId = Bundle.main.bundleIdentifier ?? "dev.yaime.inputmethod.YAIME"
        let connectionName = (Bundle.main.infoDictionary?["InputMethodConnectionName"] as? String)
            ?? "dev.yaime.inputmethod.YAIME_Connection"

        // Best-effort input source registration for fresh installs (ignore if already registered).
        _ = TISRegisterInputSource(Bundle.main.bundleURL as CFURL)
        self.server = IMKServer(name: connectionName, bundleIdentifier: bundleId)
        _ = YaimeSharedEngine.shared
        AnalyticsManager.shared.sendImmediate("app_launched")
        DictionaryUpdater.shared.startBackgroundScheduler()
        AppUpdater.shared.startBackgroundScheduler()
        AppUpdateInstaller.shared.startDiskVersionWatcher()
        NSLog("[YAIME] IMKServer started (connection=%@, bundle=%@)", connectionName, bundleId)
    }

    func applicationWillTerminate(_ notification: Notification) {
        AnalyticsManager.shared.shutdown()
        YaimeSharedEngine.shared.shutdown()
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let delegate = AppDelegate()
app.delegate = delegate
app.run()
