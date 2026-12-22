import Foundation

/// Privacy-preserving aggregate analytics backed by PostHog US Cloud (/batch/).
/// Strictly transmits anonymous UUID + aggregate counters/latencies/feature toggles.
/// Never transmits keystrokes, romaji, preedit, committed text, surrounding context,
/// user dictionary entries, or excluded bundle IDs.
final class AnalyticsManager: @unchecked Sendable {
    static let shared = AnalyticsManager()

    private static let endpoint = URL(string: "https://us.i.posthog.com/batch/")!
    private static let distinctIdKey = "dev.yaime.inputmethod.YAIME.analytics.distinctId"
    private static let enabledKey = "dev.yaime.inputmethod.YAIME.analytics.optInV2"
    private static let maxBatchSize = 20
    private static let flushIntervalSeconds: TimeInterval = 30
    private static let summaryIntervalSeconds: TimeInterval = 300
    private static let maxLatencySamples = 500

    private let apiKey: String
    private let session: URLSession
    private let analyticsQueue = DispatchQueue(label: "dev.yaime.inputmethod.YAIME.analytics", qos: .utility)
    private let isoFormatter: ISO8601DateFormatter
    private var distinctId: String?
    private var eventQueue: [[String: Any]] = []
    private var flushTimer: DispatchSourceTimer?
    private var summaryTimer: DispatchSourceTimer?

    // Aggregated typing session counters (protected exclusively on analyticsQueue)
    private var commitCount = 0
    private var totalClauses = 0
    private var totalChars = 0
    private var jaOnlyCommits = 0
    private var enOnlyCommits = 0
    private var mixedCommits = 0
    private var candidateChangedCommits = 0
    private var typoCorrectionCommits = 0
    private var liveConversionCommits = 0
    private var ghostShownCount = 0
    private var ghostAcceptedCommits = 0
    private var ghostIgnoredCount = 0
    private var maxSelectedRankSeen = 0
    private var latencySamplesUs: [UInt64] = []

    var isEnabled: Bool {
        get {
            guard UserDefaults.standard.object(forKey: Self.enabledKey) != nil else {
                return false
            }
            return UserDefaults.standard.bool(forKey: Self.enabledKey)
        }
        set {
            UserDefaults.standard.set(newValue, forKey: Self.enabledKey)
            analyticsQueue.async { [weak self] in
                self?.handleEnabledStateChangedLocked(newValue)
            }
        }
    }

    private init() {
        let infoKey = (Bundle.main.infoDictionary?["YAIMEPostHogAPIKey"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let envKey = ProcessInfo.processInfo.environment["YAIME_POSTHOG_API_KEY"]?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        self.apiKey = !infoKey.isEmpty ? infoKey : envKey

        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        self.isoFormatter = fmt

        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 8
        cfg.timeoutIntervalForResource = 12
        self.session = URLSession(configuration: cfg)

        if UserDefaults.standard.bool(forKey: Self.enabledKey) {
            let saved = UserDefaults.standard.string(forKey: Self.distinctIdKey)
            if let saved = saved, !saved.isEmpty {
                self.distinctId = saved
            } else {
                let fresh = UUID().uuidString.lowercased()
                UserDefaults.standard.set(fresh, forKey: Self.distinctIdKey)
                self.distinctId = fresh
            }
            startTimersLocked()
        }
    }

    private func handleEnabledStateChangedLocked(_ enabled: Bool) {
        if enabled {
            _ = ensureDistinctIdLocked()
            startTimersLocked()
        } else {
            stopTimersLocked()
            eventQueue.removeAll()
            resetSummaryLocked()
            distinctId = nil
            UserDefaults.standard.removeObject(forKey: Self.distinctIdKey)
        }
    }

    private func ensureDistinctIdLocked() -> String {
        if let existing = distinctId, !existing.isEmpty {
            return existing
        }
        if let saved = UserDefaults.standard.string(forKey: Self.distinctIdKey), !saved.isEmpty {
            distinctId = saved
            return saved
        }
        let fresh = UUID().uuidString.lowercased()
        UserDefaults.standard.set(fresh, forKey: Self.distinctIdKey)
        distinctId = fresh
        return fresh
    }

    private func startTimersLocked() {
        if flushTimer == nil {
            let fTimer = DispatchSource.makeTimerSource(queue: analyticsQueue)
            fTimer.schedule(
                deadline: .now() + Self.flushIntervalSeconds,
                repeating: Self.flushIntervalSeconds,
                leeway: .seconds(2)
            )
            fTimer.setEventHandler { [weak self] in
                self?.flushLocked(sync: false)
            }
            fTimer.resume()
            self.flushTimer = fTimer
        }

        if summaryTimer == nil {
            let sTimer = DispatchSource.makeTimerSource(queue: analyticsQueue)
            sTimer.schedule(
                deadline: .now() + Self.summaryIntervalSeconds,
                repeating: Self.summaryIntervalSeconds,
                leeway: .seconds(5)
            )
            sTimer.setEventHandler { [weak self] in
                guard let self = self else { return }
                self.enqueueSummaryIfNeededLocked()
                self.flushLocked(sync: false)
            }
            sTimer.resume()
            self.summaryTimer = sTimer
        }
    }

    private func stopTimersLocked() {
        flushTimer?.cancel()
        flushTimer = nil
        summaryTimer?.cancel()
        summaryTimer = nil
    }

    func resetDistinctId() {
        analyticsQueue.async { [weak self] in
            guard let self = self else { return }
            self.eventQueue.removeAll()
            self.resetSummaryLocked()
            if self.isEnabled {
                let fresh = UUID().uuidString.lowercased()
                UserDefaults.standard.set(fresh, forKey: Self.distinctIdKey)
                self.distinctId = fresh
            } else {
                self.distinctId = nil
                UserDefaults.standard.removeObject(forKey: Self.distinctIdKey)
            }
        }
    }

    func capture(_ event: String, properties: [String: Any] = [:]) {
        guard isEnabled, !apiKey.isEmpty else { return }
        analyticsQueue.async { [weak self] in
            guard let self = self else { return }
            self.enqueueLocked(event: event, properties: properties)
            if self.eventQueue.count >= Self.maxBatchSize {
                self.flushLocked(sync: false)
            }
        }
    }

    func sendImmediate(_ event: String, properties: [String: Any] = [:]) {
        guard isEnabled, !apiKey.isEmpty else { return }
        analyticsQueue.async { [weak self] in
            guard let self = self else { return }
            self.enqueueLocked(event: event, properties: properties)
            self.flushLocked(sync: false)
        }
    }

    func recordCommitMetrics(_ metrics: CommitMetricsModel) {
        guard isEnabled, !apiKey.isEmpty else { return }
        analyticsQueue.async { [weak self] in
            guard let self = self else { return }
            self.commitCount += 1
            self.totalClauses += metrics.clause_count
            self.totalChars += metrics.char_count
            if metrics.has_japanese && metrics.has_english {
                self.mixedCommits += 1
            } else if metrics.has_english {
                self.enOnlyCommits += 1
            } else if metrics.has_japanese {
                self.jaOnlyCommits += 1
            }
            if metrics.candidate_changed {
                self.candidateChangedCommits += 1
            }
            if metrics.used_typo_correction {
                self.typoCorrectionCommits += 1
            }
            if metrics.used_live_conversion {
                self.liveConversionCommits += 1
            }
            if metrics.used_autosuggest == true {
                self.ghostAcceptedCommits += 1
            }
            if metrics.ignored_ghost == true {
                self.ghostIgnoredCount += 1
            }
            if metrics.max_selected_rank > self.maxSelectedRankSeen {
                self.maxSelectedRankSeen = metrics.max_selected_rank
            }
            if self.latencySamplesUs.count < Self.maxLatencySamples {
                self.latencySamplesUs.append(metrics.latency_us)
            }
        }
    }

    func recordGhostShown() {
        guard isEnabled, !apiKey.isEmpty else { return }
        analyticsQueue.async { [weak self] in
            self?.ghostShownCount += 1
        }
    }

    func flush(sync: Bool = false) {
        guard isEnabled, !apiKey.isEmpty else { return }
        let block = { [weak self] in
            guard let self = self else { return }
            self.enqueueSummaryIfNeededLocked()
            self.flushLocked(sync: sync)
        }
        if sync {
            analyticsQueue.sync(execute: block)
        } else {
            analyticsQueue.async(execute: block)
        }
    }

    func shutdown() {
        analyticsQueue.sync {
            stopTimersLocked()
            guard isEnabled, !apiKey.isEmpty else {
                eventQueue.removeAll()
                resetSummaryLocked()
                return
            }
            enqueueSummaryIfNeededLocked()
            flushLocked(sync: true)
        }
    }

    private func enqueueLocked(event: String, properties: [String: Any]) {
        guard isEnabled, !apiKey.isEmpty else { return }
        let activeDistinctId = ensureDistinctIdLocked()
        var props = properties
        let info = Bundle.main.infoDictionary
        let version = (info?["CFBundleShortVersionString"] as? String) ?? "0.1.0"
        let build = (info?["CFBundleVersion"] as? String) ?? "1"
        let osVer = ProcessInfo.processInfo.operatingSystemVersion
        let isJa = Locale.preferredLanguages.first?.hasPrefix("ja") ?? true
        let dictInfo = YaimeSharedEngine.shared.getDictInfo()

        props["$lib"] = "yaime-macos"
        props["$os"] = "macOS"
        props["$os_version"] = "\(osVer.majorVersion).\(osVer.minorVersion).\(osVer.patchVersion)"
        props["$process_person_profile"] = false
        props["$geoip_disable"] = true
        props["app_version"] = version
        props["app_build"] = build
        props["locale"] = isJa ? "ja" : "en"
        props["dict_base_version"] = dictInfo.base_version
        props["dict_overlay_version"] = dictInfo.overlay_version ?? "none"

        let item: [String: Any] = [
            "event": event,
            "distinct_id": activeDistinctId,
            "uuid": UUID().uuidString.lowercased(),
            "timestamp": self.isoFormatter.string(from: Date()),
            "properties": props,
        ]
        eventQueue.append(item)
        if eventQueue.count > 200 {
            eventQueue.removeFirst(eventQueue.count - 200)
        }
    }

    private func enqueueSummaryIfNeededLocked() {
        guard commitCount > 0, isEnabled, !apiKey.isEmpty else {
            resetSummaryLocked()
            return
        }
        var sorted = latencySamplesUs
        sorted.sort()
        let pct: (Int) -> UInt64 = { p in
            guard !sorted.isEmpty else { return 0 }
            let idx = ((sorted.count - 1) * p) / 100
            return sorted[idx]
        }

        let maxLatencyUs: UInt64 = sorted.last ?? 0
        let props: [String: Any] = [
            "commit_count": commitCount,
            "total_clauses": totalClauses,
            "total_chars": totalChars,
            "ja_only_commits": jaOnlyCommits,
            "en_only_commits": enOnlyCommits,
            "mixed_commits": mixedCommits,
            "candidate_changed_commits": candidateChangedCommits,
            "typo_correction_commits": typoCorrectionCommits,
            "live_conversion_commits": liveConversionCommits,
            "ghost_shown_count": ghostShownCount,
            "ghost_accepted_commits": ghostAcceptedCommits,
            "ghost_ignored_count": ghostIgnoredCount,
            "max_selected_rank": maxSelectedRankSeen,
            "latency_p50_us": pct(50),
            "latency_p95_us": pct(95),
            "latency_max_us": maxLatencyUs,
        ]
        resetSummaryLocked()
        enqueueLocked(event: "typing_session_summary", properties: props)
    }

    private func resetSummaryLocked() {
        commitCount = 0
        totalClauses = 0
        totalChars = 0
        jaOnlyCommits = 0
        enOnlyCommits = 0
        mixedCommits = 0
        candidateChangedCommits = 0
        typoCorrectionCommits = 0
        liveConversionCommits = 0
        ghostShownCount = 0
        ghostAcceptedCommits = 0
        ghostIgnoredCount = 0
        maxSelectedRankSeen = 0
        latencySamplesUs.removeAll(keepingCapacity: true)
    }

    private func flushLocked(sync: Bool) {
        guard isEnabled, !apiKey.isEmpty, !eventQueue.isEmpty else {
            eventQueue.removeAll(keepingCapacity: true)
            return
        }

        let batch = eventQueue
        eventQueue.removeAll(keepingCapacity: true)

        let payload: [String: Any] = [
            "api_key": apiKey,
            "batch": batch,
        ]
        guard JSONSerialization.isValidJSONObject(payload),
              let body = try? JSONSerialization.data(withJSONObject: payload, options: []) else {
            return
        }

        var req = URLRequest(url: Self.endpoint)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = body

        if sync {
            let sem = DispatchSemaphore(value: 0)
            session.dataTask(with: req) { _, _, _ in
                sem.signal()
            }.resume()
            _ = sem.wait(timeout: .now() + 1.5)
        } else {
            session.dataTask(with: req) { _, _, _ in }.resume()
        }
    }
}
