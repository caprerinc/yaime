import ApplicationServices
import Cocoa
import SwiftUI
import UniformTypeIdentifiers

struct RunningAppItem: Identifiable, Hashable {
    let bundleId: String
    let name: String

    var id: String { bundleId }
}

@MainActor
private final class ExportFormatController: NSObject {
    weak var panel: NSSavePanel?
    let popup: NSPopUpButton

    override init() {
        self.popup = NSPopUpButton(frame: NSRect(x: 0, y: 0, width: 160, height: 26), pullsDown: false)
        super.init()
        popup.addItems(withTitles: ["TSV (.tsv)", "CSV (.csv)", "JSON (.json)"])
        popup.selectItem(at: 0)
        popup.target = self
        popup.action = #selector(formatChanged(_:))
    }

    var selectedExtension: String {
        switch popup.indexOfSelectedItem {
        case 1: return "csv"
        case 2: return "json"
        default: return "tsv"
        }
    }

    func makeAccessoryView() -> NSView {
        let container = NSView(frame: NSRect(x: 0, y: 0, width: 250, height: 36))
        let label = NSTextField(labelWithString: "形式:")
        label.frame = NSRect(x: 12, y: 9, width: 42, height: 18)
        popup.frame = NSRect(x: 58, y: 5, width: 176, height: 26)
        container.addSubview(label)
        container.addSubview(popup)
        return container
    }

    @objc func formatChanged(_ sender: NSPopUpButton) {
        guard let panel = panel else { return }
        let ext = selectedExtension
        let curName = panel.nameFieldStringValue
        let stem = (curName as NSString).deletingPathExtension
        let cleanStem = stem.isEmpty ? "yaime-user-dict" : stem
        panel.nameFieldStringValue = "\(cleanStem).\(ext)"
        switch ext {
        case "csv":
            panel.allowedContentTypes = [.commaSeparatedText]
        case "json":
            panel.allowedContentTypes = [.json]
        default:
            panel.allowedContentTypes = [.tabSeparatedText, .plainText]
        }
    }
}

enum DictManagementTab: Hashable {
    case userDict
    case learning
    case phrases
}

@MainActor
final class SettingsViewModel: ObservableObject {
    private static let phraseDateFormatter: DateFormatter = {
        let fmt = DateFormatter()
        fmt.dateFormat = "yyyy/MM/dd"
        return fmt
    }()

    static func formatUnixDate(_ ts: UInt64) -> String {
        guard ts > 0 else { return "-" }
        return phraseDateFormatter.string(from: Date(timeIntervalSince1970: TimeInterval(ts)))
    }

    @Published var config: EngineConfigModel = YaimeSharedEngine.shared.getConfig()
    @Published var analyticsEnabled: Bool = AnalyticsManager.shared.isEnabled
    @Published var axTrusted: Bool = AXIsProcessTrusted()
    @Published var runningApps: [RunningAppItem] = []
    @Published var excludedInput: String = ""
    @Published var codeSafeInput: String = ""
    @Published var autosuggestDeniedInput: String = ""
    @Published var selectedDictTab: DictManagementTab = .userDict
    @Published var userDictEntries: [UserDictEntryModel] = []
    @Published var userDictQuery: String = ""
    @Published var learningEntries: [LearningEntryModel] = []
    @Published var learningQuery: String = ""
    @Published var phraseEntries: [PhraseEntryModel] = []
    @Published var phraseQuery: String = ""
    @Published var editingEntryId: String? = nil
    @Published var editingOldReading: String = ""
    @Published var editingOldSurface: String = ""
    @Published var editReading: String = ""
    @Published var editSurface: String = ""
    @Published var editNote: String = ""
    @Published var newReading: String = ""
    @Published var newSurface: String = ""
    @Published var newNote: String = ""
    @Published var userDictFeedback: String = ""
    @Published var savedStatus: String = ""
    @Published var recentConversions: [RecentConversionModel] = []
    @Published var feedbackRawRomaji: String = ""
    @Published var feedbackActualCommitted: String = ""
    @Published var feedbackExpectedSurface: String = ""
    @Published var feedbackNote: String = ""
    @Published var feedbackStatus: String = ""
    @Published var isSubmittingFeedback: Bool = false
    @Published var profile: UserProfileModel = .empty
    @Published var profileKwReading: String = ""
    @Published var profileKwSurface: String = ""
    @Published var profileAvoidInput: String = ""
    @Published var profileStatus: String = ""
    @Published var availablePacks: [PackMetadataModel] = []
    @Published var packsStatus: String = ""
    @Published var diagnosticsStatus: String = ""

    private var suppressAutoSave = false

    init() {
        reload()
    }

    var filteredUserDictEntries: [UserDictEntryModel] {
        let q = userDictQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return userDictEntries }
        return userDictEntries.filter {
            $0.reading.localizedCaseInsensitiveContains(q)
                || $0.surface.localizedCaseInsensitiveContains(q)
                || $0.note.localizedCaseInsensitiveContains(q)
        }
    }

    var filteredLearningEntries: [LearningEntryModel] {
        let q = learningQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return learningEntries }
        return learningEntries.filter { entry in
            entry.reading.localizedCaseInsensitiveContains(q)
                || entry.surface.localizedCaseInsensitiveContains(q)
                || entry.contexts.contains { $0.localizedCaseInsensitiveContains(q) }
        }
    }

    var filteredPhraseEntries: [PhraseEntryModel] {
        let q = phraseQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return phraseEntries }
        return phraseEntries.filter { entry in
            entry.reading.localizedCaseInsensitiveContains(q)
                || entry.surface.localizedCaseInsensitiveContains(q)
        }
    }

    func reload() {
        suppressAutoSave = true
        defer { suppressAutoSave = false }
        let fresh = YaimeSharedEngine.shared.getConfig()
        self.config = fresh
        self.analyticsEnabled = AnalyticsManager.shared.isEnabled
        self.axTrusted = AXIsProcessTrusted()
        self.userDictEntries = YaimeSharedEngine.shared.listUserDict()
        self.learningEntries = YaimeSharedEngine.shared.listLearning()
        self.phraseEntries = YaimeSharedEngine.shared.listPhrases()
        self.recentConversions = YaimeSharedEngine.shared.listRecentConversions()
        self.profile = YaimeSharedEngine.shared.getProfile()
        self.profileStatus = ""
        self.availablePacks = YaimeSharedEngine.shared.listPacks()
        self.packsStatus = ""
        self.editingEntryId = nil
        self.savedStatus = ""
        self.userDictFeedback = ""
        refreshRunningApps()
        DictionaryUpdateStatus.shared.refreshFromEngine()
    }

    func refreshRecentConversions() {
        self.recentConversions = YaimeSharedEngine.shared.listRecentConversions()
    }

    func clearRecentConversions() {
        YaimeSharedEngine.shared.clearRecentConversions()
        self.recentConversions = []
        self.feedbackStatus = "メモリ内の変換履歴を消去しました"
    }

    func prefillFeedback(from item: RecentConversionModel) {
        self.feedbackRawRomaji = item.raw_romaji
        self.feedbackActualCommitted = item.committed
        self.feedbackExpectedSurface = ""
        self.feedbackNote = ""
        self.feedbackStatus = ""
    }

    func submitFeedback() {
        let raw = feedbackRawRomaji.trimmingCharacters(in: .whitespacesAndNewlines)
        let actual = feedbackActualCommitted.trimmingCharacters(in: .whitespacesAndNewlines)
        let expected = feedbackExpectedSurface.trimmingCharacters(in: .whitespacesAndNewlines)
        let note = feedbackNote.trimmingCharacters(in: .whitespacesAndNewlines)

        guard !raw.isEmpty, raw.count <= 200 else {
            feedbackStatus = "ローマ字を 1〜200 文字で入力してください"
            return
        }
        guard !expected.isEmpty, expected.count <= 200 else {
            feedbackStatus = "期待した変換結果を 1〜200 文字で入力してください"
            return
        }
        guard actual.count <= 200 else {
            feedbackStatus = "実際の変換結果は 200 文字以内で入力してください"
            return
        }
        guard note.count <= 400 else {
            feedbackStatus = "補足メモは 400 文字以内で入力してください"
            return
        }
        guard let url = URL(string: "https://yaime.caprer.co.jp/v1/feedback") else {
            feedbackStatus = "送信先 URL が不正です"
            return
        }

        let appVersion = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? ""
        let payload: [String: String] = [
            "raw_romaji": raw,
            "actual_committed": actual,
            "expected_surface": expected,
            "note": note,
            "app_version": appVersion,
            "os": "macOS",
        ]
        guard let bodyData = try? JSONSerialization.data(withJSONObject: payload, options: []) else {
            feedbackStatus = "送信データの作成に失敗しました"
            return
        }

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json; charset=utf-8", forHTTPHeaderField: "Content-Type")
        req.timeoutInterval = 15
        req.httpBody = bodyData

        isSubmittingFeedback = true
        feedbackStatus = "送信中…"

        let cfg = URLSessionConfiguration.ephemeral
        cfg.httpShouldSetCookies = false
        cfg.timeoutIntervalForRequest = 15
        let urlSession = URLSession(configuration: cfg)
        urlSession.dataTask(with: req) { [weak self] _, response, error in
            urlSession.finishTasksAndInvalidate()
            let statusCode = (response as? HTTPURLResponse)?.statusCode ?? 0
            let errText = error?.localizedDescription
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self = self else { return }
                    self.isSubmittingFeedback = false
                    if let errText = errText {
                        self.feedbackStatus = "送信エラー: \(errText)"
                        return
                    }
                    if statusCode == 201 {
                        self.feedbackRawRomaji = ""
                        self.feedbackActualCommitted = ""
                        self.feedbackExpectedSurface = ""
                        self.feedbackNote = ""
                        self.feedbackStatus = "送信しました（ご協力ありがとうございます）"
                    } else if statusCode == 429 {
                        self.feedbackStatus = "送信回数の上限に達しました。1分ほど待ってから再試行してください"
                    } else {
                        self.feedbackStatus = "送信に失敗しました (HTTP \(statusCode))"
                    }
                }
            }
        }.resume()
    }

    func refreshRunningApps() {
        let selfBundle = Bundle.main.bundleIdentifier ?? "dev.yaime.inputmethod.YAIME"
        var seen = Set<String>()
        var items: [RunningAppItem] = []
        for app in NSWorkspace.shared.runningApplications {
            guard app.activationPolicy == .regular,
                  let bid = app.bundleIdentifier,
                  !bid.isEmpty,
                  bid != selfBundle,
                  seen.insert(bid).inserted else {
                continue
            }
            let name = app.localizedName ?? bid
            items.append(RunningAppItem(bundleId: bid, name: name))
        }
        items.sort { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
        self.runningApps = items
    }

    func autoSaveConfig() {
        guard !suppressAutoSave else { return }
        if YaimeSharedEngine.shared.updateConfig(config) {
            savedStatus = "自動保存済み"
        }
    }

    func addExcludedBundleId(_ raw: String) {
        let bid = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !bid.isEmpty, !config.excluded_bundle_ids.contains(bid) else { return }
        config.excluded_bundle_ids.append(bid)
        excludedInput = ""
    }

    func removeExcludedBundleId(_ bid: String) {
        config.excluded_bundle_ids.removeAll { $0 == bid }
    }

    func addCodeSafeBundleId(_ raw: String) {
        let bid = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !bid.isEmpty, !config.code_safe_bundle_ids.contains(bid) else { return }
        config.code_safe_bundle_ids.append(bid)
        codeSafeInput = ""
    }

    func removeCodeSafeBundleId(_ bid: String) {
        config.code_safe_bundle_ids.removeAll { $0 == bid }
    }

    func addAutosuggestDeniedBundleId(_ raw: String) {
        let bid = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !bid.isEmpty, !config.autosuggest_denied_bundle_ids.contains(bid) else { return }
        config.autosuggest_denied_bundle_ids.append(bid)
        autosuggestDeniedInput = ""
    }

    func removeAutosuggestDeniedBundleId(_ bid: String) {
        config.autosuggest_denied_bundle_ids.removeAll { $0 == bid }
    }

    func saveProfile() {
        if YaimeSharedEngine.shared.updateProfile(profile) {
            profile = YaimeSharedEngine.shared.getProfile()
            profileStatus = "プロフィール設定を保存しました"
        } else {
            profileStatus = "入力形式を確認してください（例: ひらがな 2〜10 文字、URL・制御文字不可）"
        }
    }

    func toggleProfileRole(_ roleId: String) {
        var next = profile
        if let idx = next.roles.firstIndex(of: roleId) {
            next.roles.remove(at: idx)
        } else if next.roles.count < 3 {
            next.roles.append(roleId)
        } else {
            profileStatus = "職種ロールは最大 3 件まで選択できます"
            return
        }
        profile = next
        saveProfile()
    }

    func addProfileKeyword() {
        let r = profileKwReading.trimmingCharacters(in: .whitespacesAndNewlines)
        let s = profileKwSurface.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !s.isEmpty else { return }
        var next = profile
        next.keywords.append(ProfileKeywordModel(reading: r, surface: s))
        if YaimeSharedEngine.shared.updateProfile(next) {
            profile = YaimeSharedEngine.shared.getProfile()
            profileKwReading = ""
            profileKwSurface = ""
            profileStatus = "専門語・固有名詞を追加しました"
        } else {
            profileStatus = "よみ（ひらがな 2〜10 文字または ASCII/空欄）と表記（1〜32 文字）を確認してください"
        }
    }

    func removeProfileKeyword(_ kw: ProfileKeywordModel) {
        var next = profile
        next.keywords.removeAll { $0 == kw }
        profile = next
        saveProfile()
    }

    func addProfileAvoid() {
        let term = profileAvoidInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !term.isEmpty else { return }
        var next = profile
        if !next.avoid.contains(term) {
            next.avoid.append(term)
        }
        if YaimeSharedEngine.shared.updateProfile(next) {
            profile = YaimeSharedEngine.shared.getProfile()
            profileAvoidInput = ""
            profileStatus = "抑制する候補を追加しました"
        } else {
            profileStatus = "抑制語は 1〜32 文字（制御文字・URL 不可）で入力してください"
        }
    }

    func togglePack(_ slug: String) {
        if let idx = config.enabled_packs.firstIndex(of: slug) {
            config.enabled_packs.remove(at: idx)
            packsStatus = ""
        } else if config.enabled_packs.count < 5 {
            config.enabled_packs.append(slug)
            packsStatus = ""
        } else {
            packsStatus = "共有パックは最大 5 個まで同時に有効にできます"
            return
        }
        autoSaveConfig()
        availablePacks = YaimeSharedEngine.shared.listPacks()
        DictionaryUpdateStatus.shared.refreshFromEngine()
    }

    func purgePackLearning(_ slug: String, title: String) {
        let count = YaimeSharedEngine.shared.purgePackLearning(slug: slug)
        learningEntries = YaimeSharedEngine.shared.listLearning()
        packsStatus = count > 0
            ? "「\(title)」由来の学習を \(count) 件削除しました"
            : "「\(title)」由来の学習データはありません"
    }

    func refreshPacksList() {
        availablePacks = YaimeSharedEngine.shared.listPacks()
    }

    func removeProfileAvoid(_ term: String) {
        var next = profile
        next.avoid.removeAll { $0 == term }
        profile = next
        saveProfile()
    }

    func addUserEntry() {
        let r = newReading.trimmingCharacters(in: .whitespacesAndNewlines)
        let s = newSurface.trimmingCharacters(in: .whitespacesAndNewlines)
        let n = newNote.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !r.isEmpty, !s.isEmpty else {
            userDictFeedback = "「よみ」と「表記」を入力してください"
            return
        }
        if YaimeSharedEngine.shared.addUserDictEntry(reading: r, surface: s, note: n) {
            newReading = ""
            newSurface = ""
            newNote = ""
            userDictEntries = YaimeSharedEngine.shared.listUserDict()
            userDictFeedback = "「\(r) → \(s)」を登録しました"
        } else {
            userDictFeedback = "登録に失敗しました"
        }
    }

    func removeUserEntry(_ entry: UserDictEntryModel) {
        if editingEntryId == entry.id {
            editingEntryId = nil
        }
        if YaimeSharedEngine.shared.removeUserDictEntry(reading: entry.reading, surface: entry.surface) {
            userDictEntries = YaimeSharedEngine.shared.listUserDict()
            userDictFeedback = "「\(entry.reading) → \(entry.surface)」を削除しました"
        }
    }

    func beginEditUserEntry(_ entry: UserDictEntryModel) {
        editingEntryId = entry.id
        editingOldReading = entry.reading
        editingOldSurface = entry.surface
        editReading = entry.reading
        editSurface = entry.surface
        editNote = entry.note
    }

    func cancelEditUserEntry() {
        editingEntryId = nil
    }

    func saveEditedUserEntry() {
        let nr = editReading.trimmingCharacters(in: .whitespacesAndNewlines)
        let ns = editSurface.trimmingCharacters(in: .whitespacesAndNewlines)
        let nn = editNote.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !nr.isEmpty, !ns.isEmpty else {
            userDictFeedback = "「よみ」と「表記」を入力してください"
            return
        }
        if YaimeSharedEngine.shared.updateUserDictEntry(
            oldReading: editingOldReading,
            oldSurface: editingOldSurface,
            newReading: nr,
            newSurface: ns,
            newNote: nn
        ) {
            editingEntryId = nil
            userDictEntries = YaimeSharedEngine.shared.listUserDict()
            userDictFeedback = "「\(nr) → \(ns)」を更新しました"
        } else {
            userDictFeedback = "更新に失敗しました"
        }
    }

    func removeLearningEntry(_ entry: LearningEntryModel) {
        if YaimeSharedEngine.shared.removeLearningEntry(reading: entry.reading, surface: entry.surface) {
            learningEntries = YaimeSharedEngine.shared.listLearning()
            userDictFeedback = "「\(entry.reading) → \(entry.surface)」の学習を削除しました"
        } else {
            userDictFeedback = "学習データの削除に失敗しました"
        }
    }

    func importTSV() {
        let panel = NSOpenPanel()
        panel.title = "ユーザー辞書をインポート"
        panel.message = "TSV / CSV / JSON / Apple ユーザ辞書 (.plist) ファイルを選択してください"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.tabSeparatedText, .commaSeparatedText, .plainText, .json, .propertyList]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let content: String
            if url.pathExtension.lowercased() == "plist" {
                let rawData = try Data(contentsOf: url)
                let plistObj = try PropertyListSerialization.propertyList(from: rawData, options: [], format: nil)
                if let items = plistObj as? [[String: Any]] {
                    let mapped: [[String: String]] = items.compactMap { row in
                        guard let reading = (row["shortcut"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
                              let surface = (row["phrase"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
                              !reading.isEmpty, !surface.isEmpty else {
                            return nil
                        }
                        return ["reading": reading, "surface": surface]
                    }
                    let jsonData = try JSONSerialization.data(withJSONObject: mapped, options: [])
                    content = String(data: jsonData, encoding: .utf8) ?? "[]"
                } else {
                    content = String(data: rawData, encoding: .utf8) ?? ""
                }
            } else {
                content = try (try? String(contentsOf: url, encoding: .utf8))
                    ?? String(contentsOf: url, encoding: .utf16)
            }
            let count = YaimeSharedEngine.shared.importUserDictTSV(content)
            userDictEntries = YaimeSharedEngine.shared.listUserDict()
            if count >= 0 {
                userDictFeedback = "\(count) 件の単語をインポートしました"
            } else {
                userDictFeedback = "インポートに失敗しました"
            }
        } catch {
            userDictFeedback = "ファイル読み込みエラー: \(error.localizedDescription)"
        }
    }

    func exportUserDict() {
        let entries = YaimeSharedEngine.shared.listUserDict()
        let panel = NSSavePanel()
        panel.title = "ユーザー辞書をエクスポート"
        panel.nameFieldStringValue = "yaime-user-dict.tsv"
        panel.allowedContentTypes = [.tabSeparatedText, .plainText]
        let fmtCtrl = ExportFormatController()
        fmtCtrl.panel = panel
        panel.accessoryView = fmtCtrl.makeAccessoryView()
        guard panel.runModal() == .OK, let url = panel.url else { return }

        let chosenExt = url.pathExtension.lowercased().isEmpty
            ? fmtCtrl.selectedExtension
            : url.pathExtension.lowercased()
        do {
            let payloadData: Data
            switch chosenExt {
            case "csv":
                let csvCell: (String) -> String = { raw in
                    if raw.contains(",") || raw.contains("\"") || raw.contains("\n") || raw.contains("\r") {
                        return "\"" + raw.replacingOccurrences(of: "\"", with: "\"\"") + "\""
                    }
                    return raw
                }
                var lines = ["reading,surface,note"]
                for e in entries {
                    lines.append("\(csvCell(e.reading)),\(csvCell(e.surface)),\(csvCell(e.note))")
                }
                payloadData = Data((lines.joined(separator: "\n") + "\n").utf8)
            case "json":
                let enc = JSONEncoder()
                enc.outputFormatting = [.prettyPrinted, .sortedKeys]
                payloadData = try enc.encode(entries)
            default:
                var lines = ["# YAIME ユーザー辞書 (読み<TAB>表記<TAB>コメント)"]
                for e in entries {
                    if e.note.isEmpty {
                        lines.append("\(e.reading)\t\(e.surface)")
                    } else {
                        lines.append("\(e.reading)\t\(e.surface)\t\(e.note)")
                    }
                }
                payloadData = Data((lines.joined(separator: "\n") + "\n").utf8)
            }
            try payloadData.write(to: url, options: .atomic)
            try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
            userDictFeedback = "\(entries.count) 件を書き出しました"
        } catch {
            userDictFeedback = "エクスポートエラー: \(error.localizedDescription)"
        }
    }

    func confirmClearLearning() {
        let alert = NSAlert()
        alert.messageText = "学習データをリセットしますか？"
        alert.informativeText = "変換履歴から学習した候補の優先度と予測フレーズ履歴がすべて消去されます。登録済みのユーザー辞書は保持されます。"
        alert.alertStyle = .warning
        alert.addButton(withTitle: "リセット")
        alert.addButton(withTitle: "キャンセル")
        if alert.runModal() == .alertFirstButtonReturn {
            if YaimeSharedEngine.shared.clearLearning() {
                learningEntries = YaimeSharedEngine.shared.listLearning()
                phraseEntries = YaimeSharedEngine.shared.listPhrases()
                userDictFeedback = "学習データをリセットしました"
            } else {
                userDictFeedback = "リセットに失敗しました"
            }
        }
    }

    func removePhraseEntry(_ entry: PhraseEntryModel) {
        if YaimeSharedEngine.shared.removePhrase(reading: entry.reading, surface: entry.surface) {
            phraseEntries = YaimeSharedEngine.shared.listPhrases()
            userDictFeedback = "「\(entry.reading) → \(entry.surface)」の予測フレーズを削除しました"
        } else {
            userDictFeedback = "予測フレーズの削除に失敗しました"
        }
    }

    func confirmClearPhrases() {
        let alert = NSAlert()
        alert.messageText = "予測フレーズ履歴をすべて消去しますか？"
        alert.informativeText = "予測ゴースト補完のために端末内に記録されたフレーズ履歴と保留中のハッシュ記録がすべて消去されます。変換学習データやユーザー辞書は保持されます。"
        alert.alertStyle = .warning
        alert.addButton(withTitle: "すべて消去")
        alert.addButton(withTitle: "キャンセル")
        if alert.runModal() == .alertFirstButtonReturn {
            if YaimeSharedEngine.shared.clearPhrases() {
                phraseEntries = []
                userDictFeedback = "予測フレーズ履歴をすべて消去しました"
            } else {
                userDictFeedback = "予測フレーズ履歴の消去に失敗しました"
            }
        }
    }

    func requestAccessibilityPermission() {
        let opts = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(opts)
        axTrusted = AXIsProcessTrusted()
    }

    func openAccessibilitySettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
    }

    func setAnalyticsEnabled(_ next: Bool) {
        let prev = AnalyticsManager.shared.isEnabled
        AnalyticsManager.shared.isEnabled = next
        analyticsEnabled = next
        if prev != next {
            if !next {
                AnalyticsManager.shared.resetDistinctId()
            } else {
                AnalyticsManager.shared.sendImmediate("analytics_opt_in")
            }
        }
    }

    func copyDiagnostics() {
        let info = Bundle.main.infoDictionary
        let appVersion = info?["CFBundleShortVersionString"] as? String ?? "0.0.0"
        let appBuild = info?["CFBundleVersion"] as? String ?? "0"
        let osVer = ProcessInfo.processInfo.operatingSystemVersionString
        let dictInfo = YaimeSharedEngine.shared.getDictInfo()
        let rerankerInfo = YaimeSharedEngine.shared.getRerankerInfo()
        let otaStatus = DictionaryUpdateStatus.shared.statusMessage.isEmpty
            ? "idle"
            : DictionaryUpdateStatus.shared.statusMessage
        let json = DiagnosticsBuilder.buildJSON(
            appVersion: appVersion,
            appBuild: appBuild,
            osVersion: osVer,
            arch: DiagnosticsBuilder.currentArch(),
            dictInfo: dictInfo,
            rerankerInfo: rerankerInfo,
            config: config,
            otaStatus: otaStatus,
            imkCountersJSON: yaime_safe_imk_counters_json()
        )
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(json, forType: .string)
        diagnosticsStatus = "診断情報（本文 0 バイト）をコピーしました"
    }
}

struct SettingsContentView: View {
    @ObservedObject var viewModel: SettingsViewModel
    @ObservedObject var dictStatus = DictionaryUpdateStatus.shared
    @ObservedObject var appUpdateStatus = AppUpdateStatus.shared

    private var spacingPresetBinding: Binding<Int> {
        Binding<Int>(
            get: {
                if !viewModel.config.cjk_latin_spacing {
                    return 2
                }
                return viewModel.config.space_around_digits ? 0 : 1
            },
            set: { preset in
                switch preset {
                case 0:
                    viewModel.config.cjk_latin_spacing = true
                    viewModel.config.space_around_digits = true
                case 1:
                    viewModel.config.cjk_latin_spacing = true
                    viewModel.config.space_around_digits = false
                default:
                    viewModel.config.cjk_latin_spacing = false
                    viewModel.config.space_around_digits = false
                }
            }
        )
    }

    var body: some View {
        Form {
            Section("入力・日英モードレス・誤字補正") {
                Toggle("逐次変換（打鍵と同時にかな漢字変換）", isOn: $viewModel.config.live_conversion)
                Toggle("日英モードレス自動判定（GitHub / ./path / camelCase）", isOn: $viewModel.config.auto_english)
                Toggle("AI エージェント記法をそのまま入力（/plan / @path / $skill）", isOn: $viewModel.config.agent_notation)
                    .disabled(!viewModel.config.auto_english || !viewModel.config.live_conversion)
                Toggle("英語入力中は Space で半角スペースを繋げて英文継続", isOn: $viewModel.config.space_continues_english)
                    .disabled(!viewModel.config.auto_english || !viewModel.config.live_conversion)
                Toggle("自動誤字・タイポ補正（誤打鍵 / スペル / 読み間違い）", isOn: $viewModel.config.typo_correction)
                Toggle("誤字を自動補正したときに小さな通知を表示する", isOn: $viewModel.config.show_correction_badge)
                    .disabled(!viewModel.config.typo_correction || !viewModel.config.live_conversion)
                Toggle("カタカナ語の英語スペル候補を追加（実験的・既定 OFF・第 1 候補は不変）", isOn: $viewModel.config.kana_english_candidates)
            }

            Section("和欧間スペース自動挿入") {
                Picker("空白ルール", selection: spacingPresetBinding) {
                    Text("技術文書・推奨（英字・数字）").tag(0)
                    Text("英字のみ（数字は詰める）").tag(1)
                    Text("入れない（CSS text-autospace 向け）").tag(2)
                }
                .pickerStyle(.segmented)
                Text("Web 標準や W3C JLReq / CSS text-autospace 環境向けに、英字・数字の前後にスペースを入れない運用も選べます。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Toggle("日本語と英字の間に半角スペースを自動挿入", isOn: $viewModel.config.cjk_latin_spacing)
                Toggle("数字の前後にも半角スペースを入れる（例: 3 件）", isOn: $viewModel.config.space_around_digits)
                    .disabled(!viewModel.config.cjk_latin_spacing)
            }

            Section("キーボード・表示") {
                Toggle("入力中に候補ウィンドウを自動表示する（デフォルトOFF）", isOn: $viewModel.config.show_candidates_while_composing)
                Toggle("左/右 Command キー単押しで直接英数/自動を切り替える", isOn: $viewModel.config.cmd_tap_switch)
                Toggle("候補ウィンドウに詳細情報（レイテンシ・辞書ソース）を表示", isOn: $viewModel.config.show_debug_overlay)
            }

            Section("予測ゴースト補完（実験的・端末内履歴のみ）") {
                Toggle(
                    "過去の確定履歴から定型句を予測し、→ キーで確定する（既定 OFF）",
                    isOn: $viewModel.config.autosuggest_enabled
                )
                Text("10 分以上の間隔で 2 回以上確定した純日本語フレーズのみ端末内 phrases.tsv（0600）に保存します。1 回目の確定および文脈照合用データはいずれも平文を残さずソルト付きハッシュのみで保持します。英数字・数字・URL・パスワード欄・IDE・ターミナルは自動で除外されますが、純日本語の人名・住所などは自動判別できないため下の「予測フレーズ」タブから個別削除・全消去できます。機能を OFF にすると表示と記録は停止し、既存ファイルは削除操作まで保持されます。")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                VStack(alignment: .leading, spacing: 6) {
                    Text("予測ゴーストを表示しないアプリ（IDE・ターミナル・パスワード管理など）")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    HStack {
                        Menu("起動中アプリを追加…") {
                            ForEach(viewModel.runningApps) { app in
                                Button("\(app.name) (\(app.bundleId))") {
                                    viewModel.addAutosuggestDeniedBundleId(app.bundleId)
                                }
                            }
                        }
                        TextField("com.microsoft.VSCode", text: $viewModel.autosuggestDeniedInput)
                            .textFieldStyle(.roundedBorder)
                        Button("追加") {
                            viewModel.addAutosuggestDeniedBundleId(viewModel.autosuggestDeniedInput)
                        }
                        .disabled(viewModel.autosuggestDeniedInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                    if !viewModel.config.autosuggest_denied_bundle_ids.isEmpty {
                        ForEach(viewModel.config.autosuggest_denied_bundle_ids, id: \.self) { bid in
                            HStack {
                                Text(bid)
                                    .font(.system(size: 11, design: .monospaced))
                                Spacer()
                                Button("削除") {
                                    viewModel.removeAutosuggestDeniedBundleId(bid)
                                }
                                .buttonStyle(.borderless)
                                .foregroundStyle(.red)
                            }
                        }
                    }
                }
            }

            Section("アプリ別動作・コード安全モード") {
                VStack(alignment: .leading, spacing: 6) {
                    Text("IME 無効化アプリ（起動中アプリから追加、または Bundle ID を入力）")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    HStack {
                        Menu("起動中アプリを追加…") {
                            ForEach(viewModel.runningApps) { app in
                                Button("\(app.name) (\(app.bundleId))") {
                                    viewModel.addExcludedBundleId(app.bundleId)
                                }
                            }
                        }
                        TextField("com.example.App", text: $viewModel.excludedInput)
                            .textFieldStyle(.roundedBorder)
                        Button("追加") {
                            viewModel.addExcludedBundleId(viewModel.excludedInput)
                        }
                        .disabled(viewModel.excludedInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                    if !viewModel.config.excluded_bundle_ids.isEmpty {
                        ForEach(viewModel.config.excluded_bundle_ids, id: \.self) { bid in
                            HStack {
                                Text(bid)
                                    .font(.system(size: 11, design: .monospaced))
                                Spacer()
                                Button("削除") {
                                    viewModel.removeExcludedBundleId(bid)
                                }
                                .buttonStyle(.borderless)
                                .foregroundStyle(.red)
                            }
                        }
                    }
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("コード安全モード（IDE / ターミナル向けに誤字補正と変換学習を無効化）")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Toggle(
                        "コード行で ASCII 優先（コメント・文字列内は日本語変換）",
                        isOn: $viewModel.config.code_safe_ascii_first
                    )
                    HStack {
                        Menu("起動中アプリを追加…") {
                            ForEach(viewModel.runningApps) { app in
                                Button("\(app.name) (\(app.bundleId))") {
                                    viewModel.addCodeSafeBundleId(app.bundleId)
                                }
                            }
                        }
                        TextField("com.apple.Terminal", text: $viewModel.codeSafeInput)
                            .textFieldStyle(.roundedBorder)
                        Button("追加") {
                            viewModel.addCodeSafeBundleId(viewModel.codeSafeInput)
                        }
                        .disabled(viewModel.codeSafeInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                    if !viewModel.config.code_safe_bundle_ids.isEmpty {
                        ForEach(viewModel.config.code_safe_bundle_ids, id: \.self) { bid in
                            HStack {
                                Text(bid)
                                    .font(.system(size: 11, design: .monospaced))
                                Spacer()
                                Button("削除") {
                                    viewModel.removeCodeSafeBundleId(bid)
                                }
                                .buttonStyle(.borderless)
                                .foregroundStyle(.red)
                            }
                        }
                    }
                }
            }

            Section("文脈読み取り（カーソル前後）") {
                Toggle(
                    "カーソル前後（最大 512 文字）の文脈から同音異義語・専門用語を最適化する（端末内で処理）",
                    isOn: $viewModel.config.use_full_field_context
                )
                Toggle(
                    "ブラウザ・Electron 等でアクセシビリティ経由の文脈取得を有効にする",
                    isOn: $viewModel.config.use_accessibility_context
                )
                .disabled(!viewModel.config.use_full_field_context)
                HStack {
                    Text(viewModel.axTrusted ? "アクセシビリティ権限: 許可済み" : "アクセシビリティ権限: 未許可")
                        .font(.caption)
                        .foregroundStyle(viewModel.axTrusted ? .green : .secondary)
                    Spacer()
                    Button("権限を確認・許可") {
                        viewModel.requestAccessibilityPermission()
                    }
                    Button("システム設定を開く") {
                        viewModel.openAccessibilitySettings()
                    }
                }
            }

            Section("プロフィール最適化（プレビュー）") {
                Toggle("職業・専門用語プロフィールで変換を最適化する（初期値 OFF）", isOn: Binding(
                    get: { viewModel.profile.enabled },
                    set: { enabled in
                        viewModel.profile.enabled = enabled
                        viewModel.saveProfile()
                    }
                ))
                Text("設定は端末内の profile.json（0600）のみに保存され、外部サーバーや AI 推論には送信されません。コード安全モードでは自動的に無効になります。")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                VStack(alignment: .leading, spacing: 6) {
                    Text("役割ロール（最大 3 件）")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 115), spacing: 6)], alignment: .leading, spacing: 6) {
                        ForEach([
                            ("engineer", "エンジニア"),
                            ("finance", "金融・会計"),
                            ("hr", "人事・労務"),
                            ("writer", "執筆・広報")
                        ], id: \.0) { roleId, label in
                            let selected = viewModel.profile.roles.contains(roleId)
                            Button {
                                viewModel.toggleProfileRole(roleId)
                            } label: {
                                Text(selected ? "✓ \(label)" : label)
                                    .font(.caption)
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 4)
                                    .background(selected ? Color.accentColor.opacity(0.22) : Color.primary.opacity(0.06))
                                    .foregroundStyle(selected ? Color.accentColor : Color.primary)
                                    .clipShape(Capsule())
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
                .disabled(!viewModel.profile.enabled)

                VStack(alignment: .leading, spacing: 6) {
                    Text("よく使う固有名詞・専門語 (\(viewModel.profile.keywords.count)/200)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    HStack(spacing: 8) {
                        TextField("", text: $viewModel.profileKwReading, prompt: Text("よみ (例: おるか / caprer)"))
                            .labelsHidden()
                            .textFieldStyle(.roundedBorder)
                        TextField("", text: $viewModel.profileKwSurface, prompt: Text("表記 (例: Orca / Caprer)"))
                            .labelsHidden()
                            .textFieldStyle(.roundedBorder)
                        Button("追加") {
                            viewModel.addProfileKeyword()
                        }
                        .disabled(viewModel.profileKwSurface.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                    ForEach(viewModel.profile.keywords) { kw in
                        HStack {
                            Text(kw.reading.isEmpty ? "(英字) \(kw.surface)" : "\(kw.reading) → \(kw.surface)")
                                .font(.caption)
                            Spacer()
                            Button("削除") {
                                viewModel.removeProfileKeyword(kw)
                            }
                            .buttonStyle(.borderless)
                            .foregroundStyle(.red)
                        }
                    }
                }
                .disabled(!viewModel.profile.enabled)

                VStack(alignment: .leading, spacing: 6) {
                    Text("優先度を下げる候補 (\(viewModel.profile.avoid.count)/100)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    HStack(spacing: 8) {
                        TextField("", text: $viewModel.profileAvoidInput, prompt: Text("出にくくする語句（例: 雲）"))
                            .labelsHidden()
                            .textFieldStyle(.roundedBorder)
                        Button("追加") {
                            viewModel.addProfileAvoid()
                        }
                        .disabled(viewModel.profileAvoidInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                    ForEach(viewModel.profile.avoid, id: \.self) { term in
                        HStack {
                            Text(term)
                                .font(.caption)
                            Spacer()
                            Button("削除") {
                                viewModel.removeProfileAvoid(term)
                            }
                            .buttonStyle(.borderless)
                            .foregroundStyle(.red)
                        }
                    }
                }
                .disabled(!viewModel.profile.enabled)

                if !viewModel.profileStatus.isEmpty {
                    Text(viewModel.profileStatus)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            Section("業界・界隈共有辞書パック（任意購読・端末内切替）") {
                Toggle(
                    "共有辞書パックを有効にする（既定オフ・端末内でワンクリック切替）",
                    isOn: $viewModel.config.packs_enabled
                )
                .onChange(of: viewModel.config.packs_enabled) { _, _ in
                    viewModel.refreshPacksList()
                    dictStatus.refreshFromEngine()
                }
                Text("署名付き単一バンドルを取得し、どのパックを ON にしているか外部へ送信しません（最大 5 件、基盤辞書・ユーザー辞書を上書きしない安全コストで動作します）。")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                if viewModel.availablePacks.isEmpty {
                    HStack {
                        Text("まだ共有パックバンドルが読み込まれていません（下の辞書更新で確認できます）。")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button("今すぐ取得") {
                            DictionaryUpdater.shared.checkForUpdates(force: true)
                        }
                        .disabled(dictStatus.isChecking)
                    }
                } else {
                    ForEach(viewModel.availablePacks) { pack in
                        VStack(alignment: .leading, spacing: 4) {
                            HStack(spacing: 8) {
                                Toggle(
                                    "",
                                    isOn: Binding(
                                        get: { viewModel.config.enabled_packs.contains(pack.slug) },
                                        set: { _ in viewModel.togglePack(pack.slug) }
                                    )
                                )
                                .labelsHidden()
                                .disabled(!viewModel.config.packs_enabled)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(pack.title)
                                        .fontWeight(.medium)
                                    Text("\(pack.license) · 日 \(pack.ja_count) / 英 \(pack.en_count) · v\(pack.version)")
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                Button("学習削除") {
                                    viewModel.purgePackLearning(pack.slug, title: pack.title)
                                }
                                .buttonStyle(.borderless)
                                .font(.caption)
                            }
                            if !pack.description.isEmpty {
                                Text(pack.description)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        .padding(.vertical, 2)
                    }
                }

                if !viewModel.packsStatus.isEmpty {
                    Text(viewModel.packsStatus)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .onChange(of: dictStatus.packsSummary) { _, _ in
                viewModel.refreshPacksList()
            }

            Section("ユーザー辞書・学習データ管理") {
                Picker("表示タブ", selection: $viewModel.selectedDictTab) {
                    Text("ユーザー辞書 (\(viewModel.userDictEntries.count))")
                        .tag(DictManagementTab.userDict)
                    Text("変換学習履歴 (\(viewModel.learningEntries.count))")
                        .tag(DictManagementTab.learning)
                    Text("予測フレーズ (\(viewModel.phraseEntries.count))")
                        .tag(DictManagementTab.phrases)
                }
                .pickerStyle(.segmented)

                if viewModel.selectedDictTab == .userDict {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 8) {
                            TextField("", text: $viewModel.newReading, prompt: Text("よみ（ひらがな）"))
                                .labelsHidden()
                                .textFieldStyle(.roundedBorder)
                                .frame(minWidth: 110)
                            TextField("", text: $viewModel.newSurface, prompt: Text("表記（単語・定型文）"))
                                .labelsHidden()
                                .textFieldStyle(.roundedBorder)
                                .frame(minWidth: 130)
                            TextField("", text: $viewModel.newNote, prompt: Text("メモ（任意）"))
                                .labelsHidden()
                                .textFieldStyle(.roundedBorder)
                                .frame(minWidth: 100)
                            Button("登録") {
                                viewModel.addUserEntry()
                            }
                        }

                        TextField("", text: $viewModel.userDictQuery, prompt: Text("よみ・表記・メモで検索"))
                            .labelsHidden()
                            .textFieldStyle(.roundedBorder)

                        if !viewModel.filteredUserDictEntries.isEmpty {
                            List(viewModel.filteredUserDictEntries) { entry in
                                if viewModel.editingEntryId == entry.id {
                                    HStack(spacing: 6) {
                                        TextField("", text: $viewModel.editReading, prompt: Text("よみ"))
                                            .labelsHidden()
                                            .textFieldStyle(.roundedBorder)
                                            .frame(minWidth: 90)
                                        TextField("", text: $viewModel.editSurface, prompt: Text("表記"))
                                            .labelsHidden()
                                            .textFieldStyle(.roundedBorder)
                                            .frame(minWidth: 110)
                                        TextField("", text: $viewModel.editNote, prompt: Text("メモ"))
                                            .labelsHidden()
                                            .textFieldStyle(.roundedBorder)
                                            .frame(minWidth: 80)
                                        Button("保存") {
                                            viewModel.saveEditedUserEntry()
                                        }
                                        .buttonStyle(.borderedProminent)
                                        Button("キャンセル") {
                                            viewModel.cancelEditUserEntry()
                                        }
                                        .buttonStyle(.borderless)
                                    }
                                } else {
                                    HStack {
                                        Text(entry.reading)
                                            .font(.system(size: 12))
                                            .frame(minWidth: 95, alignment: .leading)
                                        Text(entry.surface)
                                            .font(.system(size: 12, weight: .medium))
                                        Spacer()
                                        if !entry.note.isEmpty {
                                            Text(entry.note)
                                                .font(.caption)
                                                .foregroundStyle(.secondary)
                                        }
                                        Button("編集") {
                                            viewModel.beginEditUserEntry(entry)
                                        }
                                        .buttonStyle(.borderless)
                                        Button("削除") {
                                            viewModel.removeUserEntry(entry)
                                        }
                                        .buttonStyle(.borderless)
                                        .foregroundStyle(.red)
                                    }
                                }
                            }
                            .frame(height: 165)
                        } else if viewModel.userDictEntries.isEmpty {
                            Text("登録済みのユーザー辞書単語はありません")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        } else {
                            Text("検索条件に一致する単語はありません")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }

                        HStack {
                            Button("辞書をインポート…") {
                                viewModel.importTSV()
                            }
                            Button("エクスポート…") {
                                viewModel.exportUserDict()
                            }
                            Button("フォルダを開く") {
                                NSWorkspace.shared.open(YaimeSharedEngine.shared.dataDirectory)
                            }
                            Button("再読込") {
                                YaimeSharedEngine.shared.reloadUserDict()
                                viewModel.userDictEntries = YaimeSharedEngine.shared.listUserDict()
                            }
                            Spacer()
                        }
                    }
                } else if viewModel.selectedDictTab == .learning {
                    VStack(alignment: .leading, spacing: 8) {
                        Toggle("変換学習を一時停止する", isOn: $viewModel.config.learning_paused)

                        TextField("", text: $viewModel.learningQuery, prompt: Text("よみ・表記で検索"))
                            .labelsHidden()
                            .textFieldStyle(.roundedBorder)

                        if !viewModel.filteredLearningEntries.isEmpty {
                            List(viewModel.filteredLearningEntries) { entry in
                                HStack(spacing: 6) {
                                    Text(entry.reading)
                                        .font(.system(size: 12))
                                        .frame(minWidth: 85, alignment: .leading)
                                    Text("→")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                    Text(entry.surface)
                                        .font(.system(size: 12, weight: .medium))
                                    Spacer()
                                    ForEach(entry.contexts, id: \.self) { ctx in
                                        Text(ctx)
                                            .font(.caption2)
                                            .padding(.horizontal, 5)
                                            .padding(.vertical, 2)
                                            .background(Color.secondary.opacity(0.14))
                                            .clipShape(RoundedRectangle(cornerRadius: 4))
                                    }
                                    Text("\(entry.frequency)回")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                        .monospacedDigit()
                                    Button("削除") {
                                        viewModel.removeLearningEntry(entry)
                                    }
                                    .buttonStyle(.borderless)
                                    .foregroundStyle(.red)
                                }
                            }
                            .frame(height: 175)
                        } else if viewModel.learningEntries.isEmpty {
                            Text("記録された変換学習履歴はありません")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        } else {
                            Text("検索条件に一致する学習履歴はありません")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }

                        HStack {
                            Text("誤って確定した変換は行ごとに「削除」できます")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Spacer()
                            Button("再読込") {
                                viewModel.learningEntries = YaimeSharedEngine.shared.listLearning()
                            }
                            Button("学習リセット…") {
                                viewModel.confirmClearLearning()
                            }
                            .foregroundStyle(.red)
                        }
                    }
                } else {
                    VStack(alignment: .leading, spacing: 8) {
                        TextField("", text: $viewModel.phraseQuery, prompt: Text("よみ・表記で検索"))
                            .labelsHidden()
                            .textFieldStyle(.roundedBorder)

                        if !viewModel.filteredPhraseEntries.isEmpty {
                            List(viewModel.filteredPhraseEntries) { entry in
                                HStack(spacing: 6) {
                                    Text(entry.reading)
                                        .font(.system(size: 11))
                                        .foregroundStyle(.secondary)
                                        .lineLimit(1)
                                        .frame(minWidth: 90, alignment: .leading)
                                    Text("→")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                    Text(entry.surface)
                                        .font(.system(size: 12, weight: .medium))
                                        .lineLimit(1)
                                    Spacer()
                                    if entry.suppressed == true {
                                        Text("一時抑止")
                                            .font(.caption2)
                                            .padding(.horizontal, 5)
                                            .padding(.vertical, 2)
                                            .background(Color.orange.opacity(0.16))
                                            .foregroundStyle(.orange)
                                            .clipShape(RoundedRectangle(cornerRadius: 4))
                                    }
                                    Text("\(entry.count)回 · \(SettingsViewModel.formatUnixDate(entry.last_ts))")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                        .monospacedDigit()
                                    Button("削除") {
                                        viewModel.removePhraseEntry(entry)
                                    }
                                    .buttonStyle(.borderless)
                                    .foregroundStyle(.red)
                                }
                            }
                            .frame(height: 175)
                        } else if viewModel.phraseEntries.isEmpty {
                            Text("昇格済みの予測フレーズはまだありません（有効化後に 10 分以上空けて 2 回以上確定した純日本語定型句が表示されます）")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        } else {
                            Text("検索条件に一致する予測フレーズはありません")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }

                        HStack {
                            Text("不要なフレーズは行ごとに削除、または一括消去できます")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Spacer()
                            Button("再読込") {
                                viewModel.phraseEntries = YaimeSharedEngine.shared.listPhrases()
                            }
                            Button("予測履歴をすべて消去…") {
                                viewModel.confirmClearPhrases()
                            }
                            .foregroundStyle(.red)
                        }
                    }
                }

                if !viewModel.userDictFeedback.isEmpty {
                    Text(viewModel.userDictFeedback)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            Section("AI かな漢字変換・文脈リランキング（100% ローカル）") {
                Toggle(
                    "同音異義語・文脈の AI 文脈リランキングを有効にする",
                    isOn: $viewModel.config.neural_reranker_enabled
                )
                Picker("表記スタイル", selection: $viewModel.config.reranker_style) {
                    Text("標準（バランス）").tag("standard")
                    Text("硬め（漢字多め）").tag("formal")
                    Text("やわらかめ（かな多め）").tag("kana")
                    Text("指定なし").tag("none")
                }
                .disabled(!viewModel.config.neural_reranker_enabled)
                LabeledContent("モデル状態", value: dictStatus.rerankerStatus)
                HStack {
                    Button(dictStatus.isChecking ? "確認中…" : "モデルを確認・取得") {
                        DictionaryUpdater.shared.checkForUpdates(force: true)
                    }
                    .disabled(dictStatus.isChecking)
                    Spacer()
                }
                Text("かな漢字変換モデル重みは CC BY-SA 4.0（同梱 models/ATTRIBUTION.md 参照）、リランキング重み（Nazuna-xsmall）は Apache-2.0 です。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                if let url = URL(string: "https://yaime.caprer.co.jp/licenses/#neural-converter") {
                    Link("モデルのライセンスと帰属表示", destination: url)
                        .font(.caption)
                }
            }

            Section("最近の変換履歴・改善要望（ローカル RAM のみ・手動送信）") {
                Text("直近 20 件の変換結果だけをメモリ（RAM）上に一時保持し、ディスクには保存しません（コード安全モード・パスワード欄・直接英数は除外）。送信ボタンを押さない限り外部へは送信されません。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                HStack {
                    Button("履歴を更新") {
                        viewModel.refreshRecentConversions()
                    }
                    Button("履歴を消去") {
                        viewModel.clearRecentConversions()
                    }
                    .disabled(viewModel.recentConversions.isEmpty)
                    Spacer()
                }
                if viewModel.recentConversions.isEmpty {
                    Text("最近の変換履歴はありません")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(viewModel.recentConversions.prefix(10)) { item in
                        HStack(spacing: 8) {
                            Text(item.raw_romaji)
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                            Text("→")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Text(item.committed)
                                .font(.system(size: 12))
                                .lineLimit(1)
                            Spacer()
                            Button("改善要望に転記") {
                                viewModel.prefillFeedback(from: item)
                            }
                            .buttonStyle(.borderless)
                        }
                    }
                }
                VStack(alignment: .leading, spacing: 6) {
                    TextField("入力したローマ字（必須）", text: $viewModel.feedbackRawRomaji)
                        .textFieldStyle(.roundedBorder)
                    TextField("実際の変換結果（任意）", text: $viewModel.feedbackActualCommitted)
                        .textFieldStyle(.roundedBorder)
                    TextField("期待した変換結果（必須）", text: $viewModel.feedbackExpectedSurface)
                        .textFieldStyle(.roundedBorder)
                    TextField("補足メモ（任意・個人情報を含めないでください）", text: $viewModel.feedbackNote)
                        .textFieldStyle(.roundedBorder)
                }
                Text("送信内容: ローマ字・変換結果・期待表記・メモ・アプリバージョン・OS のみ（IP・端末ID・周辺文脈は保存しません）")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                HStack {
                    Button(viewModel.isSubmittingFeedback ? "送信中…" : "改善要望を送信") {
                        viewModel.submitFeedback()
                    }
                    .disabled(
                        viewModel.isSubmittingFeedback
                            || viewModel.feedbackRawRomaji.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                            || viewModel.feedbackExpectedSurface.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    )
                    Spacer()
                    if !viewModel.feedbackStatus.isEmpty {
                        Text(viewModel.feedbackStatus)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }

            Section("辞書アップデート（Ed25519 署名検証付き自動配信）") {
                Toggle(
                    "辞書データを自動で最新に保つ（ユーザー辞書・学習データは保持）",
                    isOn: $viewModel.config.auto_dict_update
                )
                LabeledContent("ベース辞書バージョン", value: dictStatus.baseVersion)
                LabeledContent("追加オーバーレイ辞書", value: "\(dictStatus.overlayVersion) (\(dictStatus.overlayCountsSummary))")
                LabeledContent("共有辞書パックバンドル", value: dictStatus.packsSummary)
                LabeledContent("最終確認", value: dictStatus.lastCheckedAt)
                HStack {
                    Button(dictStatus.isChecking ? "確認中…" : "今すぐ辞書を確認・更新") {
                        DictionaryUpdater.shared.checkForUpdates(force: true)
                    }
                    .disabled(dictStatus.isChecking)
                    Spacer()
                    if !dictStatus.statusMessage.isEmpty {
                        Text(dictStatus.statusMessage)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }

            Section("アプリ・アップデート") {
                LabeledContent(
                    "バージョン",
                    value: "v\(appUpdateStatus.currentVersion) (build \(appUpdateStatus.currentBuild))"
                )
                LabeledContent("最終確認", value: appUpdateStatus.lastCheckedAt)
                HStack {
                    Button(appUpdateStatus.isChecking ? "確認中…" : "アプリの更新を確認") {
                        AppUpdater.shared.checkForUpdates(force: true)
                    }
                    .disabled(appUpdateStatus.isChecking || appUpdateStatus.isInstalling)
                    if appUpdateStatus.verifiedForInAppInstall,
                       let info = appUpdateStatus.pendingVerifiedUpdate
                    {
                        Button(appUpdateStatus.isInstalling ? "更新中…" : "今すぐ v\(info.version) にアップデート") {
                            AppUpdateInstaller.shared.installVerifiedUpdate(info)
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(appUpdateStatus.isInstalling)
                    } else if appUpdateStatus.updateAvailable, let url = appUpdateStatus.downloadURL {
                        Button("ダウンロードページを開く") {
                            NSWorkspace.shared.open(url)
                        }
                        .buttonStyle(.borderedProminent)
                    }
                    Spacer()
                    if !appUpdateStatus.statusMessage.isEmpty {
                        Text(appUpdateStatus.statusMessage)
                            .font(.caption)
                            .foregroundStyle(appUpdateStatus.updateAvailable ? .blue : .secondary)
                    }
                }
                Text("通常は再ログイン不要。入力できない場合は入力ソースを切り替え直すか、再ログインしてください。")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            Section("プライバシー・匿名利用統計") {
                Toggle(
                    "匿名の利用統計を送信する（既定オフ・入力テキストは一切送信しません）",
                    isOn: Binding(
                        get: { viewModel.analyticsEnabled },
                        set: { viewModel.setAnalyticsEnabled($0) }
                    )
                )
                HStack {
                    Button("プライバシーポリシー") {
                        if let u = URL(string: "https://yaime.caprer.co.jp/privacy") {
                            NSWorkspace.shared.open(u)
                        }
                    }
                    Button("サードパーティライセンス") {
                        if let u = URL(string: "https://yaime.caprer.co.jp/licenses/") {
                            NSWorkspace.shared.open(u)
                        }
                    }
                    Button("診断情報をコピー（本文 0 バイト）") {
                        viewModel.copyDiagnostics()
                    }
                    Spacer()
                    if !viewModel.diagnosticsStatus.isEmpty {
                        Text(viewModel.diagnosticsStatus)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else if !viewModel.savedStatus.isEmpty {
                        Text(viewModel.savedStatus)
                            .font(.caption)
                            .foregroundStyle(.green)
                    }
                }
            }
        }
        .formStyle(.grouped)
        .frame(width: 700, height: 800)
        .onChange(of: viewModel.config) { _, _ in
            viewModel.autoSaveConfig()
        }
    }
}

@MainActor
final class SettingsWindowController {
    static let shared = SettingsWindowController()
    private let viewModel = SettingsViewModel()
    private var window: NSWindow?

    func show() {
        viewModel.reload()
        if let win = window {
            NSApp.activate(ignoringOtherApps: true)
            win.makeKeyAndOrderFront(nil)
            return
        }
        let win = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 700, height: 800),
            styleMask: [.titled, .closable, .resizable],
            backing: .buffered,
            defer: false
        )
        win.title = "YAIME 設定"
        win.center()
        win.isReleasedWhenClosed = false
        win.contentView = NSHostingView(rootView: SettingsContentView(viewModel: viewModel))
        self.window = win
        NSApp.activate(ignoringOtherApps: true)
        win.makeKeyAndOrderFront(nil)
    }
}
