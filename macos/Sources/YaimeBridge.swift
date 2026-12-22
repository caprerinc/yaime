import Cocoa
import Foundation

struct CandidateDisplayModel: Codable, Identifiable, Equatable {
    let surface: String
    let source: String
    let annotation: String

    var id: String { "\(surface)|\(source)" }
}

struct ClauseDisplayModel: Codable, Equatable {
    let start_utf16: Int
    let len_utf16: Int
    let focused: Bool
}

struct CommitMetricsModel: Codable {
    let clause_count: Int
    let char_count: Int
    let has_japanese: Bool
    let has_english: Bool
    let used_live_conversion: Bool
    let candidate_changed: Bool
    let max_selected_rank: Int
    let used_typo_correction: Bool
    let used_autosuggest: Bool?
    let ignored_ghost: Bool?
    let latency_us: UInt64
}

struct GhostSuggestionModel: Codable, Equatable {
    let id: UInt32
    let surface: String
    let anchor_utf16: Int
    let typed_kana: Int
    let total_kana: Int
    let source: String
}

struct CorrectionNoticeModel: Codable, Equatable {
    let kind: String
    let raw_fragment: String
    let corrected_surface: String
    let original_surface: String
}

struct EngineResponseModel: Codable {
    let handled: Bool
    let preedit: String
    let clauses: [ClauseDisplayModel]
    let raw_romaji: String
    let committed: String
    let mode_badge: String
    let candidates: [CandidateDisplayModel]
    let selected_index: Int
    let page: Int
    let total_pages: Int
    let total_candidates: Int
    let show_panel: Bool
    let latency_us: UInt64
    let commit_metrics: CommitMetricsModel?
    let correction_notice: CorrectionNoticeModel?
    let ghost: GhostSuggestionModel?

    static let unhandled = EngineResponseModel(
        handled: false,
        preedit: "",
        clauses: [],
        raw_romaji: "",
        committed: "",
        mode_badge: "",
        candidates: [],
        selected_index: 0,
        page: 0,
        total_pages: 0,
        total_candidates: 0,
        show_panel: false,
        latency_us: 0,
        commit_metrics: nil,
        correction_notice: nil,
        ghost: nil
    )
}

struct RerankerInfoModel: Codable {
    let ready: Bool
    let model_name: String?
    let model_path: String?
    let quant_type: String?
    let vocab_size: Int
    let layers: Int
    let lang: String?
    let reading_charset: String?

    static let unloaded = RerankerInfoModel(
        ready: false,
        model_name: nil,
        model_path: nil,
        quant_type: nil,
        vocab_size: 0,
        layers: 0,
        lang: nil,
        reading_charset: nil
    )
}

struct DictInfoModel: Codable {
    let base_version: String
    let overlay_version: String?
    let overlay_ja_count: Int
    let overlay_en_count: Int
    let overlay_correction_count: Int
    let ja_entry_count: UInt64
    let en_entry_count: UInt64
    let packs_version: String?
    let enabled_packs_count: Int?

    static let empty = DictInfoModel(
        base_version: "bundled",
        overlay_version: nil,
        overlay_ja_count: 0,
        overlay_en_count: 0,
        overlay_correction_count: 0,
        ja_entry_count: 0,
        en_entry_count: 0,
        packs_version: nil,
        enabled_packs_count: 0
    )
}

struct PackMetadataModel: Codable, Identifiable, Equatable {
    let slug: String
    let title: String
    let title_en: String
    let category: String
    let description: String
    let license: String
    let version: String
    let ja_count: Int
    let en_count: Int
    var enabled: Bool

    var id: String { slug }
}

struct UserDictEntryModel: Codable, Identifiable, Equatable {
    let reading: String
    let surface: String
    let note: String

    var id: String { "\(reading)\t\(surface)" }
}

struct LearningEntryModel: Codable, Identifiable, Equatable {
    let reading: String
    let surface: String
    let contexts: [String]
    let frequency: Int
    let last_ts: UInt64

    var id: String { "\(reading)\t\(surface)" }
}

struct PhraseEntryModel: Codable, Identifiable, Equatable {
    let reading: String
    let surface: String
    let count: Int
    let last_ts: UInt64
    let suppressed: Bool?

    var id: String { "\(reading)\t\(surface)" }
}

struct RecentConversionModel: Codable, Identifiable, Equatable {
    let raw_romaji: String
    let committed: String
    let timestamp_unix: UInt64
    let used_typo_correction: Bool
    let used_reranker: Bool
    let had_english: Bool

    var id: String { "\(timestamp_unix)-\(raw_romaji)-\(committed)" }
}

struct EngineConfigModel: Codable, Equatable {
    var live_conversion: Bool
    var auto_english: Bool
    var space_continues_english: Bool
    var typo_correction: Bool
    var show_correction_badge: Bool
    var cjk_latin_spacing: Bool
    var space_around_digits: Bool
    var agent_notation: Bool
    var show_candidates_while_composing: Bool
    var cmd_tap_switch: Bool
    var auto_dict_update: Bool
    var use_full_field_context: Bool
    var use_accessibility_context: Bool
    var excluded_bundle_ids: [String]
    var code_safe_bundle_ids: [String]
    var code_safe_ascii_first: Bool
    var learning_paused: Bool
    var show_debug_overlay: Bool
    var neural_reranker_enabled: Bool
    var reranker_style: String
    var packs_enabled: Bool
    var enabled_packs: [String]
    var autosuggest_enabled: Bool
    var autosuggest_denied_bundle_ids: [String]
    var kana_english_candidates: Bool

    static let defaultCodeSafeBundleIds: [String] = [
        "com.apple.Terminal",
        "com.googlecode.iterm2",
        "com.mitchellh.ghostty",
        "dev.warp.Warp-Stable",
        "com.github.wez.wezterm",
        "org.alacritty",
        "net.kovidgoyal.kitty",
    ]

    static let defaultAutosuggestDeniedBundleIds: [String] = [
        "com.apple.Terminal",
        "com.googlecode.iterm2",
        "com.mitchellh.ghostty",
        "dev.warp.Warp-Stable",
        "com.github.wez.wezterm",
        "org.alacritty",
        "net.kovidgoyal.kitty",
        "com.cmuxterm.app",
        "com.microsoft.VSCode",
        "com.todesktop.230313mzl4w4u92",
        "com.exafunction.windsurf",
        "com.apple.dt.Xcode",
        "dev.zed.Zed",
        "com.google.android.studio",
        "com.jetbrains.*",
        "com.stablyai.orca",
        "com.google.antigravity",
        "com.apple.Spotlight",
        "com.raycast.macos",
        "com.runningwithcrayons.Alfred",
        "com.1password.1password",
        "com.agilebits.onepassword7",
        "com.bitwarden.desktop",
        "com.apple.Passwords",
        "com.apple.keychainaccess",
    ]

    static let fallback = EngineConfigModel(
        live_conversion: true,
        auto_english: true,
        space_continues_english: true,
        typo_correction: true,
        show_correction_badge: true,
        cjk_latin_spacing: true,
        space_around_digits: true,
        agent_notation: true,
        show_candidates_while_composing: false,
        cmd_tap_switch: false,
        auto_dict_update: true,
        use_full_field_context: true,
        use_accessibility_context: false,
        excluded_bundle_ids: [],
        code_safe_bundle_ids: defaultCodeSafeBundleIds,
        code_safe_ascii_first: true,
        learning_paused: false,
        show_debug_overlay: false,
        neural_reranker_enabled: true,
        reranker_style: "standard",
        packs_enabled: false,
        enabled_packs: [],
        autosuggest_enabled: false,
        autosuggest_denied_bundle_ids: defaultAutosuggestDeniedBundleIds,
        kana_english_candidates: false
    )

    init(
        live_conversion: Bool,
        auto_english: Bool,
        space_continues_english: Bool,
        typo_correction: Bool,
        show_correction_badge: Bool = true,
        cjk_latin_spacing: Bool,
        space_around_digits: Bool,
        agent_notation: Bool = true,
        show_candidates_while_composing: Bool,
        cmd_tap_switch: Bool,
        auto_dict_update: Bool,
        use_full_field_context: Bool,
        use_accessibility_context: Bool,
        excluded_bundle_ids: [String],
        code_safe_bundle_ids: [String] = EngineConfigModel.defaultCodeSafeBundleIds,
        code_safe_ascii_first: Bool = true,
        learning_paused: Bool = false,
        show_debug_overlay: Bool = false,
        neural_reranker_enabled: Bool = true,
        reranker_style: String = "standard",
        packs_enabled: Bool = false,
        enabled_packs: [String] = [],
        autosuggest_enabled: Bool = false,
        autosuggest_denied_bundle_ids: [String] = EngineConfigModel.defaultAutosuggestDeniedBundleIds,
        kana_english_candidates: Bool = false
    ) {
        self.live_conversion = live_conversion
        self.auto_english = auto_english
        self.space_continues_english = space_continues_english
        self.typo_correction = typo_correction
        self.show_correction_badge = show_correction_badge
        self.cjk_latin_spacing = cjk_latin_spacing
        self.space_around_digits = space_around_digits
        self.agent_notation = agent_notation
        self.show_candidates_while_composing = show_candidates_while_composing
        self.cmd_tap_switch = cmd_tap_switch
        self.auto_dict_update = auto_dict_update
        self.use_full_field_context = use_full_field_context
        self.use_accessibility_context = use_accessibility_context
        self.excluded_bundle_ids = excluded_bundle_ids
        self.code_safe_bundle_ids = code_safe_bundle_ids
        self.code_safe_ascii_first = code_safe_ascii_first
        self.learning_paused = learning_paused
        self.show_debug_overlay = show_debug_overlay
        self.neural_reranker_enabled = neural_reranker_enabled
        self.reranker_style = reranker_style
        self.packs_enabled = packs_enabled
        self.enabled_packs = enabled_packs
        self.autosuggest_enabled = autosuggest_enabled
        self.autosuggest_denied_bundle_ids = autosuggest_denied_bundle_ids
        self.kana_english_candidates = kana_english_candidates
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let fb = Self.fallback
        self.live_conversion = try c.decodeIfPresent(Bool.self, forKey: .live_conversion) ?? fb.live_conversion
        self.auto_english = try c.decodeIfPresent(Bool.self, forKey: .auto_english) ?? fb.auto_english
        self.space_continues_english = try c.decodeIfPresent(Bool.self, forKey: .space_continues_english) ?? fb.space_continues_english
        self.typo_correction = try c.decodeIfPresent(Bool.self, forKey: .typo_correction) ?? fb.typo_correction
        self.show_correction_badge = try c.decodeIfPresent(Bool.self, forKey: .show_correction_badge) ?? fb.show_correction_badge
        self.cjk_latin_spacing = try c.decodeIfPresent(Bool.self, forKey: .cjk_latin_spacing) ?? fb.cjk_latin_spacing
        self.space_around_digits = try c.decodeIfPresent(Bool.self, forKey: .space_around_digits) ?? fb.space_around_digits
        self.agent_notation = try c.decodeIfPresent(Bool.self, forKey: .agent_notation) ?? fb.agent_notation
        self.show_candidates_while_composing = try c.decodeIfPresent(Bool.self, forKey: .show_candidates_while_composing) ?? fb.show_candidates_while_composing
        self.cmd_tap_switch = try c.decodeIfPresent(Bool.self, forKey: .cmd_tap_switch) ?? fb.cmd_tap_switch
        self.auto_dict_update = try c.decodeIfPresent(Bool.self, forKey: .auto_dict_update) ?? fb.auto_dict_update
        self.use_full_field_context = try c.decodeIfPresent(Bool.self, forKey: .use_full_field_context) ?? fb.use_full_field_context
        self.use_accessibility_context = try c.decodeIfPresent(Bool.self, forKey: .use_accessibility_context) ?? fb.use_accessibility_context
        self.excluded_bundle_ids = try c.decodeIfPresent([String].self, forKey: .excluded_bundle_ids) ?? fb.excluded_bundle_ids
        self.code_safe_bundle_ids = try c.decodeIfPresent([String].self, forKey: .code_safe_bundle_ids) ?? fb.code_safe_bundle_ids
        self.code_safe_ascii_first = try c.decodeIfPresent(Bool.self, forKey: .code_safe_ascii_first) ?? fb.code_safe_ascii_first
        self.learning_paused = try c.decodeIfPresent(Bool.self, forKey: .learning_paused) ?? fb.learning_paused
        self.show_debug_overlay = try c.decodeIfPresent(Bool.self, forKey: .show_debug_overlay) ?? fb.show_debug_overlay
        self.neural_reranker_enabled = try c.decodeIfPresent(Bool.self, forKey: .neural_reranker_enabled) ?? fb.neural_reranker_enabled
        self.reranker_style = try c.decodeIfPresent(String.self, forKey: .reranker_style) ?? fb.reranker_style
        self.packs_enabled = try c.decodeIfPresent(Bool.self, forKey: .packs_enabled) ?? fb.packs_enabled
        self.enabled_packs = try c.decodeIfPresent([String].self, forKey: .enabled_packs) ?? fb.enabled_packs
        self.autosuggest_enabled = try c.decodeIfPresent(Bool.self, forKey: .autosuggest_enabled) ?? fb.autosuggest_enabled
        self.autosuggest_denied_bundle_ids = try c.decodeIfPresent([String].self, forKey: .autosuggest_denied_bundle_ids) ?? fb.autosuggest_denied_bundle_ids
        self.kana_english_candidates = try c.decodeIfPresent(Bool.self, forKey: .kana_english_candidates) ?? fb.kana_english_candidates
    }

    func isAutosuggestDenied(bundleId: String?) -> Bool {
        guard let rawBid = bundleId?.trimmingCharacters(in: .whitespacesAndNewlines),
              !rawBid.isEmpty else {
            return true
        }
        let matches: (String) -> Bool = { pattern in
            let pat = pattern.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !pat.isEmpty else { return false }
            if pat.hasSuffix(".*") {
                let prefix = String(pat.dropLast(2))
                return rawBid == prefix || rawBid.hasPrefix(prefix + ".")
            }
            return rawBid == pat
        }
        return code_safe_bundle_ids.contains(where: matches)
            || autosuggest_denied_bundle_ids.contains(where: matches)
    }
}

struct ProfileKeywordModel: Codable, Identifiable, Equatable {
    var reading: String
    var surface: String

    var id: String { "\(reading)\t\(surface)" }
}

struct UserProfileModel: Codable, Equatable {
    var version: Int
    var enabled: Bool
    var roles: [String]
    var keywords: [ProfileKeywordModel]
    var avoid: [String]

    static let empty = UserProfileModel(
        version: 1,
        enabled: false,
        roles: [],
        keywords: [],
        avoid: []
    )
}

final class YaimeSharedEngine: @unchecked Sendable {
    static let shared = YaimeSharedEngine()

    let dataDirectory: URL
    private var handle: OpaquePointer?
    private var cachedConfig: EngineConfigModel = .fallback
    private let lock = NSLock()
    private let decoder = JSONDecoder()
    private let encoder = JSONEncoder()

    private init() {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        self.dataDirectory = appSupport.appendingPathComponent("YAIME", isDirectory: true)
        try? FileManager.default.createDirectory(at: dataDirectory, withIntermediateDirectories: true)

        let dictPath = Bundle.main.path(forResource: "yaime", ofType: "dict") ?? ""
        if dictPath.isEmpty {
            NSLog("[YAIME] ERROR: Bundled dictionary 'yaime.dict' missing in Bundle.main resources")
        }
        self.handle = dictPath.withCString { cDict in
            dataDirectory.path.withCString { cDir in
                yaime_engine_new(cDict, cDir)
            }
        }
        if self.handle == nil {
            NSLog("[YAIME] ERROR: yaime_engine_new returned nil (dictPath='%@', dataDir='%@')", dictPath, dataDirectory.path)
        }
        if let h = self.handle, let ptr = yaime_engine_get_config(h) {
            let data = Data(bytes: ptr, count: strlen(ptr))
            yaime_string_free(ptr)
            if let loaded = try? decoder.decode(EngineConfigModel.self, from: data) {
                self.cachedConfig = loaded
            }
        }
        DictionaryUpdater.shared.applyCachedDictionaries(using: self)
    }

    func createSessionHandle() -> OpaquePointer? {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return nil }
        return yaime_session_new(h)
    }

    func shutdown() {
        lock.lock()
        defer { lock.unlock() }
        if let h = handle {
            yaime_engine_free(h)
            handle = nil
        }
    }

    func getCachedConfig() -> EngineConfigModel {
        lock.lock()
        defer { lock.unlock() }
        return cachedConfig
    }

    func getConfig() -> EngineConfigModel {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle, let ptr = yaime_engine_get_config(h) else {
            return .fallback
        }
        defer { yaime_string_free(ptr) }
        let data = Data(bytes: ptr, count: strlen(ptr))
        let loaded = (try? decoder.decode(EngineConfigModel.self, from: data)) ?? .fallback
        cachedConfig = loaded
        return loaded
    }

    @discardableResult
    func updateConfig(_ config: EngineConfigModel) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle,
              let data = try? encoder.encode(config),
              let jsonStr = String(data: data, encoding: .utf8) else {
            return false
        }
        let ok = jsonStr.withCString { cJson in
            yaime_engine_update_config(h, cJson)
        }
        if ok {
            cachedConfig = config
        }
        return ok
    }

    @discardableResult
    func clearLearning() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return false }
        return yaime_engine_clear_learning(h)
    }

    func listUserDict() -> [UserDictEntryModel] {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle, let ptr = yaime_engine_list_user_dict(h) else {
            return []
        }
        defer { yaime_string_free(ptr) }
        let data = Data(bytes: ptr, count: strlen(ptr))
        return (try? decoder.decode([UserDictEntryModel].self, from: data)) ?? []
    }

    @discardableResult
    func addUserDictEntry(reading: String, surface: String, note: String = "") -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return false }
        return reading.withCString { cRead in
            surface.withCString { cSurf in
                note.withCString { cNote in
                    yaime_engine_add_user_dict_entry(h, cRead, cSurf, cNote)
                }
            }
        }
    }

    @discardableResult
    func removeUserDictEntry(reading: String, surface: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return false }
        return reading.withCString { cRead in
            surface.withCString { cSurf in
                yaime_engine_remove_user_dict_entry(h, cRead, cSurf)
            }
        }
    }

    @discardableResult
    func updateUserDictEntry(
        oldReading: String,
        oldSurface: String,
        newReading: String,
        newSurface: String,
        newNote: String = ""
    ) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return false }
        return oldReading.withCString { cOldRead in
            oldSurface.withCString { cOldSurf in
                newReading.withCString { cNewRead in
                    newSurface.withCString { cNewSurf in
                        newNote.withCString { cNewNote in
                            yaime_engine_update_user_dict_entry(
                                h,
                                cOldRead,
                                cOldSurf,
                                cNewRead,
                                cNewSurf,
                                cNewNote
                            )
                        }
                    }
                }
            }
        }
    }

    func listLearning() -> [LearningEntryModel] {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle, let ptr = yaime_engine_list_learning(h) else {
            return []
        }
        defer { yaime_string_free(ptr) }
        let data = Data(bytes: ptr, count: strlen(ptr))
        return (try? decoder.decode([LearningEntryModel].self, from: data)) ?? []
    }

    @discardableResult
    func removeLearningEntry(reading: String, surface: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return false }
        return reading.withCString { cRead in
            surface.withCString { cSurf in
                yaime_engine_remove_learning_entry(h, cRead, cSurf)
            }
        }
    }

    func importUserDictTSV(_ tsv: String) -> Int {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return -1 }
        return tsv.withCString { cTsv in
            Int(yaime_engine_import_user_dict_tsv(h, cTsv))
        }
    }

    func reloadUserDict() {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return }
        yaime_engine_reload_user_dict(h)
    }

    @discardableResult
    func reloadBaseDict(path: String, version: String?) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return false }
        return path.withCString { cPath in
            if let version = version, !version.isEmpty {
                return version.withCString { cVer in
                    yaime_engine_reload_base_dict(h, cPath, cVer)
                }
            } else {
                return yaime_engine_reload_base_dict(h, cPath, nil)
            }
        }
    }

    @discardableResult
    func reloadOverlayDict(path: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return false }
        return path.withCString { cPath in
            yaime_engine_reload_overlay_dict(h, cPath)
        }
    }

    func clearOverlayDict() {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return }
        yaime_engine_clear_overlay_dict(h)
    }

    @discardableResult
    func reloadPacksBundle(path: String, revoked: [String] = []) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return false }
        let csv = revoked.joined(separator: ",")
        return path.withCString { cPath in
            csv.withCString { cRev in
                yaime_engine_reload_packs_bundle(h, cPath, cRev)
            }
        }
    }

    func clearPacksBundle() {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return }
        yaime_engine_clear_packs_bundle(h)
    }

    func listPacks() -> [PackMetadataModel] {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle, let ptr = yaime_engine_list_packs_json(h) else {
            return []
        }
        defer { yaime_string_free(ptr) }
        let data = Data(bytes: ptr, count: strlen(ptr))
        return (try? decoder.decode([PackMetadataModel].self, from: data)) ?? []
    }

    @discardableResult
    func purgePackLearning(slug: String) -> Int {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return 0 }
        return slug.withCString { cSlug in
            Int(yaime_engine_purge_pack_learning(h, cSlug))
        }
    }

    func getDictInfo() -> DictInfoModel {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle, let ptr = yaime_engine_get_dict_info(h) else {
            return .empty
        }
        defer { yaime_string_free(ptr) }
        let data = Data(bytes: ptr, count: strlen(ptr))
        return (try? decoder.decode(DictInfoModel.self, from: data)) ?? .empty
    }

    @discardableResult
    func loadReranker(path: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return false }
        return path.withCString { cPath in
            yaime_engine_load_reranker(h, cPath)
        }
    }

    func unloadReranker() {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return }
        yaime_engine_unload_reranker(h)
    }

    func getRerankerInfo() -> RerankerInfoModel {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle, let ptr = yaime_engine_get_reranker_info(h) else {
            return .unloaded
        }
        defer { yaime_string_free(ptr) }
        let data = Data(bytes: ptr, count: strlen(ptr))
        return (try? decoder.decode(RerankerInfoModel.self, from: data)) ?? .unloaded
    }

    func listRecentConversions() -> [RecentConversionModel] {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle, let ptr = yaime_engine_list_recent_conversions_json(h) else {
            return []
        }
        defer { yaime_string_free(ptr) }
        let data = Data(bytes: ptr, count: strlen(ptr))
        return (try? decoder.decode([RecentConversionModel].self, from: data)) ?? []
    }

    func clearRecentConversions() {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return }
        yaime_engine_clear_recent_conversions(h)
    }

    func listPhrases() -> [PhraseEntryModel] {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle, let ptr = yaime_engine_list_phrases_json(h) else {
            return []
        }
        defer { yaime_string_free(ptr) }
        let data = Data(bytes: ptr, count: strlen(ptr))
        return (try? decoder.decode([PhraseEntryModel].self, from: data)) ?? []
    }

    @discardableResult
    func removePhrase(reading: String, surface: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return false }
        return reading.withCString { cRead in
            surface.withCString { cSurf in
                yaime_engine_remove_phrase(h, cRead, cSurf)
            }
        }
    }

    @discardableResult
    func clearPhrases() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return false }
        return yaime_engine_clear_phrases(h)
    }

    func getProfile() -> UserProfileModel {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle, let ptr = yaime_engine_get_profile(h) else {
            return .empty
        }
        defer { yaime_string_free(ptr) }
        let data = Data(bytes: ptr, count: strlen(ptr))
        return (try? decoder.decode(UserProfileModel.self, from: data)) ?? .empty
    }

    @discardableResult
    func updateProfile(_ profile: UserProfileModel) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle, let data = try? encoder.encode(profile),
              let json = String(data: data, encoding: .utf8) else {
            return false
        }
        return json.withCString { cJson in
            yaime_engine_update_profile(h, cJson)
        }
    }
}

final class YaimeSessionClient: @unchecked Sendable {
    private var handle: OpaquePointer?
    private let lock = NSLock()
    private let decoder = JSONDecoder()

    init() {
        self.handle = YaimeSharedEngine.shared.createSessionHandle()
    }

    deinit {
        lock.lock()
        if let h = handle {
            yaime_session_free(h)
            handle = nil
        }
        lock.unlock()
    }

    private func rawModifierFlags(_ modifiers: NSEvent.ModifierFlags) -> UInt32 {
        var rawMods: UInt32 = 0
        if modifiers.contains(.shift) { rawMods |= UInt32(YAIME_MOD_SHIFT) }
        if modifiers.contains(.control) { rawMods |= UInt32(YAIME_MOD_CONTROL) }
        if modifiers.contains(.option) { rawMods |= UInt32(YAIME_MOD_OPTION) }
        if modifiers.contains(.command) { rawMods |= UInt32(YAIME_MOD_COMMAND) }
        return rawMods
    }

    func willConsumeKey(keyCode: UInt16, characters: String, modifiers: NSEvent.ModifierFlags) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return false }
        let rawMods = rawModifierFlags(modifiers)
        return characters.withCString { cChars in
            yaime_session_will_consume_macos_key(h, keyCode, cChars, rawMods)
        }
    }

    func hasPreedit() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return false }
        return yaime_session_has_preedit(h)
    }

    func setCodeSafe(_ codeSafe: Bool) {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return }
        yaime_session_set_code_safe(h, codeSafe)
    }

    func setAutosuggestAllowed(_ allowed: Bool) {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return }
        yaime_session_set_autosuggest_allowed(h, allowed)
    }

    @discardableResult
    func armGhost(id: UInt32) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return false }
        return yaime_session_arm_ghost(h, id)
    }

    func dismissGhost() {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return }
        yaime_session_dismiss_ghost(h)
    }

    func processKey(
        keyCode: UInt16,
        characters: String,
        modifiers: NSEvent.ModifierFlags,
        leftContext: String?,
        rightContext: String?
    ) -> EngineResponseModel {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return .unhandled }

        let rawMods = rawModifierFlags(modifiers)
        let ptr = withOptionalCString(leftContext) { cLeft in
            withOptionalCString(rightContext) { cRight in
                characters.withCString { cChars in
                    yaime_session_process_key(h, keyCode, cChars, rawMods, cLeft, cRight)
                }
            }
        }
        return decodeAndFree(ptr)
    }

    func selectCandidate(
        pageLocalIndex: Int,
        leftContext: String?,
        rightContext: String?
    ) -> EngineResponseModel {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle, pageLocalIndex >= 0 else { return .unhandled }
        let ptr = withOptionalCString(leftContext) { cLeft in
            withOptionalCString(rightContext) { cRight in
                yaime_session_select_candidate(h, UInt32(pageLocalIndex), cLeft, cRight)
            }
        }
        return decodeAndFree(ptr)
    }

    func forceCommit(leftContext: String?, rightContext: String?) -> EngineResponseModel {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return .unhandled }
        let ptr = withOptionalCString(leftContext) { cLeft in
            withOptionalCString(rightContext) { cRight in
                yaime_session_force_commit(h, cLeft, cRight)
            }
        }
        return decodeAndFree(ptr)
    }

    func prepareIdleRerank(leftContext: String?, rightContext: String?) -> OpaquePointer? {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return nil }
        return withOptionalCString(leftContext) { cLeft in
            withOptionalCString(rightContext) { cRight in
                yaime_session_prepare_idle_rerank(h, cLeft, cRight)
            }
        }
    }

    static func runIdleRerankJob(_ job: OpaquePointer) {
        yaime_rerank_job_run(job)
    }

    static func freeIdleRerankJob(_ job: OpaquePointer) {
        yaime_rerank_job_free(job)
    }

    func finishIdleRerank(_ job: OpaquePointer) -> EngineResponseModel {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else {
            yaime_rerank_job_free(job)
            return .unhandled
        }
        return decodeAndFree(yaime_session_finish_idle_rerank(h, job))
    }

    func resetContext() {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return }
        yaime_session_reset_context(h)
    }

    func setDirectEnglish(_ direct: Bool) -> EngineResponseModel {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return .unhandled }
        return decodeAndFree(yaime_session_set_direct_english(h, direct))
    }

    private func withOptionalCString<R>(_ value: String?, _ body: (UnsafePointer<CChar>?) -> R) -> R {
        if let v = value {
            return v.withCString { body($0) }
        } else {
            return body(nil)
        }
    }

    private func decodeAndFree(_ ptr: UnsafeMutablePointer<CChar>?) -> EngineResponseModel {
        guard let ptr = ptr else { return .unhandled }
        defer { yaime_string_free(ptr) }
        let data = Data(bytes: ptr, count: strlen(ptr))
        return (try? decoder.decode(EngineResponseModel.self, from: data)) ?? .unhandled
    }
}
