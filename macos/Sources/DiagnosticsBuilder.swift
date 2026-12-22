import Foundation

/// Builds a strict-allowlist diagnostic JSON string containing ZERO user text,
/// zero file paths, zero raw romaji/committed strings, and zero exception messages.
struct DiagnosticsSnapshot: Codable, Equatable {
    struct AppInfo: Codable, Equatable {
        let version: String
        let build: String
        let os_version: String
        let arch: String
    }

    struct DictSummary: Codable, Equatable {
        let base_version: String
        let overlay_version: String
        let packs_version: String
        let ja_entry_count: UInt64
        let en_entry_count: UInt64
        let enabled_packs_count: Int
    }

    struct RerankerSummary: Codable, Equatable {
        let ready: Bool
        let quant_type: String
        let vocab_size: Int
        let layers: Int
        let lang: String
        let reading_charset: String
    }

    struct FlagsSummary: Codable, Equatable {
        let live_conversion: Bool
        let auto_english: Bool
        let space_continues_english: Bool
        let typo_correction: Bool
        let show_correction_badge: Bool
        let cjk_latin_spacing: Bool
        let space_around_digits: Bool
        let agent_notation: Bool
        let code_safe_ascii_first: Bool
        let use_full_field_context: Bool
        let use_accessibility_context: Bool
        let learning_paused: Bool
        let neural_reranker_enabled: Bool
        let reranker_style: String
        let packs_enabled: Bool
        let autosuggest_enabled: Bool
        let kana_english_candidates: Bool
        let excluded_bundle_count: Int
        let code_safe_bundle_count: Int
    }

    struct IMKCounter: Codable, Equatable {
        let exceptions: Int
        let nils: Int
    }

    let schema_version: Int
    let user_text_bytes: Int
    let app: AppInfo
    let dict: DictSummary
    let reranker: RerankerSummary
    let flags: FlagsSummary
    let enabled_pack_slugs: [String]
    let ota_status: String
    let imk_counters: [String: [String: IMKCounter]]

    static let allowedTopLevelKeys: Set<String> = [
        "schema_version",
        "user_text_bytes",
        "app",
        "dict",
        "reranker",
        "flags",
        "enabled_pack_slugs",
        "ota_status",
        "imk_counters",
    ]

    static let forbiddenSubstrings: [String] = [
        "raw_romaji",
        "committed",
        "actual_committed",
        "expected_surface",
        "model_path",
        "left_ctx",
        "right_ctx",
        "preedit",
        "note",
        "reason",
    ]

    func toSortedJSONString() -> String {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? enc.encode(self),
              let str = String(data: data, encoding: .utf8) else {
            return "{}"
        }
        return str
    }
}

enum DiagnosticsBuilder {
    static func parseIMKCounters(json: String) -> [String: [String: DiagnosticsSnapshot.IMKCounter]] {
        guard let data = json.data(using: .utf8),
              let decoded = try? JSONDecoder().decode(
                  [String: [String: DiagnosticsSnapshot.IMKCounter]].self,
                  from: data
              ) else {
            return [:]
        }
        return decoded
    }

    static func currentArch() -> String {
        #if arch(arm64)
        return "arm64"
        #elseif arch(x86_64)
        return "x86_64"
        #else
        return "unknown"
        #endif
    }

    static func buildJSON(
        appVersion: String,
        appBuild: String,
        osVersion: String,
        arch: String,
        dictInfo: DictInfoModel,
        rerankerInfo: RerankerInfoModel,
        config: EngineConfigModel,
        otaStatus: String,
        imkCountersJSON: String
    ) -> String {
        let snap = DiagnosticsSnapshot(
            schema_version: 1,
            user_text_bytes: 0,
            app: .init(
                version: appVersion,
                build: appBuild,
                os_version: osVersion,
                arch: arch
            ),
            dict: .init(
                base_version: dictInfo.base_version,
                overlay_version: dictInfo.overlay_version ?? "none",
                packs_version: dictInfo.packs_version ?? "none",
                ja_entry_count: dictInfo.ja_entry_count,
                en_entry_count: dictInfo.en_entry_count,
                enabled_packs_count: dictInfo.enabled_packs_count ?? config.enabled_packs.count
            ),
            reranker: .init(
                ready: rerankerInfo.ready,
                quant_type: rerankerInfo.quant_type ?? "none",
                vocab_size: rerankerInfo.vocab_size,
                layers: rerankerInfo.layers,
                lang: rerankerInfo.lang ?? "ja",
                reading_charset: rerankerInfo.reading_charset ?? "unknown"
            ),
            flags: .init(
                live_conversion: config.live_conversion,
                auto_english: config.auto_english,
                space_continues_english: config.space_continues_english,
                typo_correction: config.typo_correction,
                show_correction_badge: config.show_correction_badge,
                cjk_latin_spacing: config.cjk_latin_spacing,
                space_around_digits: config.space_around_digits,
                agent_notation: config.agent_notation,
                code_safe_ascii_first: config.code_safe_ascii_first,
                use_full_field_context: config.use_full_field_context,
                use_accessibility_context: config.use_accessibility_context,
                learning_paused: config.learning_paused,
                neural_reranker_enabled: config.neural_reranker_enabled,
                reranker_style: config.reranker_style,
                packs_enabled: config.packs_enabled,
                autosuggest_enabled: config.autosuggest_enabled,
                kana_english_candidates: config.kana_english_candidates,
                excluded_bundle_count: config.excluded_bundle_ids.count,
                code_safe_bundle_count: config.code_safe_bundle_ids.count
            ),
            enabled_pack_slugs: config.enabled_packs.sorted(),
            ota_status: otaStatus,
            imk_counters: parseIMKCounters(json: imkCountersJSON)
        )
        return snap.toSortedJSONString()
    }
}
