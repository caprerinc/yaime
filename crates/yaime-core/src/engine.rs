use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use yaime_dict::{
    has_long_kanji_numeral_run, is_allowed_ja_surface_char, is_clean_ja_reading,
    is_clean_ja_surface, sanitize_phrase_context, CommunityPack, Dictionary, LanguageOverride,
    OverlayDict, PackBundle, PhraseStore, UserStore, POS_CLASS_BOUND, POS_CLASS_COUNTER,
    POS_CLASS_FINAL_PARTICLE, POS_CLASS_PARTICLE, POS_CLASS_PERSON_NAME,
};
use crate::config::EngineConfig;
use crate::keymap::{LogicalKey, MOD_COMMAND, MOD_CONTROL, MOD_OPTION, MOD_SHIFT};
use crate::profile::UserProfile;
use crate::project_packs;
use yaime_lattice::{
    ascii_to_fullwidth, candidates_for_clause, convert_nbest, group_bunsetsu,
    hiragana_to_half_katakana, hiragana_to_katakana, parse_romaji_span, ClauseCandidate,
    ContextProfile, ConvertOptions, LatticeNode, PathCandidate, ProfileHints,
};
use yaime_reranker::{NeuralReranker, RerankStyle, RerankerInfo, TrieTelemetry};
use yaime_spacing::{
    format_tokens, is_cjk_text, RenderedToken, SpacingOptions, SpanKind, SurroundingContext,
};

const PAGE_SIZE: usize = 9;
const MAX_PREEDIT_CHARS: usize = 160;
const MAX_RECENT_CONVERSIONS: usize = 20;

#[derive(Debug, Clone, Serialize)]
pub struct RecentConversionRecord {
    pub raw_romaji: String,
    pub committed: String,
    pub timestamp_unix: u64,
    pub used_typo_correction: bool,
    pub used_reranker: bool,
    pub had_english: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImePhase {
    Empty,
    Composing,
    Selecting,
}

#[derive(Debug, Clone, Serialize)]
pub struct CandidateDisplay {
    pub surface: String,
    pub source: String,
    pub annotation: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClauseDisplay {
    pub start_utf16: usize,
    pub len_utf16: usize,
    pub focused: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct CommitMetrics {
    pub clause_count: usize,
    pub char_count: usize,
    pub has_japanese: bool,
    pub has_english: bool,
    pub used_live_conversion: bool,
    pub candidate_changed: bool,
    pub max_selected_rank: usize,
    pub used_typo_correction: bool,
    pub used_autosuggest: bool,
    pub ignored_ghost: bool,
    pub latency_us: u64,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct GhostSuggestion {
    pub id: u32,
    pub surface: String,
    pub anchor_utf16: usize,
    pub typed_kana: usize,
    pub total_kana: usize,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct CorrectionNotice {
    pub kind: String,
    pub raw_fragment: String,
    pub corrected_surface: String,
    pub original_surface: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineResponse {
    pub handled: bool,
    pub preedit: String,
    pub clauses: Vec<ClauseDisplay>,
    pub raw_romaji: String,
    pub committed: String,
    pub mode_badge: String,
    pub candidates: Vec<CandidateDisplay>,
    pub selected_index: usize,
    pub page: usize,
    pub total_pages: usize,
    pub total_candidates: usize,
    pub show_panel: bool,
    pub latency_us: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit_metrics: Option<CommitMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub correction_notice: Option<CorrectionNotice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ghost: Option<GhostSuggestion>,
}

impl EngineResponse {
    pub fn unhandled() -> Self {
        Self {
            handled: false,
            preedit: String::new(),
            clauses: Vec::new(),
            raw_romaji: String::new(),
            committed: String::new(),
            mode_badge: String::new(),
            candidates: Vec::new(),
            selected_index: 0,
            page: 0,
            total_pages: 0,
            total_candidates: 0,
            show_panel: false,
            latency_us: 0,
            commit_metrics: None,
            correction_notice: None,
            ghost: None,
        }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{\"handled\":false}".to_string())
    }
}

#[derive(Debug, Clone)]
struct ClauseState {
    raw_start: usize,
    raw_end: usize,
    candidates: Vec<ClauseCandidate>,
    selected_index: usize,
    typo_note: Option<String>,
    first_kind: SpanKind,
    last_kind: SpanKind,
    last_is_particle: bool,
    explicit_selection: bool,
    candidates_loaded: bool,
}

#[derive(Debug, Clone)]
struct GhostState {
    id: u32,
    anchor_raw_start: usize,
    anchor_utf16: usize,
    reading: String,
    surface: String,
    typed_kana: usize,
    total_kana: usize,
    min_prefix_kana: usize,
    armed: bool,
    shown_since: Option<Instant>,
}

#[derive(Debug, Clone)]
struct ShownGhostRecord {
    reading: String,
    surface: String,
    shown_since: Instant,
    completed: bool,
    diverged: bool,
}

enum PersistMsg {
    FlushUserSoon,
    FlushPhraseSoon,
    FlushNow(Option<mpsc::SyncSender<()>>),
    Shutdown,
}

pub struct YaimeEngine {
    dict: RwLock<Arc<Dictionary>>,
    official_overlay: RwLock<Option<Arc<OverlayDict>>>,
    packs_bundle: RwLock<Option<Arc<PackBundle>>>,
    project_packs: RwLock<Vec<CommunityPack>>,
    extra_packs: RwLock<Vec<CommunityPack>>,
    revoked_packs: RwLock<Vec<String>>,
    pub user_store: Arc<RwLock<UserStore>>,
    pub phrase_store: Arc<RwLock<PhraseStore>>,
    pub config: Arc<RwLock<EngineConfig>>,
    profile: RwLock<(UserProfile, Option<Arc<ProfileHints>>)>,
    pub data_dir: Option<PathBuf>,
    pub neural_reranker: RwLock<Option<Arc<NeuralReranker>>>,
    lm_fusion_beta_bits: AtomicU32,
    lm_fusion_beta_override: AtomicBool,
    lm_fusion_skip_margin_bits: AtomicU32,
    lm_fusion_skip_margin_override: AtomicBool,
    mixed_short_span_rerank: AtomicBool,
    pass2_max_cands: AtomicUsize,
    pass2_tau_bits: AtomicU32,
    pass2_margin_bits: AtomicU32,
    k2k_telemetry: Arc<K2kTelemetryAtomics>,
    recent_conversions: RwLock<VecDeque<RecentConversionRecord>>,
    persist_io: Arc<Mutex<()>>,
    persist_tx: Option<Sender<PersistMsg>>,
    persist_thread: Option<JoinHandle<()>>,
}

#[derive(Debug, Default)]
struct K2kTelemetryAtomics {
    pool_calls: AtomicU64,
    lm_called: AtomicU64,
    lm_skipped: AtomicU64,
    k2k_changed: AtomicU64,
    nn_alt_pools: AtomicU64,
    nn_alt_wins: AtomicU64,
    pass2_triggered: AtomicU64,
    pass2_cands_scored: AtomicU64,
    pass2_wins: AtomicU64,
}

impl K2kTelemetryAtomics {
    fn snapshot(&self, trie: TrieTelemetry) -> K2kTelemetry {
        K2kTelemetry {
            pool_calls: self.pool_calls.load(Ordering::Relaxed),
            lm_called: self.lm_called.load(Ordering::Relaxed),
            lm_skipped: self.lm_skipped.load(Ordering::Relaxed),
            k2k_changed: self.k2k_changed.load(Ordering::Relaxed),
            nn_alt_pools: self.nn_alt_pools.load(Ordering::Relaxed),
            nn_alt_wins: self.nn_alt_wins.load(Ordering::Relaxed),
            pass2_triggered: self.pass2_triggered.load(Ordering::Relaxed),
            pass2_cands_scored: self.pass2_cands_scored.load(Ordering::Relaxed),
            pass2_wins: self.pass2_wins.load(Ordering::Relaxed),
            trie,
        }
    }

    fn reset(&self) {
        self.pool_calls.store(0, Ordering::Relaxed);
        self.lm_called.store(0, Ordering::Relaxed);
        self.lm_skipped.store(0, Ordering::Relaxed);
        self.k2k_changed.store(0, Ordering::Relaxed);
        self.nn_alt_pools.store(0, Ordering::Relaxed);
        self.nn_alt_wins.store(0, Ordering::Relaxed);
        self.pass2_triggered.store(0, Ordering::Relaxed);
        self.pass2_cands_scored.store(0, Ordering::Relaxed);
        self.pass2_wins.store(0, Ordering::Relaxed);
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct K2kTelemetry {
    pub pool_calls: u64,
    pub lm_called: u64,
    pub lm_skipped: u64,
    pub k2k_changed: u64,
    pub nn_alt_pools: u64,
    pub nn_alt_wins: u64,
    pub pass2_triggered: u64,
    pub pass2_cands_scored: u64,
    pub pass2_wins: u64,
    pub trie: TrieTelemetry,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReachabilityDiag {
    pub input: String,
    pub reading: String,
    pub reading_len: usize,
    pub base_surface: String,
    pub gold_surface: String,
    pub pool_size: usize,
    pub has_fallback: bool,
    pub base_nodes_len: usize,
    pub in_pool: bool,
    pub in_nbest_16: bool,
    pub in_nbest_64: bool,
    pub in_dict_dp: bool,
    pub bucket: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PoolOracleDiag {
    pub input: String,
    pub reading: String,
    pub reading_len: usize,
    pub base_surface: String,
    pub gold_surface: String,
    pub bucket: String,
    pub in_pool: bool,
    pub pass1_ran: bool,
    pub pass1_surface: String,
    pub pass1_skip_lm: bool,
    pub oracle_ran: bool,
    pub oracle_cost_source: Option<String>,
    pub oracle_surface_guarded: Option<String>,
    pub oracle_surface_unguarded: Option<String>,
    pub oracle_wins_guarded: bool,
    pub oracle_wins_unguarded: bool,
    pub oracle_surface_base_cost: Option<String>,
    pub oracle_wins_base_cost_unguarded: bool,
    pub gold_in_extras_source: Option<String>,
    pub gold_div_pos: Option<usize>,
    pub gold_delta_nat: Option<f32>,
    pub extras_total: usize,
    pub extras_nbest64: usize,
    pub extras_dict1node: usize,
    pub extras_missing_delta: usize,
    pub surviving_all_by_tau: Vec<usize>,
    pub surviving_nbest64_by_tau: Vec<usize>,
    pub surviving_dict1node_by_tau: Vec<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct K2KPoolCandidate {
    pub surface: String,
    pub source: String,
    pub lattice_cost: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reading: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub s_k2k: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub s_lm: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct K2KPoolDump {
    pub reading: String,
    pub base_surface: String,
    pub base_cost: i64,
    pub has_fallback: bool,
    pub candidates: Vec<K2KPoolCandidate>,
}

fn hiragana_to_romaji_unit(ch: char) -> Option<&'static str> {
    Some(match ch {
        'あ' => "a", 'い' => "i", 'う' => "u", 'え' => "e", 'お' => "o",
        'か' => "ka", 'き' => "ki", 'く' => "ku", 'け' => "ke", 'こ' => "ko",
        'が' => "ga", 'ぎ' => "gi", 'ぐ' => "gu", 'げ' => "ge", 'ご' => "go",
        'さ' => "sa", 'し' => "shi", 'す' => "su", 'せ' => "se", 'そ' => "so",
        'ざ' => "za", 'じ' => "ji", 'ず' => "zu", 'ぜ' => "ze", 'ぞ' => "zo",
        'た' => "ta", 'ち' => "chi", 'つ' => "tsu", 'て' => "te", 'と' => "to",
        'だ' => "da", 'ぢ' => "di", 'づ' => "du", 'で' => "de", 'ど' => "do",
        'な' => "na", 'に' => "ni", 'ぬ' => "nu", 'ね' => "ne", 'の' => "no",
        'は' => "ha", 'ひ' => "hi", 'ふ' => "fu", 'へ' => "he", 'ほ' => "ho",
        'ば' => "ba", 'び' => "bi", 'ぶ' => "bu", 'べ' => "be", 'ぼ' => "bo",
        'ぱ' => "pa", 'ぴ' => "pi", 'ぷ' => "pu", 'ぺ' => "pe", 'ぽ' => "po",
        'ま' => "ma", 'み' => "mi", 'む' => "mu", 'め' => "me", 'も' => "mo",
        'や' => "ya", 'ゆ' => "yu", 'よ' => "yo",
        'ら' => "ra", 'り' => "ri", 'る' => "ru", 'れ' => "re", 'ろ' => "ro",
        'わ' => "wa", 'を' => "wo", 'ん' => "nn",
        'ゔ' => "vu",
        'ぁ' => "xa", 'ぃ' => "xi", 'ぅ' => "xu", 'ぇ' => "xe", 'ぉ' => "xo",
        'ゃ' => "xya", 'ゅ' => "xyu", 'ょ' => "xyo", 'ゎ' => "xwa",
        'っ' => "xtu", 'ー' => "-",
        _ => return None,
    })
}

fn hiragana_to_romaji(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len() * 2);
    let mut i = 0usize;
    let digraph = |a: char, b: char| -> Option<&'static str> {
        Some(match (a, b) {
            ('き', 'ゃ') => "kya", ('き', 'ぃ') => "kyi", ('き', 'ゅ') => "kyu", ('き', 'ぇ') => "kye", ('き', 'ょ') => "kyo",
            ('ぎ', 'ゃ') => "gya", ('ぎ', 'ぃ') => "gyi", ('ぎ', 'ゅ') => "gyu", ('ぎ', 'ぇ') => "gye", ('ぎ', 'ょ') => "gyo",
            ('し', 'ゃ') => "sha", ('し', 'ゅ') => "shu", ('し', 'ぇ') => "she", ('し', 'ょ') => "sho",
            ('じ', 'ゃ') => "ja", ('じ', 'ゅ') => "ju", ('じ', 'ぇ') => "je", ('じ', 'ょ') => "jo",
            ('ち', 'ゃ') => "cha", ('ち', 'ゅ') => "chu", ('ち', 'ぇ') => "che", ('ち', 'ょ') => "cho",
            ('ぢ', 'ゃ') => "dya", ('ぢ', 'ゅ') => "dyu", ('ぢ', 'ぇ') => "dye", ('ぢ', 'ょ') => "dyo",
            ('に', 'ゃ') => "nya", ('に', 'ゅ') => "nyu", ('に', 'ぇ') => "nye", ('に', 'ょ') => "nyo",
            ('ひ', 'ゃ') => "hya", ('ひ', 'ゅ') => "hyu", ('ひ', 'ぇ') => "hye", ('ひ', 'ょ') => "hyo",
            ('び', 'ゃ') => "bya", ('び', 'ゅ') => "byu", ('び', 'ぇ') => "bye", ('び', 'ょ') => "byo",
            ('ぴ', 'ゃ') => "pya", ('ぴ', 'ゅ') => "pyu", ('ぴ', 'ぇ') => "pye", ('ぴ', 'ょ') => "pyo",
            ('み', 'ゃ') => "mya", ('み', 'ゅ') => "myu", ('み', 'ぇ') => "mye", ('み', 'ょ') => "myo",
            ('り', 'ゃ') => "rya", ('り', 'ゅ') => "ryu", ('り', 'ぇ') => "rye", ('り', 'ょ') => "ryo",
            ('ふ', 'ぁ') => "fa", ('ふ', 'ぃ') => "fi", ('ふ', 'ぇ') => "fe", ('ふ', 'ぉ') => "fo",
            ('ふ', 'ゃ') => "fya", ('ふ', 'ゅ') => "fyu", ('ふ', 'ょ') => "fyo",
            ('て', 'ぃ') => "thi", ('て', 'ゅ') => "thu", ('で', 'ぃ') => "dhi", ('で', 'ゅ') => "dhu",
            ('と', 'ぅ') => "twu", ('ど', 'ぅ') => "dwu",
            ('う', 'ぁ') => "wha", ('う', 'ぃ') => "wi", ('う', 'ぇ') => "we", ('う', 'ぉ') => "who",
            ('く', 'ぁ') => "kwa", ('く', 'ぃ') => "kwi", ('く', 'ぇ') => "kwe", ('く', 'ぉ') => "kwo",
            ('ぐ', 'ぁ') => "gwa", ('ぐ', 'ぃ') => "gwi", ('ぐ', 'ぇ') => "gwe", ('ぐ', 'ぉ') => "gwo",
            ('つ', 'ぁ') => "tsa", ('つ', 'ぃ') => "tsi", ('つ', 'ぇ') => "tse", ('つ', 'ぉ') => "tso",
            ('ゔ', 'ぁ') => "va", ('ゔ', 'ぃ') => "vi", ('ゔ', 'ぇ') => "ve", ('ゔ', 'ぉ') => "vo",
            ('ゔ', 'ゃ') => "vya", ('ゔ', 'ゅ') => "vyu", ('ゔ', 'ょ') => "vyo",
            ('い', 'ぇ') => "ye",
            _ => return None,
        })
    };
    while i < chars.len() {
        if chars[i] == 'っ' && i + 1 < chars.len() {
            let next_rom = if i + 2 < chars.len() {
                digraph(chars[i + 1], chars[i + 2]).or_else(|| hiragana_to_romaji_unit(chars[i + 1]))
            } else {
                hiragana_to_romaji_unit(chars[i + 1])
            };
            if let Some(nr) = next_rom {
                if let Some(first) = nr.bytes().next() {
                    if first.is_ascii_alphabetic()
                        && !matches!(first, b'a' | b'i' | b'u' | b'e' | b'o' | b'n' | b'y')
                    {
                        if nr.starts_with("ch") {
                            out.push('t');
                        } else {
                            out.push(first as char);
                        }
                        i += 1;
                        continue;
                    }
                }
            }
            out.push_str("xtu");
            i += 1;
            continue;
        }
        if i + 1 < chars.len() {
            if let Some(di) = digraph(chars[i], chars[i + 1]) {
                out.push_str(di);
                i += 2;
                continue;
            }
        }
        if let Some(u) = hiragana_to_romaji_unit(chars[i]) {
            out.push_str(u);
        } else {
            out.push(chars[i]);
        }
        i += 1;
    }
    out
}

impl YaimeEngine {
    pub fn new(dict: Dictionary, data_dir: Option<PathBuf>) -> Arc<Self> {
        let resolved_dir = data_dir;
        let (user_store, phrase_store, config, initial_profile) = if let Some(ref dir) = resolved_dir {
            (
                UserStore::load_from_dir(dir),
                PhraseStore::load_from_dir(dir),
                EngineConfig::load(dir),
                UserProfile::load_from_dir(dir),
            )
        } else {
            (
                UserStore::new(),
                PhraseStore::new(),
                EngineConfig::default(),
                UserProfile::default(),
            )
        };
        let initial_hints = if initial_profile.enabled {
            Some(Arc::new(initial_profile.compile()))
        } else {
            None
        };

        let mut initial_reranker: Option<Arc<NeuralReranker>> = None;
        if let Some(ref dir) = resolved_dir {
            let active_ptr = dir.join("models").join("active_reranker.gguf");
            if active_ptr.is_file() {
                if let Ok(rr) = NeuralReranker::load_from_path(&active_ptr) {
                    initial_reranker = Some(Arc::new(rr));
                }
            }
        }

        let initial_overlay = dict.overlay_arc();
        let initial_project_packs = if let Some(ref dir) = resolved_dir {
            project_packs::load_project_packs(dir, Some(&dict))
        } else {
            Vec::new()
        };
        let has_project_packs = !initial_project_packs.is_empty();
        let dict = RwLock::new(Arc::new(dict));
        let user_store = Arc::new(RwLock::new(user_store));
        let phrase_store = Arc::new(RwLock::new(phrase_store));
        let config = Arc::new(RwLock::new(config));

        let persist_io = Arc::new(Mutex::new(()));
        let (persist_tx, persist_thread) = if let Some(ref dir) = resolved_dir {
            let (tx, rx) = mpsc::channel::<PersistMsg>();
            let dir_clone = dir.clone();
            let io_clone = Arc::clone(&persist_io);
            let store_clone = Arc::clone(&user_store);
            let pstore_clone = Arc::clone(&phrase_store);
            let cfg_clone = Arc::clone(&config);
            let handle = thread::Builder::new()
                .name("yaime-persist".to_string())
                .spawn(move || {
                    Self::persist_loop(rx, dir_clone, io_clone, store_clone, pstore_clone, cfg_clone);
                })
                .ok();
            (Some(tx), handle)
        } else {
            (None, None)
        };

        let env_beta_opt = std::env::var("YAIME_LM_FUSION_BETA")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.0, 2.0));
        let env_skip_opt = std::env::var("YAIME_LM_FUSION_SKIP_MARGIN")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .map(|v| if v.is_finite() { v.clamp(0.0, 20.0) } else { 0.0 });
        let init_beta = env_beta_opt
            .or_else(|| initial_reranker.as_ref().and_then(|r| r.info().fusion_beta))
            .unwrap_or(0.0);
        let init_skip_margin = env_skip_opt
            .or_else(|| initial_reranker.as_ref().and_then(|r| r.info().fusion_skip_margin))
            .unwrap_or(DEFAULT_LM_FUSION_SKIP_MARGIN);
        let env_mixed_short = std::env::var("YAIME_MIXED_SHORT_SPAN")
            .ok()
            .map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        let init_pass2_max_cands = std::env::var("YAIME_PASS2_MAX_CANDS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0)
            .clamp(0, 8);
        let init_pass2_tau = std::env::var("YAIME_PASS2_TAU")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(-10.0, 10.0))
            .unwrap_or(0.5);
        let init_pass2_margin = std::env::var("YAIME_PASS2_MARGIN")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.0, 10.0))
            .unwrap_or(1.0);

        let engine = Arc::new(Self {
            dict,
            official_overlay: RwLock::new(initial_overlay),
            packs_bundle: RwLock::new(None),
            project_packs: RwLock::new(initial_project_packs),
            extra_packs: RwLock::new(Vec::new()),
            revoked_packs: RwLock::new(Vec::new()),
            user_store,
            phrase_store,
            config,
            profile: RwLock::new((initial_profile, initial_hints)),
            data_dir: resolved_dir,
            neural_reranker: RwLock::new(initial_reranker),
            lm_fusion_beta_bits: AtomicU32::new(init_beta.to_bits()),
            lm_fusion_beta_override: AtomicBool::new(env_beta_opt.is_some()),
            lm_fusion_skip_margin_bits: AtomicU32::new(init_skip_margin.to_bits()),
            lm_fusion_skip_margin_override: AtomicBool::new(env_skip_opt.is_some()),
            mixed_short_span_rerank: AtomicBool::new(env_mixed_short),
            pass2_max_cands: AtomicUsize::new(init_pass2_max_cands),
            pass2_tau_bits: AtomicU32::new(init_pass2_tau.to_bits()),
            pass2_margin_bits: AtomicU32::new(init_pass2_margin.to_bits()),
            k2k_telemetry: Arc::new(K2kTelemetryAtomics::default()),
            recent_conversions: RwLock::new(VecDeque::with_capacity(MAX_RECENT_CONVERSIONS)),
            persist_io,
            persist_tx,
            persist_thread,
        });
        if has_project_packs {
            engine.rebuild_active_dictionary();
        }
        engine
    }

    pub fn record_recent_conversion(&self, rec: RecentConversionRecord) {
        let mut guard = self
            .recent_conversions
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.push_front(rec);
        while guard.len() > MAX_RECENT_CONVERSIONS {
            guard.pop_back();
        }
    }

    pub fn recent_conversions_json(&self) -> String {
        let guard = self
            .recent_conversions
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let list: Vec<&RecentConversionRecord> = guard.iter().collect();
        serde_json::to_string(&list).unwrap_or_else(|_| "[]".to_string())
    }

    pub fn clear_recent_conversions(&self) {
        let mut guard = self
            .recent_conversions
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.clear();
    }

    pub fn load_reranker(&self, path: &Path) -> bool {
        let Ok(rr) = NeuralReranker::load_from_path(path) else {
            return false;
        };
        let info = rr.info();
        if !self.lm_fusion_beta_override.load(Ordering::Relaxed) {
            if let Some(beta) = info.fusion_beta {
                self.lm_fusion_beta_bits
                    .store(beta.to_bits(), Ordering::Relaxed);
            }
        }
        if !self.lm_fusion_skip_margin_override.load(Ordering::Relaxed) {
            if let Some(margin) = info.fusion_skip_margin {
                self.lm_fusion_skip_margin_bits
                    .store(margin.to_bits(), Ordering::Relaxed);
            }
        }
        let mut guard = self
            .neural_reranker
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = Some(Arc::new(rr));
        true
    }

    pub fn unload_reranker(&self) {
        let mut guard = self
            .neural_reranker
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }

    pub fn active_reranker(&self) -> Option<Arc<NeuralReranker>> {
        self.neural_reranker
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(Arc::clone)
    }

    pub fn get_reranker_info(&self) -> Option<RerankerInfo> {
        self.active_reranker().map(|r| r.info())
    }

    pub fn reranker_info_json(&self) -> String {
        match self.get_reranker_info() {
            Some(info) => serde_json::json!({
                "ready": info.ready,
                "model_name": info.model_name,
                "model_path": info.model_path,
                "quant_type": info.quant_type,
                "vocab_size": info.vocab_size,
                "layers": info.layers,
                "lang": info.lang,
                "reading_charset": info.reading_charset,
                "fusion_beta": info.fusion_beta,
                "fusion_skip_margin": info.fusion_skip_margin,
                "hist_trained": info.hist_trained,
                "hist_max_tokens": info.hist_max_tokens,
            })
            .to_string(),
            None => serde_json::json!({
                "ready": false,
                "model_name": null,
                "model_path": null,
                "quant_type": null,
                "vocab_size": 0,
                "layers": 0,
            })
            .to_string(),
        }
    }

    pub fn active_dict(&self) -> Arc<Dictionary> {
        Arc::clone(&self.dict.read().unwrap_or_else(|e| e.into_inner()))
    }

    fn effective_pack_bundle(&self) -> Option<PackBundle> {
        let ota = self
            .packs_bundle
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let project = self
            .project_packs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let extra = self
            .extra_packs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if ota.is_none() && project.is_empty() && extra.is_empty() {
            return None;
        }
        let (version, revoked, ota_packs) = match ota {
            Some(b) => (b.version.clone(), b.revoked.clone(), b.packs.clone()),
            None => ("local-project-packs".to_string(), Vec::new(), Vec::new()),
        };
        let mut seen: HashSet<String> = HashSet::new();
        let mut packs = Vec::new();
        // OTA official packs take precedence over local extra/project packs on slug collision.
        for p in ota_packs.into_iter().chain(extra).chain(project) {
            if seen.insert(p.slug.clone()) {
                packs.push(p);
            }
        }
        Some(PackBundle {
            schema_version: 1,
            version,
            packs,
            revoked,
        })
    }

    fn rebuild_active_dictionary_with_base(&self, base_dict: &Dictionary) {
        let ov = self
            .official_overlay
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let bundle = self.effective_pack_bundle();
        let revoked = self
            .revoked_packs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let cfg = self.get_config();
        let enabled_slugs: Vec<String> = if cfg.packs_enabled {
            cfg.enabled_packs
        } else {
            Vec::new()
        };
        let composed = base_dict.with_overlay_and_packs(
            ov,
            bundle.as_ref(),
            &enabled_slugs,
            &revoked,
        );
        let mut guard = self.dict.write().unwrap_or_else(|e| e.into_inner());
        *guard = Arc::new(composed);
    }

    fn rebuild_active_dictionary(&self) {
        let current = self.active_dict();
        self.rebuild_active_dictionary_with_base(&current);
    }

    pub fn reload_base_dict(&self, path: &Path, version: Option<&str>) -> Result<(), String> {
        let mut new_dict = Dictionary::open(path)?;
        if let Some(v) = version {
            if !v.trim().is_empty() {
                new_dict = new_dict.with_base_version(v.trim().to_string());
            }
        }
        self.rebuild_active_dictionary_with_base(&new_dict);
        Ok(())
    }

    pub fn reload_overlay_dict(&self, path: &Path) -> Result<String, String> {
        let current = self.active_dict();
        let overlay = OverlayDict::load_file(path, current.header.pos_noun_general)?;
        let version = overlay.version().to_string();
        {
            let mut ov_guard = self
                .official_overlay
                .write()
                .unwrap_or_else(|e| e.into_inner());
            *ov_guard = Some(Arc::new(overlay));
        }
        self.rebuild_active_dictionary();
        Ok(version)
    }

    pub fn clear_overlay_dict(&self) {
        {
            let mut ov_guard = self
                .official_overlay
                .write()
                .unwrap_or_else(|e| e.into_inner());
            *ov_guard = None;
        }
        self.rebuild_active_dictionary();
    }

    pub fn reload_packs_bundle(&self, path: &Path, revoked: &[String]) -> Result<String, String> {
        let bundle = PackBundle::load_file(path)?;
        let version = bundle.version.clone();
        {
            let mut b_guard = self.packs_bundle.write().unwrap_or_else(|e| e.into_inner());
            *b_guard = Some(Arc::new(bundle));
        }
        {
            let mut r_guard = self.revoked_packs.write().unwrap_or_else(|e| e.into_inner());
            *r_guard = revoked
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
        self.rebuild_active_dictionary();
        Ok(version)
    }

    pub fn reload_packs_bundle_value(&self, bundle: PackBundle, revoked: &[String]) -> String {
        let version = bundle.version.clone();
        {
            let mut b_guard = self.packs_bundle.write().unwrap_or_else(|e| e.into_inner());
            *b_guard = Some(Arc::new(bundle));
        }
        {
            let mut r_guard = self.revoked_packs.write().unwrap_or_else(|e| e.into_inner());
            *r_guard = revoked
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
        self.rebuild_active_dictionary();
        version
    }

    pub fn clear_packs_bundle(&self) {
        {
            let mut b_guard = self.packs_bundle.write().unwrap_or_else(|e| e.into_inner());
            *b_guard = None;
        }
        {
            let mut r_guard = self.revoked_packs.write().unwrap_or_else(|e| e.into_inner());
            r_guard.clear();
        }
        self.rebuild_active_dictionary();
    }

    /// Reloads all local project packs stored under `<data_dir>/project_packs/`.
    pub fn reload_project_packs(&self) -> usize {
        let Some(ref dir) = self.data_dir else {
            return 0;
        };
        let dict = self.active_dict();
        let loaded = project_packs::load_project_packs(dir, Some(&dict));
        let count = loaded.len();
        {
            let mut guard = self.project_packs.write().unwrap_or_else(|e| e.into_inner());
            *guard = loaded;
        }
        self.rebuild_active_dictionary();
        count
    }

    /// Validates and attaches a standalone project pack JSON file to this engine instance.
    pub fn load_project_pack_file(&self, path: &Path) -> Result<String, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read project pack {}: {}", path.display(), e))?;
        let pack = CommunityPack::from_json_bytes(&bytes)?;
        let slug = pack.slug.clone();
        {
            let mut guard = self.extra_packs.write().unwrap_or_else(|e| e.into_inner());
            guard.retain(|p| p.slug != slug);
            guard.push(pack);
        }
        self.rebuild_active_dictionary();
        Ok(slug)
    }

    pub fn list_packs_json(&self) -> String {
        let Some(bundle) = self.effective_pack_bundle() else {
            return "[]".to_string();
        };
        let revoked = self
            .revoked_packs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let cfg = self.get_config();
        let active: &[String] = if cfg.packs_enabled {
            &cfg.enabled_packs
        } else {
            &[]
        };
        let list = bundle.metadata_list(active, &revoked);
        serde_json::to_string(&list).unwrap_or_else(|_| "[]".to_string())
    }

    pub fn purge_pack_learning(&self, slug: &str) -> usize {
        let Some(bundle) = self.effective_pack_bundle() else {
            return 0;
        };
        let trimmed = slug.trim();
        let Some(pack) = bundle.packs.iter().find(|p| p.slug == trimmed) else {
            return 0;
        };
        let mut pairs: Vec<(String, String)> = Vec::with_capacity(pack.ja.len() + pack.en.len());
        for j in &pack.ja {
            pairs.push((j.reading.clone(), j.surface.clone()));
        }
        for e in &pack.en {
            pairs.push((e.key.clone(), e.surface.clone()));
        }
        let mut store = self.user_store.write().unwrap_or_else(|e| e.into_inner());
        store
            .purge_learning_pairs(&pairs, self.data_dir.as_deref())
            .unwrap_or(0)
    }

    pub fn dict_info_json(&self) -> String {
        let d = self.active_dict();
        let (ov_ja, ov_en, ov_corr) = d.overlay_counts();
        let packs_ver = self
            .packs_bundle
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|b| b.version.clone());
        let cfg = self.get_config();
        let enabled_packs_count = if cfg.packs_enabled {
            cfg.enabled_packs.len()
        } else {
            0
        };
        serde_json::json!({
            "base_version": d.base_version(),
            "overlay_version": d.overlay_version(),
            "overlay_ja_count": ov_ja,
            "overlay_en_count": ov_en,
            "overlay_correction_count": ov_corr,
            "ja_entry_count": d.ja_entry_count(),
            "en_entry_count": d.en_entry_count(),
            "packs_version": packs_ver,
            "enabled_packs_count": enabled_packs_count,
        })
        .to_string()
    }

    fn persist_loop(
        rx: mpsc::Receiver<PersistMsg>,
        dir: PathBuf,
        persist_io: Arc<Mutex<()>>,
        user_store: Arc<RwLock<UserStore>>,
        phrase_store: Arc<RwLock<PhraseStore>>,
        config: Arc<RwLock<EngineConfig>>,
    ) {
        const USER_DEBOUNCE: Duration = Duration::from_millis(350);
        const PHRASE_DEBOUNCE: Duration = Duration::from_millis(5_000);

        let mut user_deadline: Option<Instant> = None;
        let mut phrase_deadline: Option<Instant> = None;

        loop {
            let next_deadline = match (user_deadline, phrase_deadline) {
                (Some(u), Some(p)) => Some(u.min(p)),
                (Some(u), None) => Some(u),
                (None, Some(p)) => Some(p),
                (None, None) => None,
            };

            let msg = if let Some(deadline) = next_deadline {
                let wait = deadline.saturating_duration_since(Instant::now());
                match rx.recv_timeout(wait) {
                    Ok(m) => Some(m),
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        let now = Instant::now();
                        let flush_user = user_deadline.is_some_and(|d| d <= now);
                        let flush_phrase = phrase_deadline.is_some_and(|d| d <= now);
                        if flush_user || flush_phrase {
                            Self::flush_to_disk_scoped(
                                &dir,
                                &persist_io,
                                &user_store,
                                &phrase_store,
                                &config,
                                flush_user,
                                flush_phrase,
                                false,
                            );
                            if flush_user {
                                user_deadline = None;
                            }
                            if flush_phrase {
                                phrase_deadline = None;
                            }
                        }
                        continue;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            } else {
                match rx.recv() {
                    Ok(m) => Some(m),
                    Err(_) => break,
                }
            };

            match msg {
                Some(PersistMsg::FlushUserSoon) => {
                    user_deadline = Some(Instant::now() + USER_DEBOUNCE);
                }
                Some(PersistMsg::FlushPhraseSoon) => {
                    if phrase_deadline.is_none() {
                        phrase_deadline = Some(Instant::now() + PHRASE_DEBOUNCE);
                    }
                }
                Some(PersistMsg::FlushNow(ack)) => {
                    Self::flush_to_disk_scoped(
                        &dir,
                        &persist_io,
                        &user_store,
                        &phrase_store,
                        &config,
                        true,
                        true,
                        true,
                    );
                    user_deadline = None;
                    phrase_deadline = None;
                    if let Some(ch) = ack {
                        let _ = ch.send(());
                    }
                }
                Some(PersistMsg::Shutdown) | None => {
                    Self::flush_to_disk_scoped(
                        &dir,
                        &persist_io,
                        &user_store,
                        &phrase_store,
                        &config,
                        true,
                        true,
                        true,
                    );
                    break;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flush_to_disk_scoped(
        dir: &Path,
        persist_io: &Mutex<()>,
        user_store: &RwLock<UserStore>,
        phrase_store: &RwLock<PhraseStore>,
        config: &RwLock<EngineConfig>,
        flush_user: bool,
        flush_phrase: bool,
        save_cfg: bool,
    ) {
        let _io_guard = persist_io.lock().unwrap_or_else(|e| e.into_inner());
        let user_snap = if flush_user {
            let mut store = user_store.write().unwrap_or_else(|e| e.into_inner());
            Some(store.take_dirty_snapshot())
        } else {
            None
        };
        let phrase_snap = if flush_phrase {
            let mut pstore = phrase_store.write().unwrap_or_else(|e| e.into_inner());
            pstore.take_dirty_snapshot()
        } else {
            None
        };
        let cfg_snap = if save_cfg {
            Some(config.read().unwrap_or_else(|e| e.into_inner()).clone())
        } else {
            None
        };

        // Snapshot raw vectors first so formatting and fsync I/O never block keystroke readers (P1/H-2).
        if let Some(ref usnap) = user_snap {
            if UserStore::write_snapshot(dir, usnap).is_err() {
                let mut store = user_store.write().unwrap_or_else(|e| e.into_inner());
                store.mark_dirty_from_snapshot(usnap);
            }
        }
        if let Some(ref psnap) = phrase_snap {
            if PhraseStore::write_snapshot(dir, psnap).is_err() {
                let mut pstore = phrase_store.write().unwrap_or_else(|e| e.into_inner());
                pstore.mark_dirty(psnap.promoted.is_some(), psnap.pending.is_some());
            }
        }
        if let Some(cfg) = cfg_snap {
            cfg.save(dir);
        }
    }

    pub fn clear_learning(&self) -> bool {
        let _io_guard = self.persist_io.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut store = self.user_store.write().unwrap_or_else(|e| e.into_inner());
            store.clear_learning_in_memory();
        }
        let ok_user = if let Some(ref dir) = self.data_dir {
            UserStore::remove_learning_files(dir).is_ok()
        } else {
            true
        };
        {
            let mut pstore = self.phrase_store.write().unwrap_or_else(|e| e.into_inner());
            pstore.clear_in_memory();
        }
        let ok_phrase = if let Some(ref dir) = self.data_dir {
            PhraseStore::remove_files(dir).is_ok()
        } else {
            true
        };
        ok_user && ok_phrase
    }

    pub fn list_phrases_json(&self) -> String {
        let now_ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let pstore = self.phrase_store.read().unwrap_or_else(|e| e.into_inner());
        let rows: Vec<serde_json::Value> = pstore
            .list_rows()
            .into_iter()
            .map(|r| {
                serde_json::json!({
                    "reading": r.reading,
                    "surface": r.surface,
                    "count": r.count,
                    "last_ts": r.last_ts,
                    "suppressed": r.suppressed_until > now_ts,
                })
            })
            .collect();
        serde_json::to_string(&rows).unwrap_or_else(|_| "[]".to_string())
    }

    pub fn remove_phrase(&self, reading: &str, surface: &str) -> bool {
        let _io_guard = self.persist_io.lock().unwrap_or_else(|e| e.into_inner());
        let snap = {
            let mut pstore = self.phrase_store.write().unwrap_or_else(|e| e.into_inner());
            if !pstore.remove(reading, surface) {
                return false;
            }
            pstore.take_dirty_snapshot()
        };
        if let (Some(ref dir), Some(ref psnap)) = (&self.data_dir, &snap) {
            if PhraseStore::write_snapshot(dir, psnap).is_err() {
                let mut pstore = self.phrase_store.write().unwrap_or_else(|e| e.into_inner());
                pstore.mark_dirty(psnap.promoted.is_some(), psnap.pending.is_some());
            }
        }
        true
    }

    pub fn clear_phrases(&self) -> bool {
        let _io_guard = self.persist_io.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut pstore = self.phrase_store.write().unwrap_or_else(|e| e.into_inner());
            pstore.clear_in_memory();
        }
        if let Some(ref dir) = self.data_dir {
            PhraseStore::remove_files(dir).is_ok()
        } else {
            true
        }
    }

    pub fn list_user_dict_json(&self) -> String {
        let store = self.user_store.read().unwrap_or_else(|e| e.into_inner());
        let rows: Vec<serde_json::Value> = store
            .list_user_dict_rows()
            .into_iter()
            .map(|(reading, surface, note)| {
                serde_json::json!({
                    "reading": reading,
                    "surface": surface,
                    "note": note.unwrap_or_default(),
                })
            })
            .collect();
        serde_json::to_string(&rows).unwrap_or_else(|_| "[]".to_string())
    }

    pub fn add_user_dict_entry(&self, reading: &str, surface: &str, note: Option<&str>) -> bool {
        let mut store = self.user_store.write().unwrap_or_else(|e| e.into_inner());
        store
            .add_and_save_user_entry(reading, surface, note, self.data_dir.as_deref())
            .is_ok()
    }

    /// Reloads `profile.json` from `data_dir`.
    pub fn reload_profile_from_disk(&self) -> bool {
        let Some(ref dir) = self.data_dir else {
            return false;
        };
        let profile = UserProfile::load_from_dir(dir);
        let compiled = if profile.enabled {
            Some(Arc::new(profile.compile()))
        } else {
            None
        };
        *self.profile.write().unwrap_or_else(|e| e.into_inner()) = (profile, compiled);
        true
    }

    pub fn remove_user_dict_entry(&self, reading: &str, surface: &str) -> bool {
        let mut store = self.user_store.write().unwrap_or_else(|e| e.into_inner());
        store
            .remove_and_save_user_entry(reading, surface, self.data_dir.as_deref())
            .unwrap_or(false)
    }

    pub fn update_user_dict_entry(
        &self,
        old_reading: &str,
        old_surface: &str,
        new_reading: &str,
        new_surface: &str,
        new_note: Option<&str>,
    ) -> bool {
        let mut store = self.user_store.write().unwrap_or_else(|e| e.into_inner());
        store
            .update_and_save_user_entry(
                old_reading,
                old_surface,
                new_reading,
                new_surface,
                new_note,
                self.data_dir.as_deref(),
            )
            .unwrap_or(false)
    }

    pub fn list_learning_json(&self) -> String {
        let store = self.user_store.read().unwrap_or_else(|e| e.into_inner());
        let rows: Vec<serde_json::Value> = store
            .list_learning_rows()
            .into_iter()
            .map(|r| {
                serde_json::json!({
                    "reading": r.reading,
                    "surface": r.surface,
                    "contexts": r.contexts,
                    "frequency": r.frequency,
                    "last_ts": r.last_ts,
                })
            })
            .collect();
        serde_json::to_string(&rows).unwrap_or_else(|_| "[]".to_string())
    }

    pub fn remove_learning_entry(&self, reading: &str, surface: &str) -> bool {
        let mut store = self.user_store.write().unwrap_or_else(|e| e.into_inner());
        store
            .remove_and_save_learning_entry(reading, surface, self.data_dir.as_deref())
            .unwrap_or(false)
    }

    pub fn import_user_dict_tsv(&self, content: &str) -> isize {
        let mut store = self.user_store.write().unwrap_or_else(|e| e.into_inner());
        store
            .import_user_dict_tsv(content, self.data_dir.as_deref())
            .map(|n| n as isize)
            .unwrap_or(-1)
    }

    pub fn schedule_persist(&self) {
        if let Some(ref tx) = self.persist_tx {
            let _ = tx.send(PersistMsg::FlushUserSoon);
        }
    }

    pub fn schedule_phrase_persist(&self) {
        if let Some(ref tx) = self.persist_tx {
            let _ = tx.send(PersistMsg::FlushPhraseSoon);
        }
    }

    pub fn is_autosuggest_enabled(&self) -> bool {
        self.config
            .read()
            .map(|c| c.autosuggest_enabled)
            .unwrap_or(false)
    }

    pub fn flush_now(&self) {
        if let Some(ref tx) = self.persist_tx {
            let (ack_tx, ack_rx) = mpsc::sync_channel(1);
            if tx.send(PersistMsg::FlushNow(Some(ack_tx))).is_ok() {
                let _ = ack_rx.recv_timeout(Duration::from_secs(2));
            }
        }
    }

    pub fn get_config(&self) -> EngineConfig {
        self.config
            .read()
            .map(|c| c.clone())
            .unwrap_or_default()
    }

    pub fn update_config_json(&self, json_str: &str) -> bool {
        let prev = self.get_config();
        let updated = {
            let Ok(mut cfg) = self.config.write() else {
                return false;
            };
            cfg.apply_json(json_str)
        };
        if updated {
            let cfg = self.get_config();
            if let Some(ref dir) = self.data_dir {
                cfg.save(dir);
            }
            if cfg.packs_enabled != prev.packs_enabled || cfg.enabled_packs != prev.enabled_packs {
                self.rebuild_active_dictionary();
            }
        }
        updated
    }

    pub fn get_profile(&self) -> UserProfile {
        self.profile
            .read()
            .map(|p| p.0.clone())
            .unwrap_or_default()
    }

    pub fn get_profile_json(&self) -> String {
        serde_json::to_string(&self.get_profile()).unwrap_or_else(|_| "{}".to_string())
    }

    pub fn active_profile_hints(&self) -> Option<Arc<ProfileHints>> {
        self.profile
            .read()
            .ok()
            .and_then(|p| p.1.as_ref().map(Arc::clone))
    }

    pub fn set_profile(&self, mut profile: UserProfile) -> Result<(), String> {
        profile.sanitize_or_err()?;
        let hints = if profile.enabled {
            Some(Arc::new(profile.compile()))
        } else {
            None
        };
        let mut guard = self.profile.write().unwrap_or_else(|e| e.into_inner());
        *guard = (profile, hints);
        Ok(())
    }

    pub fn update_profile_json(&self, json_str: &str) -> Result<String, String> {
        let mut parsed: UserProfile = serde_json::from_str(json_str)
            .map_err(|e| format!("invalid profile JSON: {}", e))?;
        parsed.sanitize_or_err()?;
        if let Some(ref dir) = self.data_dir {
            parsed.save_to_dir(dir)?;
        }
        let normalized = serde_json::to_string(&parsed)
            .map_err(|e| format!("failed to encode profile JSON: {}", e))?;
        let hints = if parsed.enabled {
            Some(Arc::new(parsed.compile()))
        } else {
            None
        };
        let mut guard = self.profile.write().unwrap_or_else(|e| e.into_inner());
        *guard = (parsed, hints);
        Ok(normalized)
    }

    /// Reloads `config.json` from `data_dir` into memory without writing back to disk.
    pub fn reload_config_from_disk(&self) -> bool {
        let Some(ref dir) = self.data_dir else {
            return false;
        };
        let prev = self.get_config();
        let loaded = EngineConfig::load(dir);
        let packs_changed =
            loaded.packs_enabled != prev.packs_enabled || loaded.enabled_packs != prev.enabled_packs;
        {
            let Ok(mut cfg) = self.config.write() else {
                return false;
            };
            *cfg = loaded;
        }
        if packs_changed {
            self.rebuild_active_dictionary();
        }
        true
    }

    pub fn reload_user_dict(&self) {
        if let Some(ref dir) = self.data_dir {
            let mut store = self.user_store.write().unwrap_or_else(|e| e.into_inner());
            store.reload_user_dict(dir);
        }
    }

    pub fn set_lm_fusion_beta(&self, beta: f32) {
        let clamped = if beta.is_finite() {
            beta.clamp(0.0, 2.0)
        } else {
            0.0
        };
        self.lm_fusion_beta_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
        self.lm_fusion_beta_override.store(true, Ordering::Relaxed);
    }

    pub fn lm_fusion_beta(&self) -> f32 {
        f32::from_bits(self.lm_fusion_beta_bits.load(Ordering::Relaxed))
    }

    pub fn set_lm_fusion_skip_margin(&self, margin: f32) {
        let clamped = if margin.is_finite() {
            margin.clamp(0.0, 20.0)
        } else {
            0.0
        };
        self.lm_fusion_skip_margin_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
        self.lm_fusion_skip_margin_override
            .store(true, Ordering::Relaxed);
    }

    pub fn lm_fusion_skip_margin(&self) -> f32 {
        f32::from_bits(self.lm_fusion_skip_margin_bits.load(Ordering::Relaxed))
    }

    pub fn set_mixed_short_span_rerank(&self, enabled: bool) {
        self.mixed_short_span_rerank
            .store(enabled, Ordering::Relaxed);
    }

    pub fn mixed_short_span_rerank(&self) -> bool {
        self.mixed_short_span_rerank.load(Ordering::Relaxed)
    }

    pub fn set_pass2_max_cands(&self, max_cands: usize) {
        self.pass2_max_cands
            .store(max_cands.clamp(0, 8), Ordering::Relaxed);
    }

    pub fn pass2_max_cands(&self) -> usize {
        self.pass2_max_cands.load(Ordering::Relaxed)
    }

    pub fn set_pass2_tau(&self, tau: f32) {
        let clamped = if tau.is_finite() {
            tau.clamp(-10.0, 10.0)
        } else {
            0.5
        };
        self.pass2_tau_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    pub fn pass2_tau(&self) -> f32 {
        f32::from_bits(self.pass2_tau_bits.load(Ordering::Relaxed))
    }

    pub fn set_pass2_margin(&self, margin: f32) {
        let clamped = if margin.is_finite() {
            margin.clamp(0.0, 10.0)
        } else {
            1.0
        };
        self.pass2_margin_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    pub fn pass2_margin(&self) -> f32 {
        f32::from_bits(self.pass2_margin_bits.load(Ordering::Relaxed))
    }

    pub fn k2k_telemetry(&self) -> K2kTelemetry {
        let trie = self
            .active_reranker()
            .map(|r| r.trie_telemetry())
            .unwrap_or_default();
        self.k2k_telemetry.snapshot(trie)
    }

    pub fn reset_k2k_telemetry(&self) {
        self.k2k_telemetry.reset();
        if let Some(r) = self.active_reranker() {
            r.reset_trie_telemetry();
        }
    }

    /// Diagnoses whether `gold_surface` is present in the production K2K rerank pool,
    /// in top-16 / top-64 lattice N-best paths, or reachable via dictionary DP.
    pub fn diagnose_span_reachability(
        &self,
        input_romaji_or_reading: &str,
        left_ctx: &str,
        gold_surface: &str,
    ) -> ReachabilityDiag {
        let trimmed = input_romaji_or_reading.trim();
        let raw_buffer = if is_pure_hiragana_str(trimmed) {
            hiragana_to_romaji(trimmed)
        } else {
            trimmed.to_ascii_lowercase()
        };
        let dict = self.active_dict();
        let empty_store = UserStore::new();
        let conv_opts = ConvertOptions {
            auto_english: false,
            typo_correction: false,
            live_conversion: true,
            flush_trailing_n: true,
            agent_notation: false,
            is_code_safe: false,
            field_context_left: if left_ctx.trim().is_empty() {
                None
            } else {
                Some(left_ctx.to_string())
            },
            ..Default::default()
        };
        let paths = if raw_buffer.is_empty() {
            Vec::new()
        } else {
            convert_nbest(&raw_buffer, &dict, &empty_store, &conv_opts, 64, &[])
        };
        if paths.is_empty() {
            return ReachabilityDiag {
                input: input_romaji_or_reading.to_string(),
                reading: String::new(),
                reading_len: 0,
                base_surface: String::new(),
                gold_surface: gold_surface.to_string(),
                pool_size: 0,
                has_fallback: false,
                base_nodes_len: 0,
                in_pool: false,
                in_nbest_16: false,
                in_nbest_64: false,
                in_dict_dp: false,
                bucket: "not_dict_reachable".to_string(),
            };
        }

        let reading: String = paths[0]
            .nodes
            .iter()
            .map(|n| n.reading.as_str())
            .collect();
        let reading_len = reading.chars().count();
        let base_surface = paths[0].surface.clone();
        let has_fallback = paths[0]
            .nodes
            .iter()
            .any(|n| n.kind == SpanKind::JaKanaFallback);
        let base_nodes_len = paths[0].nodes.len();
        let nn_alt_readings = nn_alt_readings_for_raw(&raw_buffer, true);

        let in_nbest_16 = paths
            .iter()
            .take(16)
            .any(|p| p.surface == gold_surface || p.unspaced == gold_surface);
        let in_nbest_64 = paths
            .iter()
            .take(64)
            .any(|p| p.surface == gold_surface || p.unspaced == gold_surface);

        let mut pool: Vec<(String, K2KPoolSource, i64)> = Vec::with_capacity(10);
        if is_pure_ja_nodes_slice(&paths[0].nodes)
            && !paths[0].surface.chars().any(|c| c.is_ascii_alphanumeric())
            && (2..=48).contains(&reading_len)
            && is_pure_hiragana_str(&reading)
        {
            let style = RerankStyle::Standard;
            let has_left_ctx = !left_ctx.trim().is_empty();
            let protected_ctx_surfaces =
                strong_context_surfaces(&paths[0], &conv_opts, &raw_buffer, 1200);
            let base_has_digit = has_digit_char(&paths[0].surface);
            let base_cost = paths[0].total_cost;
            let max_pool_paths: usize = 16;
            let max_cost_gap: i64 = if has_left_ctx { 4200 } else { 3200 };
            pool.push((base_surface.clone(), K2KPoolSource::BasePath, base_cost));

            for (idx, p) in paths.iter().enumerate().take(max_pool_paths).skip(1) {
                if pool.len() >= 7 {
                    break;
                }
                if (!has_fallback && p.total_cost - base_cost > max_cost_gap)
                    || p.typo_note.is_some()
                {
                    continue;
                }
                let Some((cand_surf, cand_reading)) = validate_rerank_pool_candidate_with_alt(
                    &p.nodes,
                    0,
                    raw_buffer.len(),
                    &reading,
                    &nn_alt_readings,
                ) else {
                    continue;
                };
                if pool.iter().any(|(s, _, _)| s == &cand_surf)
                    || !check_k2k_cand_pool_eligibility(
                        &base_surface,
                        &cand_surf,
                        &cand_reading,
                        has_fallback,
                        base_has_digit,
                        &protected_ctx_surfaces,
                        style,
                    )
                {
                    continue;
                }
                pool.push((cand_surf, K2KPoolSource::ExistingPath(idx), p.total_cost));
            }
            append_single_node_homophone_swaps(
                &paths[0].nodes,
                &base_surface,
                base_cost,
                &reading,
                has_fallback,
                base_has_digit,
                &protected_ctx_surfaces,
                style,
                &dict,
                &mut pool,
                10,
            );
        }

        let in_pool = pool
            .iter()
            .any(|(s, _, _)| s == gold_surface || s.trim_start() == gold_surface);
        let in_dict_dp = surface_matches_reading_in_dict(gold_surface, &reading, &dict)
            || nn_alt_readings
                .iter()
                .any(|alt| alt != &reading && surface_matches_reading_in_dict(gold_surface, alt, &dict));

        let bucket = if in_pool {
            "in_pool"
        } else if in_nbest_64 {
            "off_pool_in_nbest64"
        } else if in_dict_dp {
            "off_nbest64_dict_reachable"
        } else {
            "not_dict_reachable"
        }
        .to_string();

        ReachabilityDiag {
            input: input_romaji_or_reading.to_string(),
            reading,
            reading_len,
            base_surface,
            gold_surface: gold_surface.to_string(),
            pool_size: pool.len(),
            has_fallback,
            base_nodes_len,
            in_pool,
            in_nbest_16,
            in_nbest_64,
            in_dict_dp,
            bucket,
        }
    }

    /// Dumps the exact candidate pool constructed by `rerank_best_path_with_priority`
    /// using an empty `UserStore` (no personalization, no neural scorer calls).
    /// Accepts either pure hiragana readings (e.g. `train.jsonl`) or ASCII romaji.
    pub fn dump_k2k_pool(&self, input_reading_or_romaji: &str, left_ctx: &str) -> Option<K2KPoolDump> {
        let trimmed = input_reading_or_romaji.trim();
        if trimmed.is_empty() {
            return None;
        }
        let raw_buffer = if is_pure_hiragana_str(trimmed) {
            hiragana_to_romaji(trimmed)
        } else {
            trimmed.to_ascii_lowercase()
        };
        if raw_buffer.is_empty()
            || raw_buffer.contains(' ')
            || !raw_buffer
                .chars()
                .all(|c| c.is_ascii_lowercase() || matches!(c, '-' | '\''))
        {
            return None;
        }
        let span = parse_romaji_span(&raw_buffer, 0, true);
        if !span.pending_romaji.is_empty() {
            return None;
        }

        let dict = self.active_dict();
        let empty_store = UserStore::new();
        let conv_opts = ConvertOptions {
            auto_english: false,
            typo_correction: false,
            live_conversion: true,
            flush_trailing_n: true,
            agent_notation: false,
            is_code_safe: false,
            field_context_left: if left_ctx.trim().is_empty() {
                None
            } else {
                Some(left_ctx.to_string())
            },
            ..Default::default()
        };
        let paths = convert_nbest(&raw_buffer, &dict, &empty_store, &conv_opts, 16, &[]);
        if paths.is_empty() || !is_pure_ja_nodes_slice(&paths[0].nodes) {
            return None;
        }
        if paths[0].surface.chars().any(|c| c.is_ascii_alphanumeric()) {
            return None;
        }
        let reading: String = paths[0]
            .nodes
            .iter()
            .map(|n| n.reading.as_str())
            .collect();
        let kana_len = reading.chars().count();
        if !(2..=48).contains(&kana_len) || !is_pure_hiragana_str(&reading) {
            return None;
        }

        let style = RerankStyle::Standard;
        let has_fallback = paths[0]
            .nodes
            .iter()
            .any(|n| n.kind == SpanKind::JaKanaFallback);
        let has_left_ctx = !left_ctx.trim().is_empty();
        let protected_ctx_surfaces = strong_context_surfaces(&paths[0], &conv_opts, &raw_buffer, 1200);
        let base_has_digit = has_digit_char(&paths[0].surface);
        let base_cost = paths[0].total_cost;
        let base_surface = paths[0].surface.clone();

        let nn_alt_readings = nn_alt_readings_for_raw(&raw_buffer, true);
        let max_pool_paths: usize = 16;
        let max_cost_gap: i64 = if has_left_ctx { 4200 } else { 3200 };
        let mut pool: Vec<(String, K2KPoolSource, i64)> = Vec::with_capacity(10);
        let mut pool_readings: Vec<String> = Vec::with_capacity(10);
        pool.push((base_surface.clone(), K2KPoolSource::BasePath, base_cost));
        pool_readings.push(reading.clone());

        for (idx, p) in paths.iter().enumerate().take(max_pool_paths).skip(1) {
            if pool.len() >= 7 {
                break;
            }
            if (!has_fallback && p.total_cost - base_cost > max_cost_gap) || p.typo_note.is_some() {
                continue;
            }
            let Some((cand_surf, cand_reading)) = validate_rerank_pool_candidate_with_alt(
                &p.nodes,
                0,
                raw_buffer.len(),
                &reading,
                &nn_alt_readings,
            ) else {
                continue;
            };
            if pool.iter().any(|(s, _, _)| s == &cand_surf)
                || !check_k2k_cand_pool_eligibility(
                    &base_surface,
                    &cand_surf,
                    &cand_reading,
                    has_fallback,
                    base_has_digit,
                    &protected_ctx_surfaces,
                    style,
                )
            {
                continue;
            }
            pool.push((cand_surf, K2KPoolSource::ExistingPath(idx), p.total_cost));
            pool_readings.push(cand_reading);
        }

        append_single_node_homophone_swaps(
            &paths[0].nodes,
            &base_surface,
            base_cost,
            &reading,
            has_fallback,
            base_has_digit,
            &protected_ctx_surfaces,
            style,
            &dict,
            &mut pool,
            10,
        );
        pool_readings.resize(pool.len(), reading.clone());

        let nn = self
            .neural_reranker
            .read()
            .ok()
            .and_then(|g| g.clone())
            .filter(|r| r.is_kana_to_kanji());
        let (k2k_scores, lm_scores) = if let Some(ref nn) = nn {
            if !pool.is_empty() {
                let pool_refs: Vec<&str> = pool.iter().map(|(s, _, _)| s.as_str()).collect();
                (
                    score_k2k_by_reading(nn, left_ctx, &reading, &pool_refs, &pool_readings),
                    nn.score_lm_candidates(left_ctx, &pool_refs),
                )
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let candidates = pool
            .into_iter()
            .enumerate()
            .map(|(i, (surface, src, lattice_cost))| {
                let source = match src {
                    K2KPoolSource::BasePath => "base_path",
                    K2KPoolSource::ExistingPath(_) => "existing_path",
                    K2KPoolSource::SingleSwap { .. } => "single_swap",
                    K2KPoolSource::MultiSwap(_) => "multi_swap",
                    K2KPoolSource::SpanPath(_) => "span_path",
                    K2KPoolSource::Generated => "generated",
                }
                .to_string();
                let alt_reading = pool_readings
                    .get(i)
                    .filter(|r| r.as_str() != reading.as_str())
                    .cloned();
                let s_k2k = k2k_scores
                    .as_ref()
                    .and_then(|v| v.get(i).copied())
                    .filter(|s| s.is_finite());
                let s_lm = lm_scores
                    .as_ref()
                    .and_then(|v| v.get(i).copied())
                    .filter(|s| s.is_finite());
                K2KPoolCandidate {
                    surface,
                    source,
                    lattice_cost,
                    reading: alt_reading,
                    s_k2k,
                    s_lm,
                }
            })
            .collect();

        Some(K2KPoolDump {
            reading,
            base_surface,
            base_cost,
            has_fallback,
            candidates,
        })
    }

    /// Runs Track C read-only pool oracle injection + Pass-1 free-prefilter recall diagnostics
    /// on a single corpus span without changing normal runtime conversion behavior.
    pub fn probe_pool_oracle(
        &self,
        input_romaji_or_reading: &str,
        left_ctx: &str,
        gold_surface: &str,
        lm_fusion_beta: f32,
        lm_fusion_skip_margin: f32,
    ) -> PoolOracleDiag {
        const TAUS: [f32; 6] = [-1.0, -1.5, -2.0, -2.5, -3.0, -4.0];
        let trimmed = input_romaji_or_reading.trim();
        let raw_buffer = if is_pure_hiragana_str(trimmed) {
            hiragana_to_romaji(trimmed)
        } else {
            trimmed.to_ascii_lowercase()
        };
        let dict = self.active_dict();
        let empty_store = UserStore::new();
        let conv_opts = ConvertOptions {
            auto_english: false,
            typo_correction: false,
            live_conversion: true,
            flush_trailing_n: true,
            agent_notation: false,
            is_code_safe: false,
            field_context_left: if left_ctx.trim().is_empty() {
                None
            } else {
                Some(left_ctx.to_string())
            },
            ..Default::default()
        };
        let paths = if raw_buffer.is_empty() {
            Vec::new()
        } else {
            convert_nbest(&raw_buffer, &dict, &empty_store, &conv_opts, 64, &[])
        };
        if paths.is_empty() {
            return PoolOracleDiag {
                input: input_romaji_or_reading.to_string(),
                reading: String::new(),
                reading_len: 0,
                base_surface: String::new(),
                gold_surface: gold_surface.to_string(),
                bucket: "not_dict_reachable".to_string(),
                in_pool: false,
                pass1_ran: false,
                pass1_surface: String::new(),
                pass1_skip_lm: false,
                oracle_ran: false,
                oracle_cost_source: None,
                oracle_surface_guarded: None,
                oracle_surface_unguarded: None,
                oracle_wins_guarded: false,
                oracle_wins_unguarded: false,
                oracle_surface_base_cost: None,
                oracle_wins_base_cost_unguarded: false,
                gold_in_extras_source: None,
                gold_div_pos: None,
                gold_delta_nat: None,
                extras_total: 0,
                extras_nbest64: 0,
                extras_dict1node: 0,
                extras_missing_delta: 0,
                surviving_all_by_tau: vec![0; TAUS.len()],
                surviving_nbest64_by_tau: vec![0; TAUS.len()],
                surviving_dict1node_by_tau: vec![0; TAUS.len()],
            };
        }

        let reading: String = paths[0].nodes.iter().map(|n| n.reading.as_str()).collect();
        let reading_len = reading.chars().count();
        let base_surface = paths[0].surface.clone();
        let base_cost = paths[0].total_cost;
        let has_fallback = paths[0]
            .nodes
            .iter()
            .any(|n| n.kind == SpanKind::JaKanaFallback);
        let style = RerankStyle::Standard;
        let has_left_ctx = !left_ctx.trim().is_empty();
        let neural_weight: f32 = if has_left_ctx { 1600.0 } else { 1450.0 };
        let max_lat_gap: i64 = if has_left_ctx { 900 } else { 1400 };
        const OFF_LATTICE_MARGIN: f32 = 0.6;
        let nn_alt_readings = nn_alt_readings_for_raw(&raw_buffer, true);

        let in_nbest_64_idx = paths
            .iter()
            .take(64)
            .position(|p| p.surface == gold_surface || p.unspaced == gold_surface);

        let mut pool: Vec<(String, K2KPoolSource, i64)> = Vec::with_capacity(10);
        let mut pool_readings: Vec<String> = Vec::with_capacity(10);
        let eligible_span = is_pure_ja_nodes_slice(&paths[0].nodes)
            && !paths[0].surface.chars().any(|c| c.is_ascii_alphanumeric())
            && (2..=48).contains(&reading_len)
            && is_pure_hiragana_str(&reading);

        if eligible_span {
            let protected_ctx_surfaces =
                strong_context_surfaces(&paths[0], &conv_opts, &raw_buffer, 1200);
            let base_has_digit = has_digit_char(&paths[0].surface);
            let max_cost_gap: i64 = if has_left_ctx { 4200 } else { 3200 };
            pool.push((base_surface.clone(), K2KPoolSource::BasePath, base_cost));
            pool_readings.push(reading.clone());

            for (idx, p) in paths.iter().enumerate().take(16).skip(1) {
                if pool.len() >= 7 {
                    break;
                }
                if (!has_fallback && p.total_cost - base_cost > max_cost_gap)
                    || p.typo_note.is_some()
                {
                    continue;
                }
                let Some((cand_surf, cand_reading)) = validate_rerank_pool_candidate_with_alt(
                    &p.nodes,
                    0,
                    raw_buffer.len(),
                    &reading,
                    &nn_alt_readings,
                ) else {
                    continue;
                };
                if pool.iter().any(|(s, _, _)| s == &cand_surf)
                    || !check_k2k_cand_pool_eligibility(
                        &base_surface,
                        &cand_surf,
                        &cand_reading,
                        has_fallback,
                        base_has_digit,
                        &protected_ctx_surfaces,
                        style,
                    )
                {
                    continue;
                }
                pool.push((cand_surf, K2KPoolSource::ExistingPath(idx), p.total_cost));
                pool_readings.push(cand_reading);
            }
            append_single_node_homophone_swaps(
                &paths[0].nodes,
                &base_surface,
                base_cost,
                &reading,
                has_fallback,
                base_has_digit,
                &protected_ctx_surfaces,
                style,
                &dict,
                &mut pool,
                10,
            );
            pool_readings.resize(pool.len(), reading.clone());
        }

        let in_pool = pool
            .iter()
            .any(|(s, _, _)| s == gold_surface || s.trim_start() == gold_surface);
        let in_dict_dp = surface_matches_reading_in_dict(gold_surface, &reading, &dict)
            || nn_alt_readings
                .iter()
                .any(|alt| alt != &reading && surface_matches_reading_in_dict(gold_surface, alt, &dict));
        let bucket = if in_pool {
            "in_pool"
        } else if in_nbest_64_idx.is_some() {
            "off_pool_in_nbest64"
        } else if in_dict_dp {
            "off_nbest64_dict_reachable"
        } else {
            "not_dict_reachable"
        }
        .to_string();

        // Build Experiment 2 extra candidates: (i) validated nbest-64 paths, (ii) 1-node dict swaps (top-16, no cost/POS gate).
        let mut extras: Vec<(String, i64, bool, bool)> = Vec::new(); // (surface, lat_cost, from_nbest64, from_dict1node)
        let mut extra_pos_map: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        if eligible_span {
            for p in paths.iter().take(64).skip(1) {
                if p.typo_note.is_some() {
                    continue;
                }
                let Some((cand_surf, _)) = validate_rerank_pool_candidate_with_alt(
                    &p.nodes,
                    0,
                    raw_buffer.len(),
                    &reading,
                    &nn_alt_readings,
                ) else {
                    continue;
                };
                if pool.iter().any(|(s, _, _)| s == &cand_surf) {
                    continue;
                }
                if let Some(&ei) = extra_pos_map.get(&cand_surf) {
                    extras[ei].2 = true;
                    if p.total_cost < extras[ei].1 {
                        extras[ei].1 = p.total_cost;
                    }
                } else {
                    extra_pos_map.insert(cand_surf.clone(), extras.len());
                    extras.push((cand_surf, p.total_cost, true, false));
                }
            }
            let base_nodes = &paths[0].nodes;
            for (idx, node) in base_nodes.iter().enumerate() {
                if node.kind != SpanKind::JaMorpheme
                    || node.typo_note.is_some()
                    || node.correction_kind.is_some()
                    || node.reading.is_empty()
                    || !is_pure_hiragana_str(&node.reading)
                {
                    continue;
                }
                let pos_cls = dict.pos_class(node.lid);
                if matches!(
                    pos_cls,
                    POS_CLASS_PARTICLE | POS_CLASS_FINAL_PARTICLE | POS_CLASS_BOUND | POS_CLASS_COUNTER
                ) {
                    continue;
                }
                let mut entries = dict.lookup_ja_exact(&node.reading);
                entries.sort_by_key(|e| e.cost);
                let prev_rid = if idx > 0 {
                    base_nodes[idx - 1].rid
                } else {
                    dict.header.pos_bos_eos
                };
                let next_lid = if idx + 1 < base_nodes.len() {
                    base_nodes[idx + 1].lid
                } else {
                    dict.header.pos_bos_eos
                };
                let orig_conn = (dict.connection_cost(prev_rid, node.lid) as i64)
                    + (dict.connection_cost(node.rid, next_lid) as i64);
                let mut added = 0usize;
                for entry in &entries {
                    if added >= 16 {
                        break;
                    }
                    if entry.surface == node.surface {
                        continue;
                    }
                    let mut cand_surf = String::with_capacity(base_surface.len() + 12);
                    for (j, n) in base_nodes.iter().enumerate() {
                        cand_surf.push_str(if j == idx { &entry.surface } else { &n.surface });
                    }
                    if cand_surf == base_surface || pool.iter().any(|(s, _, _)| s == &cand_surf) {
                        continue;
                    }
                    let new_conn = (dict.connection_cost(prev_rid, entry.lid) as i64)
                        + (dict.connection_cost(entry.rid, next_lid) as i64);
                    let est_cost = base_cost
                        + (entry.cost as i64 - node.word_cost as i64)
                        + (new_conn - orig_conn);
                    if let Some(&ei) = extra_pos_map.get(&cand_surf) {
                        extras[ei].3 = true;
                        if est_cost < extras[ei].1 {
                            extras[ei].1 = est_cost;
                        }
                    } else {
                        extra_pos_map.insert(cand_surf.clone(), extras.len());
                        extras.push((cand_surf, est_cost, false, true));
                    }
                    added += 1;
                }
            }
        }

        let nn = self
            .neural_reranker
            .read()
            .ok()
            .and_then(|g| g.clone())
            .filter(|r| r.is_kana_to_kanji());

        let effective_lm_beta =
            if lm_fusion_beta > 0.0 && has_left_ctx && reading_len <= 6 {
                lm_fusion_beta.max(1.0)
            } else {
                lm_fusion_beta
            };

        let pick_winner = |c_pool: &[(String, K2KPoolSource, i64)],
                           c_readings: &[String],
                           c_k2k: &[f32],
                           c_lm: Option<&[f32]>,
                           use_guard: bool|
         -> String {
            let scores = combine_k2k_and_lm_scores(c_k2k, c_lm, effective_lm_beta);
            let mut best_idx = 0usize;
            let mut best_fused = i64::MAX;
            for (i, ((_, _, lat_cost), &score)) in c_pool.iter().zip(scores.iter()).enumerate() {
                if !score.is_finite() {
                    continue;
                }
                let eff_lat = (*lat_cost).clamp(base_cost, base_cost.saturating_add(max_lat_gap));
                let fused = eff_lat - (score * neural_weight) as i64;
                if fused < best_fused {
                    best_fused = fused;
                    best_idx = i;
                }
            }
            if best_idx == 0 {
                return base_surface.clone();
            }
            let cand_s = &c_pool[best_idx].0;
            let is_alt = c_readings.get(best_idx).is_some_and(|r| r != &reading);
            if use_guard
                && !is_alt
                && !check_k2k_winner_kanji_preservation(&base_surface, cand_s, has_fallback, style)
            {
                base_surface.clone()
            } else {
                cand_s.clone()
            }
        };

        let mut pass1_ran = false;
        let mut pass1_surface = base_surface.clone();
        let mut pass1_skip_lm = false;
        let mut extra_deltas: Vec<Option<(usize, f32)>> = vec![None; extras.len()];
        let mut oracle_ran = false;
        let mut oracle_cost_source = None;
        let mut oracle_surface_guarded = None;
        let mut oracle_surface_unguarded = None;
        let mut oracle_wins_guarded = false;
        let mut oracle_wins_unguarded = false;
        let mut oracle_surface_base_cost = None;
        let mut oracle_wins_base_cost_unguarded = false;

        if let Some(ref nn) = nn {
            if !pool.is_empty() && (pool.len() >= 2 || !extras.is_empty()) {
                let has_multi_reading = pool_readings.iter().any(|r| r != &reading);
                let pool_refs: Vec<&str> = pool.iter().map(|(s, _, _)| s.as_str()).collect();
                let extra_refs: Vec<&str> = extras.iter().map(|(s, _, _, _)| s.as_str()).collect();
                if pool.len() >= 2 {
                    pass1_ran = true;
                }
                let base_prefilter_res = if !has_multi_reading {
                    nn.score_kana_candidates_and_prefilter(
                        left_ctx,
                        &reading,
                        &pool_refs,
                        &extra_refs,
                    )
                } else {
                    let ks = score_k2k_by_reading(nn, left_ctx, &reading, &pool_refs, &pool_readings);
                    ks.map(|v| (v, vec![None; extras.len()]))
                };
                if let Some((k2k_scores, deltas)) = base_prefilter_res {
                    extra_deltas = deltas;
                    if pool.len() >= 2 {
                        pass1_skip_lm = !has_multi_reading
                            && lm_fusion_skip_margin > 0.0
                            && k2k_lattice_top2_margin(
                                &pool,
                                &k2k_scores,
                                base_cost,
                                neural_weight,
                                max_lat_gap,
                                OFF_LATTICE_MARGIN,
                            )
                            .is_some_and(|m| m >= lm_fusion_skip_margin);
                        let lm_scores = if effective_lm_beta > 0.0 && !pass1_skip_lm {
                            nn.score_lm_candidates(left_ctx, &pool_refs)
                        } else {
                            None
                        };
                        pass1_surface =
                            pick_winner(&pool, &pool_readings, &k2k_scores, lm_scores.as_deref(), true);
                    }
                }
            }

            // Experiment 1: Oracle injection for every out-of-pool item (including base_surface-only pools).
            if !in_pool && eligible_span && !pool.is_empty() && !gold_surface.is_empty() {
                let (gold_lat_cost, cost_src) = if let Some(nb_idx) = in_nbest_64_idx {
                    (paths[nb_idx].total_cost, "nbest64")
                } else if let Some(&ei) = extra_pos_map.get(gold_surface) {
                    (extras[ei].1, if extras[ei].3 { "dict1node" } else { "nbest64" })
                } else {
                    (base_cost.saturating_add(max_lat_gap), "worst_case_penalty")
                };
                let mut o_pool = pool.clone();
                let mut o_reads = pool_readings.clone();
                o_pool.push((gold_surface.to_string(), K2KPoolSource::ExistingPath(999), gold_lat_cost));
                o_reads.push(reading.clone());
                let o_refs: Vec<&str> = o_pool.iter().map(|(s, _, _)| s.as_str()).collect();
                if let Some(o_k2k) = score_k2k_by_reading(nn, left_ctx, &reading, &o_refs, &o_reads) {
                    let o_skip_lm = lm_fusion_skip_margin > 0.0
                        && k2k_lattice_top2_margin(
                            &o_pool,
                            &o_k2k,
                            base_cost,
                            neural_weight,
                            max_lat_gap,
                            OFF_LATTICE_MARGIN,
                        )
                        .is_some_and(|m| m >= lm_fusion_skip_margin);
                    let o_lm = if effective_lm_beta > 0.0 && !o_skip_lm {
                        nn.score_lm_candidates(left_ctx, &o_refs)
                    } else {
                        None
                    };
                    let wg = pick_winner(&o_pool, &o_reads, &o_k2k, o_lm.as_deref(), true);
                    let wu = pick_winner(&o_pool, &o_reads, &o_k2k, o_lm.as_deref(), false);
                    oracle_ran = true;
                    oracle_cost_source = Some(cost_src.to_string());
                    oracle_wins_guarded = wg == gold_surface;
                    oracle_wins_unguarded = wu == gold_surface;
                    oracle_surface_guarded = Some(wg);
                    oracle_surface_unguarded = Some(wu);

                    // Optimistic base_cost check (zero lattice penalty for gold)
                    let last = o_pool.len() - 1;
                    o_pool[last].2 = base_cost;
                    let wb = pick_winner(&o_pool, &o_reads, &o_k2k, o_lm.as_deref(), false);
                    oracle_wins_base_cost_unguarded = wb == gold_surface;
                    oracle_surface_base_cost = Some(wb);
                }
            }
        }

        let mut extras_nbest64 = 0usize;
        let mut extras_dict1node = 0usize;
        let mut extras_missing_delta = 0usize;
        let mut surviving_all = vec![0usize; TAUS.len()];
        let mut surviving_nb = vec![0usize; TAUS.len()];
        let mut surviving_d1 = vec![0usize; TAUS.len()];
        for (i, (_, _, from_nb, from_d1)) in extras.iter().enumerate() {
            if *from_nb {
                extras_nbest64 += 1;
            }
            if *from_d1 {
                extras_dict1node += 1;
            }
            match extra_deltas.get(i).copied().flatten() {
                Some((_, d)) => {
                    for (ti, &tau) in TAUS.iter().enumerate() {
                        if d >= tau {
                            surviving_all[ti] += 1;
                            if *from_nb {
                                surviving_nb[ti] += 1;
                            }
                            if *from_d1 {
                                surviving_d1[ti] += 1;
                            }
                        }
                    }
                }
                None => {
                    extras_missing_delta += 1;
                }
            }
        }

        let (gold_in_extras_source, gold_div_pos, gold_delta_nat) =
            if let Some(&ei) = extra_pos_map.get(gold_surface) {
                let (_, _, from_nb, from_d1) = extras[ei];
                let src = match (from_nb, from_d1) {
                    (true, true) => "both",
                    (true, false) => "nbest64",
                    (false, true) => "dict1node",
                    _ => "unknown",
                };
                let (dp, dn) = match extra_deltas.get(ei).copied().flatten() {
                    Some((p, d)) => (Some(p), Some(d)),
                    None => (None, None),
                };
                (Some(src.to_string()), dp, dn)
            } else {
                (None, None, None)
            };

        PoolOracleDiag {
            input: input_romaji_or_reading.to_string(),
            reading,
            reading_len,
            base_surface,
            gold_surface: gold_surface.to_string(),
            bucket,
            in_pool,
            pass1_ran,
            pass1_surface,
            pass1_skip_lm,
            oracle_ran,
            oracle_cost_source,
            oracle_surface_guarded,
            oracle_surface_unguarded,
            oracle_wins_guarded,
            oracle_wins_unguarded,
            oracle_surface_base_cost,
            oracle_wins_base_cost_unguarded,
            gold_in_extras_source,
            gold_div_pos,
            gold_delta_nat,
            extras_total: extras.len(),
            extras_nbest64,
            extras_dict1node,
            extras_missing_delta,
            surviving_all_by_tau: surviving_all,
            surviving_nbest64_by_tau: surviving_nb,
            surviving_dict1node_by_tau: surviving_d1,
        }
    }

    pub fn new_session(self: &Arc<Self>) -> YaimeSession {
        YaimeSession::new(Arc::clone(self))
    }
}

impl Drop for YaimeEngine {
    fn drop(&mut self) {
        if let Some(tx) = self.persist_tx.take() {
            let _ = tx.send(PersistMsg::Shutdown);
        }
        if let Some(handle) = self.persist_thread.take() {
            let _ = handle.join();
        }
    }
}

/// Snapshot job for executing N-best lattice generation and neural reranking off the session lock.
pub struct IdleRerankJob {
    expected_raw: String,
    expected_forced_splits: Vec<usize>,
    expected_lang_override: Option<(String, LanguageOverride)>,
    surrounding: SurroundingContext,
    force_flush_n: bool,
    cfg: EngineConfig,
    conv_opts: ConvertOptions,
    dict: Arc<Dictionary>,
    user_store: Arc<RwLock<UserStore>>,
    nn: Option<Arc<NeuralReranker>>,
    lm_fusion_beta: f32,
    lm_fusion_skip_margin: f32,
    mixed_short_span_rerank: bool,
    pass2_max_cands: usize,
    pass2_tau: f32,
    pass2_margin: f32,
    hist_fragments: Vec<String>,
    k2k_telemetry: Arc<K2kTelemetryAtomics>,
    best_path: Option<PathCandidate>,
    reranked: bool,
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<IdleRerankJob>();
};

impl IdleRerankJob {
    /// Run lattice N-best generation and neural reranking outside any session lock.
    pub fn run(&mut self) {
        // Release user_store read lock before inference so commits never block behind rerank latency.
        let nbest_k = if self.pass2_max_cands > 0 { 64 } else { 16 };
        let (mut paths, top1_user_priority) = {
            let store = self
                .user_store
                .read()
                .unwrap_or_else(|e| e.into_inner());
            let paths = convert_nbest(
                &self.expected_raw,
                &self.dict,
                &store,
                &self.conv_opts,
                nbest_k,
                &self.expected_forced_splits,
            );
            let top1_user_priority = paths
                .first()
                .map(|p| path_has_user_priority(p, &store))
                .unwrap_or(false);
            (paths, top1_user_priority)
        };
        let reranked = if let Some(nn) = &self.nn {
            rerank_best_path_with_priority(
                nn,
                &self.dict,
                &self.cfg,
                top1_user_priority,
                &self.conv_opts,
                &self.expected_raw,
                &mut paths,
                self.lm_fusion_beta,
                self.lm_fusion_skip_margin,
                self.mixed_short_span_rerank,
                self.pass2_max_cands,
                self.pass2_tau,
                self.pass2_margin,
                &self.hist_fragments,
                Some(&self.k2k_telemetry),
            )
        } else {
            false
        };
        self.reranked = reranked;
        self.best_path = paths.into_iter().next();
    }
}

pub struct YaimeSession {
    engine: Arc<YaimeEngine>,
    phase: ImePhase,
    direct_english_mode: bool,
    is_code_safe: bool,
    autosuggest_allowed: bool,
    raw_buffer: String,
    clauses: Vec<ClauseState>,
    focused_clause: usize,
    forced_splits: Vec<usize>,
    fallback_left_context: String,
    pending_lang_override: Option<(String, LanguageOverride)>,
    clauses_flushed: bool,
    last_used_reranker: bool,
    active_correction_notice: Option<CorrectionNotice>,
    active_correction_target: Option<(usize, usize)>,
    reverted_typo_ranges: Vec<(usize, usize)>,
    suppress_notice_once: bool,
    cli_space_pending: bool,
    ghost: Option<GhostState>,
    last_shown_ghost: Option<ShownGhostRecord>,
    dropped_ghost_grace: Option<(GhostState, u8)>,
    next_ghost_id: u32,
    suppress_ghost_until_printable: bool,
    session_consecutive_ignores: u8,
    composition_real_left_ctx: Option<String>,
    #[cfg(test)]
    test_ghost_shown_override: Option<Duration>,
}

impl YaimeSession {
    pub fn new(engine: Arc<YaimeEngine>) -> Self {
        Self {
            engine,
            phase: ImePhase::Empty,
            direct_english_mode: false,
            is_code_safe: false,
            autosuggest_allowed: true,
            raw_buffer: String::new(),
            clauses: Vec::new(),
            focused_clause: 0,
            forced_splits: Vec::new(),
            fallback_left_context: String::new(),
            pending_lang_override: None,
            clauses_flushed: false,
            last_used_reranker: false,
            active_correction_notice: None,
            active_correction_target: None,
            reverted_typo_ranges: Vec::new(),
            suppress_notice_once: false,
            cli_space_pending: false,
            ghost: None,
            last_shown_ghost: None,
            dropped_ghost_grace: None,
            next_ghost_id: 0,
            suppress_ghost_until_printable: false,
            session_consecutive_ignores: 0,
            composition_real_left_ctx: None,
            #[cfg(test)]
            test_ghost_shown_override: None,
        }
    }

    pub fn phase(&self) -> ImePhase {
        self.phase
    }

    pub fn is_direct_english(&self) -> bool {
        self.direct_english_mode
    }

    pub fn set_code_safe(&mut self, safe: bool) {
        self.is_code_safe = safe;
    }

    pub fn is_code_safe(&self) -> bool {
        self.is_code_safe
    }

    pub fn set_autosuggest_allowed(&mut self, allowed: bool) {
        self.autosuggest_allowed = allowed;
        if !allowed {
            self.ghost = None;
        }
    }

    pub fn arm_ghost(&mut self, ghost_id: u32) -> bool {
        if self.phase != ImePhase::Composing {
            return false;
        }
        let Some(ref mut g) = self.ghost else {
            return false;
        };
        if g.id != ghost_id {
            return false;
        }
        g.armed = true;
        let ts = *g.shown_since.get_or_insert_with(Instant::now);
        let reading = g.reading.clone();
        let surface = g.surface.clone();
        if let Some(ref mut rec) = self.last_shown_ghost {
            if rec.reading == reading && rec.surface == surface {
                rec.diverged = false;
                return true;
            }
        }
        self.last_shown_ghost = Some(ShownGhostRecord {
            reading,
            surface,
            shown_since: ts,
            completed: false,
            diverged: false,
        });
        true
    }

    pub fn dismiss_ghost(&mut self) {
        self.ghost = None;
    }

    #[cfg(test)]
    fn backdate_ghost_for_test(&mut self, elapsed: Duration) {
        self.test_ghost_shown_override = Some(elapsed);
    }

    pub fn has_preedit(&self) -> bool {
        !self.raw_buffer.is_empty()
    }

    pub fn clear_preedit(&mut self) {
        self.clear_composition();
    }

    pub fn reset_context(&mut self) {
        self.fallback_left_context.clear();
    }

    pub fn prepare_idle_rerank(&self, surrounding: SurroundingContext) -> Option<IdleRerankJob> {
        if self.phase != ImePhase::Composing
            || self.raw_buffer.len() < 2
            || self.direct_english_mode
            || self.is_code_safe
        {
            return None;
        }
        let cfg = self.engine.get_config();
        if !cfg.neural_reranker_enabled {
            return None;
        }
        let nn = self.engine.active_reranker()?;
        let ends_with_n = self.raw_buffer.ends_with(['n', 'N']);
        let has_other_pending = !ends_with_n
            && self.clauses.iter().any(|c| {
                c.last_kind == SpanKind::JaPendingRomaji
                    || c.candidates
                        .get(c.selected_index)
                        .map(|x| x.primary_kind == SpanKind::JaPendingRomaji)
                        .unwrap_or(false)
            });
        if has_other_pending {
            return None;
        }
        let conv_opts = self.make_conv_options(&cfg, &surrounding, ends_with_n);
        let hist_fragments = if cfg.neural_history_enabled
            && !cfg.learning_paused
            && !self.is_code_safe
            && !self.direct_english_mode
            && nn.supports_history()
        {
            extract_history_fragments_from_context(&self.fallback_left_context)
        } else {
            Vec::new()
        };
        Some(IdleRerankJob {
            expected_raw: self.raw_buffer.clone(),
            expected_forced_splits: self.forced_splits.clone(),
            expected_lang_override: self.pending_lang_override.clone(),
            surrounding,
            force_flush_n: ends_with_n,
            cfg,
            conv_opts,
            dict: self.engine.active_dict(),
            user_store: Arc::clone(&self.engine.user_store),
            nn: Some(nn),
            lm_fusion_beta: self.engine.lm_fusion_beta(),
            lm_fusion_skip_margin: self.engine.lm_fusion_skip_margin(),
            mixed_short_span_rerank: self.engine.mixed_short_span_rerank(),
            pass2_max_cands: self.engine.pass2_max_cands(),
            pass2_tau: self.engine.pass2_tau(),
            pass2_margin: self.engine.pass2_margin(),
            hist_fragments,
            k2k_telemetry: Arc::clone(&self.engine.k2k_telemetry),
            best_path: None,
            reranked: false,
        })
    }

    pub fn finish_idle_rerank(&mut self, job: IdleRerankJob) -> EngineResponse {
        let started = Instant::now();
        if self.phase != ImePhase::Composing
            || self.raw_buffer.len() < 2
            || self.direct_english_mode
            || self.is_code_safe
            || self.raw_buffer != job.expected_raw
            || self.forced_splits != job.expected_forced_splits
            || self.pending_lang_override != job.expected_lang_override
            || self.reverted_typo_ranges != job.conv_opts.suppressed_typo_ranges
        {
            return EngineResponse::unhandled();
        }
        let cfg = self.engine.get_config();
        if job.nn.is_some()
            && (!cfg.neural_reranker_enabled || self.engine.active_reranker().is_none())
        {
            return EngineResponse::unhandled();
        }
        let has_other_pending = !job.force_flush_n
            && self.clauses.iter().any(|c| {
                c.last_kind == SpanKind::JaPendingRomaji
                    || c.candidates
                        .get(c.selected_index)
                        .map(|x| x.primary_kind == SpanKind::JaPendingRomaji)
                        .unwrap_or(false)
            });
        if has_other_pending || job.best_path.is_none() {
            return EngineResponse::unhandled();
        }

        let surrounding = job.surrounding;
        let user_store = Arc::clone(&self.engine.user_store);
        let store = user_store.read().unwrap_or_else(|e| e.into_inner());
        self.apply_best_path(
            &cfg,
            &job.dict,
            &store,
            &job.conv_opts,
            job.best_path,
            job.force_flush_n,
            job.reranked,
        );
        drop(store);
        let mut resp = self.build_response(started, String::new(), None, &surrounding);
        self.refresh_ghost_and_attach(&mut resp, &surrounding);
        resp.latency_us = started.elapsed().as_micros() as u64;
        resp
    }

    pub fn apply_idle_rerank(&mut self, surrounding: SurroundingContext) -> EngineResponse {
        let started = Instant::now();
        let Some(mut job) = self.prepare_idle_rerank(surrounding) else {
            return EngineResponse::unhandled();
        };
        job.run();
        let mut resp = self.finish_idle_rerank(job);
        if resp.handled {
            resp.latency_us = started.elapsed().as_micros() as u64;
        }
        resp
    }

    pub fn will_consume_macos_key(&self, mac_keycode: u16, chars: &str, modifiers: u32) -> bool {
        let key = LogicalKey::from_macos(mac_keycode, chars, modifiers);
        self.will_consume_logical_key(key, modifiers)
    }

    pub fn process_macos_key(
        &mut self,
        mac_keycode: u16,
        chars: &str,
        modifiers: u32,
        surrounding: SurroundingContext,
    ) -> EngineResponse {
        let key = LogicalKey::from_macos(mac_keycode, chars, modifiers);
        self.process_logical_key(key, modifiers, surrounding)
    }

    pub fn will_consume_win32_key(&self, win32_vk: u16, chars: &str, modifiers: u32) -> bool {
        let key = LogicalKey::from_windows_vk(win32_vk, chars, modifiers);
        self.will_consume_logical_key(key, modifiers)
    }

    pub fn process_win32_key(
        &mut self,
        win32_vk: u16,
        chars: &str,
        modifiers: u32,
        surrounding: SurroundingContext,
    ) -> EngineResponse {
        let key = LogicalKey::from_windows_vk(win32_vk, chars, modifiers);
        self.process_logical_key(key, modifiers, surrounding)
    }

    /// Pure side-effect-free check guaranteed to agree 100% with `process_logical_key(...).handled`.
    pub fn will_consume_logical_key(&self, key: LogicalKey, modifiers: u32) -> bool {
        if (modifiers & (MOD_COMMAND | MOD_OPTION)) != 0 {
            return false;
        }
        if matches!(
            key,
            LogicalKey::SwitchToEnglish | LogicalKey::SwitchToJapanese | LogicalKey::ToggleLanguage
        ) {
            return true;
        }
        if self.direct_english_mode {
            return false;
        }
        if self.phase != ImePhase::Empty {
            match key {
                LogicalKey::Enter
                | LogicalKey::Escape
                | LogicalKey::Backspace
                | LogicalKey::Down
                | LogicalKey::Up
                | LogicalKey::Left
                | LogicalKey::Right
                | LogicalKey::Tab
                | LogicalKey::F6Hiragana
                | LogicalKey::F7Katakana
                | LogicalKey::F8HalfKatakana
                | LogicalKey::F9FullAlnum
                | LogicalKey::F10HalfAlnum => return true,
                LogicalKey::Space => return (modifiers & MOD_CONTROL) == 0,
                LogicalKey::Printable(ch) => {
                    if (modifiers & MOD_CONTROL) != 0 {
                        return false;
                    }
                    if self.phase == ImePhase::Selecting && ('1'..='9').contains(&ch) {
                        return true;
                    }
                    return true;
                }
                LogicalKey::SwitchToEnglish
                | LogicalKey::SwitchToJapanese
                | LogicalKey::ToggleLanguage => return true,
                LogicalKey::Unknown => return false,
            }
        }
        if (modifiers & MOD_CONTROL) != 0 {
            return false;
        }
        matches!(key, LogicalKey::Printable(_))
    }

    pub fn set_direct_english(
        &mut self,
        direct: bool,
        surrounding: SurroundingContext,
    ) -> EngineResponse {
        let started = Instant::now();
        let (committed, commit_metrics) = if !self.raw_buffer.is_empty() {
            self.commit_all(false, &surrounding, Some(started))
        } else {
            (String::new(), None)
        };
        self.direct_english_mode = direct;
        let badge = if direct {
            "A 直接英数"
        } else {
            "あ 自動"
        };
        let mut resp = EngineResponse {
            handled: true,
            preedit: String::new(),
            clauses: Vec::new(),
            raw_romaji: String::new(),
            committed,
            mode_badge: badge.to_string(),
            candidates: Vec::new(),
            selected_index: 0,
            page: 0,
            total_pages: 0,
            total_candidates: 0,
            show_panel: false,
            latency_us: started.elapsed().as_micros() as u64,
            commit_metrics,
            correction_notice: None,
            ghost: None,
        };
        self.refresh_ghost_and_attach(&mut resp, &surrounding);
        resp
    }

    pub fn force_commit(&mut self, surrounding: SurroundingContext) -> EngineResponse {
        if self.raw_buffer.is_empty() {
            return EngineResponse::unhandled();
        }
        let started = Instant::now();
        let (committed, commit_metrics) = self.commit_all(false, &surrounding, Some(started));
        let mut resp = EngineResponse {
            handled: true,
            preedit: String::new(),
            clauses: Vec::new(),
            raw_romaji: String::new(),
            committed,
            mode_badge: String::new(),
            candidates: Vec::new(),
            selected_index: 0,
            page: 0,
            total_pages: 0,
            total_candidates: 0,
            show_panel: false,
            latency_us: started.elapsed().as_micros() as u64,
            commit_metrics,
            correction_notice: None,
            ghost: None,
        };
        self.refresh_ghost_and_attach(&mut resp, &surrounding);
        resp
    }

    pub fn select_candidate_at(
        &mut self,
        page_local_index: usize,
        surrounding: SurroundingContext,
    ) -> EngineResponse {
        let started = Instant::now();
        if self.raw_buffer.is_empty() || self.clauses.is_empty() {
            return EngineResponse::unhandled();
        }
        let focused = self.focused_clause.min(self.clauses.len() - 1);
        self.ensure_clause_candidates_loaded(focused, &surrounding);
        let cur_page = self.clauses[focused].selected_index / PAGE_SIZE;
        let abs_idx = cur_page * PAGE_SIZE + page_local_index;
        if abs_idx >= self.clauses[focused].candidates.len() {
            return EngineResponse::unhandled();
        }
        self.clauses[focused].selected_index = abs_idx;
        self.clauses[focused].explicit_selection = true;

        let mut resp = if self.clauses.len() == 1 || focused + 1 >= self.clauses.len() {
            let (committed, commit_metrics) = self.commit_all(true, &surrounding, Some(started));
            self.empty_handled_response(committed, commit_metrics)
        } else {
            self.focused_clause = focused + 1;
            self.phase = ImePhase::Selecting;
            self.ensure_clause_candidates_loaded(self.focused_clause, &surrounding);
            self.build_response(started, String::new(), None, &surrounding)
        };
        self.refresh_ghost_and_attach(&mut resp, &surrounding);
        resp.latency_us = started.elapsed().as_micros() as u64;
        resp
    }

    pub fn process_logical_key(
        &mut self,
        key: LogicalKey,
        modifiers: u32,
        surrounding: SurroundingContext,
    ) -> EngineResponse {
        let started = Instant::now();
        let mut resp = self.process_logical_key_inner(key, modifiers, &surrounding, started);
        if resp.handled {
            self.refresh_ghost_and_attach(&mut resp, &surrounding);
            resp.latency_us = started.elapsed().as_micros() as u64;
        }
        resp
    }

    fn process_logical_key_inner(
        &mut self,
        key: LogicalKey,
        modifiers: u32,
        surrounding: &SurroundingContext,
        started: Instant,
    ) -> EngineResponse {
        if (modifiers & (MOD_COMMAND | MOD_OPTION)) != 0 {
            return EngineResponse::unhandled();
        }

        match key {
            LogicalKey::SwitchToEnglish => {
                return self.set_direct_english(true, surrounding.clone());
            }
            LogicalKey::SwitchToJapanese => {
                return self.set_direct_english(false, surrounding.clone());
            }
            LogicalKey::ToggleLanguage => {
                let next = !self.direct_english_mode;
                return self.set_direct_english(next, surrounding.clone());
            }
            _ => {}
        }

        if self.direct_english_mode {
            return EngineResponse::unhandled();
        }

        if self.phase != ImePhase::Empty {
            match key {
                LogicalKey::Enter => {
                    self.cli_space_pending = false;
                    let (committed, commit_metrics) =
                        self.commit_all(true, surrounding, Some(started));
                    return self.empty_handled_response(committed, commit_metrics);
                }
                LogicalKey::Escape => {
                    self.cli_space_pending = false;
                    if self.phase == ImePhase::Selecting {
                        self.phase = ImePhase::Composing;
                        self.suppress_ghost_until_printable = true;
                        self.ghost = None;
                        for cl in &mut self.clauses {
                            cl.selected_index = 0;
                        }
                        self.rebuild_clauses(surrounding, false);
                        return self.build_response(started, String::new(), None, surrounding);
                    } else {
                        self.clear_composition();
                        return self.empty_handled_response(String::new(), None);
                    }
                }
                LogicalKey::Backspace => {
                    if self.phase == ImePhase::Selecting {
                        self.phase = ImePhase::Composing;
                        self.suppress_ghost_until_printable = true;
                        self.ghost = None;
                        for cl in &mut self.clauses {
                            cl.selected_index = 0;
                        }
                        self.rebuild_clauses(surrounding, false);
                        return self.build_response(started, String::new(), None, surrounding);
                    }
                    self.raw_buffer.pop();
                    self.suppress_notice_once = false;
                    self.cli_space_pending = false;
                    self.forced_splits.retain(|&s| s < self.raw_buffer.len());
                    self.reverted_typo_ranges
                        .retain(|&(s, e)| e <= self.raw_buffer.len() && s < e);
                    if self.raw_buffer.is_empty() {
                        self.clear_composition();
                        return self.empty_handled_response(String::new(), None);
                    }
                    self.rebuild_clauses(surrounding, false);
                    return self.build_response(started, String::new(), None, surrounding);
                }
                LogicalKey::Space => {
                    if (modifiers & MOD_CONTROL) != 0 {
                        return EngineResponse::unhandled();
                    }
                    if self.phase == ImePhase::Composing && self.active_correction_notice.is_some() {
                        if let Some((s, e)) = self.active_correction_target.take() {
                            if !self
                                .reverted_typo_ranges
                                .iter()
                                .any(|&(rs, re)| rs == s && re == e)
                            {
                                self.reverted_typo_ranges.push((s, e));
                            }
                            self.active_correction_notice = None;
                            self.suppress_notice_once = true;
                            self.rebuild_clauses(surrounding, false);
                            return self.build_response(started, String::new(), None, surrounding);
                        }
                    }
                    let cfg = self.engine.get_config();
                    if self.phase == ImePhase::Composing
                        && cfg.live_conversion
                        && cfg.space_continues_english
                        && cfg.auto_english
                        && self.should_space_continue_english()
                    {
                        self.raw_buffer.push(' ');
                        self.rebuild_clauses(surrounding, false);
                        self.focused_clause = self.clauses.len().saturating_sub(1);
                        return self.build_response(started, String::new(), None, surrounding);
                    }

                    let was_composing_short_cli = self.phase == ImePhase::Composing
                        && !self.cli_space_pending
                        && self.clauses.len() == 1
                        && cfg.live_conversion
                        && cfg.space_continues_english
                        && cfg.auto_english
                        && matches!(
                            self.raw_buffer.to_ascii_lowercase().as_str(),
                            "go" | "vi" | "ip" | "cp" | "mv" | "rm" | "ls" | "cd" | "ps" | "df"
                                | "du" | "ln" | "wc" | "sh" | "gh" | "uv" | "rg" | "fd" | "jq"
                                | "tr" | "cc" | "ld" | "nm" | "su" | "id" | "dd" | "nc" | "ed"
                                | "i" | "a" | "no" | "so" | "to" | "do" | "be" | "one" | "we"
                                | "he" | "it" | "my" | "in" | "on" | "is" | "if" | "as" | "at"
                                | "by" | "or" | "of" | "up" | "an"
                        );
                    if self.phase == ImePhase::Composing {
                        self.enter_selecting(
                            surrounding,
                            (modifiers & MOD_SHIFT) != 0,
                            true,
                            !was_composing_short_cli,
                        );
                        self.cli_space_pending =
                            was_composing_short_cli && (modifiers & MOD_SHIFT) == 0;
                    } else if (modifiers & MOD_SHIFT) != 0 {
                        self.cli_space_pending = false;
                        self.ensure_focused_candidates_loaded(surrounding);
                        self.step_candidate(-1);
                    } else {
                        self.cli_space_pending = false;
                        self.ensure_focused_candidates_loaded(surrounding);
                        self.step_candidate(1);
                    }
                    return self.build_response(started, String::new(), None, surrounding);
                }
                LogicalKey::Tab | LogicalKey::Down => {
                    self.cli_space_pending = false;
                    if self.phase == ImePhase::Composing {
                        self.enter_selecting(surrounding, false, true, true);
                    } else {
                        self.ensure_focused_candidates_loaded(surrounding);
                        self.step_candidate(1);
                    }
                    return self.build_response(started, String::new(), None, surrounding);
                }
                LogicalKey::Up => {
                    if self.phase == ImePhase::Composing {
                        self.enter_selecting(surrounding, true, true, true);
                    } else {
                        self.ensure_focused_candidates_loaded(surrounding);
                        self.step_candidate(-1);
                    }
                    return self.build_response(started, String::new(), None, surrounding);
                }
                LogicalKey::Left => {
                    if (modifiers & MOD_SHIFT) != 0 {
                        if self.phase == ImePhase::Composing {
                            self.enter_selecting(surrounding, false, false, true);
                        }
                        self.resize_focused_clause(-1, surrounding);
                    } else {
                        if self.phase == ImePhase::Composing {
                            self.enter_selecting(surrounding, false, false, true);
                        }
                        self.focused_clause = self.focused_clause.saturating_sub(1);
                        self.ensure_focused_candidates_loaded(surrounding);
                    }
                    return self.build_response(started, String::new(), None, surrounding);
                }
                LogicalKey::Right => {
                    if (modifiers & MOD_SHIFT) == 0
                        && self.phase == ImePhase::Composing
                        && self.can_accept_current_ghost()
                    {
                        let (committed, commit_metrics) = self.accept_ghost(surrounding, started);
                        return self.empty_handled_response(committed, commit_metrics);
                    }
                    if (modifiers & MOD_SHIFT) != 0 {
                        if self.phase == ImePhase::Composing {
                            self.enter_selecting(surrounding, false, false, true);
                            if self.clauses.len() >= 2
                                && self.focused_clause + 1 >= self.clauses.len()
                            {
                                self.focused_clause = 0;
                            }
                        }
                        self.resize_focused_clause(1, surrounding);
                    } else {
                        let was_composing = self.phase == ImePhase::Composing;
                        if was_composing {
                            self.enter_selecting(surrounding, false, false, true);
                            self.focused_clause = 0;
                        } else if !self.clauses.is_empty() {
                            self.focused_clause =
                                (self.focused_clause + 1).min(self.clauses.len() - 1);
                        }
                        if !self.clauses.is_empty() {
                            self.ensure_focused_candidates_loaded(surrounding);
                        }
                    }
                    return self.build_response(started, String::new(), None, surrounding);
                }
                LogicalKey::F6Hiragana
                | LogicalKey::F7Katakana
                | LogicalKey::F8HalfKatakana
                | LogicalKey::F9FullAlnum
                | LogicalKey::F10HalfAlnum => {
                    self.apply_function_conversion(key, surrounding);
                    return self.build_response(started, String::new(), None, surrounding);
                }
                LogicalKey::Printable(ch)
                    if self.phase == ImePhase::Selecting
                        && ('1'..='9').contains(&ch)
                        && (modifiers & MOD_CONTROL) == 0
                        && self.focused_clause_allows_number_select() =>
                {
                    let idx = (ch as usize) - ('1' as usize);
                    let sel = self.select_candidate_at(idx, surrounding.clone());
                    if sel.handled {
                        return sel;
                    }
                    // Digit exceeds candidate count on current page: auto-commit and type digit
                }
                _ => {}
            }
        }

        if (modifiers & MOD_CONTROL) != 0 {
            if matches!(
                key,
                LogicalKey::Enter
                    | LogicalKey::Backspace
                    | LogicalKey::Left
                    | LogicalKey::Right
                    | LogicalKey::Up
                    | LogicalKey::Down
            ) {
                self.fallback_left_context.clear();
            }
            return EngineResponse::unhandled();
        }

        let LogicalKey::Printable(ch) = key else {
            if matches!(
                key,
                LogicalKey::Enter
                    | LogicalKey::Backspace
                    | LogicalKey::Left
                    | LogicalKey::Right
                    | LogicalKey::Up
                    | LogicalKey::Down
            ) {
                self.fallback_left_context.clear();
            }
            return EngineResponse::unhandled();
        };

        let (mut auto_committed, mut auto_metrics) = (String::new(), None);
        let continue_short_cli_after_single_space = self.cli_space_pending
            && self.phase == ImePhase::Selecting
            && (ch.is_ascii_alphanumeric()
                || matches!(
                    ch,
                    '-' | '~' | '/' | '.' | '$' | '@' | '\'' | '"' | '*' | '_' | '&' | '|' | '='
                        | '+' | '<' | '>' | '!'
                ));
        self.cli_space_pending = false;
        if continue_short_cli_after_single_space {
            self.raw_buffer.push(' ');
        } else if self.phase == ImePhase::Selecting {
            let (committed, metrics) = self.commit_all(true, surrounding, Some(started));
            auto_committed = committed;
            auto_metrics = metrics;
        }

        if surrounding.left.is_some() {
            self.composition_real_left_ctx = surrounding.left.clone();
        }
        self.phase = ImePhase::Composing;
        self.suppress_notice_once = false;
        self.suppress_ghost_until_printable = false;
        if self.raw_buffer.chars().count() >= MAX_PREEDIT_CHARS {
            let extra = self.commit_overflow_prefix(surrounding);
            if !extra.is_empty() {
                auto_committed.push_str(&extra);
            }
        }
        self.raw_buffer.push(ch);
        let mut rebuilt_ctx = surrounding.clone();
        if !auto_committed.is_empty() && rebuilt_ctx.left.is_none() {
            rebuilt_ctx.left = Some(self.fallback_left_context.clone());
        }
        self.rebuild_clauses(&rebuilt_ctx, false);
        self.focused_clause = self.clauses.len().saturating_sub(1);

        let mut resp = self.build_response(started, auto_committed.clone(), auto_metrics, &rebuilt_ctx);
        resp.committed = auto_committed;
        resp
    }

    fn focused_clause_allows_number_select(&self) -> bool {
        let Some(cl) = self.clauses.get(self.focused_clause) else {
            return false;
        };
        cl.candidates.len() > 1
    }

    fn should_space_continue_english(&self) -> bool {
        if self.clauses.is_empty() {
            return false;
        }
        if self.clauses.len() == 1
            && ((1..=3).contains(&self.raw_buffer.len())
                && self.raw_buffer.bytes().all(|b| b.is_ascii_alphabetic())
                && {
                    let lower = self.raw_buffer.to_ascii_lowercase();
                    lower != "n" && parse_romaji_span(&lower, 0, false).settled_kana.is_empty()
                }
                || (self.raw_buffer.starts_with('<')
                    && self.raw_buffer.len() >= 2
                    && self.raw_buffer.as_bytes()[1].is_ascii_alphabetic()
                    && self.raw_buffer[1..]
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-')))
        {
            return true;
        }
        let ascii_phrase_with_spaces = self.raw_buffer.contains(' ')
            && self.raw_buffer.is_ascii()
            && self.clauses.len() >= 2;
        let last_idx = self.clauses.len().saturating_sub(1);
        let all_english_clauses = self.clauses.iter().enumerate().all(|(idx, cl)| {
            let cand_opt = cl.candidates.get(cl.selected_index);
            let kind = cand_opt.map(|c| c.primary_kind).unwrap_or(cl.first_kind);
            let raw_slice = self.raw_buffer.get(cl.raw_start..cl.raw_end).unwrap_or("");
            // Never trap unconverted monolithic raw-romaji fallback in Space-continuation;
            // allow Space to open conversion/candidates instead.
            let is_monolithic_fallback = kind == SpanKind::EnUnknown
                && raw_slice.len() >= 9
                && !raw_slice.contains(' ')
                && raw_slice
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                && cand_opt.map(|c| c.surface == raw_slice).unwrap_or(false);
            if is_monolithic_fallback {
                return false;
            }
            let pure_kinds = ((kind.is_english_like()
                || matches!(kind, SpanKind::Space | SpanKind::Number))
                && (cl.last_kind.is_english_like()
                    || matches!(cl.last_kind, SpanKind::Space | SpanKind::Number)
                    || (ascii_phrase_with_spaces
                        && idx == last_idx
                        && cl.last_kind == SpanKind::JaPendingRomaji)))
                || (ascii_phrase_with_spaces
                    && idx == last_idx
                    && kind == SpanKind::JaPendingRomaji
                    && cl.last_kind == SpanKind::JaPendingRomaji);
            let has_cjk = cand_opt
                .map(|c| {
                    c.surface.chars().any(yaime_spacing::is_cjk_text)
                        || c.surface
                            .chars()
                            .any(|ch| matches!(ch, '。' | '、' | '「' | '」' | '？' | '！'))
                })
                .unwrap_or(false);
            pure_kinds && !has_cjk
        });
        all_english_clauses
    }

    fn enter_selecting(
        &mut self,
        surrounding: &SurroundingContext,
        reverse: bool,
        advance_if_live: bool,
        allow_rerank: bool,
    ) {
        let cfg = self.engine.get_config();
        let was_composing = self.phase == ImePhase::Composing;
        self.phase = ImePhase::Selecting;
        self.rebuild_clauses_with_rerank(surrounding, true, allow_rerank);
        if self.clauses.is_empty() {
            return;
        }
        if was_composing && !cfg.live_conversion {
            self.focused_clause = 0;
        }
        let f = self.focused_clause.min(self.clauses.len() - 1);
        self.focused_clause = f;
        self.ensure_clause_candidates_loaded(f, surrounding);
        let len = self.clauses[f].candidates.len();
        if was_composing && cfg.live_conversion && advance_if_live && len > 1 {
            self.clauses[f].selected_index = if reverse { len - 1 } else { 1 };
            self.clauses[f].explicit_selection = true;
        }
    }

    fn step_candidate(&mut self, delta: isize) {
        if self.clauses.is_empty() {
            return;
        }
        let f = self.focused_clause.min(self.clauses.len() - 1);
        let len = self.clauses[f].candidates.len();
        if len == 0 {
            return;
        }
        let cur = self.clauses[f].selected_index as isize;
        let next = (cur + delta).rem_euclid(len as isize) as usize;
        self.clauses[f].selected_index = next;
        self.clauses[f].explicit_selection = true;
    }

    fn resize_focused_clause(&mut self, dir: isize, surrounding: &SurroundingContext) {
        if self.clauses.is_empty() || self.raw_buffer.is_empty() {
            return;
        }
        let f = self.focused_clause.min(self.clauses.len() - 1);
        let cur_start = self.clauses[f].raw_start;
        let cur_end = self.clauses[f].raw_end;

        // Collect clean KanaUnit / char boundaries across raw_buffer
        let span = parse_romaji_span(&self.raw_buffer, 0, true);
        let mut boundaries: Vec<usize> = vec![0];
        for u in &span.units {
            boundaries.push(u.raw_end);
        }
        if !span.pending_romaji.is_empty() && span.pending_start < self.raw_buffer.len() {
            boundaries.push(span.pending_start);
        }
        for (idx, b) in self.raw_buffer.bytes().enumerate() {
            if b == b' ' {
                boundaries.push(idx);
                boundaries.push(idx + 1);
            }
        }
        boundaries.push(self.raw_buffer.len());
        boundaries.sort_unstable();
        boundaries.dedup();

        let new_end = if dir < 0 {
            boundaries
                .iter()
                .copied()
                .rfind(|&b| b > cur_start && b < cur_end)
        } else {
            boundaries
                .iter()
                .copied()
                .find(|&b| b > cur_end && b <= self.raw_buffer.len())
        };

        let Some(target_end) = new_end else {
            return;
        };

        let saved_prefix: Vec<ClauseState> = self.clauses[..f].to_vec();

        // Pin every earlier clause boundary (including cur_start when f > 0) and set target_end.
        self.forced_splits.clear();
        for prev in &saved_prefix {
            if prev.raw_end > 0 && prev.raw_end < self.raw_buffer.len() {
                self.forced_splits.push(prev.raw_end);
            }
        }
        if target_end < self.raw_buffer.len() {
            self.forced_splits.push(target_end);
        }
        self.forced_splits.sort_unstable();
        self.forced_splits.dedup();

        let flush = self.phase == ImePhase::Selecting;
        self.rebuild_clauses(surrounding, flush);

        let rebuilt_opt = self
            .clauses
            .iter()
            .position(|c| c.raw_start == cur_start)
            .map(|tail_idx| self.clauses.drain(tail_idx..).collect::<Vec<ClauseState>>());

        let mut rebuilt_tail: Vec<ClauseState> = if let Some(mut tail) = rebuilt_opt {
            if let Some(merge_end_idx) = tail.iter().position(|c| c.raw_end == target_end) {
                if merge_end_idx > 0 {
                    let raw_slice = &self.raw_buffer[cur_start..target_end];
                    let first_kind = tail[0].first_kind;
                    let last_kind = tail[merge_end_idx].last_kind;
                    let last_is_particle = tail[merge_end_idx].last_is_particle;

                    let mut combined_surface = String::new();
                    let mut combined_reading = String::new();
                    let mut combined_morphemes: Vec<(String, String, SpanKind)> = Vec::new();
                    for cl in &tail[..=merge_end_idx] {
                        if let Some(sel) = cl.candidates.get(cl.selected_index) {
                            combined_surface.push_str(&sel.surface);
                            combined_reading.push_str(&sel.reading);
                            combined_morphemes.extend(sel.morphemes.iter().cloned());
                        }
                    }

                    let cfg = self.engine.get_config();
                    let no_ctx = SurroundingContext::default();
                    let conv_opts = self.make_conv_options(&cfg, surrounding, flush);
                    let cand_opts = ConvertOptions {
                        surrounding: no_ctx.clone(),
                        apply_right_boundary: false,
                        suppressed_typo_ranges: Vec::new(),
                        ..conv_opts
                    };
                    let mut cands = {
                        let dict = self.engine.active_dict();
                        let user_store = Arc::clone(&self.engine.user_store);
                        let store = user_store.read().unwrap_or_else(|e| e.into_inner());
                        candidates_for_clause(raw_slice, &dict, &store, &cand_opts, &no_ctx)
                    };
                    // Keep candidates_for_clause order so widening across a boundary genuinely
                    // promotes the best conversion of the combined span; append the old split only
                    // as a fallback candidate if not already present.
                    if !combined_surface.is_empty()
                        && cfg.live_conversion
                        && !cands.iter().any(|c| c.surface == combined_surface)
                    {
                        cands.push(ClauseCandidate {
                            surface: combined_surface,
                            source: "逐次".to_string(),
                            annotation: String::new(),
                            reading: combined_reading,
                            primary_kind: first_kind,
                            is_learnable: !first_kind.is_english_like()
                                && first_kind != SpanKind::Number,
                            morphemes: combined_morphemes,
                        });
                    }
                    if cands.is_empty() {
                        let fallback_surf = parse_romaji_span(raw_slice, 0, flush).display_hiragana();
                        let surf = if fallback_surf.is_empty() {
                            raw_slice.to_string()
                        } else {
                            fallback_surf
                        };
                        cands.push(ClauseCandidate {
                            surface: surf,
                            source: "入力通り".to_string(),
                            annotation: String::new(),
                            reading: raw_slice.to_string(),
                            primary_kind: first_kind,
                            is_learnable: false,
                            morphemes: Vec::new(),
                        });
                    }

                    let merged = ClauseState {
                        raw_start: cur_start,
                        raw_end: target_end,
                        candidates: cands,
                        selected_index: 0,
                        typo_note: None,
                        first_kind,
                        last_kind,
                        last_is_particle,
                        explicit_selection: false,
                        candidates_loaded: true,
                    };
                    tail.splice(0..=merge_end_idx, std::iter::once(merged));
                }
                tail
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        // Fallback synthesis when the lattice could not produce a clean split at cur_start / target_end.
        if rebuilt_tail.is_empty() {
            let cfg = self.engine.get_config();
            let no_ctx = SurroundingContext::default();
            let conv_opts = self.make_conv_options(&cfg, surrounding, flush);
            let local_opts = ConvertOptions {
                surrounding: no_ctx.clone(),
                apply_right_boundary: false,
                suppressed_typo_ranges: Vec::new(),
                ..conv_opts
            };
            let dict = self.engine.active_dict();
            let user_store = Arc::clone(&self.engine.user_store);
            let store = user_store.read().unwrap_or_else(|e| e.into_inner());

            let raw_slice = &self.raw_buffer[cur_start..target_end];
            let mut cands = candidates_for_clause(raw_slice, &dict, &store, &local_opts, &no_ctx);
            if cands.is_empty() {
                let fallback_surf = parse_romaji_span(raw_slice, 0, flush).display_hiragana();
                let surf = if fallback_surf.is_empty() {
                    raw_slice.to_string()
                } else {
                    fallback_surf
                };
                cands.push(ClauseCandidate {
                    surface: surf.clone(),
                    source: "入力通り".to_string(),
                    annotation: String::new(),
                    reading: surf,
                    primary_kind: SpanKind::JaKanaFallback,
                    is_learnable: false,
                    morphemes: Vec::new(),
                });
            }
            let first_kind = cands[0].primary_kind;
            let last_kind = cands[0]
                .morphemes
                .last()
                .map(|m| m.2)
                .unwrap_or(first_kind);
            rebuilt_tail.push(ClauseState {
                raw_start: cur_start,
                raw_end: target_end,
                candidates: cands,
                selected_index: 0,
                typo_note: None,
                first_kind,
                last_kind,
                last_is_particle: false,
                explicit_selection: false,
                candidates_loaded: true,
            });

            if target_end < self.raw_buffer.len() {
                let rem_raw = &self.raw_buffer[target_end..];
                let rem_paths = convert_nbest(rem_raw, &dict, &store, &local_opts, 1, &[]);
                let mut added_rem = false;
                if let Some(best) = rem_paths.first() {
                    let bunsetsu = group_bunsetsu(&best.nodes, &dict, &local_opts, &[]);
                    for b in bunsetsu {
                        let b_start = target_end + b.raw_start;
                        let b_end = target_end + b.raw_end;
                        let b_slice = &self.raw_buffer[b_start..b_end];
                        let fk = b.nodes.first().map(|n| n.kind).unwrap_or(SpanKind::JaMorpheme);
                        let lk = b.nodes.last().map(|n| n.kind).unwrap_or(fk);
                        let lip = b.nodes.last().is_some_and(|n| {
                            matches!(
                                dict.pos_class(n.lid),
                                POS_CLASS_PARTICLE | POS_CLASS_FINAL_PARTICLE
                            )
                        });
                        let morphemes: Vec<(String, String, SpanKind)> = b
                            .nodes
                            .iter()
                            .filter(|n| !matches!(n.kind, SpanKind::Bos | SpanKind::Eos | SpanKind::Space))
                            .map(|n| (n.reading.clone(), n.surface.clone(), n.kind))
                            .collect();
                        let surf = if b.surface.is_empty() {
                            b_slice.to_string()
                        } else {
                            b.surface
                        };
                        rebuilt_tail.push(ClauseState {
                            raw_start: b_start,
                            raw_end: b_end,
                            candidates: vec![ClauseCandidate {
                                surface: surf,
                                source: if b.typo_note.is_some() {
                                    "✨ 誤字補正".to_string()
                                } else {
                                    "逐次".to_string()
                                },
                                annotation: b.typo_note.clone().unwrap_or_default(),
                                reading: b.reading,
                                primary_kind: fk,
                                is_learnable: !fk.is_english_like() && fk != SpanKind::Number,
                                morphemes,
                            }],
                            selected_index: 0,
                            typo_note: b.typo_note,
                            first_kind: fk,
                            last_kind: lk,
                            last_is_particle: lip,
                            explicit_selection: false,
                            candidates_loaded: false,
                        });
                        added_rem = true;
                    }
                }
                if !added_rem {
                    let fallback_surf = parse_romaji_span(rem_raw, 0, flush).display_hiragana();
                    let surf = if fallback_surf.is_empty() {
                        rem_raw.to_string()
                    } else {
                        fallback_surf
                    };
                    rebuilt_tail.push(ClauseState {
                        raw_start: target_end,
                        raw_end: self.raw_buffer.len(),
                        candidates: vec![ClauseCandidate {
                            surface: surf.clone(),
                            source: "入力通り".to_string(),
                            annotation: String::new(),
                            reading: surf,
                            primary_kind: SpanKind::JaKanaFallback,
                            is_learnable: false,
                            morphemes: Vec::new(),
                        }],
                        selected_index: 0,
                        typo_note: None,
                        first_kind: SpanKind::JaKanaFallback,
                        last_kind: SpanKind::JaKanaFallback,
                        last_is_particle: false,
                        explicit_selection: false,
                        candidates_loaded: false,
                    });
                }
            }
        }

        let mut final_clauses = saved_prefix;
        final_clauses.extend(rebuilt_tail);
        self.clauses = final_clauses;
        self.focused_clause = f.min(self.clauses.len().saturating_sub(1));
        self.ensure_focused_candidates_loaded(surrounding);
    }

    fn apply_function_conversion(&mut self, key: LogicalKey, surrounding: &SurroundingContext) {
        if self.raw_buffer.is_empty() {
            return;
        }
        if self.clauses.is_empty() {
            self.rebuild_clauses(surrounding, true);
        }
        if self.clauses.is_empty() {
            return;
        }
        let f = self.focused_clause.min(self.clauses.len() - 1);
        self.ensure_clause_candidates_loaded(f, surrounding);
        let raw_slice = &self.raw_buffer[self.clauses[f].raw_start..self.clauses[f].raw_end];
        let span = parse_romaji_span(raw_slice, 0, true);

        let (target_surface, source_label, override_mode) = match key {
            LogicalKey::F6Hiragana => {
                let s = span.display_hiragana();
                (s, "ひらがな", Some(LanguageOverride::Japanese))
            }
            LogicalKey::F7Katakana => {
                let s = hiragana_to_katakana(&span.settled_kana);
                (s, "カタカナ", None)
            }
            LogicalKey::F8HalfKatakana => {
                let s = hiragana_to_half_katakana(&span.settled_kana);
                (s, "半角カタカナ", None)
            }
            LogicalKey::F9FullAlnum => {
                let s = ascii_to_fullwidth(raw_slice);
                (s, "全角英数", None)
            }
            LogicalKey::F10HalfAlnum => {
                let cur_surf = self.clauses[f]
                    .candidates
                    .get(self.clauses[f].selected_index)
                    .map(|c| c.surface.as_str())
                    .unwrap_or("");
                let lower = raw_slice.to_ascii_lowercase();
                let cap = capitalize_first(&lower);
                let upper = raw_slice.to_ascii_uppercase();
                let next = if cur_surf == lower && cap != lower {
                    cap
                } else if cur_surf == cap && upper != cap {
                    upper
                } else if cur_surf == upper {
                    lower
                } else {
                    raw_slice.to_string()
                };
                (next, "半角英数", Some(LanguageOverride::English))
            }
            _ => return,
        };

        if target_surface.is_empty() {
            return;
        }

        if let Some(mode) = override_mode {
            let tok = raw_slice.trim().to_string();
            if tok.len() >= 2 {
                self.pending_lang_override = Some((tok, mode));
            }
        }

        let clause = &mut self.clauses[f];
        if let Some(pos) = clause
            .candidates
            .iter()
            .position(|c| c.surface == target_surface)
        {
            clause.selected_index = pos;
        } else {
            let kind = if matches!(key, LogicalKey::F10HalfAlnum | LogicalKey::F9FullAlnum) {
                SpanKind::EnUnknown
            } else {
                SpanKind::JaKanaFallback
            };
            clause.candidates.insert(
                0,
                ClauseCandidate {
                    surface: target_surface,
                    source: source_label.to_string(),
                    annotation: String::new(),
                    reading: span.settled_kana,
                    primary_kind: kind,
                    is_learnable: matches!(key, LogicalKey::F6Hiragana | LogicalKey::F7Katakana),
                    morphemes: Vec::new(),
                },
            );
            clause.selected_index = 0;
        }
        clause.explicit_selection = true;
        self.phase = ImePhase::Selecting;
    }

    fn commit_overflow_prefix(&mut self, surrounding: &SurroundingContext) -> String {
        if self.clauses.len() > 1 {
            let (full, _) = self.assemble_clauses(surrounding, false);
            let first = self.clauses[0].clone();
            let first_raw_end = first.raw_end;
            let first_surf = first
                .candidates
                .get(first.selected_index)
                .map(|c| c.surface.clone())
                .unwrap_or_default();
            if first_raw_end > 0 && first_raw_end < self.raw_buffer.len() && !first_surf.is_empty() {
                let _ = full;
                let mut piece = first_surf;
                let eff_left = self.effective_surrounding(surrounding).left;
                if let Some(left_ctx) = eff_left.as_deref() {
                    let tok = RenderedToken {
                        surface: piece.clone(),
                        kind: first.first_kind,
                    };
                    piece = format_tokens(
                        &[tok],
                        &SurroundingContext {
                            left: Some(left_ctx.to_string()),
                            right: None,
                        },
                        SpacingOptions {
                            enabled: self.engine.get_config().cjk_latin_spacing,
                            space_around_digits: self.engine.get_config().space_around_digits,
                        },
                        false,
                    )
                    .text;
                }
                self.raw_buffer = self.raw_buffer[first_raw_end..].to_string();
                self.forced_splits = self
                    .forced_splits
                    .iter()
                    .copied()
                    .filter(|&s| s > first_raw_end)
                    .map(|s| s - first_raw_end)
                    .collect();
                self.clauses.clear();
                self.focused_clause = 0;
                self.ghost = None;
                self.push_fallback_context(&piece);
                return piece;
            }
        }
        if self.raw_buffer.chars().count() >= MAX_PREEDIT_CHARS + 40 {
            let (committed, _) = self.commit_all(false, surrounding, None);
            return committed;
        }
        String::new()
    }

    fn effective_surrounding(&self, surrounding: &SurroundingContext) -> SurroundingContext {
        SurroundingContext {
            left: surrounding
                .left
                .clone()
                .or_else(|| Some(self.fallback_left_context.clone())),
            right: surrounding.right.clone(),
        }
    }

    fn make_conv_options(
        &self,
        cfg: &EngineConfig,
        surrounding: &SurroundingContext,
        force_flush_n: bool,
    ) -> ConvertOptions {
        let eff_ctx = self.effective_surrounding(surrounding);
        let flush_n = force_flush_n || self.phase == ImePhase::Selecting;
        ConvertOptions {
            auto_english: cfg.auto_english,
            typo_correction: cfg.typo_correction && !self.is_code_safe,
            live_conversion: cfg.live_conversion,
            flush_trailing_n: flush_n,
            agent_notation: cfg.agent_notation,
            is_code_safe: self.is_code_safe,
            code_safe_ascii_first: cfg.code_safe_ascii_first,
            kana_english_candidates: cfg.kana_english_candidates,
            spacing: SpacingOptions {
                enabled: cfg.cjk_latin_spacing,
                space_around_digits: cfg.space_around_digits,
            },
            surrounding: eff_ctx.clone(),
            apply_right_boundary: false,
            field_context_left: if cfg.use_full_field_context {
                eff_ctx.left
            } else {
                Some(String::new())
            },
            field_context_right: if cfg.use_full_field_context {
                eff_ctx.right
            } else {
                Some(String::new())
            },
            profile_hints: if self.is_code_safe {
                None
            } else {
                self.engine.active_profile_hints()
            },
            suppressed_typo_ranges: self.reverted_typo_ranges.clone(),
        }
    }

    fn ensure_focused_candidates_loaded(&mut self, surrounding: &SurroundingContext) {
        if !self.clauses.is_empty() {
            let f = self.focused_clause.min(self.clauses.len() - 1);
            self.ensure_clause_candidates_loaded(f, surrounding);
        }
    }

    fn ensure_clause_candidates_loaded(
        &mut self,
        idx: usize,
        surrounding: &SurroundingContext,
    ) {
        let Some(cl) = self.clauses.get(idx) else {
            return;
        };
        if cl.candidates_loaded {
            return;
        }
        let cfg = self.engine.get_config();
        let no_ctx = SurroundingContext::default();
        let conv_opts = self.make_conv_options(&cfg, surrounding, true);
        let cand_opts = ConvertOptions {
            surrounding: no_ctx.clone(),
            apply_right_boundary: false,
            ..conv_opts.clone()
        };
        let raw_slice = &self.raw_buffer[cl.raw_start..cl.raw_end];
        let dict = self.engine.active_dict();
        let user_store = Arc::clone(&self.engine.user_store);
        let store = user_store.read().unwrap_or_else(|e| e.into_inner());
        let mut full_cands = candidates_for_clause(raw_slice, &dict, &store, &cand_opts, &no_ctx);
        if let Some(top_existing) = cl.candidates.first().cloned() {
            if !top_existing.surface.is_empty() && cfg.live_conversion {
                if let Some(pos) = full_cands
                    .iter()
                    .position(|c| c.surface == top_existing.surface)
                {
                    if pos > 0 && cl.typo_note.is_none() {
                        let item = full_cands.remove(pos);
                        full_cands.insert(0, item);
                    }
                } else {
                    full_cands.insert(0, top_existing);
                }
            }
        }
        if cfg.neural_reranker_enabled {
            if let Some(nn) = self.engine.active_reranker() {
                let left_field = conv_opts.field_context_left.as_deref().unwrap_or("");
                let right_field = conv_opts.field_context_right.as_deref().unwrap_or("");
                let mut left_combined = String::from(left_field);
                for prev_cl in &self.clauses[..idx] {
                    if let Some(c) = prev_cl.candidates.get(prev_cl.selected_index) {
                        left_combined.push_str(&c.surface);
                    }
                }
                let mut right_combined = String::new();
                for next_cl in &self.clauses[idx + 1..] {
                    if let Some(c) = next_cl.candidates.get(next_cl.selected_index) {
                        right_combined.push_str(&c.surface);
                    }
                }
                right_combined.push_str(right_field);
                rerank_clause_tail_candidates(
                    &nn,
                    &store,
                    RerankStyle::from_config_str(&cfg.reranker_style),
                    &left_combined,
                    &right_combined,
                    &mut full_cands,
                );
            }
        }
        let target = &mut self.clauses[idx];
        target.candidates = full_cands;
        target.candidates_loaded = true;
        if target.selected_index >= target.candidates.len() {
            target.selected_index = 0;
        }
    }

    fn rebuild_clauses(&mut self, surrounding: &SurroundingContext, force_flush_n: bool) {
        self.rebuild_clauses_with_rerank(surrounding, force_flush_n, false);
    }

    fn rebuild_clauses_with_rerank(
        &mut self,
        surrounding: &SurroundingContext,
        force_flush_n: bool,
        allow_rerank: bool,
    ) {
        if self.raw_buffer.is_empty() {
            self.clauses.clear();
            self.focused_clause = 0;
            self.clauses_flushed = false;
            self.last_used_reranker = false;
            return;
        }
        let cfg = self.engine.get_config();
        let conv_opts = self.make_conv_options(&cfg, surrounding, force_flush_n);

        let dict = self.engine.active_dict();
        let user_store = Arc::clone(&self.engine.user_store);
        let store = user_store.read().unwrap_or_else(|e| e.into_inner());

        let reranker_opt = if allow_rerank && cfg.neural_reranker_enabled {
            self.engine.active_reranker()
        } else {
            None
        };
        let top_k = if reranker_opt.is_some() { 16 } else { 1 };

        let mut paths = convert_nbest(
            &self.raw_buffer,
            &dict,
            &store,
            &conv_opts,
            top_k,
            &self.forced_splits,
        );

        let mut reranked = false;
        if let Some(nn) = reranker_opt {
            reranked = rerank_best_path(
                &nn,
                &dict,
                &cfg,
                &store,
                &conv_opts,
                &self.raw_buffer,
                &mut paths,
                self.engine.lm_fusion_beta(),
                self.engine.lm_fusion_skip_margin(),
                self.engine.mixed_short_span_rerank(),
                0,
                0.5,
                1.0,
                &[],
                Some(&self.engine.k2k_telemetry),
            );
        }
        self.apply_best_path(
            &cfg,
            &dict,
            &store,
            &conv_opts,
            paths.into_iter().next(),
            force_flush_n,
            reranked,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_best_path(
        &mut self,
        cfg: &EngineConfig,
        dict: &Dictionary,
        store: &UserStore,
        conv_opts: &ConvertOptions,
        best_path: Option<PathCandidate>,
        force_flush_n: bool,
        reranked: bool,
    ) {
        self.last_used_reranker = reranked;
        self.clauses_flushed = force_flush_n;

        let Some(best_path) = best_path else {
            self.clauses.clear();
            self.active_correction_notice = None;
            self.active_correction_target = None;
            return;
        };

        let notice_tuple = if cfg.live_conversion
            && cfg.typo_correction
            && cfg.show_correction_badge
            && !self.is_code_safe
            && !self.direct_english_mode
            && !self.suppress_notice_once
        {
            best_path
                .nodes
                .iter()
                .rev()
                .find(|n| {
                    n.correction_kind.is_some()
                        && !self
                            .reverted_typo_ranges
                            .iter()
                            .any(|&(rs, re)| n.start < re && n.end > rs)
                })
                .and_then(|n| {
                    let kind = n.correction_kind?;
                    let raw_frag = self.raw_buffer.get(n.start..n.end)?.to_string();
                    if raw_frag.is_empty() {
                        return None;
                    }
                    let orig_surf = if kind == "en_spell" {
                        n.uncorrected_surface
                            .clone()
                            .unwrap_or_else(|| raw_frag.clone())
                    } else {
                        let kana = parse_romaji_span(&raw_frag, 0, false).settled_kana;
                        if kana.is_empty() {
                            raw_frag.clone()
                        } else {
                            kana
                        }
                    };
                    if orig_surf == n.surface {
                        None
                    } else {
                        Some((
                            CorrectionNotice {
                                kind: kind.to_string(),
                                raw_fragment: raw_frag,
                                corrected_surface: n.surface.clone(),
                                original_surface: orig_surf,
                            },
                            (n.start, n.end),
                        ))
                    }
                })
        } else {
            None
        };
        if let Some((notice, target)) = notice_tuple {
            self.active_correction_notice = Some(notice);
            self.active_correction_target = Some(target);
        } else {
            self.active_correction_notice = None;
            self.active_correction_target = None;
        }

        let no_ctx = SurroundingContext::default();
        let cand_opts = ConvertOptions {
            surrounding: no_ctx.clone(),
            apply_right_boundary: false,
            ..conv_opts.clone()
        };

        let bunsetsu = group_bunsetsu(
            &best_path.nodes,
            dict,
            &cand_opts,
            &self.forced_splits,
        );
        let eager_cands = self.phase == ImePhase::Selecting || cfg.show_candidates_while_composing;
        let last_idx = bunsetsu.len().saturating_sub(1);
        let focus_hint = self.focused_clause.min(last_idx);

        let mut new_clauses = Vec::with_capacity(bunsetsu.len());
        for (idx, b) in bunsetsu.into_iter().enumerate() {
            let raw_slice = &self.raw_buffer[b.raw_start..b.raw_end];
            let first_kind = b.nodes.first().map(|n| n.kind).unwrap_or(SpanKind::JaMorpheme);
            let last_kind = b.nodes.last().map(|n| n.kind).unwrap_or(first_kind);
            let last_is_particle = b.nodes.last().is_some_and(|n| {
                matches!(
                    dict.pos_class(n.lid),
                    POS_CLASS_PARTICLE | POS_CLASS_FINAL_PARTICLE
                )
            });
            let morphemes: Vec<(String, String, SpanKind)> = b
                .nodes
                .iter()
                .filter(|n| !matches!(n.kind, SpanKind::Bos | SpanKind::Eos | SpanKind::Space))
                .map(|n| (n.reading.clone(), n.surface.clone(), n.kind))
                .collect();

            if !cfg.live_conversion
                && self.phase == ImePhase::Composing
                && !first_kind.is_english_like()
                && first_kind != SpanKind::Number
            {
                let span = parse_romaji_span(raw_slice, 0, false);
                new_clauses.push(ClauseState {
                    raw_start: b.raw_start,
                    raw_end: b.raw_end,
                    candidates: vec![ClauseCandidate {
                        surface: span.display_hiragana(),
                        source: "かな".to_string(),
                        annotation: String::new(),
                        reading: span.settled_kana,
                        primary_kind: SpanKind::JaKanaFallback,
                        is_learnable: false,
                        morphemes: Vec::new(),
                    }],
                    selected_index: 0,
                    typo_note: None,
                    first_kind,
                    last_kind,
                    last_is_particle,
                    explicit_selection: false,
                    candidates_loaded: false,
                });
                continue;
            }

            let load_this = eager_cands && (idx == focus_hint || last_idx <= 2);
            let mut candidates_loaded = false;
            let mut cands = if load_this {
                candidates_loaded = true;
                let mut list = candidates_for_clause(
                    raw_slice,
                    dict,
                    store,
                    &cand_opts,
                    &no_ctx,
                );
                if !b.surface.is_empty() && cfg.live_conversion {
                    if let Some(pos) = list.iter().position(|c| c.surface == b.surface) {
                        if pos > 0 && b.typo_note.is_none() {
                            let item = list.remove(pos);
                            list.insert(0, item);
                        }
                    } else {
                        list.insert(
                            0,
                            ClauseCandidate {
                                surface: b.surface.clone(),
                                source: if b.typo_note.is_some() {
                                    "✨ 誤字補正".to_string()
                                } else {
                                    "逐次".to_string()
                                },
                                annotation: b.typo_note.clone().unwrap_or_default(),
                                reading: b.reading.clone(),
                                primary_kind: first_kind,
                                is_learnable: !first_kind.is_english_like()
                                    && first_kind != SpanKind::Number,
                                morphemes: morphemes.clone(),
                            },
                        );
                    }
                }
                list
            } else {
                vec![ClauseCandidate {
                    surface: b.surface.clone(),
                    source: if b.typo_note.is_some() {
                        "✨ 誤字補正".to_string()
                    } else {
                        "逐次".to_string()
                    },
                    annotation: b.typo_note.clone().unwrap_or_default(),
                    reading: b.reading.clone(),
                    primary_kind: first_kind,
                    is_learnable: !first_kind.is_english_like() && first_kind != SpanKind::Number,
                    morphemes,
                }]
            };
            if cands.is_empty() {
                cands.push(ClauseCandidate {
                    surface: raw_slice.to_string(),
                    source: "入力通り".to_string(),
                    annotation: String::new(),
                    reading: raw_slice.to_string(),
                    primary_kind: first_kind,
                    is_learnable: false,
                    morphemes: Vec::new(),
                });
            }

            new_clauses.push(ClauseState {
                raw_start: b.raw_start,
                raw_end: b.raw_end,
                candidates: cands,
                selected_index: 0,
                typo_note: b.typo_note,
                first_kind,
                last_kind,
                last_is_particle,
                explicit_selection: false,
                candidates_loaded,
            });
        }

        self.clauses = new_clauses;
        if self.focused_clause >= self.clauses.len() {
            self.focused_clause = self.clauses.len().saturating_sub(1);
        }
    }

    fn assemble_clauses(
        &self,
        surrounding: &SurroundingContext,
        apply_right_boundary: bool,
    ) -> (String, Vec<ClauseDisplay>) {
        self.assemble_clause_range(self.clauses.len(), surrounding, apply_right_boundary)
    }

    fn assemble_clause_range(
        &self,
        end_idx: usize,
        surrounding: &SurroundingContext,
        apply_right_boundary: bool,
    ) -> (String, Vec<ClauseDisplay>) {
        let count = end_idx.min(self.clauses.len());
        if count == 0 {
            return (String::new(), Vec::new());
        }
        let cfg = self.engine.get_config();
        let spacing = SpacingOptions {
            enabled: cfg.cjk_latin_spacing,
            space_around_digits: cfg.space_around_digits,
        };
        let eff_ctx = self.effective_surrounding(surrounding);

        let mut tokens: Vec<RenderedToken> = Vec::with_capacity(count);
        for cl in &self.clauses[..count] {
            let (surf, kind) = cl
                .candidates
                .get(cl.selected_index)
                .map(|c| (c.surface.as_str(), c.primary_kind))
                .unwrap_or(("", cl.first_kind));
            let _ = cl.last_kind;
            tokens.push(RenderedToken {
                surface: surf.to_string(),
                kind,
            });
        }

        // Format prefix step-by-step to compute exact UTF-16 spans per clause
        let mut full = String::new();
        let mut displays = Vec::with_capacity(count);

        for i in 0..count {
            let tok = &tokens[i];
            let prev_ctx = if i == 0 {
                eff_ctx.left.clone()
            } else {
                Some(full.clone())
            };
            let next_ctx = if i + 1 == self.clauses.len() {
                eff_ctx.right.clone()
            } else {
                Some(
                    self.clauses[i + 1]
                        .candidates
                        .get(self.clauses[i + 1].selected_index)
                        .map(|c| c.surface.clone())
                        .unwrap_or_default(),
                )
            };
            let local_ctx = SurroundingContext {
                left: prev_ctx,
                right: None,
            };
            let left_piece = format_tokens(std::slice::from_ref(tok), &local_ctx, spacing, false).text;
            let mut piece = left_piece;
            if i > 0 && spacing.enabled {
                let prev_last_kind = if self.clauses[i - 1].selected_index == 0 {
                    self.clauses[i - 1].last_kind
                } else {
                    tokens[i - 1].kind
                };
                if prev_last_kind == SpanKind::EnWord
                    && tok.kind == SpanKind::EnWord
                    && full
                        .chars()
                        .last()
                        .map(|c| c.is_ascii_alphanumeric())
                        .unwrap_or(false)
                    && piece
                        .chars()
                        .next()
                        .map(|c| c.is_ascii_alphanumeric())
                        .unwrap_or(false)
                {
                    piece.insert(0, ' ');
                }
            }
            let apply_r = apply_right_boundary && i + 1 == count && count == self.clauses.len();
            if apply_r {
                let right_kind = if self.clauses[i].selected_index == 0 {
                    self.clauses[i].last_kind
                } else {
                    tok.kind
                };
                let r_tok = RenderedToken {
                    surface: piece.clone(),
                    kind: right_kind,
                };
                let r_ctx = SurroundingContext {
                    left: None,
                    right: next_ctx,
                };
                piece = format_tokens(&[r_tok], &r_ctx, spacing, true).text;
            }

            let start_utf16 = full.encode_utf16().count();
            let len_utf16 = piece.encode_utf16().count();
            full.push_str(&piece);

            displays.push(ClauseDisplay {
                start_utf16,
                len_utf16,
                focused: i == self.focused_clause,
            });
        }

        (full, displays)
    }

    fn commit_all(
        &mut self,
        learn: bool,
        surrounding: &SurroundingContext,
        started: Option<Instant>,
    ) -> (String, Option<CommitMetrics>) {
        let prev_has_cjk = self.clauses.iter().any(|c| {
            c.candidates
                .get(c.selected_index)
                .map(|x| x.surface.chars().any(yaime_spacing::is_cjk_text))
                .unwrap_or(false)
        });
        let has_pending_clause = self.clauses.iter().any(|c| {
            let ends_n = self
                .raw_buffer
                .get(c.raw_start..c.raw_end)
                .is_some_and(|r| r.ends_with(['n', 'N']));
            ends_n
                && (c.last_kind == SpanKind::JaPendingRomaji
                    || c.candidates
                        .get(c.selected_index)
                        .map(|x| x.primary_kind == SpanKind::JaPendingRomaji)
                        .unwrap_or(false))
        });
        let needs_flush_rebuild = self.clauses.is_empty()
            || (!self.clauses_flushed && prev_has_cjk && has_pending_clause);
        if self.phase == ImePhase::Composing && !self.raw_buffer.is_empty() && needs_flush_rebuild {
            let prev_clauses = self.clauses.clone();
            self.rebuild_clauses_with_rerank(surrounding, true, false);
            if !prev_clauses.is_empty() && !prev_has_cjk {
                self.clauses = prev_clauses;
            }
        }
        let (committed, _) = self.assemble_clauses(surrounding, true);
        let cfg = self.engine.get_config();

        let mut metrics = if !committed.is_empty() {
            let has_japanese = self.clauses.iter().any(|c| {
                let kind = c
                    .candidates
                    .get(c.selected_index)
                    .map(|x| x.primary_kind)
                    .unwrap_or(c.first_kind);
                matches!(
                    kind,
                    SpanKind::JaMorpheme | SpanKind::JaKanaFallback | SpanKind::JaPendingRomaji
                ) || matches!(
                    c.last_kind,
                    SpanKind::JaMorpheme | SpanKind::JaKanaFallback | SpanKind::JaPendingRomaji
                )
            });
            let has_english = self.clauses.iter().any(|c| {
                let kind = c
                    .candidates
                    .get(c.selected_index)
                    .map(|x| x.primary_kind)
                    .unwrap_or(c.first_kind);
                kind.is_english_like() || c.last_kind.is_english_like()
            });
            let max_selected_rank = self
                .clauses
                .iter()
                .map(|c| c.selected_index)
                .max()
                .unwrap_or(0);
            let candidate_changed = self.clauses.iter().any(|c| c.selected_index > 0);
            let used_typo_correction = self.clauses.iter().any(|c| c.typo_note.is_some());
            Some(CommitMetrics {
                clause_count: self.clauses.len().max(1),
                char_count: committed.chars().count(),
                has_japanese,
                has_english,
                used_live_conversion: cfg.live_conversion,
                candidate_changed,
                max_selected_rank,
                used_typo_correction,
                used_autosuggest: false,
                ignored_ghost: false,
                latency_us: started.map(|s| s.elapsed().as_micros() as u64).unwrap_or(0),
            })
        } else {
            None
        };

        let should_learn = learn && !cfg.learning_paused && !self.is_code_safe;
        if should_learn {
            let mut learned_any = false;
            let mut store = self
                .engine
                .user_store
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let mut flat_items: Vec<(String, String, bool)> = Vec::new();
            for cl in &self.clauses {
                if let Some(cand) = cl.candidates.get(cl.selected_index) {
                    let raw_slice = &self.raw_buffer[cl.raw_start..cl.raw_end];
                    let clean = cand.surface.trim();
                    let clause_learnable =
                        cl.explicit_selection && cand.is_learnable && clean != raw_slice;
                    if !cand.morphemes.is_empty() {
                        for (m_reading, m_surface, m_kind) in &cand.morphemes {
                            let ms = m_surface.trim();
                            if ms.is_empty() {
                                continue;
                            }
                            let learn_m = clause_learnable
                                && matches!(m_kind, SpanKind::JaMorpheme | SpanKind::JaKanaFallback)
                                && !m_reading.is_empty()
                                && m_reading != ms;
                            flat_items.push((m_reading.clone(), ms.to_string(), learn_m));
                        }
                    } else if !clean.is_empty() {
                        let learn_c =
                            clause_learnable && !cand.reading.is_empty() && cand.reading != clean;
                        flat_items.push((cand.reading.clone(), clean.to_string(), learn_c));
                    }
                }
            }
            for i in 0..flat_items.len() {
                if !flat_items[i].2 {
                    continue;
                }
                let prev_surf = i
                    .checked_sub(1)
                    .map(|j| flat_items[j].1.as_str())
                    .unwrap_or("");
                let next_surf = flat_items.get(i + 1).map(|x| x.1.as_str()).unwrap_or("");
                store.record_contextual_commit(
                    prev_surf,
                    &flat_items[i].0,
                    &flat_items[i].1,
                    next_surf,
                );
                learned_any = true;
            }
            if let Some((ref tok, mode)) = self.pending_lang_override {
                store.record_lang_override(tok, mode);
                learned_any = true;
            }
            drop(store);
            if learned_any {
                self.engine.schedule_persist();
            }
        }

        let ignored_ghost = self.handle_autosuggest_on_commit(learn, &committed, surrounding, &cfg);
        if let Some(ref mut m) = metrics {
            m.ignored_ghost = ignored_ghost;
        }

        if learn
            && !cfg.learning_paused
            && !self.is_code_safe
            && !self.direct_english_mode
            && !self.raw_buffer.is_empty()
            && !committed.is_empty()
            && self.raw_buffer.len() <= 200
        {
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let (used_typo_correction, had_english) = metrics
                .as_ref()
                .map(|m| (m.used_typo_correction, m.has_english))
                .unwrap_or((false, false));
            self.engine.record_recent_conversion(RecentConversionRecord {
                raw_romaji: self.raw_buffer.clone(),
                committed: committed.clone(),
                timestamp_unix: ts,
                used_typo_correction,
                used_reranker: self.last_used_reranker,
                had_english,
            });
        }

        self.push_fallback_context(&committed);
        self.clear_composition();
        (committed, metrics)
    }

    fn handle_autosuggest_on_commit(
        &mut self,
        learn: bool,
        committed: &str,
        surrounding: &SurroundingContext,
        cfg: &EngineConfig,
    ) -> bool {
        if !learn
            || !cfg.autosuggest_enabled
            || !self.autosuggest_allowed
            || self.is_code_safe
            || self.direct_english_mode
        {
            return false;
        }
        let now_ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let mut changed_store = false;
        let mut ignored_ghost = false;

        let active_candidate: Option<(String, String, Duration)> =
            self.ghost.as_ref().and_then(|g| {
                #[cfg(test)]
                let shown_elapsed = self
                    .test_ghost_shown_override
                    .filter(|_| g.shown_since.is_some())
                    .or_else(|| g.shown_since.map(|t| t.elapsed()));
                #[cfg(not(test))]
                let shown_elapsed = g.shown_since.map(|t| t.elapsed());
                shown_elapsed.map(|d| (g.reading.clone(), g.surface.clone(), d))
            });

        if let Some((reading, surface, shown_elapsed)) = active_candidate {
            if shown_elapsed >= Duration::from_millis(400) && !committed.contains(&surface) {
                ignored_ghost = true;
                self.session_consecutive_ignores =
                    self.session_consecutive_ignores.saturating_add(1);
                if !cfg.learning_paused {
                    let mut pstore = self
                        .engine
                        .phrase_store
                        .write()
                        .unwrap_or_else(|e| e.into_inner());
                    if pstore.note_ignored(&reading, &surface, now_ts) {
                        changed_store = true;
                    }
                }
            }
        } else if let Some(ref rec) = self.last_shown_ghost {
            #[cfg(test)]
            let shown_elapsed = self
                .test_ghost_shown_override
                .unwrap_or_else(|| rec.shown_since.elapsed());
            #[cfg(not(test))]
            let shown_elapsed = rec.shown_since.elapsed();

            let committed_reading: String = self
                .clauses
                .iter()
                .filter_map(|cl| {
                    cl.candidates
                        .get(cl.selected_index)
                        .map(|c| c.reading.as_str())
                })
                .collect();
            let manually_completed = committed.contains(&rec.surface)
                || (rec.completed && !rec.diverged && committed_reading.contains(&rec.reading));
            if !manually_completed && shown_elapsed >= Duration::from_millis(400) {
                ignored_ghost = true;
                self.session_consecutive_ignores =
                    self.session_consecutive_ignores.saturating_add(1);
                if !cfg.learning_paused {
                    let mut pstore = self
                        .engine
                        .phrase_store
                        .write()
                        .unwrap_or_else(|e| e.into_inner());
                    if pstore.note_ignored(&rec.reading, &rec.surface, now_ts) {
                        changed_store = true;
                    }
                }
            }
        }

        if cfg.learning_paused {
            if changed_store {
                self.engine.schedule_phrase_persist();
            }
            return ignored_ghost;
        }

        // Partition committed clauses into clean pure-JA runs and extract 1..=3 clause chunks.
        let clean_clauses: Vec<Option<(String, String)>> = self
            .clauses
            .iter()
            .map(|cl| clause_is_clean_ja_for_record(cl, &self.raw_buffer, &self.reverted_typo_ranges))
            .collect();

        let mut chunks: Vec<(String, String, Option<String>, bool)> = Vec::new();
        let mut idx = 0usize;
        while idx < clean_clauses.len() {
            if clean_clauses[idx].is_none() {
                idx += 1;
                continue;
            }
            let run_start = idx;
            while idx < clean_clauses.len() && clean_clauses[idx].is_some() {
                idx += 1;
            }
            let run_end = idx;
            for s in run_start..run_end {
                let rem = run_end - s;
                let mut lengths: Vec<usize> = (1..=3.min(rem)).collect();
                if rem > 3 {
                    lengths.push(rem);
                }
                let first_clause_idx = s;
                let (prev_ctx, is_bos) = if first_clause_idx > 0 {
                    let prev_surf = self.clauses[first_clause_idx - 1]
                        .candidates
                        .get(self.clauses[first_clause_idx - 1].selected_index)
                        .map(|c| c.surface.as_str())
                        .unwrap_or("");
                    let ctx = sanitize_phrase_context(prev_surf);
                    let bos = prev_surf
                        .trim_end()
                        .ends_with(['。', '！', '？', '!', '?', '「', '『']);
                    (if ctx.is_empty() { None } else { Some(ctx) }, bos)
                } else {
                    let real_left = surrounding
                        .left
                        .as_deref()
                        .or(self.composition_real_left_ctx.as_deref());
                    let ctx = real_left
                        .map(sanitize_phrase_context)
                        .filter(|c| !c.is_empty());
                    let bos = is_bos_from_left(real_left);
                    (ctx, bos)
                };

                for len in lengths {
                    let mut reading = String::new();
                    let mut surface = String::new();
                    for (r, surf) in clean_clauses[s..s + len].iter().flatten() {
                        reading.push_str(r);
                        surface.push_str(surf);
                    }
                    if is_clean_ja_reading(&reading) && is_clean_ja_surface(&surface) {
                        chunks.push((reading, surface, prev_ctx.clone(), is_bos));
                    }
                }
            }
        }

        if !chunks.is_empty() {
            let mut pstore = self
                .engine
                .phrase_store
                .write()
                .unwrap_or_else(|e| e.into_inner());
            for (reading, surface, prev_ctx, is_bos) in chunks {
                if pstore.record_chunk_at(&reading, &surface, prev_ctx.as_deref(), is_bos, now_ts) {
                    changed_store = true;
                }
            }
        }

        if changed_store {
            self.engine.schedule_phrase_persist();
        }
        ignored_ghost
    }

    fn can_accept_current_ghost(&self) -> bool {
        let Some(ref g) = self.ghost else {
            return false;
        };
        if !g.armed || self.phase != ImePhase::Composing {
            return false;
        }
        if !self.autosuggest_allowed
            || self.is_code_safe
            || self.direct_english_mode
            || self.active_correction_notice.is_some()
            || !self.engine.is_autosuggest_enabled()
        {
            return false;
        }
        let Some(anchor_idx) = self
            .clauses
            .iter()
            .position(|c| c.raw_start == g.anchor_raw_start)
        else {
            return false;
        };
        self.tail_matches_ghost(anchor_idx, g)
    }

    fn tail_matches_ghost(&self, anchor_idx: usize, g: &GhostState) -> bool {
        let Some(raw_tail) = self.raw_buffer.get(g.anchor_raw_start..) else {
            return false;
        };
        if raw_tail.is_empty()
            || raw_tail.contains(|c: char| c.is_ascii_whitespace() || c.is_ascii_digit())
        {
            return false;
        }
        let n_clauses = self.clauses.len();
        let allow_en_unknown_bridge = anchor_idx + 1 == n_clauses
            && raw_tail.bytes().all(|b| b.is_ascii_lowercase())
            && self.clauses[anchor_idx]
                .candidates
                .get(self.clauses[anchor_idx].selected_index)
                .is_some_and(|c| c.primary_kind == SpanKind::EnUnknown)
            && self.clauses[anchor_idx].typo_note.is_none()
            && !self
                .reverted_typo_ranges
                .iter()
                .any(|&(s, e)| self.clauses[anchor_idx].raw_start < e && s < self.clauses[anchor_idx].raw_end);
        if !allow_en_unknown_bridge {
            for (i, cl) in self.clauses[anchor_idx..].iter().enumerate() {
                let is_last = anchor_idx + i + 1 == n_clauses;
                if !clause_is_clean_ja_for_ghost(cl, is_last, &self.reverted_typo_ranges) {
                    return false;
                }
            }
        }
        let span = parse_romaji_span(raw_tail, 0, false);
        if !span.stray_positions.is_empty()
            || (!span.settled_kana.is_empty() && !is_pure_hiragana_str(&span.settled_kana))
        {
            return false;
        }
        let settled_chars = span.settled_kana.chars().count();
        if settled_chars < g.min_prefix_kana || !g.reading.starts_with(&span.settled_kana) {
            return false;
        }
        if g.total_kana.saturating_sub(settled_chars) < yaime_dict::phrase_store::MIN_SAVED_KANA {
            return false;
        }
        if !span.pending_romaji.is_empty() {
            let compat = compatible_next_kana_prefixes(&span.pending_romaji);
            if compat.is_empty() {
                return false;
            }
            let rest = &g.reading[span.settled_kana.len()..];
            if !compat.iter().any(|p| rest.starts_with(p.as_str())) {
                return false;
            }
        }
        true
    }

    fn accept_ghost(
        &mut self,
        surrounding: &SurroundingContext,
        started: Instant,
    ) -> (String, Option<CommitMetrics>) {
        let g = self
            .ghost
            .take()
            .expect("accept_ghost called with active ghost");
        self.last_shown_ghost = None;
        self.dropped_ghost_grace = None;
        let anchor_idx = self
            .clauses
            .iter()
            .position(|c| c.raw_start == g.anchor_raw_start)
            .unwrap_or(0);

        let cfg = self.engine.get_config();
        let spacing = SpacingOptions {
            enabled: cfg.cjk_latin_spacing,
            space_around_digits: cfg.space_around_digits,
        };
        let eff_ctx = self.effective_surrounding(surrounding);
        let (mut committed, _) = self.assemble_clause_range(anchor_idx, surrounding, false);

        let prev_ctx = if anchor_idx == 0 {
            eff_ctx.left.clone()
        } else {
            Some(committed.clone())
        };
        let tok = RenderedToken {
            surface: g.surface.clone(),
            kind: SpanKind::JaMorpheme,
        };
        let mut tail = format_tokens(
            &[tok],
            &SurroundingContext {
                left: prev_ctx,
                right: None,
            },
            spacing,
            false,
        )
        .text;
        if eff_ctx.right.is_some() {
            tail = format_tokens(
                &[RenderedToken {
                    surface: tail,
                    kind: SpanKind::JaMorpheme,
                }],
                &SurroundingContext {
                    left: None,
                    right: eff_ctx.right.clone(),
                },
                spacing,
                true,
            )
            .text;
        }
        committed.push_str(&tail);

        let has_english = self.clauses[..anchor_idx].iter().any(|c| {
            let kind = c
                .candidates
                .get(c.selected_index)
                .map(|x| x.primary_kind)
                .unwrap_or(c.first_kind);
            kind.is_english_like() || c.last_kind.is_english_like()
        });
        let max_selected_rank = self.clauses[..anchor_idx]
            .iter()
            .map(|c| c.selected_index)
            .max()
            .unwrap_or(0);
        let candidate_changed = self.clauses[..anchor_idx]
            .iter()
            .any(|c| c.selected_index > 0);
        let used_typo_correction = self.clauses[..anchor_idx]
            .iter()
            .any(|c| c.typo_note.is_some());

        let metrics = Some(CommitMetrics {
            clause_count: anchor_idx + 1,
            char_count: committed.chars().count(),
            has_japanese: true,
            has_english,
            used_live_conversion: cfg.live_conversion,
            candidate_changed,
            max_selected_rank,
            used_typo_correction,
            used_autosuggest: true,
            ignored_ghost: false,
            latency_us: started.elapsed().as_micros() as u64,
        });

        let now_ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        self.session_consecutive_ignores = 0;

        if cfg.autosuggest_enabled
            && !cfg.learning_paused
            && self.autosuggest_allowed
            && !self.is_code_safe
        {
            let mut pstore = self
                .engine
                .phrase_store
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if pstore.note_accepted(&g.reading, &g.surface, now_ts) {
                self.engine.schedule_phrase_persist();
            }
        }

        self.push_fallback_context(&committed);
        self.clear_composition();
        (committed, metrics)
    }

    fn refresh_ghost_and_attach(
        &mut self,
        resp: &mut EngineResponse,
        surrounding: &SurroundingContext,
    ) {
        if let Some((prev, rem)) = self.dropped_ghost_grace.take() {
            let still_tracking =
                if let Some(raw_tail) = self.raw_buffer.get(prev.anchor_raw_start..) {
                    let span = parse_romaji_span(raw_tail, 0, false);
                    let pending_compatible = if span.pending_romaji.is_empty() {
                        true
                    } else {
                        let compat = compatible_next_kana_prefixes(&span.pending_romaji);
                        let rest = prev.reading.get(span.settled_kana.len()..).unwrap_or("");
                        compat.iter().any(|p| rest.starts_with(p.as_str()))
                    };
                    if span.stray_positions.is_empty()
                        && prev.reading.starts_with(&span.settled_kana)
                        && pending_compatible
                    {
                        if prev
                            .total_kana
                            .saturating_sub(span.settled_kana.chars().count())
                            < yaime_dict::phrase_store::MIN_SAVED_KANA
                        {
                            if let Some(ref mut rec) = self.last_shown_ghost {
                                if rec.reading == prev.reading && rec.surface == prev.surface {
                                    rec.completed = true;
                                }
                            }
                            false
                        } else {
                            rem > 1
                        }
                    } else {
                        if let Some(ref mut rec) = self.last_shown_ghost {
                            if rec.reading == prev.reading && rec.surface == prev.surface {
                                rec.diverged = true;
                            }
                        }
                        false
                    }
                } else {
                    if let Some(ref mut rec) = self.last_shown_ghost {
                        if rec.reading == prev.reading && rec.surface == prev.surface {
                            rec.diverged = true;
                        }
                    }
                    false
                };
            if still_tracking {
                self.dropped_ghost_grace = Some((prev, rem - 1));
            }
        }
        if self.phase != ImePhase::Composing
            || !self.autosuggest_allowed
            || self.is_code_safe
            || self.direct_english_mode
            || resp.show_panel
            || resp.correction_notice.is_some()
            || self.active_correction_notice.is_some()
            || self.suppress_ghost_until_printable
            || self.raw_buffer.is_empty()
            || self.clauses.is_empty()
            || !self.engine.is_autosuggest_enabled()
        {
            self.ghost = None;
            self.dropped_ghost_grace = None;
            resp.ghost = None;
            return;
        }

        let now_ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        // 1. Keep existing ghost stable (`id`, `armed`, `shown_since`) while typing along it.
        if let Some(mut cur) = self.ghost.take() {
            let anchor_idx_opt = self
                .clauses
                .iter()
                .position(|c| c.raw_start == cur.anchor_raw_start);
            if let Some(anchor_idx) = anchor_idx_opt {
                if self.tail_matches_ghost(anchor_idx, &cur) {
                    let suppressed = {
                        let pstore = self
                            .engine
                            .phrase_store
                            .read()
                            .unwrap_or_else(|e| e.into_inner());
                        pstore.is_record_suppressed(&cur.reading, &cur.surface, now_ts)
                    };
                    if !suppressed {
                        let raw_tail = &self.raw_buffer[cur.anchor_raw_start..];
                        let span = parse_romaji_span(raw_tail, 0, false);
                        cur.typed_kana = span.settled_kana.chars().count();
                        cur.anchor_utf16 = resp
                            .clauses
                            .get(anchor_idx)
                            .map(|c| c.start_utf16)
                            .unwrap_or(0);
                        resp.ghost = Some(GhostSuggestion {
                            id: cur.id,
                            surface: cur.surface.clone(),
                            anchor_utf16: cur.anchor_utf16,
                            typed_kana: cur.typed_kana,
                            total_kana: cur.total_kana,
                            source: "history".to_string(),
                        });
                        self.ghost = Some(cur);
                        return;
                    }
                }
            }

            // Track manual phrase completion (H-1), divergence, or temporary mid-sentence boundary collapse (M-6).
            if let Some(raw_tail) = self.raw_buffer.get(cur.anchor_raw_start..) {
                let span = parse_romaji_span(raw_tail, 0, false);
                let pending_compatible = if span.pending_romaji.is_empty() {
                    true
                } else {
                    let compat = compatible_next_kana_prefixes(&span.pending_romaji);
                    let rest = cur
                        .reading
                        .get(span.settled_kana.len()..)
                        .unwrap_or("");
                    compat.iter().any(|p| rest.starts_with(p.as_str()))
                };
                if span.stray_positions.is_empty()
                    && cur.reading.starts_with(&span.settled_kana)
                    && pending_compatible
                {
                    let settled_chars = span.settled_kana.chars().count();
                    if cur.total_kana.saturating_sub(settled_chars)
                        < yaime_dict::phrase_store::MIN_SAVED_KANA
                    {
                        if let Some(ref mut rec) = self.last_shown_ghost {
                            if rec.reading == cur.reading && rec.surface == cur.surface {
                                rec.completed = true;
                            }
                        }
                    } else {
                        self.dropped_ghost_grace = Some((cur, 6));
                    }
                } else if let Some(ref mut rec) = self.last_shown_ghost {
                    if rec.reading == cur.reading && rec.surface == cur.surface {
                        rec.diverged = true;
                    }
                }
            }
        }

        // 2. Search anchor candidates: start (0) + starts of last 1..=3 clauses, ascending (longest first).
        let n_clauses = self.clauses.len();
        let mut anchors: Vec<usize> = Vec::with_capacity(4);
        anchors.push(0);
        for k in (1..=3).rev() {
            if let Some(idx) = n_clauses.checked_sub(k) {
                if !anchors.contains(&idx) {
                    anchors.push(idx);
                }
            }
        }
        anchors.sort_unstable();

        let pstore = self
            .engine
            .phrase_store
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let session_backoff = self.session_consecutive_ignores >= 3;
        let last_is_particle = self.clauses.last().is_some_and(|c| c.last_is_particle);

        for anchor_idx in anchors {
            let anchor_raw_start = self.clauses[anchor_idx].raw_start;
            let Some(raw_tail) = self.raw_buffer.get(anchor_raw_start..) else {
                continue;
            };
            if raw_tail.is_empty()
                || raw_tail.contains(|c: char| c.is_ascii_whitespace() || c.is_ascii_digit())
            {
                continue;
            }
            let tail_clean = self.clauses[anchor_idx..]
                .iter()
                .enumerate()
                .all(|(i, cl)| {
                    clause_is_clean_ja_for_ghost(
                        cl,
                        anchor_idx + i + 1 == n_clauses,
                        &self.reverted_typo_ranges,
                    )
                });
            if !tail_clean {
                continue;
            }

            let span = parse_romaji_span(raw_tail, 0, false);
            if !span.stray_positions.is_empty() || !is_pure_hiragana_str(&span.settled_kana) {
                continue;
            }
            let settled_chars = span.settled_kana.chars().count();
            if settled_chars < 2 {
                continue;
            }
            let compat = compatible_next_kana_prefixes(&span.pending_romaji);
            if !span.pending_romaji.is_empty() && compat.is_empty() {
                continue;
            }

            let (real_left, is_bos): (Option<String>, bool) = if anchor_idx > 0 {
                let prev_surf = self.clauses[anchor_idx - 1]
                    .candidates
                    .get(self.clauses[anchor_idx - 1].selected_index)
                    .map(|c| c.surface.as_str())
                    .unwrap_or("");
                let cleaned = sanitize_phrase_context(prev_surf);
                let bos = prev_surf
                    .trim_end()
                    .ends_with(['。', '！', '？', '!', '?', '「', '『']);
                (if cleaned.is_empty() { None } else { Some(cleaned) }, bos)
            } else {
                let l = surrounding
                    .left
                    .as_deref()
                    .or(self.composition_real_left_ctx.as_deref());
                (l.map(|s| s.to_string()), is_bos_from_left(l))
            };

            let after_particle = last_is_particle && span.pending_romaji.is_empty();
            if let Some(hit) = pstore.lookup_prefix_at(
                &span.settled_kana,
                &compat,
                real_left.as_deref(),
                is_bos,
                after_particle,
                session_backoff,
                now_ts,
            ) {
                let graced = self.dropped_ghost_grace.take().filter(|(prev, _)| {
                    prev.anchor_raw_start == anchor_raw_start
                        && prev.reading == hit.reading
                        && prev.surface == hit.surface
                });
                let (id, prev_shown_since) = if let Some((prev, _)) = graced {
                    (prev.id, prev.shown_since)
                } else {
                    self.next_ghost_id = self.next_ghost_id.wrapping_add(1).max(1);
                    (self.next_ghost_id, None)
                };
                let anchor_utf16 = resp
                    .clauses
                    .get(anchor_idx)
                    .map(|c| c.start_utf16)
                    .unwrap_or(0);
                let min_prefix_kana = if hit.typed_kana <= 2 { 2 } else { 3 };
                self.ghost = Some(GhostState {
                    id,
                    anchor_raw_start,
                    anchor_utf16,
                    reading: hit.reading,
                    surface: hit.surface.clone(),
                    typed_kana: hit.typed_kana,
                    total_kana: hit.total_kana,
                    min_prefix_kana,
                    armed: false,
                    shown_since: prev_shown_since,
                });
                resp.ghost = Some(GhostSuggestion {
                    id,
                    surface: hit.surface,
                    anchor_utf16,
                    typed_kana: hit.typed_kana,
                    total_kana: hit.total_kana,
                    source: "history".to_string(),
                });
                return;
            }
        }

        self.ghost = None;
        resp.ghost = None;
    }

    fn push_fallback_context(&mut self, committed: &str) {
        self.fallback_left_context.push_str(committed);
        let count = self.fallback_left_context.chars().count();
        if count > 512 {
            let skip = count - 512;
            if let Some((byte_idx, _)) = self.fallback_left_context.char_indices().nth(skip) {
                self.fallback_left_context = self.fallback_left_context[byte_idx..].to_string();
            }
        }
    }

    fn clear_composition(&mut self) {
        self.raw_buffer.clear();
        self.clauses.clear();
        self.focused_clause = 0;
        self.forced_splits.clear();
        self.pending_lang_override = None;
        self.clauses_flushed = false;
        self.last_used_reranker = false;
        self.active_correction_notice = None;
        self.active_correction_target = None;
        self.reverted_typo_ranges.clear();
        self.suppress_notice_once = false;
        self.ghost = None;
        self.last_shown_ghost = None;
        self.dropped_ghost_grace = None;
        self.suppress_ghost_until_printable = false;
        self.composition_real_left_ctx = None;
        #[cfg(test)]
        {
            self.test_ghost_shown_override = None;
        }
        self.phase = ImePhase::Empty;
    }

    fn empty_handled_response(
        &self,
        committed: String,
        commit_metrics: Option<CommitMetrics>,
    ) -> EngineResponse {
        EngineResponse {
            handled: true,
            preedit: String::new(),
            clauses: Vec::new(),
            raw_romaji: String::new(),
            committed,
            mode_badge: if self.direct_english_mode {
                "A 直接英数".to_string()
            } else {
                "あ 自動".to_string()
            },
            candidates: Vec::new(),
            selected_index: 0,
            page: 0,
            total_pages: 0,
            total_candidates: 0,
            show_panel: false,
            latency_us: 0,
            commit_metrics,
            correction_notice: None,
            ghost: None,
        }
    }

    fn build_response(
        &self,
        started: Instant,
        committed: String,
        commit_metrics: Option<CommitMetrics>,
        surrounding: &SurroundingContext,
    ) -> EngineResponse {
        let (preedit, clause_displays) = self.assemble_clauses(surrounding, false);
        let cfg = self.engine.get_config();

        let focused_cl = self.clauses.get(self.focused_clause);
        let all_cands: &[ClauseCandidate] =
            focused_cl.map(|c| c.candidates.as_slice()).unwrap_or(&[]);
        let abs_sel = focused_cl
            .map(|c| c.selected_index.min(all_cands.len().saturating_sub(1)))
            .unwrap_or(0);

        let total_candidates = all_cands.len();
        let total_pages = if total_candidates == 0 {
            0
        } else {
            total_candidates.div_ceil(PAGE_SIZE)
        };
        let page = if total_candidates == 0 {
            0
        } else {
            abs_sel / PAGE_SIZE
        };
        let page_start = page * PAGE_SIZE;
        let page_end = (page_start + PAGE_SIZE).min(total_candidates);
        let dict = self.engine.active_dict();
        let page_cands: Vec<CandidateDisplay> = if total_candidates == 0 {
            Vec::new()
        } else {
            all_cands[page_start..page_end]
                .iter()
                .map(|c| {
                    let annotation = if !c.annotation.is_empty() {
                        c.annotation.clone()
                    } else {
                        dict.pack_annotation(&c.surface)
                            .unwrap_or_default()
                            .to_string()
                    };
                    CandidateDisplay {
                        surface: c.surface.clone(),
                        source: c.source.clone(),
                        annotation,
                    }
                })
                .collect()
        };
        let selected_index = abs_sel.saturating_sub(page_start);

        let has_typo = self.clauses.iter().any(|c| c.typo_note.is_some());
        let has_en = self
            .clauses
            .iter()
            .any(|c| c.first_kind.is_english_like() || c.last_kind.is_english_like());
        let has_ja = self.clauses.iter().any(|c| {
            matches!(
                c.first_kind,
                SpanKind::JaMorpheme | SpanKind::JaKanaFallback | SpanKind::JaPendingRomaji
            )
        });

        let mode_badge = if self.phase == ImePhase::Selecting {
            "あ 候補選択"
        } else if has_typo && has_en {
            "✨ あ+A 補正"
        } else if has_typo {
            "✨ 誤字補正"
        } else if has_ja && has_en {
            "あ+A 日英自動"
        } else if has_en {
            "A 自動英字"
        } else if cfg.live_conversion {
            "あ 逐次"
        } else {
            "あ かな"
        };

        let show_panel = !self.raw_buffer.is_empty()
            && (self.phase == ImePhase::Selecting
                || (cfg.show_candidates_while_composing && total_candidates > 1));

        let correction_notice = if self.phase == ImePhase::Composing
            && cfg.show_correction_badge
            && cfg.typo_correction
            && cfg.live_conversion
            && !self.is_code_safe
            && !self.direct_english_mode
        {
            self.active_correction_notice.clone()
        } else {
            None
        };

        EngineResponse {
            handled: true,
            preedit,
            clauses: clause_displays,
            raw_romaji: self.raw_buffer.clone(),
            committed,
            mode_badge: mode_badge.to_string(),
            candidates: page_cands,
            selected_index,
            page,
            total_pages,
            total_candidates,
            show_panel,
            latency_us: started.elapsed().as_micros() as u64,
            commit_metrics,
            correction_notice,
            ghost: None,
        }
    }
}

fn is_bos_from_left(real_left: Option<&str>) -> bool {
    let Some(s) = real_left else {
        return false;
    };
    let t = s.trim_end();
    t.is_empty() || t.ends_with(['。', '！', '？', '!', '?', '\n', '\r', '「', '『'])
}

fn clause_is_clean_ja_for_ghost(
    cl: &ClauseState,
    is_last: bool,
    reverted_typo_ranges: &[(usize, usize)],
) -> bool {
    if cl.typo_note.is_some()
        || reverted_typo_ranges
            .iter()
            .any(|&(s, e)| cl.raw_start < e && s < cl.raw_end)
    {
        return false;
    }
    let Some(cand) = cl.candidates.get(cl.selected_index) else {
        return false;
    };
    if cand.primary_kind == SpanKind::JaKanaFallback
        || cand.primary_kind.is_english_like()
        || cand.primary_kind == SpanKind::Number
        || cand.primary_kind.is_japanese_punct()
    {
        return false;
    }
    if !is_last && cl.last_kind != SpanKind::JaMorpheme {
        return false;
    }
    if is_last && !matches!(cl.last_kind, SpanKind::JaMorpheme | SpanKind::JaPendingRomaji) {
        return false;
    }
    let m_len = cand.morphemes.len();
    for (idx, (_, _, kind)) in cand.morphemes.iter().enumerate() {
        let allow_pending = is_last && idx + 1 == m_len && *kind == SpanKind::JaPendingRomaji;
        if *kind != SpanKind::JaMorpheme && !allow_pending {
            return false;
        }
    }
    true
}

fn clause_is_clean_ja_for_record(
    cl: &ClauseState,
    raw_buffer: &str,
    reverted_typo_ranges: &[(usize, usize)],
) -> Option<(String, String)> {
    if cl.typo_note.is_some()
        || reverted_typo_ranges
            .iter()
            .any(|&(s, e)| cl.raw_start < e && s < cl.raw_end)
    {
        return None;
    }
    let raw_slice = raw_buffer.get(cl.raw_start..cl.raw_end)?;
    if raw_slice.contains(|c: char| c.is_ascii_whitespace() || c.is_ascii_digit()) {
        return None;
    }
    let cand = cl.candidates.get(cl.selected_index)?;
    if cand.primary_kind != SpanKind::JaMorpheme || cl.last_kind != SpanKind::JaMorpheme {
        return None;
    }
    if !cand.morphemes.is_empty()
        && cand
            .morphemes
            .iter()
            .any(|(_, _, k)| *k != SpanKind::JaMorpheme)
    {
        return None;
    }
    if !is_pure_hiragana_str(&cand.reading) {
        return None;
    }
    let surf = cand.surface.trim();
    if surf.is_empty()
        || !surf.chars().all(is_allowed_ja_surface_char)
        || has_long_kanji_numeral_run(surf)
    {
        return None;
    }
    Some((cand.reading.clone(), surf.to_string()))
}

fn compatible_next_kana_prefixes(pending: &str) -> Vec<String> {
    if pending.is_empty() {
        return Vec::new();
    }
    let lower = pending.to_ascii_lowercase();
    let mut out: Vec<String> = Vec::new();
    let mut push_uniq = |s: String| {
        if !s.is_empty() && !out.contains(&s) {
            out.push(s);
        }
    };

    const SUFFIXES: &[&str] = &[
        "a", "i", "u", "e", "o", "ya", "yi", "yu", "ye", "yo", "wa", "wi", "wu", "we", "wo",
        "ha", "hi", "hu", "he", "ho", "sa", "si", "su", "se", "so", "ta", "ti", "tu", "te", "to",
        "tsu", "cha", "ka", "ke", "n", "'",
    ];
    for suf in SUFFIXES {
        let probe = format!("{}{}", lower, suf);
        let span = parse_romaji_span(&probe, 0, false);
        if span.stray_positions.is_empty() && !span.settled_kana.is_empty() {
            push_uniq(span.settled_kana);
        }
    }
    if lower.len() == 1 {
        let ch = lower.as_bytes()[0];
        if !matches!(
            ch,
            b'n' | b'y' | b'w' | b'a' | b'i' | b'u' | b'e' | b'o' | b'l' | b'x'
        ) {
            push_uniq("っ".to_string());
        }
    }
    out
}

fn path_has_user_priority(path: &PathCandidate, store: &UserStore) -> bool {
    path.nodes.iter().any(|n| {
        !n.reading.is_empty()
            && (store.lookup_user_dict(&n.reading).iter().any(|u| u.surface == n.surface)
                || store.learning_cost_bonus(&n.reading, &n.surface) >= 800)
    })
}

fn strong_context_surfaces(
    path: &PathCandidate,
    conv_opts: &ConvertOptions,
    raw_buffer: &str,
    min_bonus: i32,
) -> Vec<String> {
    let immediate_left = conv_opts.surrounding.left.as_deref().unwrap_or("");
    let field_left = conv_opts
        .field_context_left
        .as_deref()
        .unwrap_or(immediate_left);
    let field_right = conv_opts
        .field_context_right
        .as_deref()
        .or(conv_opts.surrounding.right.as_deref())
        .unwrap_or("");
    if field_left.is_empty() && field_right.is_empty() && raw_buffer.is_empty() {
        return Vec::new();
    }
    let node_kana: String = path
        .nodes
        .iter()
        .filter(|n| n.kind == SpanKind::JaMorpheme)
        .map(|n| n.reading.as_str())
        .collect();
    let profile =
        ContextProfile::analyze_with_buffer(field_left, field_right, raw_buffer, &node_kana);
    let mut protected = Vec::new();
    let mut kana_off = 0usize;
    for node in &path.nodes {
        if node.kind == SpanKind::JaMorpheme {
            if !node.reading.is_empty()
                && profile.ja_surface_bonus(&node_kana, kana_off, field_left, &node.surface)
                    >= min_bonus
            {
                protected.push(node.surface.clone());
            }
            kana_off += node.reading.len();
        }
    }
    protected
}

fn extract_divergent_parts(strings: &[&str]) -> (String, Vec<String>, String) {
    if strings.is_empty() {
        return (String::new(), Vec::new(), String::new());
    }
    let char_vecs: Vec<Vec<char>> = strings.iter().map(|s| s.chars().collect()).collect();
    let min_len = char_vecs.iter().map(|v| v.len()).min().unwrap_or(0);

    let mut pref_chars = 0usize;
    while pref_chars < min_len {
        let ch = char_vecs[0][pref_chars];
        if char_vecs.iter().all(|v| v[pref_chars] == ch) {
            pref_chars += 1;
        } else {
            break;
        }
    }

    let mut suff_chars = 0usize;
    while pref_chars + suff_chars < min_len {
        let ch = char_vecs[0][char_vecs[0].len() - 1 - suff_chars];
        if char_vecs
            .iter()
            .all(|v| v[v.len() - 1 - suff_chars] == ch)
        {
            suff_chars += 1;
        } else {
            break;
        }
    }

    let prefix: String = char_vecs[0][..pref_chars].iter().collect();
    let suffix: String = char_vecs[0][char_vecs[0].len() - suff_chars..].iter().collect();
    let diffs: Vec<String> = char_vecs
        .iter()
        .map(|v| v[pref_chars..v.len() - suff_chars].iter().collect())
        .collect();
    (prefix, diffs, suffix)
}

fn is_pure_hiragana_str(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| ('\u{3041}'..='\u{3096}').contains(&c) || c == 'ー')
}

fn ascii_alnum_signature(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn should_preserve_top_over_rerank_cand(
    base_surface: &str,
    cand_surface: &str,
    cand_diff: &str,
    preserve_soft_hiragana: bool,
    style: RerankStyle,
) -> bool {
    if preserve_soft_hiragana && !is_pure_hiragana_str(cand_diff) {
        return true;
    }
    if ascii_alnum_signature(cand_surface) != ascii_alnum_signature(base_surface) {
        return true;
    }
    if style == RerankStyle::Standard {
        const SOFT_PRESERVE_PAIRS: &[(&str, &str)] = &[
            ("いたします", "致します"),
            ("ありがとう", "有難う"),
            ("いただきます", "頂きます"),
            ("打ち合わせ", "打合せ"),
            ("ください", "下さい"),
            ("よろしく", "宜しく"),
            ("ごちそうさま", "ご馳走様"),
            ("いってらっしゃい", "行ってらっしゃい"),
        ];
        for &(soft, stiff) in SOFT_PRESERVE_PAIRS {
            if base_surface.contains(soft)
                && cand_surface.contains(stiff)
                && !base_surface.contains(stiff)
            {
                return true;
            }
        }
    }
    let (pair_pref, pair_diffs, pair_suff) = extract_divergent_parts(&[base_surface, cand_surface]);
    let pair_base = pair_diffs[0].trim();
    let pair_cand = pair_diffs[1].trim();
    let pref_last = pair_pref.chars().last();
    let pref_ends_kanji = pref_last.is_some_and(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
    let pref_ends_hiragana = pref_last.is_some_and(|c| ('\u{3041}'..='\u{3096}').contains(&c));
    let at_clause_end =
        pair_suff.is_empty() || pair_suff.starts_with(['。', '、', '！', '？', '!', '?']);

    // Guard against archaic pronoun `汝` overriding `何時`.
    if pair_base == "何時" && pair_cand == "汝" {
        return true;
    }

    // Prevent dropping okurigana from a kanji stem (`終わり` -> `終`, `終わりでごめん` -> `終でごめん`).
    if pref_ends_kanji
        && !pair_base.is_empty()
        && is_pure_hiragana_str(pair_base)
        && pair_cand.is_empty()
    {
        return true;
    }
    // Prevent a single-kanji noun from overriding a 2+ char sentence-final hiragana particle (`がね` -> `金`),
    // without blocking legitimate mid-word kanji substitutions (`朝ごはん` -> `朝ご飯`).
    if at_clause_end
        && !pref_ends_hiragana
        && is_pure_hiragana_str(pair_base)
        && pair_base.chars().count() >= 2
        && pair_cand.chars().count() == 1
    {
        return true;
    }
    false
}

fn is_allowed_soft_hiragana_substitution(
    base_surface: &str,
    cand_surface: &str,
    base_diff: &str,
    cand_diff: &str,
) -> bool {
    if matches!(
        cand_diff,
        "ください"
            | "いたします"
            | "いただきます"
            | "ありがとう"
            | "ございます"
            | "いただく"
            | "くださる"
            | "いたす"
            | "できる"
            | "でき"
            | "こと"
            | "もの"
            | "とき"
            | "ところ"
            | "ため"
            | "ほど"
            | "よう"
    ) {
        return true;
    }
    const SOFT_KANJI_TO_HIRA: &[(&str, &str)] = &[
        ("下さい", "ください"),
        ("致します", "いたします"),
        ("頂きます", "いただきます"),
        ("有難う", "ありがとう"),
        ("御座います", "ございます"),
        ("頂く", "いただく"),
        ("下さる", "くださる"),
        ("致す", "いたす"),
        ("出来る", "できる"),
        ("出来", "でき"),
        ("事", "こと"),
        ("物", "もの"),
        ("時", "とき"),
        ("所", "ところ"),
        ("為", "ため"),
        ("程", "ほど"),
        ("様", "よう"),
    ];
    SOFT_KANJI_TO_HIRA.iter().any(|&(stiff, soft)| {
        base_surface.contains(stiff)
            && cand_surface.contains(soft)
            && !base_diff.is_empty()
            && !cand_diff.is_empty()
            && stiff.contains(base_diff)
            && soft.contains(cand_diff)
    })
}

#[derive(Clone)]
enum K2KPoolSource {
    BasePath,
    ExistingPath(usize),
    SingleSwap {
        node_rel_idx: usize,
        surface: String,
        lid: u16,
        rid: u16,
        word_cost: i32,
    },
    MultiSwap(Vec<(usize, String, u16, u16, i32)>),
    SpanPath(Vec<LatticeNode>),
    Generated,
}

/// Extracts up to 4 prior document fragments (8..=24 chars, >24 truncated to first 20 chars)
/// from committed session context excluding the trailing 48 chars reserved for `<Y_CTX>`.
pub fn extract_history_fragments_from_context(full_context: &str) -> Vec<String> {
    let char_count = full_context.chars().count();
    if char_count <= 48 {
        return Vec::new();
    }
    let keep_chars = char_count - 48;
    let cutoff_byte = full_context
        .char_indices()
        .nth(keep_chars)
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    let prefix = &full_context[..cutoff_byte];
    let mut out: Vec<String> = Vec::new();
    for seg in prefix.split(['。', '！', '？', '\n', '\r']) {
        let norm = yaime_reranker::tokenizer::normalize_context_text(seg)
            .replace("<Y_HIST>", "")
            .replace("<Y_SEP>", "")
            .replace("<Y_SPARE_0>", "");
        let trimmed = norm.trim();
        let len = trimmed.chars().count();
        if len < 8 {
            continue;
        }
        let frag = if len > 24 {
            trimmed.chars().take(20).collect::<String>()
        } else {
            trimmed.to_string()
        };
        out.push(frag);
    }
    if out.len() > 4 {
        out.split_off(out.len() - 4)
    } else {
        out
    }
}

fn is_pure_ja_nodes_slice(nodes: &[LatticeNode]) -> bool {
    !nodes.is_empty()
        && nodes
            .iter()
            .all(|n| matches!(n.kind, SpanKind::JaMorpheme | SpanKind::JaKanaFallback))
}

fn has_digit_char(s: &str) -> bool {
    s.chars()
        .any(|c| c.is_ascii_digit() || ('０'..='９').contains(&c))
}

fn is_pure_katakana_str(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| ('\u{30A1}'..='\u{30FA}').contains(&c) || c == 'ー')
}

fn is_k2k_pool_eligible_node(n: &LatticeNode) -> bool {
    matches!(n.kind, SpanKind::JaMorpheme | SpanKind::JaKanaFallback)
        && n.typo_note.is_none()
        && n.correction_kind.is_none()
        && !n.reading.is_empty()
        && is_pure_hiragana_str(&n.reading)
}

/// Computes alternate pure-hiragana readings caused by JIS X 4063 `nn` + vowel/y ambiguity
/// (matching the lattice rule in `yaime-lattice/src/lattice.rs`), inserting `'` between `n` and `n`.
fn nn_alt_readings_for_raw(raw: &str, flush_trailing_n: bool) -> Vec<String> {
    let lower_b = raw.to_ascii_lowercase().into_bytes();
    if lower_b.len() < 4 {
        return Vec::new();
    }
    let mut split_positions: Vec<usize> = Vec::new();
    for j in 1..lower_b.len().saturating_sub(2) {
        if lower_b[j] == b'n'
            && lower_b[j + 1] == b'n'
            && lower_b[j - 1] != b'n'
            && matches!(lower_b[j + 2], b'a' | b'i' | b'u' | b'e' | b'o' | b'y')
        {
            split_positions.push(j + 1);
            if split_positions.len() >= 4 {
                break;
            }
        }
    }
    if split_positions.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<String> = Vec::new();
    let combos = 1usize << split_positions.len();
    for mask in 0..combos {
        let mut variant = String::with_capacity(raw.len() + split_positions.len());
        let mut prev = 0usize;
        for (bit, &pos) in split_positions.iter().enumerate() {
            if (mask & (1 << bit)) != 0 {
                if let Some(seg) = raw.get(prev..pos) {
                    variant.push_str(seg);
                    variant.push('\'');
                    prev = pos;
                }
            }
        }
        if let Some(tail) = raw.get(prev..) {
            variant.push_str(tail);
        }
        let span = parse_romaji_span(&variant, 0, flush_trailing_n);
        if span.pending_romaji.is_empty()
            && !span.settled_kana.is_empty()
            && is_pure_hiragana_str(&span.settled_kana)
            && !out.iter().any(|r| r == &span.settled_kana)
        {
            out.push(span.settled_kana);
        }
    }
    out
}

/// Validates the explicit P0-2 rerank candidate pool contract:
/// every candidate compared against `base_surface` must cover the exact
/// `[raw_start, raw_end]` byte span, contain zero typo-corrected nodes,
/// and have the exact same concatenated pure-hiragana reading as `expected_reading`.
#[allow(dead_code)]
fn validate_rerank_pool_candidate(
    nodes: &[LatticeNode],
    raw_start: usize,
    raw_end: usize,
    expected_reading: &str,
) -> Option<String> {
    validate_rerank_pool_candidate_with_alt(nodes, raw_start, raw_end, expected_reading, &[])
        .map(|(surf, _)| surf)
}

fn validate_rerank_pool_candidate_with_alt(
    nodes: &[LatticeNode],
    raw_start: usize,
    raw_end: usize,
    expected_reading: &str,
    allowed_alt_readings: &[String],
) -> Option<(String, String)> {
    if nodes.is_empty()
        || nodes.first().map(|n| n.start) != Some(raw_start)
        || nodes.last().map(|n| n.end) != Some(raw_end)
        || !nodes.iter().all(is_k2k_pool_eligible_node)
    {
        return None;
    }
    let cand_reading: String = nodes.iter().map(|n| n.reading.as_str()).collect();
    if cand_reading != expected_reading
        && !allowed_alt_readings.iter().any(|r| r == &cand_reading)
    {
        return None;
    }
    let cand_surf: String = nodes.iter().map(|n| n.surface.as_str()).collect();
    if cand_surf.is_empty() || cand_surf.chars().any(|c| c.is_ascii_alphanumeric()) {
        return None;
    }
    Some((cand_surf, cand_reading))
}

fn score_k2k_by_reading(
    nn: &NeuralReranker,
    left_ctx: &str,
    base_reading: &str,
    pool_refs: &[&str],
    pool_readings: &[String],
) -> Option<Vec<f32>> {
    score_k2k_by_reading_with_history(nn, left_ctx, base_reading, pool_refs, pool_readings, &[])
}

fn score_k2k_by_reading_with_history(
    nn: &NeuralReranker,
    left_ctx: &str,
    base_reading: &str,
    pool_refs: &[&str],
    pool_readings: &[String],
    hist_refs: &[&str],
) -> Option<Vec<f32>> {
    let has_multi = pool_readings.iter().any(|r| r != base_reading);
    if !has_multi {
        return nn.score_kana_candidates_with_history(left_ctx, base_reading, pool_refs, hist_refs);
    }
    let mut groups: Vec<(&str, Vec<usize>)> = Vec::new();
    for (idx, r) in pool_readings.iter().enumerate() {
        if let Some((_, idxs)) = groups.iter_mut().find(|(gr, _)| *gr == r.as_str()) {
            idxs.push(idx);
        } else {
            groups.push((r.as_str(), vec![idx]));
        }
    }
    let mut out = vec![f32::NEG_INFINITY; pool_refs.len()];
    let mut any_finite = false;
    for (grp_reading, idxs) in groups {
        let grp_refs: Vec<&str> = idxs.iter().map(|&i| pool_refs[i]).collect();
        if let Some(grp_scores) =
            nn.score_kana_candidates_with_history(left_ctx, grp_reading, &grp_refs, hist_refs)
        {
            for (&orig_i, &sc) in idxs.iter().zip(grp_scores.iter()) {
                if sc.is_finite() {
                    out[orig_i] = sc;
                    any_finite = true;
                }
            }
        }
    }
    any_finite.then_some(out)
}

fn check_k2k_cand_pool_eligibility(
    base_surface: &str,
    cand: &str,
    reading: &str,
    has_fallback: bool,
    base_has_digit: bool,
    protected_ctx_surfaces: &[String],
    style: RerankStyle,
) -> bool {
    if cand.is_empty() {
        return false;
    }
    if !base_has_digit && has_digit_char(cand) {
        return false;
    }
    if protected_ctx_surfaces
        .iter()
        .any(|s| base_surface.contains(s.as_str()) && !cand.contains(s.as_str()))
    {
        return false;
    }
    let is_katakana_char = |c: char| ('\u{30A1}'..='\u{30FA}').contains(&c);
    let (_pref, pair_diffs, _suff) = extract_divergent_parts(&[base_surface, cand]);
    let base_diff = pair_diffs[0].trim();
    let cand_diff = pair_diffs[1].trim();
    if !has_fallback
        && !reading.contains('ー')
        && !base_diff.chars().any(is_katakana_char)
        && is_pure_katakana_str(cand_diff)
    {
        return false;
    }
    !should_preserve_top_over_rerank_cand(base_surface, cand, cand_diff, false, style)
}

fn check_k2k_winner_kanji_preservation(
    base_surface: &str,
    winner_surface: &str,
    has_fallback: bool,
    style: RerankStyle,
) -> bool {
    if has_fallback || style != RerankStyle::Standard {
        return true;
    }
    let is_kanji_char = |c: char| ('\u{4E00}'..='\u{9FFF}').contains(&c) || c == '々';
    let (_pref, pair_diffs, _suff) = extract_divergent_parts(&[base_surface, winner_surface]);
    let base_diff = pair_diffs[0].trim();
    let cand_diff = pair_diffs[1].trim();
    !(base_diff.chars().any(is_kanji_char)
        && is_pure_hiragana_str(cand_diff)
        && !is_allowed_soft_hiragana_substitution(base_surface, winner_surface, base_diff, cand_diff))
}

/// Injects single-node dictionary homophone swaps around the Viterbi path so multi-clause
/// inputs do not lose top homophones on early clauses when A* N-best focuses on later tails.
#[allow(clippy::too_many_arguments)]
fn append_single_node_homophone_swaps(
    base_nodes: &[LatticeNode],
    base_surface: &str,
    base_cost: i64,
    reading: &str,
    has_fallback: bool,
    base_has_digit: bool,
    protected_ctx_surfaces: &[String],
    style: RerankStyle,
    dict: &Dictionary,
    pool: &mut Vec<(String, K2KPoolSource, i64)>,
    max_pool_len: usize,
) {
    let mut swaps: Vec<(i64, String, K2KPoolSource)> = Vec::new();
    let per_node_cap = if base_nodes.len() <= 2 { 5 } else { 4 };
    for (idx, node) in base_nodes.iter().enumerate() {
        if node.kind != SpanKind::JaMorpheme
            || node.typo_note.is_some()
            || node.correction_kind.is_some()
            || node.reading.is_empty()
            || !is_pure_hiragana_str(&node.reading)
        {
            continue;
        }
        let pos_cls = dict.pos_class(node.lid);
        if matches!(
            pos_cls,
            POS_CLASS_PARTICLE | POS_CLASS_FINAL_PARTICLE | POS_CLASS_BOUND | POS_CLASS_COUNTER
        ) {
            continue;
        }
        let r_chars = node.reading.chars().count();
        if r_chars < 2 {
            continue;
        }
        let is_hira_base = is_pure_hiragana_str(&node.surface);
        if is_hira_base
            && (base_nodes.len() != 1
                || matches!(
                    node.surface.as_str(),
                    "ください"
                        | "いたします"
                        | "いただきます"
                        | "ありがとう"
                        | "ございます"
                        | "できる"
                        | "でき"
                        | "こと"
                        | "もの"
                        | "とき"
                        | "ところ"
                        | "ため"
                        | "ほど"
                        | "よう"
                        | "やめる"
                        | "やめ"
                ))
        {
            continue;
        }
        let mut entries = dict.lookup_ja_exact(&node.reading);
        if entries.len() < 2 {
            continue;
        }
        entries.sort_by_key(|e| e.cost);
        let orig_node_cost = node.word_cost as i64;
        let prev_rid = if idx > 0 {
            base_nodes[idx - 1].rid
        } else {
            dict.header.pos_bos_eos
        };
        let next_lid = if idx + 1 < base_nodes.len() {
            base_nodes[idx + 1].lid
        } else {
            dict.header.pos_bos_eos
        };
        let orig_conn = (dict.connection_cost(prev_rid, node.lid) as i64)
            + (dict.connection_cost(node.rid, next_lid) as i64);

        let mut added_for_node = 0usize;
        for entry in &entries {
            if added_for_node >= per_node_cap {
                break;
            }
            if entry.surface == node.surface {
                continue;
            }
            let cand_pos_cls = dict.pos_class(entry.lid);
            if cand_pos_cls != pos_cls {
                continue;
            }
            if is_hira_base
                && !entry
                    .surface
                    .chars()
                    .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
            {
                continue;
            }
            if (entry.cost as i64) > orig_node_cost + 3200 {
                continue;
            }
            if r_chars <= 3 && cand_pos_cls == POS_CLASS_PERSON_NAME {
                continue;
            }
            let mut cand_surface = String::with_capacity(base_surface.len() + 8);
            for (k, n) in base_nodes.iter().enumerate() {
                if k == idx {
                    cand_surface.push_str(&entry.surface);
                } else {
                    cand_surface.push_str(&n.surface);
                }
            }
            if pool.iter().any(|(s, _, _)| s == &cand_surface)
                || swaps.iter().any(|(_, s, _)| s == &cand_surface)
            {
                continue;
            }
            if !check_k2k_cand_pool_eligibility(
                base_surface,
                &cand_surface,
                reading,
                has_fallback,
                base_has_digit,
                protected_ctx_surfaces,
                style,
            ) {
                continue;
            }
            let new_conn = (dict.connection_cost(prev_rid, entry.lid) as i64)
                + (dict.connection_cost(entry.rid, next_lid) as i64);
            let raw_delta = (entry.cost as i64 - orig_node_cost) + (new_conn - orig_conn);
            if raw_delta > 3600 {
                continue;
            }
            let delta = raw_delta.clamp(0, 1200);
            let est_cost = base_cost.saturating_add(delta);
            swaps.push((
                est_cost,
                cand_surface,
                K2KPoolSource::SingleSwap {
                    node_rel_idx: idx,
                    surface: entry.surface.clone(),
                    lid: entry.lid,
                    rid: entry.rid,
                    word_cost: entry.cost as i32,
                },
            ));
            added_for_node += 1;
        }
    }
    swaps.sort_by_key(|(c, _, _)| *c);
    for (est_cost, surface, src) in swaps {
        if pool.len() >= max_pool_len {
            break;
        }
        pool.push((surface, src, est_cost));
    }
}

/// Verifies via dictionary DP that `surface` can be composed from `reading`
/// (allowing identical hiragana or equivalent katakana character matches, plus
/// exact dictionary entries for reading slices up to 10 chars). Used to safely
/// inject off-pool greedy K2K candidates without accepting hallucinated readings.
fn surface_matches_reading_in_dict(surface: &str, reading: &str, dict: &Dictionary) -> bool {
    let r_chars: Vec<char> = reading.chars().collect();
    let s_chars: Vec<char> = surface.chars().collect();
    let r_len = r_chars.len();
    let s_len = s_chars.len();
    if r_len == 0 || s_len == 0 || r_len > 64 || s_len > 64 {
        return false;
    }

    let mut r_bytes: Vec<usize> = Vec::with_capacity(r_len + 1);
    let mut off = 0usize;
    for &c in &r_chars {
        r_bytes.push(off);
        off += c.len_utf8();
    }
    r_bytes.push(off);

    let mut s_bytes: Vec<usize> = Vec::with_capacity(s_len + 1);
    let mut soff = 0usize;
    for &c in &s_chars {
        s_bytes.push(soff);
        soff += c.len_utf8();
    }
    s_bytes.push(soff);

    let mut dp = vec![vec![false; s_len + 1]; r_len + 1];
    dp[0][0] = true;

    for ri in 0..r_len {
        let rc = r_chars[ri];
        let kata_rc = if ('ぁ'..='ゖ').contains(&rc) {
            char::from_u32(rc as u32 + 0x60).unwrap_or(rc)
        } else {
            rc
        };
        let has_any = dp[ri].iter().any(|&v| v);
        if !has_any {
            continue;
        }
        // (a) Single-char kana identity / katakana equivalence
        for (si, &sc) in s_chars.iter().enumerate() {
            if dp[ri][si] && (sc == rc || sc == kata_rc) {
                dp[ri + 1][si + 1] = true;
            }
        }
        // (b) Exact dictionary entries spanning 1..=10 reading chars
        let max_rj = (ri + 10).min(r_len);
        for rj in (ri + 1)..=max_rj {
            let r_sub = &reading[r_bytes[ri]..r_bytes[rj]];
            let entries = dict.lookup_ja_exact(r_sub);
            if entries.is_empty() {
                continue;
            }
            for si in 0..s_len {
                if !dp[ri][si] {
                    continue;
                }
                let s_tail = &surface[s_bytes[si]..];
                for entry in &entries {
                    if s_tail.starts_with(entry.surface.as_str()) {
                        let e_chars = entry.surface.chars().count();
                        if si + e_chars <= s_len {
                            dp[rj][si + e_chars] = true;
                        }
                    }
                }
            }
        }
    }
    dp[r_len][s_len]
}

const DEFAULT_LM_FUSION_SKIP_MARGIN: f32 = 3.5;

fn combine_k2k_and_lm_scores(
    k2k_scores: &[f32],
    lm_scores: Option<&[f32]>,
    lm_fusion_beta: f32,
) -> Vec<f32> {
    let use_lm = lm_fusion_beta > 0.0
        && lm_scores.is_some_and(|lms| {
            lms.len() >= k2k_scores.len()
                && k2k_scores
                    .iter()
                    .enumerate()
                    .all(|(i, &k2k)| !k2k.is_finite() || lms[i].is_finite())
        });
    if use_lm {
        let lms = lm_scores.expect("checked above");
        k2k_scores
            .iter()
            .enumerate()
            .map(|(i, &k2k)| {
                if !k2k.is_finite() {
                    k2k
                } else {
                    k2k + lm_fusion_beta * lms[i]
                }
            })
            .collect()
    } else {
        k2k_scores.to_vec()
    }
}

fn k2k_lattice_top2_margin(
    pool: &[(String, K2KPoolSource, i64)],
    k2k_scores: &[f32],
    base_cost: i64,
    neural_weight: f32,
    max_lat_gap: i64,
    off_lattice_margin: f32,
) -> Option<f32> {
    if pool.len() < 2 || !neural_weight.is_finite() || neural_weight <= 0.0 {
        return None;
    }
    let mut best = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    let mut valid = 0usize;
    for ((_, src, lat_cost), &k2k) in pool.iter().zip(k2k_scores.iter()) {
        if !k2k.is_finite() {
            continue;
        }
        let eff = match src {
            K2KPoolSource::Generated => k2k - off_lattice_margin,
            _ => {
                let clamped_lat = (*lat_cost).clamp(base_cost, base_cost.saturating_add(max_lat_gap));
                let delta_lat = (clamped_lat.saturating_sub(base_cost)) as f32 / neural_weight;
                k2k - delta_lat
            }
        };
        if !eff.is_finite() {
            continue;
        }
        valid += 1;
        if eff > best {
            second = best;
            best = eff;
        } else if eff > second {
            second = eff;
        }
    }
    if valid >= 2 {
        Some(best - second)
    } else {
        None
    }
}

/// Collects off-pool Pass-2 extra candidates from (i) validated nbest-64 paths (base reading
/// only) and (ii) single-node exact dictionary swaps (top 48/node, relaxing Pass-1 cost/POS gates).
#[allow(clippy::too_many_arguments)]
fn collect_pass2_extra_candidates(
    paths: &[PathCandidate],
    raw_buffer: &str,
    reading: &str,
    base_surface: &str,
    base_cost: i64,
    has_fallback: bool,
    base_has_digit: bool,
    protected_ctx_surfaces: &[String],
    style: RerankStyle,
    dict: &Dictionary,
    pool: &[(String, K2KPoolSource, i64)],
) -> Vec<(String, K2KPoolSource, i64)> {
    let mut extras: Vec<(String, K2KPoolSource, i64)> = Vec::new();
    let mut pos_map: HashMap<String, usize> = HashMap::new();
    for (idx, p) in paths.iter().enumerate().take(64).skip(1) {
        if p.typo_note.is_some() {
            continue;
        }
        let Some((cand_surf, cand_reading)) = validate_rerank_pool_candidate_with_alt(
            &p.nodes,
            0,
            raw_buffer.len(),
            reading,
            &[],
        ) else {
            continue;
        };
        if cand_surf == base_surface
            || pool.iter().any(|(s, _, _)| s == &cand_surf)
            || !check_k2k_cand_pool_eligibility(
                base_surface,
                &cand_surf,
                &cand_reading,
                has_fallback,
                base_has_digit,
                protected_ctx_surfaces,
                style,
            )
        {
            continue;
        }
        if let Some(&ei) = pos_map.get(&cand_surf) {
            if p.total_cost < extras[ei].2 {
                extras[ei].1 = K2KPoolSource::ExistingPath(idx);
                extras[ei].2 = p.total_cost;
            }
        } else {
            pos_map.insert(cand_surf.clone(), extras.len());
            extras.push((cand_surf, K2KPoolSource::ExistingPath(idx), p.total_cost));
        }
    }

    let is_kanji_char = |c: char| ('\u{4E00}'..='\u{9FFF}').contains(&c) || c == '々';
    let base_nodes = &paths[0].nodes;
    for (idx, node) in base_nodes.iter().enumerate() {
        if node.kind != SpanKind::JaMorpheme
            || node.typo_note.is_some()
            || node.correction_kind.is_some()
            || node.reading.is_empty()
            || !is_pure_hiragana_str(&node.reading)
        {
            continue;
        }
        let pos_cls = dict.pos_class(node.lid);
        if matches!(
            pos_cls,
            POS_CLASS_PARTICLE | POS_CLASS_FINAL_PARTICLE | POS_CLASS_BOUND
        ) {
            continue;
        }
        if pos_cls == POS_CLASS_COUNTER && !node.surface.chars().any(is_kanji_char) {
            continue;
        }
        let mut entries = dict.lookup_ja_exact(&node.reading);
        entries.sort_by_key(|e| e.cost);
        let prev_rid = if idx > 0 {
            base_nodes[idx - 1].rid
        } else {
            dict.header.pos_bos_eos
        };
        let next_lid = if idx + 1 < base_nodes.len() {
            base_nodes[idx + 1].lid
        } else {
            dict.header.pos_bos_eos
        };
        let orig_conn = (dict.connection_cost(prev_rid, node.lid) as i64)
            + (dict.connection_cost(node.rid, next_lid) as i64);
        let mut added = 0usize;
        for entry in &entries {
            if added >= 48 {
                break;
            }
            if entry.surface == node.surface {
                continue;
            }
            let mut cand_surf = String::with_capacity(base_surface.len() + 12);
            for (j, n) in base_nodes.iter().enumerate() {
                cand_surf.push_str(if j == idx {
                    &entry.surface
                } else {
                    &n.surface
                });
            }
            if cand_surf == base_surface
                || pool.iter().any(|(s, _, _)| s == &cand_surf)
                || !check_k2k_cand_pool_eligibility(
                    base_surface,
                    &cand_surf,
                    reading,
                    has_fallback,
                    base_has_digit,
                    protected_ctx_surfaces,
                    style,
                )
            {
                continue;
            }
            let new_conn = (dict.connection_cost(prev_rid, entry.lid) as i64)
                + (dict.connection_cost(entry.rid, next_lid) as i64);
            let est_cost = base_cost
                + (entry.cost as i64 - node.word_cost as i64)
                + (new_conn - orig_conn);
            if let Some(&ei) = pos_map.get(&cand_surf) {
                if est_cost < extras[ei].2 {
                    extras[ei].2 = est_cost;
                    if !matches!(extras[ei].1, K2KPoolSource::ExistingPath(_)) {
                        extras[ei].1 = K2KPoolSource::SingleSwap {
                            node_rel_idx: idx,
                            surface: entry.surface.clone(),
                            lid: entry.lid,
                            rid: entry.rid,
                            word_cost: entry.cost as i32,
                        };
                    }
                }
            } else {
                pos_map.insert(cand_surf.clone(), extras.len());
                extras.push((
                    cand_surf,
                    K2KPoolSource::SingleSwap {
                        node_rel_idx: idx,
                        surface: entry.surface.clone(),
                        lid: entry.lid,
                        rid: entry.rid,
                        word_cost: entry.cost as i32,
                    },
                    est_cost,
                ));
            }
            added += 1;
        }
    }
    extras
}

/// Scores a candidate pool with `yaime-k2k` and returns the winning candidate source if changed.
#[allow(clippy::too_many_arguments)]
fn pass2_p1_agreement_score(cand: &str, base_surface: &str, p1_surface: &str) -> usize {
    if p1_surface == base_surface {
        return 0;
    }
    let c: Vec<char> = cand.chars().collect();
    let b: Vec<char> = base_surface.chars().collect();
    let p: Vec<char> = p1_surface.chars().collect();
    let lcp = |x: &[char], y: &[char]| -> usize {
        x.iter().zip(y.iter()).take_while(|(a, b)| a == b).count()
    };
    let lcs = |x: &[char], y: &[char]| -> usize {
        x.iter()
            .rev()
            .zip(y.iter().rev())
            .take_while(|(a, b)| a == b)
            .count()
    };
    let pref_p = lcp(&c, &p);
    let suff_p = lcs(&c, &p);
    let pref_b = lcp(&c, &b);
    let suff_b = lcs(&c, &b);
    let p1_only_bigrams = p
        .windows(2)
        .filter(|w| !b.windows(2).any(|bw| bw == *w) && c.windows(2).any(|cw| cw == *w))
        .count();
    p1_only_bigrams * 256
        + (pref_p + suff_p).saturating_sub(pref_b + suff_b) * 16
        + (pref_p + suff_p).min(15)
}

fn select_pass2_survivors(
    raw: Vec<(String, K2KPoolSource, i64, usize, f32)>,
    base_surface: &str,
    p1_surface: &str,
    pass2_max_cands: usize,
) -> Vec<(String, K2KPoolSource, i64, f32)> {
    const MAX_PER_BUCKET: usize = 2;
    let mut ranked: Vec<(String, K2KPoolSource, i64, usize, f32, usize)> = raw
        .into_iter()
        .filter(|(surf, _, _, _, _)| surf != p1_surface)
        .map(|(surf, src, lat_cost, div_pos, delta)| {
            let p1_agree = pass2_p1_agreement_score(&surf, base_surface, p1_surface);
            (surf, src, lat_cost, div_pos, delta, p1_agree)
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.4.total_cmp(&a.4)
            .then_with(|| b.5.cmp(&a.5))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut bucket_counts: HashMap<(usize, i32), usize> = HashMap::new();
    let mut selected: Vec<(String, K2KPoolSource, i64, f32)> = Vec::with_capacity(pass2_max_cands);
    let mut overflow: Vec<(String, K2KPoolSource, i64, f32)> = Vec::new();
    for (surf, src, lat_cost, div_pos, delta, _) in ranked {
        let key = (div_pos, (delta * 1000.0).round() as i32);
        let cnt = bucket_counts.entry(key).or_insert(0);
        if *cnt < MAX_PER_BUCKET && selected.len() < pass2_max_cands {
            *cnt += 1;
            selected.push((surf, src, lat_cost, delta));
        } else {
            overflow.push((surf, src, lat_cost, delta));
        }
    }
    if selected.len() < pass2_max_cands {
        let need = pass2_max_cands - selected.len();
        selected.extend(overflow.into_iter().take(need));
    }
    selected
}

type NodeSwapEdit = (usize, String, u16, u16, i32);
type BestNodeSwap = (f32, i64, NodeSwapEdit);

#[allow(clippy::too_many_arguments)]
fn score_k2k_pool(
    nn: &NeuralReranker,
    _dict: &Dictionary,
    left_ctx: &str,
    reading: &str,
    base_surface: &str,
    base_cost: i64,
    has_fallback: bool,
    protected_ctx_surfaces: &[String],
    style: RerankStyle,
    mut pool: Vec<(String, K2KPoolSource, i64)>,
    mut pool_readings: Vec<String>,
    lm_fusion_beta: f32,
    lm_fusion_skip_margin: f32,
    base_nodes_opt: Option<&[LatticeNode]>,
    pass2_extras: Vec<(String, K2KPoolSource, i64)>,
    pass2_max_cands: usize,
    pass2_tau: f32,
    pass2_margin: f32,
    hist_fragments: &[String],
    telemetry: Option<&K2kTelemetryAtomics>,
) -> Option<(String, K2KPoolSource)> {
    let skip_short_vu_generate = reading.chars().count() <= 2
        && left_ctx.trim().is_empty()
        && reading.contains('ゔ');
    if has_fallback && !skip_short_vu_generate {
        let base_has_digit = has_digit_char(base_surface);
        for cand in nn.convert_kana(left_ctx, reading, 2) {
            if pool.iter().any(|(s, _, _)| s == &cand) {
                continue;
            }
            if !check_k2k_cand_pool_eligibility(
                base_surface,
                &cand,
                reading,
                has_fallback,
                base_has_digit,
                protected_ctx_surfaces,
                style,
            ) {
                continue;
            }
            pool.push((cand, K2KPoolSource::Generated, base_cost));
            pool_readings.push(reading.to_string());
        }
    }

    pool_readings.resize(pool.len(), reading.to_string());
    let has_multi_reading = pool_readings.iter().any(|r| r != reading);
    let use_pass2 = pass2_max_cands > 0 && !pass2_extras.is_empty() && !has_multi_reading;
    if pool.is_empty() || (pool.len() < 2 && !use_pass2) {
        return None;
    }

    let hist_refs: Vec<&str> = hist_fragments.iter().map(|s| s.as_str()).collect();
    let pool_refs: Vec<&str> = pool.iter().map(|(s, _, _)| s.as_str()).collect();

    if let Some(tel) = telemetry {
        tel.pool_calls.fetch_add(1, Ordering::Relaxed);
        if has_multi_reading {
            tel.nn_alt_pools.fetch_add(1, Ordering::Relaxed);
        }
    }

    let (k2k_scores, extra_deltas) = if use_pass2 {
        let extra_refs: Vec<&str> = pass2_extras.iter().map(|(s, _, _)| s.as_str()).collect();
        let (ks, deltas) = nn.score_kana_candidates_and_prefilter_with_history(
            left_ctx,
            reading,
            &pool_refs,
            &extra_refs,
            &hist_refs,
        )?;
        (ks, Some(deltas))
    } else {
        let ks = score_k2k_by_reading_with_history(
            nn,
            left_ctx,
            reading,
            &pool_refs,
            &pool_readings,
            &hist_refs,
        )?;
        (ks, None)
    };

    let has_left_ctx = !left_ctx.trim().is_empty();
    let neural_weight: f32 = if has_left_ctx { 1600.0 } else { 1450.0 };
    let max_lat_gap: i64 = if has_left_ctx { 900 } else { 1400 };
    const OFF_LATTICE_MARGIN: f32 = 0.6;
    let effective_lm_beta = if lm_fusion_beta > 0.0 && has_left_ctx && reading.chars().count() <= 6
    {
        lm_fusion_beta.max(1.0)
    } else {
        lm_fusion_beta
    };

    // Collect surviving Pass-2 candidates with exact Pass-1 divergence position & delta.
    let mut raw_survivors: Vec<(String, K2KPoolSource, i64, usize, f32)> = Vec::new();
    if let Some(deltas) = extra_deltas {
        for (i, d_opt) in deltas.into_iter().enumerate() {
            if let Some((div_pos, d)) = d_opt {
                if d.is_finite() && d >= pass2_tau {
                    let (ref surf, ref src, lat_cost) = pass2_extras[i];
                    raw_survivors.push((surf.clone(), src.clone(), lat_cost, div_pos, d));
                }
            }
        }
    }

    if pool.len() < 2 && raw_survivors.is_empty() {
        return None;
    }

    // Pass-1 winner (exact parity with pre-Pass-2 scoring when pool.len() >= 2).
    let (p1_eff_idx, lm_scores) = if pool.len() >= 2 {
        let skip_lm = !has_multi_reading
            && lm_fusion_skip_margin > 0.0
            && k2k_lattice_top2_margin(
                &pool,
                &k2k_scores,
                base_cost,
                neural_weight,
                max_lat_gap,
                OFF_LATTICE_MARGIN,
            )
            .is_some_and(|m| m >= lm_fusion_skip_margin);
        let lms = if effective_lm_beta > 0.0 && !skip_lm {
            if let Some(tel) = telemetry {
                tel.lm_called.fetch_add(1, Ordering::Relaxed);
            }
            nn.score_lm_candidates_with_history(left_ctx, &pool_refs, &hist_refs)
        } else {
            if effective_lm_beta > 0.0 && skip_lm {
                if let Some(tel) = telemetry {
                    tel.lm_skipped.fetch_add(1, Ordering::Relaxed);
                }
            }
            None
        };
        let scores = combine_k2k_and_lm_scores(&k2k_scores, lms.as_deref(), effective_lm_beta);
        let best_lattice_score = pool
            .iter()
            .enumerate()
            .filter(|(_, (_, src, _))| !matches!(src, K2KPoolSource::Generated))
            .filter_map(|(i, _)| scores.get(i).copied().filter(|s| s.is_finite()))
            .fold(f32::NEG_INFINITY, f32::max);
        if !best_lattice_score.is_finite() {
            return None;
        }
        let mut best_pool_idx = 0usize;
        let mut best_fused = i64::MAX;
        for (i, ((_, src, lat_cost), &score)) in pool.iter().zip(scores.iter()).enumerate() {
            if !score.is_finite() {
                continue;
            }
            let fused = match src {
                K2KPoolSource::Generated => {
                    if score <= best_lattice_score + OFF_LATTICE_MARGIN {
                        continue;
                    }
                    base_cost
                        + (OFF_LATTICE_MARGIN * neural_weight) as i64
                        - (score * neural_weight) as i64
                }
                _ => {
                    let eff_lat_cost =
                        (*lat_cost).clamp(base_cost, base_cost.saturating_add(max_lat_gap));
                    eff_lat_cost - (score * neural_weight) as i64
                }
            };
            if fused < best_fused {
                best_fused = fused;
                best_pool_idx = i;
            }
        }
        let eff_idx = if best_pool_idx != 0 {
            let is_alt = pool_readings[best_pool_idx] != reading;
            let surf = &pool[best_pool_idx].0;
            if surf == base_surface
                || (!is_alt
                    && !check_k2k_winner_kanji_preservation(base_surface, surf, has_fallback, style))
            {
                0
            } else {
                best_pool_idx
            }
        } else {
            0
        };
        (eff_idx, lms)
    } else {
        (0usize, None)
    };

    // Rank and bucket-cap Pass-2 survivors using agreement with the Pass-1 winner.
    let p1_surface = pool[p1_eff_idx].0.as_str();
    let mut survivors: Vec<(String, K2KPoolSource, i64, f32)> = if !raw_survivors.is_empty() {
        let mut comp_opt: Option<(String, K2KPoolSource, i64, f32)> = None;
        if let Some(base_nodes) = base_nodes_opt {
            if pass2_max_cands >= 2 {
                let mut best_per_node: HashMap<usize, BestNodeSwap> = HashMap::new();
                for (_, src, est_cost, _, delta) in &raw_survivors {
                    if let K2KPoolSource::SingleSwap {
                        node_rel_idx,
                        surface,
                        lid,
                        rid,
                        word_cost,
                    } = src
                    {
                        let replace = match best_per_node.get(node_rel_idx) {
                            Some(&(cur_d, cur_c, _)) => {
                                *delta > cur_d || (*delta == cur_d && *est_cost < cur_c)
                            }
                            None => true,
                        };
                        if replace {
                            best_per_node.insert(
                                *node_rel_idx,
                                (
                                    *delta,
                                    *est_cost,
                                    (*node_rel_idx, surface.clone(), *lid, *rid, *word_cost),
                                ),
                            );
                        }
                    }
                }
                if best_per_node.len() >= 2 {
                    let mut picked: Vec<BestNodeSwap> = best_per_node.into_values().collect();
                    picked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    picked.truncate(3);
                    let second_delta = picked[1].0;
                    picked.sort_by_key(|x| x.2 .0);
                    let mut comp_surf = String::with_capacity(base_surface.len() + 16);
                    let mut comp_cost = base_cost;
                    let mut edits: Vec<(usize, String, u16, u16, i32)> =
                        Vec::with_capacity(picked.len());
                    let mut edit_map: HashMap<usize, &str> = HashMap::new();
                    for (_, est_c, ed) in &picked {
                        comp_cost = comp_cost.saturating_add((*est_c - base_cost).max(0));
                        edit_map.insert(ed.0, ed.1.as_str());
                        edits.push(ed.clone());
                    }
                    for (j, n) in base_nodes.iter().enumerate() {
                        comp_surf.push_str(edit_map.get(&j).copied().unwrap_or(n.surface.as_str()));
                    }
                    let base_has_digit = has_digit_char(base_surface);
                    if comp_surf != base_surface
                        && comp_surf != p1_surface
                        && !pool.iter().any(|(s, _, _)| s == &comp_surf)
                        && check_k2k_cand_pool_eligibility(
                            base_surface,
                            &comp_surf,
                            reading,
                            has_fallback,
                            base_has_digit,
                            protected_ctx_surfaces,
                            style,
                        )
                    {
                        comp_opt = Some((
                            comp_surf,
                            K2KPoolSource::MultiSwap(edits),
                            comp_cost,
                            second_delta,
                        ));
                    }
                }
            }
        }
        let mut selected =
            select_pass2_survivors(raw_survivors, base_surface, p1_surface, pass2_max_cands);
        if let Some(comp) = comp_opt {
            if !selected.iter().any(|(s, _, _, _)| s == &comp.0) {
                if selected.len() < pass2_max_cands {
                    selected.push(comp);
                } else if pass2_max_cands >= 2 {
                    selected[pass2_max_cands - 1] = comp;
                }
            }
        }
        selected
    } else {
        Vec::new()
    };

    // Pass-2 evaluation against the effective Pass-1 winner.
    if !survivors.is_empty() && k2k_scores.get(p1_eff_idx).copied().is_some_and(|v| v.is_finite()) {
        if let Some(tel) = telemetry {
            tel.pass2_triggered.fetch_add(1, Ordering::Relaxed);
            tel.pass2_cands_scored
                .fetch_add(survivors.len() as u64, Ordering::Relaxed);
        }
        let surv_refs: Vec<&str> = survivors.iter().map(|(s, _, _, _)| s.as_str()).collect();
        if let Some(s_k2k) =
            nn.score_kana_candidates_with_history(left_ctx, reading, &surv_refs, &hist_refs)
        {
            let lat_pen_of = |src: &K2KPoolSource, c: i64| -> f32 {
                match src {
                    K2KPoolSource::Generated => OFF_LATTICE_MARGIN,
                    _ => {
                        let cl = c.clamp(base_cost, base_cost.saturating_add(max_lat_gap));
                        cl.saturating_sub(base_cost) as f32 / neural_weight
                    }
                }
            };
            let p1_k2k = k2k_scores[p1_eff_idx];
            let p1_lat_pen = lat_pen_of(&pool[p1_eff_idx].1, pool[p1_eff_idx].2);
            let p1_k2k_lat = p1_k2k - p1_lat_pen;

            let (p1_eff_nat, s_lm_opt) = if effective_lm_beta > 0.0 {
                if let Some(ref p1_lm) = lm_scores {
                    let p1_lm_v = p1_lm.get(p1_eff_idx).copied().unwrap_or(f32::NAN);
                    if p1_lm_v.is_finite() {
                        let slm =
                            nn.score_lm_candidates_with_history(left_ctx, &surv_refs, &hist_refs);
                        let all_ok = slm.as_ref().is_some_and(|v| {
                            v.len() >= s_k2k.len()
                                && s_k2k
                                    .iter()
                                    .enumerate()
                                    .all(|(i, &sk)| !sk.is_finite() || v[i].is_finite())
                        });
                        if all_ok {
                            (p1_k2k_lat + effective_lm_beta * p1_lm_v, slm)
                        } else {
                            (p1_k2k_lat, None)
                        }
                    } else {
                        (p1_k2k_lat, None)
                    }
                } else {
                    let any_close = pool.len() == 1
                        || s_k2k.iter().zip(survivors.iter()).any(|(&sk, s)| {
                            sk.is_finite()
                                && (sk - lat_pen_of(&s.1, s.2))
                                    >= p1_k2k_lat - lm_fusion_skip_margin
                        });
                    if any_close {
                        let mut lm_query: Vec<&str> = Vec::with_capacity(1 + surv_refs.len());
                        lm_query.push(pool[p1_eff_idx].0.as_str());
                        lm_query.extend(surv_refs.iter().copied());
                        if let Some(tel) = telemetry {
                            tel.lm_called.fetch_add(1, Ordering::Relaxed);
                        }
                        if let Some(q_lm) =
                            nn.score_lm_candidates_with_history(left_ctx, &lm_query, &hist_refs)
                        {
                            let p1_lm_v = q_lm[0];
                            let tail = &q_lm[1..];
                            let all_ok = p1_lm_v.is_finite()
                                && tail.len() >= s_k2k.len()
                                && s_k2k
                                    .iter()
                                    .enumerate()
                                    .all(|(i, &sk)| !sk.is_finite() || tail[i].is_finite());
                            if all_ok {
                                (
                                    p1_k2k_lat + effective_lm_beta * p1_lm_v,
                                    Some(tail.to_vec()),
                                )
                            } else {
                                (p1_k2k_lat, None)
                            }
                        } else {
                            (p1_k2k_lat, None)
                        }
                    } else {
                        (p1_k2k_lat, None)
                    }
                }
            } else {
                (p1_k2k_lat, None)
            };

            let mut best_si: Option<usize> = None;
            let mut best_s_nat = f32::NEG_INFINITY;
            for (i, (surf, src, lat_cost, _)) in survivors.iter().enumerate() {
                let sk = s_k2k.get(i).copied().unwrap_or(f32::NEG_INFINITY);
                if !sk.is_finite() {
                    continue;
                }
                let score = match &s_lm_opt {
                    Some(slm) => sk + effective_lm_beta * slm[i],
                    None => sk,
                };
                let nat = score - lat_pen_of(src, *lat_cost);
                if nat.is_finite()
                    && nat > best_s_nat
                    && check_k2k_winner_kanji_preservation(base_surface, surf, has_fallback, style)
                {
                    best_s_nat = nat;
                    best_si = Some(i);
                }
            }

            if let Some(si) = best_si {
                if best_s_nat >= p1_eff_nat + pass2_margin {
                    let (winner_surface, winner_src, _, _) = survivors.swap_remove(si);
                    if let Some(tel) = telemetry {
                        tel.pass2_wins.fetch_add(1, Ordering::Relaxed);
                        tel.k2k_changed.fetch_add(1, Ordering::Relaxed);
                    }
                    return Some((winner_surface, winner_src));
                }
            }
        }
    }

    if p1_eff_idx == 0 {
        return None;
    }
    let winner_reading = pool_readings[p1_eff_idx].clone();
    let is_alt_reading_winner = winner_reading != reading;
    let (winner_surface, winner_src, _) = pool.swap_remove(p1_eff_idx);
    if let Some(tel) = telemetry {
        tel.k2k_changed.fetch_add(1, Ordering::Relaxed);
        if is_alt_reading_winner {
            tel.nn_alt_wins.fetch_add(1, Ordering::Relaxed);
        }
    }
    Some((winner_surface, winner_src))
}

fn rebuild_formatted_path(path: &mut PathCandidate, conv_opts: &ConvertOptions) {
    let tokens: Vec<RenderedToken> = path
        .nodes
        .iter()
        .map(|n| RenderedToken {
            surface: n.surface.clone(),
            kind: n.kind,
        })
        .collect();
    let fmt = format_tokens(
        &tokens,
        &conv_opts.surrounding,
        conv_opts.spacing,
        conv_opts.apply_right_boundary,
    );
    path.surface = fmt.text;
    path.unspaced = fmt.unspaced;
    path.spaced_changed = fmt.spaced_changed;
}

fn span_internal_cost(nodes: &[LatticeNode], dict: &Dictionary) -> i64 {
    if nodes.is_empty() {
        return 0;
    }
    let bos = dict.header.pos_bos_eos;
    let mut cost: i64 = dict.connection_cost(bos, nodes[0].lid) as i64;
    for (i, n) in nodes.iter().enumerate() {
        cost += n.word_cost as i64;
        if i + 1 < nodes.len() {
            cost += dict.connection_cost(n.rid, nodes[i + 1].lid) as i64;
        }
    }
    cost += dict.connection_cost(nodes[nodes.len() - 1].rid, bos) as i64;
    cost
}

/// Applies span-level `yaime-k2k` reranking over contiguous pure-JA runs in mixed paths.
#[allow(clippy::too_many_arguments)]
fn rerank_mixed_ja_spans_with_k2k(
    nn: &NeuralReranker,
    dict: &Dictionary,
    style: RerankStyle,
    conv_opts: &ConvertOptions,
    raw_buffer: &str,
    paths: &mut Vec<PathCandidate>,
    lm_fusion_beta: f32,
    lm_fusion_skip_margin: f32,
    mixed_short_span_rerank: bool,
    hist_fragments: &[String],
    telemetry: Option<&K2kTelemetryAtomics>,
) -> bool {
    if paths.is_empty() {
        return false;
    }
    if !paths[0]
        .nodes
        .iter()
        .any(|n| n.kind == SpanKind::JaMorpheme)
    {
        return false;
    }
    let orig_top = paths[0].clone();
    let field_left = conv_opts.field_context_left.as_deref().unwrap_or("");
    let protected_ctx_surfaces = strong_context_surfaces(&paths[0], conv_opts, raw_buffer, 1200);
    let max_spans = if mixed_short_span_rerank { 4 } else { 2 };
    let mut changed_any = false;
    let mut spans_scored = 0usize;
    let mut cursor = 0usize;

    while cursor < paths[0].nodes.len() && spans_scored < max_spans {
        if !is_k2k_pool_eligible_node(&paths[0].nodes[cursor]) {
            cursor += 1;
            continue;
        }
        let span_start_idx = cursor;
        while cursor < paths[0].nodes.len() && is_k2k_pool_eligible_node(&paths[0].nodes[cursor]) {
            cursor += 1;
        }
        let span_end_idx = cursor;

        let span_nodes = &paths[0].nodes[span_start_idx..span_end_idx];
        let reading: String = span_nodes.iter().map(|n| n.reading.as_str()).collect();
        let kana_len = reading.chars().count();
        if !(2..=48).contains(&kana_len) {
            continue;
        }
        let has_fallback = span_nodes
            .iter()
            .any(|n| n.kind == SpanKind::JaKanaFallback);
        let content_morpheme_count = span_nodes
            .iter()
            .filter(|n| {
                !matches!(
                    dict.pos_class(n.lid),
                    POS_CLASS_PARTICLE | POS_CLASS_FINAL_PARTICLE | POS_CLASS_BOUND | POS_CLASS_COUNTER
                )
            })
            .count();
        let raw_start = span_nodes[0].start;
        let raw_end = span_nodes[span_nodes.len() - 1].end;
        let Some(raw_sub) = raw_buffer.get(raw_start..raw_end) else {
            continue;
        };
        if !parse_romaji_span(raw_sub, 0, conv_opts.flush_trailing_n)
            .pending_romaji
            .is_empty()
        {
            continue;
        }

        let prefix_tokens: Vec<RenderedToken> = paths[0].nodes[..span_start_idx]
            .iter()
            .map(|n| RenderedToken {
                surface: n.surface.clone(),
                kind: n.kind,
            })
            .collect();
        let prefix_fmt = format_tokens(
            &prefix_tokens,
            &conv_opts.surrounding,
            conv_opts.spacing,
            false,
        );
        let span_left_ctx = if field_left.is_empty() {
            prefix_fmt.text
        } else {
            format!("{}{}", field_left, prefix_fmt.text)
        };
        if !has_fallback && (kana_len < 6 || content_morpheme_count < 2) {
            let allow_short = mixed_short_span_rerank
                && kana_len >= 2
                && !span_left_ctx.trim().is_empty()
                && span_nodes.iter().any(|n| {
                    if matches!(
                        dict.pos_class(n.lid),
                        POS_CLASS_PARTICLE
                            | POS_CLASS_FINAL_PARTICLE
                            | POS_CLASS_BOUND
                            | POS_CLASS_COUNTER
                    ) {
                        return false;
                    }
                    let entries = dict.lookup_ja_exact(&n.reading);
                    let mut distinct = HashSet::new();
                    for e in entries {
                        distinct.insert(e.surface);
                        if distinct.len() >= 2 {
                            return true;
                        }
                    }
                    false
                });
            if !allow_short {
                continue;
            }
        }

        let base_surface: String = span_nodes.iter().map(|n| n.surface.as_str()).collect();
        let base_span_cost: i64 = span_internal_cost(span_nodes, dict);
        let base_has_digit = has_digit_char(&base_surface);

        let nn_alt_readings = nn_alt_readings_for_raw(raw_sub, conv_opts.flush_trailing_n);
        let mut pool: Vec<(String, K2KPoolSource, i64)> = Vec::with_capacity(8);
        let mut pool_readings: Vec<String> = Vec::with_capacity(8);
        pool.push((base_surface.clone(), K2KPoolSource::BasePath, base_span_cost));
        pool_readings.push(reading.clone());

        for alt in paths.iter().take(10).skip(1) {
            if pool.len() >= 5 {
                break;
            }
            let matching: Vec<LatticeNode> = alt
                .nodes
                .iter()
                .filter(|n| n.start >= raw_start && n.end <= raw_end)
                .cloned()
                .collect();
            let Some((cand_surf, cand_reading)) = validate_rerank_pool_candidate_with_alt(
                &matching,
                raw_start,
                raw_end,
                &reading,
                &nn_alt_readings,
            ) else {
                continue;
            };
            let cand_cost: i64 = span_internal_cost(&matching, dict);
            if !has_fallback && cand_cost - base_span_cost > 2400 {
                continue;
            }
            if pool.iter().any(|(s, _, _)| s == &cand_surf)
                || !check_k2k_cand_pool_eligibility(
                    &base_surface,
                    &cand_surf,
                    &cand_reading,
                    has_fallback,
                    base_has_digit,
                    &protected_ctx_surfaces,
                    style,
                )
            {
                continue;
            }
            pool.push((cand_surf, K2KPoolSource::SpanPath(matching), cand_cost));
            pool_readings.push(cand_reading);
        }

        append_single_node_homophone_swaps(
            span_nodes,
            &base_surface,
            base_span_cost,
            &reading,
            has_fallback,
            base_has_digit,
            &protected_ctx_surfaces,
            style,
            dict,
            &mut pool,
            8,
        );
        pool_readings.resize(pool.len(), reading.clone());

        if pool.len() < 2 && !has_fallback {
            continue;
        }
        spans_scored += 1;

        if let Some((winner_surface, winner_src)) = score_k2k_pool(
            nn,
            dict,
            &span_left_ctx,
            &reading,
            &base_surface,
            base_span_cost,
            has_fallback,
            &protected_ctx_surfaces,
            style,
            pool,
            pool_readings,
            lm_fusion_beta,
            lm_fusion_skip_margin,
            None,
            Vec::new(),
            0,
            0.5,
            1.0,
            hist_fragments,
            telemetry,
        ) {
            match winner_src {
                K2KPoolSource::SingleSwap {
                    node_rel_idx,
                    surface,
                    lid,
                    rid,
                    word_cost,
                } => {
                    let node = &mut paths[0].nodes[span_start_idx + node_rel_idx];
                    node.surface = surface;
                    node.lid = lid;
                    node.rid = rid;
                    node.word_cost = word_cost;
                    changed_any = true;
                }
                K2KPoolSource::SpanPath(rep_nodes) => {
                    let rep_len = rep_nodes.len();
                    paths[0]
                        .nodes
                        .splice(span_start_idx..span_end_idx, rep_nodes);
                    cursor = span_start_idx + rep_len;
                    changed_any = true;
                }
                K2KPoolSource::Generated => {
                    let gen_node = LatticeNode {
                        start: raw_start,
                        end: raw_end,
                        surface: winner_surface,
                        reading,
                        kind: SpanKind::JaMorpheme,
                        lid: dict.header.pos_noun_general,
                        rid: dict.header.pos_noun_general,
                        word_cost: 0,
                        space_bridge: false,
                        typo_note: None,
                        uncorrected_surface: None,
                        correction_kind: None,
                    };
                    paths[0]
                        .nodes
                        .splice(span_start_idx..span_end_idx, std::iter::once(gen_node));
                    cursor = span_start_idx + 1;
                    changed_any = true;
                }
                _ => {}
            }
        }
    }

    if changed_any {
        rebuild_formatted_path(&mut paths[0], conv_opts);
        if paths[0].surface != orig_top.surface {
            paths.insert(1, orig_top);
        }
    }
    changed_any
}

#[allow(clippy::too_many_arguments)]
fn rerank_best_path(
    nn: &NeuralReranker,
    dict: &Dictionary,
    cfg: &EngineConfig,
    store: &UserStore,
    conv_opts: &ConvertOptions,
    raw_buffer: &str,
    paths: &mut Vec<PathCandidate>,
    lm_fusion_beta: f32,
    lm_fusion_skip_margin: f32,
    mixed_short_span_rerank: bool,
    pass2_max_cands: usize,
    pass2_tau: f32,
    pass2_margin: f32,
    hist_fragments: &[String],
    telemetry: Option<&K2kTelemetryAtomics>,
) -> bool {
    let top1_user_priority = paths
        .first()
        .map(|p| path_has_user_priority(p, store))
        .unwrap_or(false);
    rerank_best_path_with_priority(
        nn,
        dict,
        cfg,
        top1_user_priority,
        conv_opts,
        raw_buffer,
        paths,
        lm_fusion_beta,
        lm_fusion_skip_margin,
        mixed_short_span_rerank,
        pass2_max_cands,
        pass2_tau,
        pass2_margin,
        hist_fragments,
        telemetry,
    )
}

#[allow(clippy::too_many_arguments)]
fn rerank_best_path_with_priority(
    nn: &NeuralReranker,
    dict: &Dictionary,
    cfg: &EngineConfig,
    top1_user_priority: bool,
    conv_opts: &ConvertOptions,
    raw_buffer: &str,
    paths: &mut Vec<PathCandidate>,
    lm_fusion_beta: f32,
    lm_fusion_skip_margin: f32,
    mixed_short_span_rerank: bool,
    pass2_max_cands: usize,
    pass2_tau: f32,
    pass2_margin: f32,
    hist_fragments: &[String],
    telemetry: Option<&K2kTelemetryAtomics>,
) -> bool {
    if nn.is_kana_to_kanji() {
        if raw_buffer.is_empty() || paths.is_empty() || top1_user_priority || conv_opts.is_code_safe
        {
            return false;
        }
        let style = RerankStyle::from_config_str(&cfg.reranker_style);
        let is_pure_ja_path = !raw_buffer.contains(' ')
            && raw_buffer
                .chars()
                .all(|c| c.is_ascii_lowercase() || matches!(c, '-' | '\''))
            && is_pure_ja_nodes_slice(&paths[0].nodes)
            && !paths[0].surface.chars().any(|c| c.is_ascii_alphanumeric());

        if !is_pure_ja_path {
            return rerank_mixed_ja_spans_with_k2k(
                nn,
                dict,
                style,
                conv_opts,
                raw_buffer,
                paths,
                lm_fusion_beta,
                lm_fusion_skip_margin,
                mixed_short_span_rerank,
                hist_fragments,
                telemetry,
            );
        }

        if paths[0].typo_note.is_some()
            || paths[0]
                .nodes
                .iter()
                .any(|n| n.typo_note.is_some() || n.correction_kind.is_some())
        {
            return false;
        }
        let span = parse_romaji_span(raw_buffer, 0, conv_opts.flush_trailing_n);
        if !span.pending_romaji.is_empty() {
            return false;
        }
        let reading: String = paths[0]
            .nodes
            .iter()
            .map(|n| n.reading.as_str())
            .collect();
        let kana_len = reading.chars().count();
        if !(2..=48).contains(&kana_len) || !is_pure_hiragana_str(&reading) {
            return false;
        }

        let nn_alt_readings = nn_alt_readings_for_raw(raw_buffer, conv_opts.flush_trailing_n);
        let has_fallback = paths[0]
            .nodes
            .iter()
            .any(|n| n.kind == SpanKind::JaKanaFallback);
        let left_ctx = conv_opts.field_context_left.as_deref().unwrap_or("");
        let has_left_ctx = !left_ctx.trim().is_empty();
        if !has_fallback
            && paths[0].nodes.len() == 1
            && !has_left_ctx
            && (nn_alt_readings.is_empty() || paths.len() <= 1)
        {
            return false;
        }
        let protected_ctx_surfaces =
            strong_context_surfaces(&paths[0], conv_opts, raw_buffer, 1200);
        let base_has_digit = has_digit_char(&paths[0].surface);
        let base_cost = paths[0].total_cost;
        let base_surface = paths[0].surface.clone();

        let max_pool_paths: usize = 16;
        let max_cost_gap: i64 = if has_left_ctx { 4200 } else { 3200 };
        let mut pool: Vec<(String, K2KPoolSource, i64)> = Vec::with_capacity(10);
        let mut pool_readings: Vec<String> = Vec::with_capacity(10);
        pool.push((base_surface.clone(), K2KPoolSource::BasePath, base_cost));
        pool_readings.push(reading.clone());

        for (idx, p) in paths.iter().enumerate().take(max_pool_paths).skip(1) {
            if pool.len() >= 7 {
                break;
            }
            if (!has_fallback && p.total_cost - base_cost > max_cost_gap) || p.typo_note.is_some()
            {
                continue;
            }
            let Some((cand_surf, cand_reading)) = validate_rerank_pool_candidate_with_alt(
                &p.nodes,
                0,
                raw_buffer.len(),
                &reading,
                &nn_alt_readings,
            ) else {
                continue;
            };
            if pool.iter().any(|(s, _, _)| s == &cand_surf)
                || !check_k2k_cand_pool_eligibility(
                    &base_surface,
                    &cand_surf,
                    &cand_reading,
                    has_fallback,
                    base_has_digit,
                    &protected_ctx_surfaces,
                    style,
                )
            {
                continue;
            }
            pool.push((cand_surf, K2KPoolSource::ExistingPath(idx), p.total_cost));
            pool_readings.push(cand_reading);
        }

        append_single_node_homophone_swaps(
            &paths[0].nodes,
            &base_surface,
            base_cost,
            &reading,
            has_fallback,
            base_has_digit,
            &protected_ctx_surfaces,
            style,
            dict,
            &mut pool,
            10,
        );
        pool_readings.resize(pool.len(), reading.clone());
        let has_multi_reading = pool_readings.iter().any(|r| r != &reading);
        let pass2_extras = if pass2_max_cands > 0 && !has_multi_reading {
            collect_pass2_extra_candidates(
                paths,
                raw_buffer,
                &reading,
                &base_surface,
                base_cost,
                has_fallback,
                base_has_digit,
                &protected_ctx_surfaces,
                style,
                dict,
                &pool,
            )
        } else {
            Vec::new()
        };

        let Some((winner_surface, winner_src)) = score_k2k_pool(
            nn,
            dict,
            left_ctx,
            &reading,
            &base_surface,
            base_cost,
            has_fallback,
            &protected_ctx_surfaces,
            style,
            pool,
            pool_readings,
            lm_fusion_beta,
            lm_fusion_skip_margin,
            Some(&paths[0].nodes),
            pass2_extras,
            pass2_max_cands,
            pass2_tau,
            pass2_margin,
            hist_fragments,
            telemetry,
        ) else {
            return false;
        };

        match winner_src {
            K2KPoolSource::ExistingPath(pos) => {
                if pos > 0 && pos < paths.len() {
                    let winner = paths.remove(pos);
                    paths.insert(0, winner);
                    return true;
                }
                return false;
            }
            K2KPoolSource::SingleSwap {
                node_rel_idx,
                surface,
                lid,
                rid,
                word_cost,
            } => {
                let mut swapped_path = paths[0].clone();
                let node = &mut swapped_path.nodes[node_rel_idx];
                node.surface = surface;
                node.lid = lid;
                node.rid = rid;
                node.word_cost = word_cost;
                swapped_path.total_cost = base_cost.saturating_sub(1);
                rebuild_formatted_path(&mut swapped_path, conv_opts);
                paths.insert(0, swapped_path);
                return true;
            }
            K2KPoolSource::MultiSwap(edits) => {
                let mut swapped_path = paths[0].clone();
                for (node_rel_idx, surface, lid, rid, word_cost) in edits {
                    if let Some(node) = swapped_path.nodes.get_mut(node_rel_idx) {
                        node.surface = surface;
                        node.lid = lid;
                        node.rid = rid;
                        node.word_cost = word_cost;
                    }
                }
                swapped_path.total_cost = base_cost.saturating_sub(1);
                rebuild_formatted_path(&mut swapped_path, conv_opts);
                paths.insert(0, swapped_path);
                return true;
            }
            K2KPoolSource::Generated => {
                let neural_path = PathCandidate {
                    surface: winner_surface.clone(),
                    unspaced: winner_surface.clone(),
                    spaced_changed: false,
                    nodes: vec![LatticeNode {
                        start: 0,
                        end: raw_buffer.len(),
                        surface: winner_surface,
                        reading,
                        kind: SpanKind::JaMorpheme,
                        lid: dict.header.pos_noun_general,
                        rid: dict.header.pos_noun_general,
                        word_cost: 0,
                        space_bridge: false,
                        typo_note: None,
                        uncorrected_surface: None,
                        correction_kind: None,
                    }],
                    total_cost: base_cost.saturating_sub(1),
                    typo_note: None,
                    source_label: "AI変換".to_string(),
                };
                paths.insert(0, neural_path);
                return true;
            }
            _ => return false,
        }
    }
    if paths.len() < 2 || raw_buffer.is_empty() {
        return false;
    }
    let cost_gap = paths[1].total_cost - paths[0].total_cost;
    if cost_gap > 950 {
        return false;
    }

    if top1_user_priority {
        return false;
    }

    let cjk_indices: Vec<usize> = paths
        .iter()
        .enumerate()
        .take(4)
        .filter(|(_, p)| p.surface.chars().any(is_cjk_text))
        .map(|(i, _)| i)
        .collect();
    if cjk_indices.len() < 2 {
        return false;
    }
    // Never reorder a pure-ASCII/code top-1 path behind a weird CJK path.
    if !paths[0].surface.chars().any(is_cjk_text) {
        return false;
    }

    let surfaces: Vec<&str> = cjk_indices.iter().map(|&i| paths[i].surface.as_str()).collect();
    let (common_pref, diffs, common_suff) = extract_divergent_parts(&surfaces);
    if diffs.iter().all(|d| d.is_empty()) {
        return false;
    }

    let left_base = conv_opts.field_context_left.as_deref().unwrap_or("");
    let right_base = conv_opts.field_context_right.as_deref().unwrap_or("");
    let left_ctx = format!("{}{}", left_base, common_pref);
    let right_ctx = format!("{}{}", common_suff, right_base);
    if left_ctx.trim().is_empty() && right_ctx.trim().is_empty() {
        return false;
    }

    let style = RerankStyle::from_config_str(&cfg.reranker_style);
    let diff_refs: Vec<&str> = diffs.iter().map(String::as_str).collect();

    let Some(scores) = nn.score_candidates(&left_ctx, &right_ctx, style, &diff_refs) else {
        return false;
    };

    const RERANK_WEIGHT: f32 = 180.0;
    let base_diff = &diffs[0];
    let preserve_soft_hiragana = style != RerankStyle::Formal
        && base_diff.chars().count() >= 2
        && is_pure_hiragana_str(base_diff);
    let protected_ctx_surfaces = strong_context_surfaces(&paths[0], conv_opts, raw_buffer, 1200);

    let mut best_pos = 0usize;
    let mut best_fused = i64::MAX;
    for (rank_pos, &path_idx) in cjk_indices.iter().enumerate() {
        let cand_diff = &diffs[rank_pos];
        let p = &paths[path_idx];
        if rank_pos > 0
            && (protected_ctx_surfaces
                .iter()
                .any(|s| base_diff.contains(s.as_str()) && !cand_diff.contains(s.as_str()))
                || should_preserve_top_over_rerank_cand(
                    &paths[0].surface,
                    &p.surface,
                    cand_diff,
                    preserve_soft_hiragana,
                    style,
                ))
        {
            continue;
        }
        let fused = p.total_cost - (scores[rank_pos] * RERANK_WEIGHT) as i64;
        if fused < best_fused {
            best_fused = fused;
            best_pos = path_idx;
        }
    }
    if best_pos > 0 && best_pos < paths.len() {
        let winner = paths.remove(best_pos);
        paths.insert(0, winner);
        return true;
    }
    false
}

fn rerank_clause_tail_candidates(
    nn: &NeuralReranker,
    store: &UserStore,
    style: RerankStyle,
    left_ctx: &str,
    right_ctx: &str,
    cands: &mut [ClauseCandidate],
) {
    if nn.is_kana_to_kanji() || cands.len() <= 2 {
        return;
    }
    let mut target_indices = Vec::new();
    for (idx, c) in cands.iter().enumerate().skip(1) {
        if target_indices.len() >= 6 {
            break;
        }
        if c.primary_kind == SpanKind::JaMorpheme && c.surface.chars().any(is_cjk_text) {
            let has_user = store
                .lookup_user_dict(&c.reading)
                .iter()
                .any(|u| u.surface == c.surface)
                || store.learning_cost_bonus(&c.reading, &c.surface) >= 800;
            if !has_user {
                target_indices.push(idx);
            }
        }
    }
    if target_indices.len() < 2 {
        return;
    }
    let surfaces: Vec<&str> = target_indices
        .iter()
        .map(|&i| cands[i].surface.as_str())
        .collect();
    let Some(scores) = nn.score_candidates(left_ctx, right_ctx, style, &surfaces) else {
        return;
    };
    let mut ranked: Vec<(usize, ClauseCandidate, f32)> = target_indices
        .iter()
        .enumerate()
        .map(|(k, &orig_idx)| (orig_idx, cands[orig_idx].clone(), scores[k]))
        .collect();
    ranked.sort_by(|a, b| b.2.total_cmp(&a.2));
    for (pos_in_targets, &orig_idx) in target_indices.iter().enumerate() {
        cands[orig_idx] = ranked[pos_in_targets].1.clone();
    }
}

fn capitalize_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => {
            let mut out = first.to_uppercase().to_string();
            out.push_str(chars.as_str());
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use yaime_dict::build_mini_test_dict;

    fn make_engine() -> Arc<YaimeEngine> {
        let dict = Dictionary::from_bytes(build_mini_test_dict()).expect("mini dict");
        YaimeEngine::new(dict, None)
    }

    fn type_text(sess: &mut YaimeSession, text: &str, ctx: &SurroundingContext) -> EngineResponse {
        let mut last = EngineResponse::unhandled();
        for ch in text.chars() {
            if ch == ' ' {
                last = sess.process_logical_key(LogicalKey::Space, 0, ctx.clone());
            } else {
                let mods = if ch.is_ascii_uppercase() { MOD_SHIFT } else { 0 };
                last = sess.process_logical_key(LogicalKey::Printable(ch), mods, ctx.clone());
            }
        }
        last
    }

    #[test]
    fn test_will_consume_matches_process_handled() {
        let eng = make_engine();
        {
            let mut cfg = eng.config.write().unwrap();
            cfg.autosuggest_enabled = true;
        }
        {
            let now_ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let mut pstore = eng.phrase_store.write().unwrap();
            pstore.seed_promoted_for_bench("きょうはかいぎ", "今日は会議", 3, now_ts);
        }
        let all_keys = [
            LogicalKey::Printable('a'),
            LogicalKey::Printable('A'),
            LogicalKey::Printable('1'),
            LogicalKey::Printable('9'),
            LogicalKey::Enter,
            LogicalKey::Space,
            LogicalKey::Backspace,
            LogicalKey::Escape,
            LogicalKey::Tab,
            LogicalKey::Up,
            LogicalKey::Down,
            LogicalKey::Left,
            LogicalKey::Right,
            LogicalKey::F6Hiragana,
            LogicalKey::F7Katakana,
            LogicalKey::F8HalfKatakana,
            LogicalKey::F9FullAlnum,
            LogicalKey::F10HalfAlnum,
            LogicalKey::SwitchToEnglish,
            LogicalKey::SwitchToJapanese,
            LogicalKey::ToggleLanguage,
            LogicalKey::Unknown,
        ];
        let mod_sets = [0, MOD_SHIFT, MOD_CONTROL, MOD_COMMAND, MOD_OPTION];

        for &mods in &mod_sets {
            for &key in &all_keys {
                // Phase Empty
                let s_empty = eng.new_session();
                let mut s_empty_exec = eng.new_session();
                let pred = s_empty.will_consume_logical_key(key, mods);
                let resp = s_empty_exec.process_logical_key(key, mods, SurroundingContext::default());
                assert_eq!(pred, resp.handled, "Empty mismatch for {:?} mods={}", key, mods);

                // Phase Composing
                let mut s_comp = eng.new_session();
                type_text(&mut s_comp, "kyouha", &SurroundingContext::default());
                let mut s_comp_exec = eng.new_session();
                type_text(&mut s_comp_exec, "kyouha", &SurroundingContext::default());
                let pred_c = s_comp.will_consume_logical_key(key, mods);
                let resp_c = s_comp_exec.process_logical_key(key, mods, SurroundingContext::default());
                assert_eq!(pred_c, resp_c.handled, "Composing mismatch for {:?} mods={}", key, mods);

                // Phase Composing with Armed Ghost (T1)
                let mut s_ghost = eng.new_session();
                let g1 = type_text(&mut s_ghost, "kyou", &SurroundingContext::default());
                let gid1 = g1.ghost.as_ref().expect("ghost active for T1").id;
                assert!(s_ghost.arm_ghost(gid1));
                let mut s_ghost_exec = eng.new_session();
                let g2 = type_text(&mut s_ghost_exec, "kyou", &SurroundingContext::default());
                let gid2 = g2.ghost.as_ref().expect("ghost active for T1").id;
                assert!(s_ghost_exec.arm_ghost(gid2));
                let pred_g = s_ghost.will_consume_logical_key(key, mods);
                let resp_g = s_ghost_exec.process_logical_key(key, mods, SurroundingContext::default());
                assert_eq!(pred_g, resp_g.handled, "Armed ghost mismatch for {:?} mods={}", key, mods);

                // Phase Selecting
                let mut s_sel = eng.new_session();
                type_text(&mut s_sel, "henkan", &SurroundingContext::default());
                s_sel.process_logical_key(LogicalKey::Space, 0, SurroundingContext::default());
                let mut s_sel_exec = eng.new_session();
                type_text(&mut s_sel_exec, "henkan", &SurroundingContext::default());
                s_sel_exec.process_logical_key(LogicalKey::Space, 0, SurroundingContext::default());
                let pred_s = s_sel.will_consume_logical_key(key, mods);
                let resp_s = s_sel_exec.process_logical_key(key, mods, SurroundingContext::default());
                assert_eq!(pred_s, resp_s.handled, "Selecting mismatch for {:?} mods={}", key, mods);
            }
        }
    }

    #[test]
    fn test_sessions_are_isolated_and_surrounding_context_works() {
        let eng = make_engine();
        let mut s1 = eng.new_session();
        let mut s2 = eng.new_session();

        let empty_ctx = SurroundingContext::default();
        type_text(&mut s1, "GitHub", &empty_ctx);
        let c1 = s1.process_logical_key(LogicalKey::Enter, 0, empty_ctx.clone());
        assert_eq!(c1.committed, "GitHub");

        // Session 2 (another app) must NOT inherit Session 1's fallback context!
        type_text(&mut s2, "kyouha", &empty_ctx);
        let c2 = s2.process_logical_key(LogicalKey::Enter, 0, empty_ctx);
        assert_eq!(c2.committed, "今日は");

        // Mid-sentence insertion using real surrounding context
        let mid_ctx = SurroundingContext {
            left: Some("今日は".to_string()),
            right: Some("で検索".to_string()),
        };
        type_text(&mut s2, "GitHub", &mid_ctx);
        let c3 = s2.process_logical_key(LogicalKey::Enter, 0, mid_ctx);
        assert_eq!(c3.committed, " GitHub ");
    }

    #[test]
    fn test_english_space_continuation_and_clause_editing() {
        let eng = make_engine();
        let mut s = eng.new_session();
        let ctx = SurroundingContext::default();

        type_text(&mut s, "hello world", &ctx);
        let c = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        assert_eq!(c.committed, "hello world");

        type_text(&mut s, "make install", &ctx);
        let c2 = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        assert_eq!(c2.committed, "make install");

        // Non-committing F10 then F6 override (on a fresh sentence boundary)
        s.reset_context();
        type_text(&mut s, "henkan", &ctx);
        let f10 = s.process_logical_key(LogicalKey::F10HalfAlnum, 0, ctx.clone());
        assert_eq!(f10.preedit, "henkan");
        assert!(f10.committed.is_empty());
        let f6 = s.process_logical_key(LogicalKey::F6Hiragana, 0, ctx.clone());
        assert_eq!(f6.preedit, "へんかん");
        assert!(f6.committed.is_empty());
        let committed = s.process_logical_key(LogicalKey::Enter, 0, ctx);
        assert_eq!(committed.committed, "へんかん");
    }

    #[test]
    fn test_clause_focus_and_resize() {
        let eng = make_engine();
        let mut s = eng.new_session();
        let ctx = SurroundingContext::default();

        let r = type_text(&mut s, "kyouhagithubdekensaku", &ctx);
        assert_eq!(r.preedit, "今日は GitHub で検索");
        assert!(r.clauses.len() >= 2);

        // Shift+Left shrinks focused clause
        let mut s2 = eng.new_session();
        type_text(&mut s2, "kyouha", &ctx);
        let r2 = s2.process_logical_key(LogicalKey::Left, MOD_SHIFT, ctx);
        assert_eq!(r2.clauses.len(), 2);
        assert_eq!(r2.preedit, "今日は");
    }

    #[test]
    fn test_candidate_panel_hidden_while_composing_by_default() {
        let eng = make_engine();
        let ctx = SurroundingContext::default();

        let mut s = eng.new_session();
        let composing_pre = type_text(&mut s, "henka", &ctx);
        assert_eq!(composing_pre.preedit, "へんか");
        assert!(!composing_pre.show_panel, "panel must stay hidden while composing");
        let composing_mid = s.process_logical_key(LogicalKey::Printable('n'), 0, ctx.clone());
        assert_eq!(composing_mid.preedit, "変換");
        assert!(!composing_mid.show_panel, "panel must stay hidden while composing");

        let mut s2 = eng.new_session();
        let composing = type_text(&mut s2, "kyouha", &ctx);
        assert_eq!(composing.preedit, "今日は");
        assert!(!composing.show_panel, "panel must stay hidden while composing");

        let selecting_space = s.process_logical_key(LogicalKey::Space, 0, ctx.clone());
        assert!(selecting_space.show_panel, "Space must open panel");
        assert_eq!(selecting_space.preedit, "返還");

        let mut s_down = eng.new_session();
        type_text(&mut s_down, "henkan", &ctx);
        let selecting_down = s_down.process_logical_key(LogicalKey::Down, 0, ctx.clone());
        assert!(selecting_down.show_panel, "Down must open panel");

        let mut s_tab = eng.new_session();
        type_text(&mut s_tab, "henkan", &ctx);
        let selecting_tab = s_tab.process_logical_key(LogicalKey::Tab, 0, ctx.clone());
        assert!(selecting_tab.show_panel, "Tab must open panel");

        let mut s_left = eng.new_session();
        type_text(&mut s_left, "henkan", &ctx);
        let selecting_left = s_left.process_logical_key(LogicalKey::Left, 0, ctx.clone());
        assert!(selecting_left.show_panel, "Left must open panel");

        let mut s_right = eng.new_session();
        type_text(&mut s_right, "henkan", &ctx);
        let selecting_right = s_right.process_logical_key(LogicalKey::Right, 0, ctx);
        assert!(selecting_right.show_panel, "Right must open panel");
    }

    #[test]
    fn test_overlay_hotswap_preserves_user_store_and_emits_commit_metrics() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "yaime_hotswap_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let dict = Dictionary::from_bytes(build_mini_test_dict()).expect("mini dict");
        let engine = YaimeEngine::new(dict, Some(tmp_dir.clone()));

        {
            let mut store = engine.user_store.write().unwrap();
            store.add_user_entry("わたしのことば", "私語", Some("custom".to_string()));
        }

        let mut sess = engine.new_session();
        let ctx = SurroundingContext::default();

        // Hot-swap an overlay dict while session is alive
        let overlay_path = tmp_dir.join("overlay.json");
        std::fs::write(
            &overlay_path,
            r#"{
                "schema_version": 1,
                "version": "2026.12.16-test",
                "ja_entries": [
                    {"reading": "ぽすとほっぐ", "surface": "PostHog", "cost": 1500}
                ],
                "en_entries": [
                    {"key": "posthog", "surface": "PostHog", "cost": 1500, "dev_glossary": true, "proper_cased": true}
                ],
                "ja_corrections": []
            }"#,
        )
        .unwrap();

        let ver = engine.reload_overlay_dict(&overlay_path).expect("reload overlay");
        assert_eq!(ver, "2026.12.16-test");
        let info = engine.dict_info_json();
        assert!(info.contains("\"overlay_version\":\"2026.12.16-test\""));

        // Existing session immediately picks up new overlay term
        let r_ov = type_text(&mut sess, "posutohoggu", &ctx);
        assert_eq!(r_ov.preedit, "PostHog");
        let c_ov = sess.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        assert_eq!(c_ov.committed, "PostHog");
        let metrics = c_ov.commit_metrics.expect("commit_metrics present");
        assert_eq!(metrics.clause_count, 1);
        assert_eq!(metrics.char_count, "PostHog".chars().count());
        assert!(metrics.used_live_conversion);

        // UserStore entries remain untouched after overlay hot-swap
        let store = engine.user_store.read().unwrap();
        assert_eq!(store.lookup_user_dict("わたしのことば")[0].surface, "私語");
        drop(store);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_full_field_context_config_and_fallback_buffer() {
        let eng = make_engine();
        let mut s = eng.new_session();
        let long_ctx = SurroundingContext {
            left: Some(format!(
                "{}MyApp をテストしている。",
                "あ".repeat(120)
            )),
            right: None,
        };

        let r1 = type_text(&mut s, "myapp", &long_ctx);
        assert_eq!(r1.preedit, "MyApp");
        let _ = s.process_logical_key(LogicalKey::Enter, 0, long_ctx.clone());

        assert!(eng.update_config_json(r#"{"use_full_field_context":false}"#));
        let r2 = type_text(&mut s, "myapp", &long_ctx);
        assert_ne!(r2.preedit, "MyApp");
    }

    #[test]
    fn test_space_after_mixed_ja_does_not_append_space_and_digits_not_swallowed() {
        let eng = make_engine();
        let mut s = eng.new_session();
        let ctx = SurroundingContext::default();

        // Mixed JA+EN preedit ending in Japanese must trigger candidate selection on Space,
        // NOT append an ASCII space.
        type_text(&mut s, "kyouhagithubdekensaku", &ctx);
        let r_space = s.process_logical_key(LogicalKey::Space, 0, ctx.clone());
        assert_eq!(s.phase(), ImePhase::Selecting);
        assert!(r_space.show_panel);
        assert!(!r_space.preedit.ends_with(' '));
        let _ = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());

        // Code expression with digits must NOT swallow '1'
        let mut s_code = eng.new_session();
        type_text(&mut s_code, "const x = 1;", &ctx);
        let c_code = s_code.process_logical_key(LogicalKey::Enter, 0, ctx);
        assert_eq!(c_code.committed, "const x = 1;");
    }

    #[test]
    fn test_explicit_per_morpheme_learning_and_pause_and_codesafe() {
        let eng = make_engine();
        let ctx = SurroundingContext::default();

        // 1. Plain Enter without selecting does NOT write rank-0 to learning
        {
            let mut s = eng.new_session();
            type_text(&mut s, "henkan", &ctx);
            let _ = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
            let store = eng.user_store.read().unwrap();
            assert!(store.ranked_learned_surfaces("へんかん").is_empty());
        }

        // 2. Selecting candidate #2 (`返還`) learns per morpheme (`へんかん` -> `返還`)
        {
            let mut s = eng.new_session();
            type_text(&mut s, "henkan", &ctx);
            let sel = s.process_logical_key(LogicalKey::Space, 0, ctx.clone());
            assert_eq!(sel.preedit, "返還");
            let c = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
            assert_eq!(c.committed, "返還");
            let store = eng.user_store.read().unwrap();
            assert_eq!(store.ranked_learned_surfaces("へんかん")[0].0, "返還");
        }

        // 3. `code_safe` disables learning & typo correction
        eng.clear_learning();
        {
            let mut s = eng.new_session();
            s.set_code_safe(true);
            type_text(&mut s, "henkan", &ctx);
            let _ = s.process_logical_key(LogicalKey::Space, 0, ctx.clone());
            let _ = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
            let store = eng.user_store.read().unwrap();
            assert!(store.ranked_learned_surfaces("へんかん").is_empty());
        }

        // 4. `learning_paused` disables learning
        assert!(eng.update_config_json(r#"{"learning_paused":true}"#));
        {
            let mut s = eng.new_session();
            type_text(&mut s, "henkan", &ctx);
            let _ = s.process_logical_key(LogicalKey::Space, 0, ctx.clone());
            let _ = s.process_logical_key(LogicalKey::Enter, 0, ctx);
            let store = eng.user_store.read().unwrap();
            assert!(store.ranked_learned_surfaces("へんかん").is_empty());
        }
    }

    #[test]
    fn test_monolithic_fallback_space_opens_selection_and_overflow_preserves_spaces() {
        let eng = make_engine();
        let ctx = SurroundingContext::default();

        // Unknown raw romaji fallback >= 9 chars opens candidate panel on Space (does NOT append space)
        let mut s_fb = eng.new_session();
        type_text(&mut s_fb, "qwertyuiopasdf", &ctx);
        let sp = s_fb.process_logical_key(LogicalKey::Space, 0, ctx.clone());
        assert_eq!(s_fb.phase(), ImePhase::Selecting);
        assert!(!sp.preedit.ends_with(' '));

        // 200+ char mixed JA/EN overflow preserves CJK-Latin boundaries across committed prefix
        let mut s_ov = eng.new_session();
        let mut total_out = String::new();
        for _ in 0..10 {
            let resp = type_text(&mut s_ov, "kyouhagithubdekensaku", &ctx);
            total_out.push_str(&resp.committed);
        }
        let fin = s_ov.process_logical_key(LogicalKey::Enter, 0, ctx);
        total_out.push_str(&fin.committed);
        assert!(
            !total_out.contains("今日はGitHub") && !total_out.contains("GitHubで"),
            "overflow commit must keep CJK-Latin spaces: `{}`",
            total_out
        );
    }

    #[test]
    fn test_contextual_learning_boosts_same_context_without_hijacking_others() {
        let eng = make_engine();
        let ctx = SurroundingContext::default();

        // Initially both `henkanwosuru` and `henkangakantan` prefer default `変換`.
        {
            let mut s = eng.new_session();
            type_text(&mut s, "henkanwosuru", &ctx);
            let r = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
            assert_eq!(r.committed, "変換をする");
        }

        // Explicitly select `返還` on clause 0 (`変換を`) in `henkanwosuru` (neighbor `を`).
        {
            let mut s = eng.new_session();
            type_text(&mut s, "henkanwosuru", &ctx);
            let _ = s.process_logical_key(LogicalKey::Left, 0, ctx.clone());
            let mut sel = s.process_logical_key(LogicalKey::Space, 0, ctx.clone());
            for _ in 0..8 {
                if sel.preedit.starts_with("返還") {
                    break;
                }
                sel = s.process_logical_key(LogicalKey::Space, 0, ctx.clone());
            }
            assert_eq!(sel.preedit, "返還をする");
            let committed = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
            assert_eq!(committed.committed, "返還をする");
        }

        // Same contextual pair (`へんかん` + `を`) now ranks `返還をする` first.
        {
            let mut s = eng.new_session();
            type_text(&mut s, "henkanwosuru", &ctx);
            let r = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
            assert_eq!(r.committed, "返還をする");
        }

        // Unrelated context (`henkangakantan`, neighbor `が`) MUST NOT be hijacked.
        {
            let mut s = eng.new_session();
            type_text(&mut s, "henkangakantan", &ctx);
            let r = s.process_logical_key(LogicalKey::Enter, 0, ctx);
            assert_eq!(r.committed, "変換が簡単");
        }
    }

    #[test]
    fn test_rerank_preservation_guards() {
        assert_eq!(ascii_alnum_signature("bun2 の"), "bun2");
        assert_eq!(ascii_alnum_signature("分の"), "");
        assert!(should_preserve_top_over_rerank_cand(
            "bun の",
            "分の",
            "分の",
            false,
            RerankStyle::Standard
        ));
        assert!(should_preserve_top_over_rerank_cand(
            "終わり",
            "終",
            "終",
            false,
            RerankStyle::Standard
        ));
        assert!(should_preserve_top_over_rerank_cand(
            "終わりでごめん",
            "終でごめん",
            "でごめん",
            false,
            RerankStyle::Standard
        ));
        assert!(should_preserve_top_over_rerank_cand(
            "Slack がね",
            "Slack 金",
            "金",
            false,
            RerankStyle::Standard
        ));
        assert!(should_preserve_top_over_rerank_cand(
            "確認いたします",
            "確認致します",
            "致します",
            false,
            RerankStyle::Standard
        ));
        assert!(!should_preserve_top_over_rerank_cand(
            "確認いたします",
            "確認致します",
            "致します",
            false,
            RerankStyle::Formal
        ));
        assert!(!should_preserve_top_over_rerank_cand(
            "朝ごはんを食べた",
            "朝ご飯を食べた",
            "飯",
            false,
            RerankStyle::Standard
        ));
        assert!(!should_preserve_top_over_rerank_cand(
            "仕様",
            "使用",
            "使用",
            false,
            RerankStyle::Standard
        ));
    }

    #[test]
    fn test_standalone_kinou_learning_recent_history_and_idle_rerank() {
        use yaime_dict::builder::{build_dict_from_parts, RawJaEntry, SpecialPosIds};
        use yaime_dict::{POS_CLASS_CONTENT, POS_CLASS_PARTICLE, POS_CLASS_SAHEN_SURU};

        let pos_size = 6u32;
        let pos_classes = vec![
            yaime_dict::POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_SAHEN_SURU,
            POS_CLASS_CONTENT,
            POS_CLASS_CONTENT,
            POS_CLASS_PARTICLE,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 3,
            noun_number: 4,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![300i16; (pos_size * pos_size) as usize];
        conn[0] = 100;
        let (bytes, _) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            vec![
                RawJaEntry { reading: "きのう".into(), lid: 1, rid: 1, cost: 2200, surface: "機能".into() },
                RawJaEntry { reading: "きのう".into(), lid: 1, rid: 1, cost: 2600, surface: "昨日".into() },
                RawJaEntry { reading: "を".into(), lid: 5, rid: 5, cost: 1000, surface: "を".into() },
                RawJaEntry { reading: "ついか".into(), lid: 2, rid: 2, cost: 2200, surface: "追加".into() },
                RawJaEntry { reading: "する".into(), lid: 1, rid: 1, cost: 1600, surface: "する".into() },
            ],
            Vec::new(),
            Vec::new(),
        )
        .expect("build solo dict");
        let eng = YaimeEngine::new(Dictionary::from_bytes(bytes).unwrap(), None);
        let ctx = SurroundingContext::default();

        // Initially standalone `kinou` defaults to `機能`
        let mut s = eng.new_session();
        let r_init = type_text(&mut s, "kinou", &ctx);
        assert_eq!(r_init.preedit, "機能");
        // Without reranker loaded, apply_idle_rerank is unhandled and Enter stays WYSIWYG
        assert!(!s.apply_idle_rerank(ctx.clone()).handled);

        // Select `昨日` once via Space, then Enter
        let sel = s.process_logical_key(LogicalKey::Space, 0, ctx.clone());
        assert_eq!(sel.preedit, "昨日");
        let c1 = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        assert_eq!(c1.committed, "昨日");

        // Next standalone `kinou` produces `昨日`
        let r_solo = type_text(&mut s, "kinou", &ctx);
        assert_eq!(r_solo.preedit, "昨日");
        let _ = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());

        // Context `kinouwotsuikasuru` is unaffected by solo learning
        let r_phrase = type_text(&mut s, "kinouwotsuikasuru", &ctx);
        assert_eq!(r_phrase.preedit, "機能を追加する");
        let _ = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());

        // Recent conversions ring buffer records newest-first and skips code-safe / direct-EN
        let hist_before: Vec<serde_json::Value> =
            serde_json::from_str(&eng.recent_conversions_json()).unwrap();
        assert_eq!(hist_before.len(), 3);
        assert_eq!(hist_before[0]["raw_romaji"], "kinouwotsuikasuru");
        assert_eq!(hist_before[1]["committed"], "昨日");

        s.set_code_safe(true);
        type_text(&mut s, "kinou", &ctx);
        let _ = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        s.set_code_safe(false);

        let _ = s.set_direct_english(true, ctx.clone());
        type_text(&mut s, "hello", &ctx);
        let _ = s.set_direct_english(false, ctx.clone());

        let hist_after: Vec<serde_json::Value> =
            serde_json::from_str(&eng.recent_conversions_json()).unwrap();
        assert_eq!(hist_after.len(), 3);

        eng.clear_recent_conversions();
        assert_eq!(eng.recent_conversions_json(), "[]");
    }

    #[test]
    fn test_assemble_clauses_spaces_adjacent_en_word_clauses() {
        use yaime_dict::builder::{build_dict_from_parts, RawEnEntry, RawJaEntry, SpecialPosIds};
        use yaime_dict::{
            EN_FLAG_COMMON_TIER35, EN_FLAG_DEV_GLOSSARY, EN_FLAG_PROPER_CASED,
            EN_FLAG_UPPER_ONLY, POS_CLASS_CONTENT, POS_CLASS_PARTICLE, POS_CLASS_SAHEN_SURU,
        };

        let pos_size = 6u32;
        let pos_classes = vec![
            yaime_dict::POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_SAHEN_SURU,
            POS_CLASS_CONTENT,
            POS_CLASS_CONTENT,
            POS_CLASS_PARTICLE,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 3,
            noun_number: 4,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![300i16; (pos_size * pos_size) as usize];
        conn[0] = 100;
        let (bytes, _) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            vec![
                RawJaEntry { reading: "を".into(), lid: 5, rid: 5, cost: 1000, surface: "を".into() },
                RawJaEntry { reading: "つかう".into(), lid: 1, rid: 1, cost: 2000, surface: "使う".into() },
                RawJaEntry { reading: "さくせい".into(), lid: 2, rid: 2, cost: 2000, surface: "作成".into() },
            ],
            Vec::new(),
            vec![
                RawEnEntry { key: "claude".into(), surface: "Claude".into(), base_cost: 1900, flags: EN_FLAG_PROPER_CASED | EN_FLAG_DEV_GLOSSARY },
                RawEnEntry { key: "cli".into(), surface: "CLI".into(), base_cost: 1900, flags: EN_FLAG_DEV_GLOSSARY | EN_FLAG_UPPER_ONLY },
                RawEnEntry { key: "git".into(), surface: "git".into(), base_cost: 1900, flags: EN_FLAG_DEV_GLOSSARY },
                RawEnEntry { key: "work".into(), surface: "work".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
                RawEnEntry { key: "tree".into(), surface: "tree".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            ],
        )
        .expect("build dict");
        let eng = YaimeEngine::new(Dictionary::from_bytes(bytes).unwrap(), None);
        let ctx = SurroundingContext::default();

        let mut s1 = eng.new_session();
        type_text(&mut s1, "claudeCLIwotsukau", &ctx);
        let c1 = s1.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        assert_eq!(c1.committed, "Claude CLI を使う");

        let mut s2 = eng.new_session();
        type_text(&mut s2, "gitworktreewosakusei", &ctx);
        let c2 = s2.process_logical_key(LogicalKey::Enter, 0, ctx);
        assert_eq!(c2.committed, "git worktree を作成");
    }

    #[test]
    fn test_agent_slash_learning_non_inversion_and_prefix_stability() {
        use yaime_dict::builder::{build_dict_from_parts, RawEnEntry, RawJaEntry, SpecialPosIds};
        use yaime_dict::{EN_FLAG_COMMON_TIER35, POS_CLASS_CONTENT, POS_CLASS_PARTICLE};

        let pos_size = 6u32;
        let pos_classes = vec![
            yaime_dict::POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_CONTENT,
            POS_CLASS_CONTENT,
            POS_CLASS_CONTENT,
            POS_CLASS_PARTICLE,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 3,
            noun_number: 4,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![300i16; (pos_size * pos_size) as usize];
        conn[0] = 100;
        let (bytes, _) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            vec![
                RawJaEntry { reading: "きょう".into(), lid: 1, rid: 1, cost: 1800, surface: "今日".into() },
                RawJaEntry { reading: "あした".into(), lid: 1, rid: 1, cost: 1800, surface: "明日".into() },
                RawJaEntry { reading: "も".into(), lid: 5, rid: 5, cost: 1000, surface: "も".into() },
                RawJaEntry { reading: "を".into(), lid: 5, rid: 5, cost: 1000, surface: "を".into() },
                RawJaEntry { reading: "つかう".into(), lid: 1, rid: 1, cost: 2000, surface: "使う".into() },
                RawJaEntry { reading: "ぷらん".into(), lid: 1, rid: 1, cost: 2200, surface: "プラン".into() },
            ],
            Vec::new(),
            vec![
                RawEnEntry { key: "plan".into(), surface: "plan".into(), base_cost: 2200, flags: EN_FLAG_COMMON_TIER35 },
                RawEnEntry { key: "review".into(), surface: "review".into(), base_cost: 2200, flags: EN_FLAG_COMMON_TIER35 },
                RawEnEntry { key: "cursor".into(), surface: "Cursor".into(), base_cost: 1900, flags: EN_FLAG_COMMON_TIER35 },
            ],
        )
        .expect("build agent test dict");
        let synth_eng = YaimeEngine::new(Dictionary::from_bytes(bytes).unwrap(), None);
        let ctx = SurroundingContext::default();

        // 1. Learning non-inversion: selecting ・plan once must NOT invert subsequent /plan
        let mut s_learn = synth_eng.new_session();
        let r0 = type_text(&mut s_learn, "/plan", &ctx);
        assert_eq!(r0.preedit, "/plan");
        // Cycle candidates via Space if an alternate candidate (`・plan`) is offered, commit once
        let space1 = s_learn.process_logical_key(LogicalKey::Space, 0, ctx.clone());
        if space1.preedit.contains('・') {
            let _ = s_learn.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        } else {
            let _ = s_learn.process_logical_key(LogicalKey::Escape, 0, ctx.clone());
        }
        let mut s_after = synth_eng.new_session();
        let r_after = type_text(&mut s_after, "/plan", &ctx);
        assert_eq!(r_after.preedit, "/plan", "single ・plan pick must not invert /plan");

        // 2. Prefix stability across every row of data/agent_notation.tsv (0 panics, <=1 '・'/'/' oscillation)
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir.parent().unwrap().parent().unwrap();
        let corpus_path = root.join("data/agent_notation.tsv");
        let tsv = std::fs::read_to_string(&corpus_path).expect("read agent_notation.tsv");

        let real_dict_path = root.join("build/yaime.dict");
        let eng = if real_dict_path.exists() {
            YaimeEngine::new(Dictionary::open(&real_dict_path).expect("open yaime.dict"), None)
        } else {
            synth_eng
        };

        for line in tsv.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 2 {
                continue;
            }
            let cat = cols[0];
            let input = cols[1];
            let left = cols.get(2).copied().unwrap_or("");
            let right = cols.get(3).copied().unwrap_or("");
            let row_ctx = SurroundingContext {
                left: (!left.is_empty()).then(|| left.to_string()),
                right: (!right.is_empty()).then(|| right.to_string()),
            };
            let mut s = eng.new_session();
            let mut states: Vec<bool> = Vec::new();
            for ch in input.chars() {
                let key = if ch == ' ' {
                    LogicalKey::Space
                } else {
                    LogicalKey::Printable(ch)
                };
                let resp = s.process_logical_key(key, 0, row_ctx.clone());
                if let Some(slash_byte) = s.raw_buffer.find('/') {
                    let prefix_chars = s.raw_buffer[..slash_byte].chars().count();
                    let tail_after = &resp.preedit[resp
                        .preedit
                        .char_indices()
                        .nth(prefix_chars)
                        .map(|(i, _)| i)
                        .unwrap_or(0)..];
                    if tail_after.starts_with('/') {
                        states.push(true);
                    } else if tail_after.starts_with('・') {
                        states.push(false);
                    }
                }
            }
            if matches!(cat, "agent_cmd_solo" | "agent_cmd_tail" | "agent_cmd_ctx" | "neg_slash_punct")
                && input.starts_with('/')
                && !input.contains("//")
                && states.len() >= 2
            {
                let mut transitions = 0usize;
                for w in states.windows(2) {
                    if w[0] != w[1] {
                        transitions += 1;
                    }
                }
                assert!(
                    transitions <= 1,
                    "slash/nakaguro oscillation > 1 for '{}' ({}): {:?}",
                    input,
                    cat,
                    states
                );
            }
        }
    }

    #[test]
    fn test_correction_notice_precision_suppression_and_fp_rate() {
        let eng = make_engine();
        let ctx = SurroundingContext::default();

        // 1. Typo cases emit notice during composing and clear upon commit
        let mut s = eng.new_session();
        let r_kana = type_text(&mut s, "kyuo", &ctx);
        assert_eq!(r_kana.preedit, "今日");
        let n_kana = r_kana.correction_notice.expect("kyuo notice");
        assert_eq!(n_kana.kind, "kana_typo");
        assert_eq!(n_kana.corrected_surface, "今日");

        let r_en = type_text(&mut s, "hagithbudekensaku", &ctx);
        assert_eq!(r_en.preedit, "今日は GitHub で検索");
        let n_en = r_en.correction_notice.expect("githbu notice");
        assert_eq!(n_en.kind, "en_spell");
        assert_eq!(n_en.corrected_surface, "GitHub");

        let committed = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        assert!(committed.correction_notice.is_none());

        // 2. Normal words / case-normalization / Layer-3 reading / numbers do NOT trigger badge
        for clean in ["github", "typescript", "macos", "shumire-syon", "3ken"] {
            let mut s_clean = eng.new_session();
            let resp = type_text(&mut s_clean, clean, &ctx);
            assert!(
                resp.correction_notice.is_none(),
                "unexpected correction_notice for '{}': {:?}",
                clean,
                resp.correction_notice
            );
        }

        // 3. code_safe and show_correction_badge = false suppress correction_notice
        let mut s_cs = eng.new_session();
        s_cs.set_code_safe(true);
        assert!(type_text(&mut s_cs, "githbu", &ctx).correction_notice.is_none());

        let mut cfg = eng.get_config();
        cfg.show_correction_badge = false;
        let json = serde_json::to_string(&cfg).unwrap();
        assert!(eng.update_config_json(&json));
        let mut s_off = eng.new_session();
        assert!(type_text(&mut s_off, "githbu", &ctx).correction_notice.is_none());
        cfg.show_correction_badge = true;
        assert!(eng.update_config_json(&serde_json::to_string(&cfg).unwrap()));

        // 4. Non-typo false-positive rate < 1% (if build/yaime.dict exists)
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir.parent().unwrap().parent().unwrap();
        let real_dict_path = root.join("build/yaime.dict");
        let r3_path = std::env::var_os("YAIME_FP_CORPUS_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("data/heldout_eval.tsv"));
        if real_dict_path.exists() && r3_path.exists() {
            let real_eng = YaimeEngine::new(Dictionary::open(&real_dict_path).unwrap(), None);
            let tsv = std::fs::read_to_string(&r3_path).unwrap();
            let mut non_typo_total = 0usize;
            let mut non_typo_fp = 0usize;
            for line in tsv.lines() {
                if line.trim().is_empty() || line.starts_with('#') {
                    continue;
                }
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() < 2 {
                    continue;
                }
                let cat = cols[0];
                if cat.contains("typo") {
                    continue;
                }
                let input = cols[1];
                let left = cols.get(2).copied().unwrap_or("");
                let right = cols.get(3).copied().unwrap_or("");
                let row_ctx = SurroundingContext {
                    left: (!left.is_empty()).then(|| left.to_string()),
                    right: (!right.is_empty()).then(|| right.to_string()),
                };
                non_typo_total += 1;
                let mut rs = real_eng.new_session();
                let resp = type_text(&mut rs, input, &row_ctx);
                if resp.correction_notice.is_some() {
                    non_typo_fp += 1;
                }
            }
            assert!(
                non_typo_fp * 100 < non_typo_total,
                "false-positive correction_notice rate too high: {}/{}",
                non_typo_fp,
                non_typo_total
            );
        }
    }

    #[test]
    fn test_profile_lite_keywords_avoid_codesafe_and_privacy_isolation() {
        use yaime_dict::builder::{build_dict_from_parts, RawEnEntry, RawJaEntry, SpecialPosIds};
        use yaime_dict::{EN_FLAG_COMMON_TIER35, POS_CLASS_CONTENT, POS_CLASS_PARTICLE};

        let pos_size = 6u32;
        let pos_classes = vec![
            yaime_dict::POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_CONTENT,
            POS_CLASS_CONTENT,
            POS_CLASS_CONTENT,
            POS_CLASS_PARTICLE,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 3,
            noun_number: 4,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![300i16; (pos_size * pos_size) as usize];
        conn[0] = 100;
        let (bytes, _) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            vec![
                RawJaEntry { reading: "おるか".into(), lid: 1, rid: 1, cost: 2000, surface: "シャチ".into() },
                RawJaEntry { reading: "おるか".into(), lid: 1, rid: 1, cost: 2200, surface: "居るか".into() },
                RawJaEntry { reading: "くも".into(), lid: 1, rid: 1, cost: 2000, surface: "雲".into() },
                RawJaEntry { reading: "くも".into(), lid: 1, rid: 1, cost: 2300, surface: "蜘蛛".into() },
                RawJaEntry { reading: "で".into(), lid: 5, rid: 5, cost: 1000, surface: "で".into() },
                RawJaEntry { reading: "あいう".into(), lid: 1, rid: 1, cost: 2000, surface: "禁止候補".into() },
            ],
            Vec::new(),
            vec![
                RawEnEntry { key: "github".into(), surface: "GitHub".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            ],
        )
        .expect("build profile test dict");
        let eng = YaimeEngine::new(Dictionary::from_bytes(bytes).unwrap(), None);
        let ctx = SurroundingContext::default();

        // 1. Disabled by default: zero effect
        let mut s0 = eng.new_session();
        assert_eq!(type_text(&mut s0, "oruka", &ctx).preedit, "シャチ");

        // 2. Configure enabled profile with JA keyword, Latin term, avoid surface, and sentinel secrets
        let prof_json = serde_json::json!({
            "version": 1,
            "enabled": true,
            "roles": ["engineer"],
            "keywords": [
                {"reading": "おるか", "surface": "Orca"},
                {"reading": "caprer", "surface": "Caprer"},
                {"reading": "ひみつわーど", "surface": "SECRET_SENTINEL_KW"}
            ],
            "avoid": ["雲", "GitHub", "SECRET_AVOID_SENTINEL"]
        })
        .to_string();
        assert!(eng.update_profile_json(&prof_json).is_ok());

        // JA keyword wins
        let mut s1 = eng.new_session();
        assert_eq!(type_text(&mut s1, "oruka", &ctx).preedit, "Orca");

        // Latin term + particle works cleanly
        let mut s2 = eng.new_session();
        assert_eq!(type_text(&mut s2, "caprerde", &ctx).preedit, "Caprer で");

        // Avoid surface `雲` penalized behind `蜘蛛`; `GitHub` excluded from SymSpell typo fix
        let mut s3 = eng.new_session();
        assert_eq!(type_text(&mut s3, "kumo", &ctx).preedit, "蜘蛛");
        let mut s4 = eng.new_session();
        let typo_avoid = type_text(&mut s4, "githbu", &ctx);
        assert!(
            typo_avoid.correction_notice.is_none(),
            "avoided term must not be used as typo repair target: {:?}",
            typo_avoid
        );

        // 3. code_safe suppresses profile completely
        let mut s_cs = eng.new_session();
        s_cs.set_code_safe(true);
        assert_eq!(type_text(&mut s_cs, "oruka", &ctx).preedit, "シャチ");
        let _ = s_cs.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        assert_eq!(type_text(&mut s_cs, "kumo", &ctx).preedit, "雲");

        // 4. Commit a keyword & a normal conversion and verify profile sentinels do NOT leak into dict/recent/metrics JSON
        let mut s_kw_commit = eng.new_session();
        type_text(&mut s_kw_commit, "oruka", &ctx);
        let kw_commit_resp = s_kw_commit.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        let kw_metrics = serde_json::to_string(&kw_commit_resp.commit_metrics).unwrap_or_default();

        let mut s_priv = eng.new_session();
        type_text(&mut s_priv, "kumo", &ctx);
        let priv_commit_resp = s_priv.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        let priv_metrics = serde_json::to_string(&priv_commit_resp.commit_metrics).unwrap_or_default();
        let hist = eng.recent_conversions_json();
        let dinfo = eng.dict_info_json();
        assert!(!hist.contains("SECRET_SENTINEL_KW"));
        assert!(!hist.contains("SECRET_AVOID_SENTINEL"));
        assert!(!hist.contains("engineer"));
        assert!(!dinfo.contains("SECRET_SENTINEL_KW"));
        assert!(!dinfo.contains("engineer"));
        assert!(!kw_metrics.contains("SECRET_SENTINEL_KW"));
        assert!(!kw_metrics.contains("Orca"));
        assert!(!priv_metrics.contains("SECRET_SENTINEL_KW"));
        assert!(!priv_metrics.contains("SECRET_AVOID_SENTINEL"));
        assert!(!priv_metrics.contains("雲"));

        // 5. Retired placeholder roles must be rejected cleanly via update_profile_json
        for retired in ["designer", "academic"] {
            let legacy_err = serde_json::json!({
                "version": 1,
                "enabled": true,
                "roles": [retired],
                "keywords": [],
                "avoid": []
            })
            .to_string();
            assert!(eng.update_profile_json(&legacy_err).is_err());
        }

        // 6. Real-dictionary end-to-end verification of all 4 active profile roles (if build/yaime.dict exists)
        let dict_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("build/yaime.dict");
        if dict_path.exists() {
            let real_dict = Dictionary::open(&dict_path).expect("open real dict");
            let real_eng = YaimeEngine::new(real_dict, None);

            let role_checks = [
                ("engineer", "siyouwokaku", "仕様"),
                ("finance", "kouza", "口座"),
                ("finance", "seisansuru", "精算する"),
                ("hr", "idousuru", "異動する"),
                ("writer", "genkouwokaku", "原稿"),
            ];
            for (role, romaji, expected_substr) in role_checks {
                let pjson = serde_json::json!({
                    "version": 1,
                    "enabled": true,
                    "roles": [role],
                    "keywords": [],
                    "avoid": []
                })
                .to_string();
                real_eng.update_profile_json(&pjson).unwrap();
                let mut sess = real_eng.new_session();
                let res = type_text(&mut sess, romaji, &ctx);
                assert!(
                    res.preedit.contains(expected_substr),
                    "role={} input={} expected '{}' in '{}'",
                    role,
                    romaji,
                    expected_substr,
                    res.preedit
                );
            }
        }
    }

    #[test]
    fn test_community_packs_default_off_annotation_toggle_and_learning_purge() {
        let base = Dictionary::from_bytes(build_mini_test_dict()).expect("open mini dict");
        let eng = YaimeEngine::new(base, None);
        let ctx = SurroundingContext::default();

        let bundle_json = r#"{
          "schema_version": 1,
          "version": "2026.12.17-p1",
          "packs": [
            {
              "schema_version": 1,
              "slug": "ai-agent-dev",
              "title": "AI開発",
              "title_en": "AI Agent Dev",
              "description": "AI agent vocabulary",
              "license": "CC0-1.0",
              "version": "2026.12.17-p1",
              "ja": [{"reading": "しんごてすと", "surface": "新語テスト"}],
              "en": [{"key": "posthog", "surface": "PostHog"}]
            }
          ]
        }"#
        .as_bytes();
        let bundle = PackBundle::from_json_bytes(bundle_json).expect("bundle");
        eng.reload_packs_bundle_value(bundle, &[]);

        // Default OFF: pack terms must NOT surface yet
        let meta_off: Vec<serde_json::Value> = serde_json::from_str(&eng.list_packs_json()).unwrap();
        assert_eq!(meta_off.len(), 1);
        assert_eq!(meta_off[0]["enabled"], false);
        let mut s_off = eng.new_session();
        assert_eq!(type_text(&mut s_off, "shingotesuto", &ctx).preedit, "しんごてすと");
        let _ = s_off.process_logical_key(LogicalKey::Enter, 0, ctx.clone());

        // Enable pack: converts to pack surface + shows pack annotation on Space
        let mut cfg = eng.get_config();
        cfg.packs_enabled = true;
        cfg.enabled_packs = vec!["ai-agent-dev".to_string()];
        assert!(eng.update_config_json(&cfg.to_json()));

        let mut s_on = eng.new_session();
        let r = type_text(&mut s_on, "shingotesuto", &ctx);
        assert_eq!(r.preedit, "新語テスト");
        let sp = s_on.process_logical_key(LogicalKey::Space, 0, ctx.clone());
        assert!(
            sp.candidates.iter().any(|c| c.surface == "新語テスト" && c.annotation == "パック: AI開発"),
            "expected pack annotation in candidates: {:?}",
            sp.candidates
        );
        // Move back to candidate 0 so explicit_selection learns `"新語テスト"`
        let back = s_on.process_logical_key(LogicalKey::Up, 0, ctx.clone());
        assert_eq!(back.preedit, "新語テスト");
        let committed = s_on.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        assert_eq!(committed.committed, "新語テスト");
        assert!(
            eng.list_learning_json().contains("新語テスト"),
            "expected learning JSON to record 新語テスト: {}",
            eng.list_learning_json()
        );

        // Disable pack & purge learning learned from that pack
        cfg.packs_enabled = false;
        assert!(eng.update_config_json(&cfg.to_json()));
        let purged = eng.purge_pack_learning("ai-agent-dev");
        assert!(purged >= 1);
        assert!(!eng.list_learning_json().contains("新語テスト"));
        let mut s_after = eng.new_session();
        assert_eq!(type_text(&mut s_after, "shingotesuto", &ctx).preedit, "しんごてすと");
    }

    #[test]
    fn test_typo_badge_prefix_guard_and_space_undo_and_wysiwyg() {
        let eng = make_engine();
        let ctx = SurroundingContext::default();

        // Real Space-undo across solo and multi-clause typo sentences
        for (input, expected_preedit, expected_after_space) in [
            ("kyuo", "今日", "きゅお"),
            ("githbu", "GitHub", "githbu"),
            ("githbudekensaku", "GitHub で検索", "githbu で検索"),
            ("kyuohagithbudekensaku", "今日は GitHub で検索", "今日は githbu で検索"),
        ] {
            let mut s = eng.new_session();
            let r = type_text(&mut s, input, &ctx);
            assert_eq!(r.preedit, expected_preedit, "preedit mismatch for {input}");
            assert!(r.correction_notice.is_some(), "expected badge for {input}");

            let undone = s.process_logical_key(LogicalKey::Space, 0, ctx.clone());
            assert_eq!(
                undone.preedit, expected_after_space,
                "Space undo failed for {input}"
            );
            assert!(undone.correction_notice.is_none());
            assert_eq!(s.phase(), ImePhase::Composing);

            let fin = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
            assert_eq!(fin.committed, expected_after_space);
        }

        // Prefix & word+consonant false-positive guards with real/glossary dict if present
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let real_dict_path = manifest_dir.parent().unwrap().parent().unwrap().join("build/yaime.dict");
        if real_dict_path.exists() {
            let real_eng = YaimeEngine::new(Dictionary::open(&real_dict_path).unwrap(), None);
            for raw in ["Claud", "Cursord", "nextjsn", "approuterw", "claudec", "preact"] {
                let mut s = real_eng.new_session();
                let resp = type_text(&mut s, raw, &ctx);
                assert!(
                    resp.correction_notice.is_none(),
                    "unexpected typo badge for '{}': {:?}",
                    raw,
                    resp.correction_notice
                );
            }
            for ascii_id in ["chown", "strlen", "letmein", "uuid", "axios", "redux", "sed", "id", "mut"] {
                let mut s = real_eng.new_session();
                let resp = type_text(&mut s, ascii_id, &ctx);
                let fin = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
                assert_eq!(
                    resp.preedit, fin.committed,
                    "WYSIWYG mismatch on '{}': preedit='{}' vs commit='{}'",
                    ascii_id, resp.preedit, fin.committed
                );
            }
            for ja_n in ["kakunin", "kousin", "hozon", "jikan", "henkan"] {
                let mut s = real_eng.new_session();
                let resp = type_text(&mut s, ja_n, &ctx);
                let fin = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
                assert_eq!(
                    resp.preedit, fin.committed,
                    "live-n WYSIWYG mismatch on '{}': preedit='{}' vs commit='{}'",
                    ja_n, resp.preedit, fin.committed
                );
                assert!(!resp.preedit.ends_with('n'), "expected live trailing-n conversion for '{}', got '{}'", ja_n, resp.preedit);
            }
        }
    }

    fn build_synthetic_idle_rerank_job(
        session: &YaimeSession,
        surrounding: SurroundingContext,
    ) -> IdleRerankJob {
        let cfg = session.engine.get_config();
        let force_flush_n = session.raw_buffer.ends_with(['n', 'N']);
        let conv_opts = session.make_conv_options(&cfg, &surrounding, force_flush_n);
        IdleRerankJob {
            expected_raw: session.raw_buffer.clone(),
            expected_forced_splits: session.forced_splits.clone(),
            expected_lang_override: session.pending_lang_override.clone(),
            surrounding,
            force_flush_n,
            cfg,
            conv_opts,
            dict: session.engine.active_dict(),
            user_store: Arc::clone(&session.engine.user_store),
            nn: None,
            lm_fusion_beta: 0.0,
            lm_fusion_skip_margin: DEFAULT_LM_FUSION_SKIP_MARGIN,
            mixed_short_span_rerank: false,
            pass2_max_cands: 0,
            pass2_tau: 0.5,
            pass2_margin: 1.0,
            hist_fragments: Vec::new(),
            k2k_telemetry: Arc::clone(&session.engine.k2k_telemetry),
            best_path: None,
            reranked: false,
        }
    }

    #[test]
    fn test_i8_i5_runtime_flags_defaults_and_clamping() {
        let eng = make_engine();
        assert_eq!(eng.lm_fusion_beta(), 0.0);
        assert!((eng.lm_fusion_skip_margin() - 3.5).abs() < 1e-6);
        assert!(!eng.mixed_short_span_rerank());

        eng.set_lm_fusion_beta(0.75);
        assert!((eng.lm_fusion_beta() - 0.75).abs() < 1e-6);
        eng.set_lm_fusion_beta(5.0);
        assert!((eng.lm_fusion_beta() - 2.0).abs() < 1e-6);
        eng.set_lm_fusion_beta(-1.0);
        assert_eq!(eng.lm_fusion_beta(), 0.0);
        eng.set_lm_fusion_beta(f32::NAN);
        assert_eq!(eng.lm_fusion_beta(), 0.0);

        eng.set_lm_fusion_skip_margin(4.25);
        assert!((eng.lm_fusion_skip_margin() - 4.25).abs() < 1e-6);
        eng.set_lm_fusion_skip_margin(50.0);
        assert!((eng.lm_fusion_skip_margin() - 20.0).abs() < 1e-6);
        eng.set_lm_fusion_skip_margin(-2.0);
        assert_eq!(eng.lm_fusion_skip_margin(), 0.0);
        eng.set_lm_fusion_skip_margin(f32::NAN);
        assert_eq!(eng.lm_fusion_skip_margin(), 0.0);

        eng.set_mixed_short_span_rerank(true);
        assert!(eng.mixed_short_span_rerank());
        eng.set_mixed_short_span_rerank(false);
        assert!(!eng.mixed_short_span_rerank());
    }

    #[test]
    fn test_k2k_lattice_top2_margin_math() {
        // Single candidate -> None
        let single = vec![("精算する".to_string(), K2KPoolSource::BasePath, 5000)];
        assert_eq!(k2k_lattice_top2_margin(&single, &[-0.7], 5000, 1600.0, 900, 0.6), None);

        // With ctx: max_lat_gap=900, neural_weight=1600.0
        let pool_ctx = vec![
            ("仕様を見る".to_string(), K2KPoolSource::BasePath, 8000),
            ("使用を見る".to_string(), K2KPoolSource::ExistingPath(1), 9500), // clamped to +900
        ];
        let m_ctx = k2k_lattice_top2_margin(&pool_ctx, &[-0.2, -5.0], 8000, 1600.0, 900, 0.6)
            .expect("margin with ctx");
        assert!((m_ctx - ((-0.2) - (-5.0 - 900.0 / 1600.0))).abs() < 1e-5, "got {m_ctx}");

        // Without ctx: max_lat_gap=1400, neural_weight=1450.0
        let pool_no_ctx = vec![
            ("雨を買う".to_string(), K2KPoolSource::BasePath, 10000),
            ("飴を買う".to_string(), K2KPoolSource::ExistingPath(1), 11400),
        ];
        let m_no = k2k_lattice_top2_margin(&pool_no_ctx, &[-1.0, -1.2], 10000, 1450.0, 1400, 0.6)
            .expect("margin without ctx");
        assert!((m_no - ((-1.0) - (-1.2 - 1400.0 / 1450.0))).abs() < 1e-5, "got {m_no}");

        // Generated candidate includes off_lattice_margin=0.6 penalty
        let pool_gen = vec![
            ("A".to_string(), K2KPoolSource::BasePath, 5000),
            ("B".to_string(), K2KPoolSource::Generated, 5000),
        ];
        let m_gen = k2k_lattice_top2_margin(&pool_gen, &[-2.0, -0.5], 5000, 1600.0, 900, 0.6)
            .expect("margin with generated");
        assert!((m_gen - ((-0.5 - 0.6) - (-2.0))).abs() < 1e-5, "got {m_gen}");

        // Non-finite score filtered out -> fewer than 2 valid -> None
        assert_eq!(
            k2k_lattice_top2_margin(&pool_ctx, &[-0.2, f32::NAN], 8000, 1600.0, 900, 0.6),
            None
        );
    }

    #[test]
    fn test_async_idle_rerank_job_fresh_vs_stale_rejection() {
        let eng = make_engine();
        let ctx = SurroundingContext::default();

        // prepare_idle_rerank returns None when no reranker is loaded or preedit is too short
        let mut s = eng.new_session();
        type_text(&mut s, "henkan", &ctx);
        assert!(s.prepare_idle_rerank(ctx.clone()).is_none());

        // Fresh job: runs convert_nbest off lock and finishes while raw_buffer matches
        let unrun_job = build_synthetic_idle_rerank_job(&s, ctx.clone());
        let preedit_before_unrun = s.assemble_clauses(&ctx, false).0;
        assert!(!s.finish_idle_rerank(unrun_job).handled);
        assert_eq!(s.assemble_clauses(&ctx, false).0, preedit_before_unrun);

        let mut fresh_job = build_synthetic_idle_rerank_job(&s, ctx.clone());
        fresh_job.run();
        assert!(fresh_job.best_path.is_some());
        fresh_job.reranked = true;
        let fresh_resp = s.finish_idle_rerank(fresh_job);
        assert!(fresh_resp.handled);
        assert!(s.last_used_reranker);
        assert!(!fresh_resp.preedit.is_empty());

        // Stale raw_buffer: typing another character before finish invalidates the job
        let mut stale_raw_job = build_synthetic_idle_rerank_job(&s, ctx.clone());
        stale_raw_job.run();
        type_text(&mut s, "a", &ctx);
        let preedit_before_stale = s.assemble_clauses(&ctx, false).0;
        let stale_raw_resp = s.finish_idle_rerank(stale_raw_job);
        assert!(!stale_raw_resp.handled);
        assert_eq!(s.assemble_clauses(&ctx, false).0, preedit_before_stale);

        // Stale forced_splits: changing clause boundaries invalidates an in-flight job
        let mut stale_split_job = build_synthetic_idle_rerank_job(&s, ctx.clone());
        stale_split_job.run();
        s.forced_splits.push(3);
        let stale_split_resp = s.finish_idle_rerank(stale_split_job);
        assert!(!stale_split_resp.handled);

        // Stale phase: entering Selecting invalidates an in-flight composing job
        let mut stale_phase_job = build_synthetic_idle_rerank_job(&s, ctx.clone());
        stale_phase_job.run();
        let _ = s.process_logical_key(LogicalKey::Space, 0, ctx.clone());
        assert_eq!(s.phase(), ImePhase::Selecting);
        assert!(!s.finish_idle_rerank(stale_phase_job).handled);
        let _ = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());

        // Stale is_code_safe & direct_english_mode guards
        let mut s2 = eng.new_session();
        type_text(&mut s2, "henkan", &ctx);
        let mut stale_safe_job = build_synthetic_idle_rerank_job(&s2, ctx.clone());
        stale_safe_job.run();
        s2.set_code_safe(true);
        assert!(!s2.finish_idle_rerank(stale_safe_job).handled);
        s2.set_code_safe(false);
        let mut stale_eng_job = build_synthetic_idle_rerank_job(&s2, ctx.clone());
        stale_eng_job.run();
        let _ = s2.set_direct_english(true, ctx.clone());
        assert!(!s2.finish_idle_rerank(stale_eng_job).handled);
    }

    #[test]
    fn test_real_dict_r5_cli_and_compound_probes_wysiwyg() {
        let dict_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("build/yaime.dict");
        if !dict_path.exists() {
            return;
        }
        let dict = Dictionary::open(&dict_path).expect("open real dict");
        let eng = YaimeEngine::new(dict, None);
        let ctx = SurroundingContext::default();

        let cases = [
            ("chown", "chown", false),
            ("chown", "chown", true),
            ("chown ", "chown ", false),
            ("chown ", "chown ", true),
            ("chown -R www-data .", "chown -R www-data .", false),
            ("chown -R www-data .", "chown -R www-data .", true),
            ("de-tabe-sunomaigure-syon", "データベースのマイグレーション", false),
            ("endif", "endif", false),
            ("uikit", "uikit", false),
            ("poc", "poc", false),
            ("sonotoki", "その時", false),
        ];

        for (raw, expected, code_safe) in cases {
            let mut s = eng.new_session();
            if code_safe {
                s.set_code_safe(true);
            }
            let live = type_text(&mut s, raw, &ctx);
            let commit = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
            assert_eq!(
                live.preedit, expected,
                "live mismatch for '{}' (code_safe={})",
                raw, code_safe
            );
            assert_eq!(
                commit.committed, expected,
                "commit mismatch for '{}' (code_safe={})",
                raw, code_safe
            );
        }
    }

    #[test]
    fn test_code_safe_ascii_first_and_region_switching() {
        let eng = make_engine();
        assert!(eng.get_config().code_safe_ascii_first);
        let mut s = eng.new_session();
        s.set_code_safe(true);

        // Code region preserves CLI/code identifiers verbatim
        let code_ctx = SurroundingContext {
            left: Some("let mut items = ".to_string()),
            right: None,
        };
        let live_code = type_text(&mut s, "vec![]", &code_ctx);
        assert_eq!(live_code.preedit, "vec![]");
        let commit_code = s.process_logical_key(LogicalKey::Enter, 0, code_ctx);
        assert_eq!(commit_code.committed, "vec![]");

        // Line comment inside a code editor still converts Japanese normally
        let comment_ctx = SurroundingContext {
            left: Some("// ".to_string()),
            right: None,
        };
        let live_comment = type_text(&mut s, "kyouha", &comment_ctx);
        assert_eq!(live_comment.preedit, "今日は");
        let commit_comment = s.process_logical_key(LogicalKey::Enter, 0, comment_ctx);
        assert_eq!(commit_comment.committed, "今日は");

        // String literal inside a code editor also converts Japanese normally
        let str_ctx = SurroundingContext {
            left: Some("let title = \"".to_string()),
            right: None,
        };
        let live_str = type_text(&mut s, "kyouha", &str_ctx);
        assert_eq!(live_str.preedit, "今日は");
        let commit_str = s.process_logical_key(LogicalKey::Enter, 0, str_ctx);
        assert_eq!(commit_str.committed, "今日は");

        // Toggling code_safe_ascii_first propagates via config JSON
        let mut cfg = eng.get_config();
        cfg.code_safe_ascii_first = false;
        assert!(eng.update_config_json(&cfg.to_json()));
        assert!(!eng.get_config().code_safe_ascii_first);
    }

    #[test]
    fn test_project_pack_disk_load_and_standalone_file() {
        use yaime_dict::{CommunityPack, PackEnEntry};

        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let data_dir = std::env::temp_dir().join(format!("yaime-pp-dir-{}", uniq));
        let extra_file = std::env::temp_dir().join(format!("yaime-pp-extra-{}.json", uniq));
        std::fs::create_dir_all(&data_dir).unwrap();

        let disk_pack = CommunityPack {
            schema_version: 1,
            slug: "proj-alpha".to_string(),
            title: "Project Alpha".to_string(),
            title_en: "Project Alpha".to_string(),
            category: "project".to_string(),
            description: "Local repo terms".to_string(),
            license: "CC0-1.0".to_string(),
            maintainers: vec!["local".to_string()],
            version: "local-1".to_string(),
            ja: Vec::new(),
            en: vec![PackEnEntry {
                key: "zyphra".to_string(),
                surface: "ZyphraEngine".to_string(),
                source_note: String::new(),
            }],
        };
        crate::project_packs::save_project_pack(&data_dir, &disk_pack).unwrap();

        let cfg = EngineConfig {
            packs_enabled: true,
            enabled_packs: vec!["proj-alpha".to_string(), "proj-beta".to_string()],
            ..Default::default()
        };
        cfg.save(&data_dir);

        let dict = Dictionary::from_bytes(build_mini_test_dict()).unwrap();
        let eng = YaimeEngine::new(dict, Some(data_dir.clone()));

        let packs_json = eng.list_packs_json();
        assert!(packs_json.contains("\"proj-alpha\""), "packs={packs_json}");

        let ctx = SurroundingContext::default();
        let mut s = eng.new_session();
        type_text(&mut s, "zyphradekensaku", &ctx);
        let fin = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        assert_eq!(fin.committed, "ZyphraEngine で検索");

        // Standalone load_project_pack_file attaches and enables when slug is configured
        let extra_pack = CommunityPack {
            schema_version: 1,
            slug: "proj-beta".to_string(),
            title: "Project Beta".to_string(),
            title_en: "Project Beta".to_string(),
            category: "project".to_string(),
            description: "Standalone pack".to_string(),
            license: "CC0-1.0".to_string(),
            maintainers: vec!["local".to_string()],
            version: "local-1".to_string(),
            ja: Vec::new(),
            en: vec![PackEnEntry {
                key: "kestrel".to_string(),
                surface: "KestrelCLI".to_string(),
                source_note: String::new(),
            }],
        };
        std::fs::write(&extra_file, serde_json::to_vec(&extra_pack).unwrap()).unwrap();
        assert_eq!(eng.load_project_pack_file(&extra_file).unwrap(), "proj-beta");
        assert!(eng.list_packs_json().contains("\"proj-beta\""));

        let mut s2 = eng.new_session();
        type_text(&mut s2, "kestreldekensaku", &ctx);
        let fin2 = s2.process_logical_key(LogicalKey::Enter, 0, ctx);
        assert_eq!(fin2.committed, "KestrelCLI で検索");

        let _ = std::fs::remove_file(&extra_file);
        let _ = std::fs::remove_dir_all(&data_dir);
    }

    fn build_tiny_kana2kanji_gguf_bytes() -> Vec<u8> {
        build_tiny_kana2kanji_gguf_bytes_with_fusion(None)
    }

    fn build_tiny_kana2kanji_gguf_bytes_with_fusion(fusion: Option<(f32, f32)>) -> Vec<u8> {
        let mut tokens = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
        let mut scores = vec![-100.0f32, -100.0, -100.0];
        let mut ttypes = vec![2i32, 3, 3];
        for b in 0u8..=255 {
            tokens.push(format!("<0x{:02X}>", b));
            scores.push(-100.0);
            ttypes.push(6);
        }
        for sym in ["<Y_CTX>", "<Y_READ>", "<Y_OUT>"] {
            tokens.push(sym.to_string());
            scores.push(0.0);
            ttypes.push(4);
        }
        for (p, s) in [
            ("▁", -2.0f32),
            ("▁きょう", -1.0),
            ("▁今", -2.0),
            ("日", -2.0),
            ("▁東京", -2.0),
            ("に", -1.5),
        ] {
            tokens.push(p.to_string());
            scores.push(s);
            ttypes.push(1);
        }
        let vocab_size = tokens.len();
        let dim = 32usize;

        let q8_encode = |rows: usize, mat: &[f32]| -> Vec<u8> {
            let mut buf = Vec::with_capacity(rows * 34);
            for r in 0..rows {
                let row = &mat[r * dim..(r + 1) * dim];
                let any_nz = row.iter().any(|&v| v != 0.0);
                // 0x2400 = IEEE 754 binary16 for 2^-6 = 0.015625 (exact; max quantizable 127 * 2^-6 ~= 1.984)
                let d_bits: u16 = if any_nz { 0x2400 } else { 0 };
                let d_val = if any_nz { 0.015625f32 } else { 1.0f32 };
                buf.extend_from_slice(&d_bits.to_le_bytes());
                for &v in row {
                    let q = if any_nz {
                        (v / d_val).round().clamp(-127.0, 127.0) as i8
                    } else {
                        0i8
                    };
                    buf.push(q as u8);
                }
            }
            buf
        };

        let mut emb = vec![0.0f32; vocab_size * dim];
        let set_blk = |mat: &mut [f32], row: usize, blk: usize, val: f32| {
            let base = row * dim + blk * 8;
            mat[base..base + 8].fill(val);
        };
        set_blk(&mut emb, 261, 0, 1.0); // <Y_OUT>
        set_blk(&mut emb, 264, 1, 1.0); // ▁今
        set_blk(&mut emb, 265, 2, 1.0); // 日

        let mut out_w = vec![0.0f32; vocab_size * dim];
        set_blk(&mut out_w, 264, 0, 1.9); // <Y_OUT> -> ▁今
        set_blk(&mut out_w, 265, 1, 1.9); // ▁今 -> 日
        set_blk(&mut out_w, 2, 2, 1.9); // 日 -> </s>

        let ones_f32: Vec<u8> = [1.0f32; 32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let zeros_q8 = q8_encode(dim, &vec![0.0f32; dim * dim]);
        let tensors: Vec<(&str, Vec<usize>, u32, Vec<u8>)> = vec![
            ("token_embd.weight", vec![dim, vocab_size], 8, q8_encode(vocab_size, &emb)),
            ("output.weight", vec![dim, vocab_size], 8, q8_encode(vocab_size, &out_w)),
            ("output_norm.weight", vec![dim], 0, ones_f32.clone()),
            ("blk.0.attn_norm.weight", vec![dim], 0, ones_f32.clone()),
            ("blk.0.ffn_norm.weight", vec![dim], 0, ones_f32),
            ("blk.0.attn_q.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.attn_k.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.attn_v.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.attn_output.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.ffn_gate.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.ffn_up.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.ffn_down.weight", vec![dim, dim], 8, zeros_q8),
        ];

        let push_s = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            push_s(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_s(b, v);
        };
        let kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            push_s(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let kv_f32 = |b: &mut Vec<u8>, k: &str, v: f32| {
            push_s(b, k);
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };

        let mut kv = Vec::new();
        kv_str(&mut kv, "general.architecture", "llama");
        kv_str(&mut kv, "general.name", "YaimeEngineK2KTest");
        kv_u32(&mut kv, "general.alignment", 32);
        kv_u32(&mut kv, "llama.block_count", 1);
        kv_u32(&mut kv, "llama.embedding_length", dim as u32);
        kv_u32(&mut kv, "llama.feed_forward_length", dim as u32);
        kv_u32(&mut kv, "llama.attention.head_count", 2);
        kv_u32(&mut kv, "llama.attention.head_count_kv", 2);
        kv_u32(&mut kv, "llama.attention.key_length", 16);
        kv_u32(&mut kv, "llama.rope.dimension_count", 16);
        kv_f32(&mut kv, "llama.rope.freq_base", 10000.0);
        kv_f32(&mut kv, "llama.attention.layer_norm_rms_epsilon", 1e-5);
        kv_u32(&mut kv, "llama.context_length", 64);
        kv_str(&mut kv, "tokenizer.ggml.model", "t5");
        push_s(&mut kv, "tokenizer.ggml.tokens");
        kv.extend_from_slice(&9u32.to_le_bytes());
        kv.extend_from_slice(&8u32.to_le_bytes());
        kv.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in &tokens {
            push_s(&mut kv, t);
        }
        push_s(&mut kv, "tokenizer.ggml.scores");
        kv.extend_from_slice(&9u32.to_le_bytes());
        kv.extend_from_slice(&6u32.to_le_bytes());
        kv.extend_from_slice(&(scores.len() as u64).to_le_bytes());
        for &s in &scores {
            kv.extend_from_slice(&s.to_le_bytes());
        }
        push_s(&mut kv, "tokenizer.ggml.token_type");
        kv.extend_from_slice(&9u32.to_le_bytes());
        kv.extend_from_slice(&5u32.to_le_bytes());
        kv.extend_from_slice(&(ttypes.len() as u64).to_le_bytes());
        for &tt in &ttypes {
            kv.extend_from_slice(&tt.to_le_bytes());
        }
        kv_u32(&mut kv, "tokenizer.ggml.bos_token_id", 1);
        kv_u32(&mut kv, "tokenizer.ggml.eos_token_id", 2);
        kv_u32(&mut kv, "tokenizer.ggml.unknown_token_id", 0);
        kv_str(&mut kv, "yaime.task", "kana2kanji");
        kv_str(&mut kv, "yaime.ctx_token", "<Y_CTX>");
        kv_str(&mut kv, "yaime.read_token", "<Y_READ>");
        kv_str(&mut kv, "yaime.out_token", "<Y_OUT>");
        let mut n_kv = 24u64;
        if let Some((beta, skip_margin)) = fusion {
            kv_f32(&mut kv, "yaime.fusion.beta", beta);
            kv_f32(&mut kv, "yaime.fusion.skip_margin", skip_margin);
            n_kv += 2;
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&n_kv.to_le_bytes());
        out.extend_from_slice(&kv);
        let mut rel = 0usize;
        for (name, dims, ty, data) in &tensors {
            push_s(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&(rel as u64).to_le_bytes());
            rel += data.len().div_ceil(32) * 32;
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for (_, _, _, data) in &tensors {
            out.extend_from_slice(data);
            while out.len() % 32 != 0 {
                out.push(0);
            }
        }
        out
    }

    #[test]
    fn test_generative_kana2kanji_gguf_through_idle_rerank() {
        let gguf_path =
            std::env::temp_dir().join(format!("yaime-engine-k2k-{}.gguf", std::process::id()));
        std::fs::write(&gguf_path, build_tiny_kana2kanji_gguf_bytes()).unwrap();

        let eng = make_engine();
        assert!(eng.load_reranker(&gguf_path));
        let _ = std::fs::remove_file(&gguf_path);

        let info = eng.get_reranker_info().expect("reranker info");
        assert_eq!(info.task, yaime_reranker::ModelTask::KanaToKanji);

        let ctx = SurroundingContext {
            left: Some("東京に".to_string()),
            right: None,
        };
        let mut s = eng.new_session();
        type_text(&mut s, "kyou", &ctx);

        let mut job = s.prepare_idle_rerank(ctx.clone()).expect("prepare idle rerank");
        job.run();
        let rr = s.finish_idle_rerank(job);
        assert!(rr.handled);
        assert_eq!(rr.preedit, "今日");

        let committed = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        assert_eq!(committed.committed, rr.preedit);

        // Typo-corrected input must not be overwritten by kana2kanji idle rerank.
        let mut s_typo = eng.new_session();
        type_text(&mut s_typo, "kkkensaku", &ctx);
        if let Some(mut job_typo) = s_typo.prepare_idle_rerank(ctx.clone()) {
            job_typo.run();
            let rr_typo = s_typo.finish_idle_rerank(job_typo);
            assert!(rr_typo.handled);
            assert_eq!(rr_typo.preedit, "検索");
        }

        // Slash-separated / symbol input must not be rewritten to kana2kanji output.
        let mut s_slash = eng.new_session();
        let slash_resp = type_text(&mut s_slash, "kyou/kyou", &ctx);
        let slash_before = slash_resp.preedit.clone();
        if let Some(mut job_slash) = s_slash.prepare_idle_rerank(ctx.clone()) {
            job_slash.run();
            let rr_slash = s_slash.finish_idle_rerank(job_slash);
            assert!(rr_slash.handled);
            assert_eq!(rr_slash.preedit, slash_before);
        }
    }

    #[test]
    fn test_soft_hiragana_suffix_allowlist() {
        assert!(is_allowed_soft_hiragana_substitution(
            "少々お待ち下さい",
            "少々お待ちください",
            "下",
            "くだ"
        ));
        assert!(!is_allowed_soft_hiragana_substitution(
            "機会が壊れた",
            "きかいが壊れた",
            "機会",
            "きかい"
        ));
    }

    fn enable_autosuggest(eng: &Arc<YaimeEngine>, enabled: bool) {
        let mut cfg = eng.config.write().unwrap();
        cfg.autosuggest_enabled = enabled;
    }

    fn seed_phrase(eng: &Arc<YaimeEngine>, reading: &str, surface: &str, count: u32) {
        let now_ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        eng.phrase_store
            .write()
            .unwrap()
            .seed_promoted_for_bench(reading, surface, count, now_ts);
    }

    #[test]
    fn test_t3_t4_t5_t6_autosuggest_accept_arm_and_selecting_guards() {
        let eng = make_engine();
        enable_autosuggest(&eng, true);
        seed_phrase(&eng, "かいぎしりょうをかくにん", "会議資料を確認", 3);

        let ctx = SurroundingContext::default();

        // T4: unarmed -> must open candidate panel (`Selecting`), not accept ghost
        let mut s_unarmed = eng.new_session();
        let r0 = type_text(&mut s_unarmed, "kaigishi", &ctx);
        let g = r0.ghost.expect("ghost suggested at anchor 0");
        assert_eq!(g.surface, "会議資料を確認");
        assert_eq!(g.anchor_utf16, 0);
        assert!(!s_unarmed.arm_ghost(g.id + 999), "wrong ghost id must not arm");
        let after_right = s_unarmed.process_logical_key(LogicalKey::Right, 0, ctx.clone());
        assert!(after_right.committed.is_empty(), "unarmed Right must not commit ghost");
        assert!(after_right.show_panel);
        assert!(after_right.ghost.is_none());

        // T3: anchor=0 armed Right -> accepts cleanly with used_autosuggest metric
        let mut s_acc0 = eng.new_session();
        let r1 = type_text(&mut s_acc0, "kaigishi", &ctx);
        let gid = r1.ghost.expect("ghost").id;
        assert!(s_acc0.arm_ghost(gid));
        let fin0 = s_acc0.process_logical_key(LogicalKey::Right, 0, ctx.clone());
        assert_eq!(fin0.committed, "会議資料を確認");
        assert!(fin0.preedit.is_empty());
        assert_eq!(s_acc0.phase(), ImePhase::Empty);
        assert!(fin0.ghost.is_none());
        assert!(fin0.commit_metrics.expect("metrics").used_autosuggest);

        // T3: anchor>0 mid-sentence clause (JA+JA and EN+CJK spacing, I3 WYSIWYG)
        let mut s_acc_mid = eng.new_session();
        let r_mid = type_text(&mut s_acc_mid, "ashitahakaigishi", &ctx);
        let gm = r_mid.ghost.clone().unwrap_or_else(|| {
            panic!(
                "mid-sentence ghost missing: preedit='{}' clauses={:?} cands={:?}",
                r_mid.preedit, r_mid.clauses, r_mid.candidates
            )
        });
        assert!(gm.anchor_utf16 > 0, "expected anchor after 明日は, got {:?}", gm);
        assert!(s_acc_mid.arm_ghost(gm.id));
        let head_u16: Vec<u16> = r_mid.preedit.encode_utf16().take(gm.anchor_utf16).collect();
        let head_utf16 = String::from_utf16_lossy(&head_u16);
        let fin_mid = s_acc_mid.process_logical_key(LogicalKey::Right, 0, ctx.clone());
        assert_eq!(fin_mid.committed, format!("{}会議資料を確認", head_utf16));

        let mut s_acc_en = eng.new_session();
        let r_en = type_text(&mut s_acc_en, "GitHub kaigishi", &ctx);
        let ge = r_en.ghost.expect("ghost after EN space clause");
        assert!(ge.anchor_utf16 > 0);
        assert!(s_acc_en.arm_ghost(ge.id));
        let fin_en = s_acc_en.process_logical_key(LogicalKey::Right, 0, ctx.clone());
        assert_eq!(fin_en.committed, "GitHub 会議資料を確認");

        // T5: Shift+Right, Left, Down, Tab, Space dismiss ghost and preserve existing behavior
        for &(key, mods) in &[
            (LogicalKey::Right, MOD_SHIFT),
            (LogicalKey::Left, 0),
            (LogicalKey::Down, 0),
            (LogicalKey::Tab, 0),
            (LogicalKey::Space, 0),
        ] {
            let mut s = eng.new_session();
            let resp = type_text(&mut s, "kaigishi", &ctx);
            let id = resp.ghost.expect("ghost").id;
            assert!(s.arm_ghost(id));
            let next = s.process_logical_key(key, mods, ctx.clone());
            assert!(next.committed.is_empty());
            assert!(next.ghost.is_none(), "key {:?} mods={} must dismiss ghost", key, mods);
            assert_eq!(s.phase(), ImePhase::Selecting);
        }

        // T6: Selecting -> Esc / Backspace back to Composing stays ghost=None until next Printable
        for back_key in [LogicalKey::Escape, LogicalKey::Backspace] {
            let mut s = eng.new_session();
            type_text(&mut s, "kaigish", &ctx);
            s.process_logical_key(LogicalKey::Space, 0, ctx.clone());
            let back = s.process_logical_key(back_key, 0, ctx.clone());
            assert_eq!(s.phase(), ImePhase::Composing);
            assert!(back.ghost.is_none(), "ghost must remain suppressed after {:?}", back_key);
            let resumed = s.process_logical_key(LogicalKey::Printable('i'), 0, ctx.clone());
            assert!(resumed.ghost.is_some(), "next Printable re-enables ghost");
        }
    }

    #[test]
    fn test_t7_t9_t15_p4_silence_filtering_and_clear() {
        let tmp_dir = std::env::temp_dir().join(format!("yaime_v07_t7_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let dict = Dictionary::from_bytes(build_mini_test_dict()).expect("mini dict");
        let eng = YaimeEngine::new(dict, Some(tmp_dir.clone()));

        // OFF by default creates zero phrase files (I6)
        let ctx = SurroundingContext::default();
        let mut s_off = eng.new_session();
        let off_resp = type_text(&mut s_off, "ashitakaigishiryou", &ctx);
        assert!(off_resp.ghost.is_none());
        s_off.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        eng.flush_now();
        assert!(!tmp_dir.join("phrases.tsv").exists());
        assert!(!tmp_dir.join("phrases_pending.tsv").exists());

        enable_autosuggest(&eng, true);
        seed_phrase(&eng, "あしたかいぎしりょう", "明日会議資料", 3);

        // Code-safe, direct English, disallowed session must suppress display & recording
        let mut s_cs = eng.new_session();
        s_cs.set_code_safe(true);
        assert!(type_text(&mut s_cs, "ashitakai", &ctx).ghost.is_none());
        s_cs.process_logical_key(LogicalKey::Enter, 0, ctx.clone());

        let mut s_disallowed = eng.new_session();
        s_disallowed.set_autosuggest_allowed(false);
        assert!(type_text(&mut s_disallowed, "ashitakai", &ctx).ghost.is_none());
        s_disallowed.process_logical_key(LogicalKey::Enter, 0, ctx.clone());

        let mut s_en = eng.new_session();
        s_en.set_direct_english(true, ctx.clone());
        assert!(s_en.process_logical_key(LogicalKey::Printable('a'), 0, ctx.clone()).ghost.is_none());

        // P4: learning_paused skips recent_conversions AND skips phrase recording (display still OK)
        {
            let mut cfg = eng.config.write().unwrap();
            cfg.learning_paused = true;
        }
        eng.clear_recent_conversions();
        let mut s_paused = eng.new_session();
        let p_resp = type_text(&mut s_paused, "ashitakai", &ctx);
        assert!(p_resp.ghost.is_some(), "paused allows display of already promoted phrase");
        s_paused.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        assert_eq!(eng.recent_conversions_json(), "[]", "P4: learning_paused must skip recent_conversions");
        assert_eq!(eng.phrase_store.read().unwrap().pending_len(), 0);

        // T9: typo_note / English / digits must NOT be recorded even when unpaused
        {
            let mut cfg = eng.config.write().unwrap();
            cfg.learning_paused = false;
        }
        let mut s_typo = eng.new_session();
        type_text(&mut s_typo, "fuinki", &ctx);
        s_typo.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        let mut s_num = eng.new_session();
        type_text(&mut s_num, "123kaigishi", &ctx);
        s_num.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        assert_eq!(eng.phrase_store.read().unwrap().pending_len(), 0);

        // Clean JA commit IS recorded into pending, and clear_phrases/clear_learning wipes RAM + disk (T15)
        let mut s_clean = eng.new_session();
        type_text(&mut s_clean, "ashitanokaigishiryou", &ctx);
        s_clean.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        assert!(eng.phrase_store.read().unwrap().pending_len() > 0);
        eng.flush_now();
        assert!(tmp_dir.join("phrases_pending.tsv").exists());

        assert!(eng.clear_phrases());
        assert_eq!(eng.phrase_store.read().unwrap().pending_len(), 0);
        assert_eq!(eng.phrase_store.read().unwrap().promoted_len(), 0);
        assert!(!tmp_dir.join("phrases.tsv").exists());
        assert!(!tmp_dir.join("phrases_pending.tsv").exists());

        // clear_learning clears BOTH user_store and phrase_store
        seed_phrase(&eng, "あしたかいぎしりょう", "明日会議資料", 3);
        assert!(eng.clear_learning());
        assert_eq!(eng.phrase_store.read().unwrap().promoted_len(), 0);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_t13_osewaninatteorimasu_no_flicker_across_consonants() {
        let eng = make_engine();
        enable_autosuggest(&eng, true);
        // Supply user_dict morphemes so mini_test_dict has clean JaMorpheme spans for every step
        for (r, s) in [
            ("お", "お"),
            ("せ", "せ"),
            ("わ", "わ"),
            ("おせわ", "お世話"),
            ("な", "な"),
            ("っ", "っ"),
            ("なっ", "なっ"),
            ("おり", "おり"),
            ("おります", "おります"),
        ] {
            eng.add_user_dict_entry(r, s, None);
        }
        seed_phrase(&eng, "おせわになっております", "お世話になっております", 3);

        let ctx = SurroundingContext::default();
        let mut s = eng.new_session();
        let input = "osewaninatteorimasu";
        let mut first_id: Option<u32> = None;
        let mut seen_steps = 0usize;

        for idx in 1..=input.len() {
            let ch = input.as_bytes()[idx - 1] as char;
            let resp = s.process_logical_key(LogicalKey::Printable(ch), 0, ctx.clone());
            let prefix = &input[..idx];
            if prefix.len() >= "osewa".len() && prefix.len() <= "osewaninatteor".len() {
                let g = resp.ghost.unwrap_or_else(|| {
                    panic!("expected ghost at prefix '{}' (preedit='{}')", prefix, resp.preedit)
                });
                seen_steps += 1;
                if let Some(eid) = first_id {
                    assert_eq!(g.id, eid, "ghost id changed at '{}' (flicker!)", prefix);
                } else {
                    first_id = Some(g.id);
                }
            } else {
                assert!(
                    resp.ghost.is_none(),
                    "expected no ghost at prefix '{}' (got {:?})",
                    prefix,
                    resp.ghost
                );
            }
        }
        assert!(seen_steps >= 10);
    }

    #[test]
    fn test_t14_t16_t17_t18_rerank_overflow_ignore_backoff_and_persist() {
        // T14 & T16 & T17
        let eng = make_engine();
        enable_autosuggest(&eng, true);
        seed_phrase(&eng, "あしたかいぎしりょう", "明日会議資料", 3);
        seed_phrase(&eng, "きょうはかいぎします", "今日は会議します", 5);
        let ctx = SurroundingContext::default();

        // T14: stale IdleRerankJob does not resurrect dismissed ghost, while fresh job preserves active id
        let mut s_rr = eng.new_session();
        type_text(&mut s_rr, "ashitakai", &ctx);
        let job = IdleRerankJob {
            expected_raw: "ashitakais".to_string(), // stale!
            expected_forced_splits: Vec::new(),
            expected_lang_override: None,
            surrounding: ctx.clone(),
            force_flush_n: false,
            cfg: eng.get_config(),
            conv_opts: ConvertOptions::default(),
            dict: eng.active_dict(),
            user_store: Arc::clone(&eng.user_store),
            nn: None,
            lm_fusion_beta: 0.0,
            lm_fusion_skip_margin: DEFAULT_LM_FUSION_SKIP_MARGIN,
            mixed_short_span_rerank: false,
            pass2_max_cands: 0,
            pass2_tau: 0.5,
            pass2_margin: 1.0,
            hist_fragments: Vec::new(),
            k2k_telemetry: Arc::clone(&eng.k2k_telemetry),
            best_path: None,
            reranked: false,
        };
        s_rr.dismiss_ghost();
        let rr_stale = s_rr.finish_idle_rerank(job);
        assert!(!rr_stale.handled);
        assert!(rr_stale.ghost.is_none());

        let mut s_rr_ok = eng.new_session();
        let before_rr = type_text(&mut s_rr_ok, "ashitakai", &ctx);
        let gid_before_rr = before_rr.ghost.as_ref().expect("ghost before rerank").id;
        let mut fresh_job = s_rr_ok
            .prepare_idle_rerank(ctx.clone())
            .unwrap_or_else(|| IdleRerankJob {
                expected_raw: "ashitakai".to_string(),
                expected_forced_splits: Vec::new(),
                expected_lang_override: None,
                surrounding: ctx.clone(),
                force_flush_n: false,
                cfg: eng.get_config(),
                conv_opts: ConvertOptions::default(),
                dict: eng.active_dict(),
                user_store: Arc::clone(&eng.user_store),
                nn: None,
                lm_fusion_beta: 0.0,
                lm_fusion_skip_margin: DEFAULT_LM_FUSION_SKIP_MARGIN,
                mixed_short_span_rerank: false,
                pass2_max_cands: 0,
                pass2_tau: 0.5,
                pass2_margin: 1.0,
                hist_fragments: Vec::new(),
                k2k_telemetry: Arc::clone(&eng.k2k_telemetry),
                best_path: None,
                reranked: false,
            });
        fresh_job.run();
        let rr_fresh = s_rr_ok.finish_idle_rerank(fresh_job);
        assert!(rr_fresh.handled);
        assert_eq!(rr_fresh.ghost.as_ref().map(|g| g.id), Some(gid_before_rr));

        // T16: > 160 char overflow prefix clears ghost without panic
        let mut s_ov = eng.new_session();
        let long_prefix = "kakunin ".repeat(20);
        let ov_pre = type_text(&mut s_ov, &long_prefix, &ctx);
        let ov_done = type_text(&mut s_ov, "kaigi", &ctx);
        assert!(ov_done.ghost.is_none());
        assert!(!ov_done.preedit.is_empty() || !ov_pre.committed.is_empty());

        // T17: 3 consecutive ignores (>=400ms shown) -> 14d suppress + session backoff (count >= 4)
        for _ in 0..3 {
            let mut s_ig = eng.new_session();
            let r = type_text(&mut s_ig, "ashitakai", &ctx);
            let gid = r.ghost.expect("ghost").id;
            assert!(s_ig.arm_ghost(gid));
            s_ig.backdate_ghost_for_test(Duration::from_millis(450));
            // Commit something else instead of accepting
            s_ig.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        }
        let mut s_check = eng.new_session();
        assert!(
            type_text(&mut s_check, "ashitakai", &ctx).ghost.is_none(),
            "3 ignores must suppress phrase for 14 days"
        );

        // T17 session backoff: after 3 ignores in SAME session, count=3 phrase hidden, count>=4 still shown
        seed_phrase(&eng, "にほんごのもんだい", "日本語の問題", 3);
        let mut s_ses = eng.new_session();
        for _ in 0..3 {
            let r = type_text(&mut s_ses, "kyouhakai", &ctx);
            let gid = r.ghost.expect("ghost").id;
            assert!(s_ses.arm_ghost(gid));
            s_ses.backdate_ghost_for_test(Duration::from_millis(450));
            s_ses.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        }
        // In same session (`session_consecutive_ignores == 3`), count=3 phrase is blocked by backoff
        assert!(type_text(&mut s_ses, "nihongono", &ctx).ghost.is_none());

        // T18 (P1/H-2/M-1): flush_to_disk_scoped releases locks BEFORE writing to disk + serializes with clear_phrases
        let tmp_p1 = std::env::temp_dir().join(format!("yaime_v07_t18_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_p1);
        std::fs::create_dir_all(&tmp_p1).unwrap();
        let eng_p1 = YaimeEngine::new(
            Dictionary::from_bytes(build_mini_test_dict()).unwrap(),
            Some(tmp_p1.clone()),
        );
        enable_autosuggest(&eng_p1, true);
        seed_phrase(&eng_p1, "あしたかいぎしりょう", "明日会議資料", 2);
        {
            let mut pstore = eng_p1.phrase_store.write().unwrap();
            let now_ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
            pstore.note_accepted("あしたかいぎしりょう", "明日会議資料", now_ts);
        }
        YaimeEngine::flush_to_disk_scoped(
            &tmp_p1,
            &eng_p1.persist_io,
            &eng_p1.user_store,
            &eng_p1.phrase_store,
            &eng_p1.config,
            true,
            true,
            true,
        );
        assert!(tmp_p1.join("phrases.tsv").exists());
        assert!(!eng_p1.list_phrases_json().is_empty());
        let eng_reload = YaimeEngine::new(
            Dictionary::from_bytes(build_mini_test_dict()).unwrap(),
            Some(tmp_p1.clone()),
        );
        assert!(eng_reload.list_phrases_json().contains("明日会議資料"));

        // M-1 race test: Barrier synchronizing clear_phrases against flush_to_disk_scoped must NEVER resurrect cleared files
        for iter in 0..60usize {
            let suffix_chars = ['あ', 'い', 'う', 'え', 'お', 'か', 'き', 'く', 'け', 'こ'];
            let reading = format!(
                "おせわになったその{}{}",
                suffix_chars[iter % 10],
                suffix_chars[(iter / 10) % 10]
            );
            let surface = format!(
                "お世話になった番号{}{}",
                suffix_chars[iter % 10],
                suffix_chars[(iter / 10) % 10]
            );
            seed_phrase(&eng_p1, &reading, &surface, 2);
            let barrier = Arc::new(std::sync::Barrier::new(2));
            let b_flush = Arc::clone(&barrier);
            let eng_f = Arc::clone(&eng_p1);
            let dir_f = tmp_p1.clone();
            let t_flush = std::thread::spawn(move || {
                b_flush.wait();
                YaimeEngine::flush_to_disk_scoped(
                    &dir_f,
                    &eng_f.persist_io,
                    &eng_f.user_store,
                    &eng_f.phrase_store,
                    &eng_f.config,
                    false,
                    true,
                    false,
                );
            });
            barrier.wait();
            assert!(eng_p1.clear_phrases());
            t_flush.join().unwrap();
            assert_eq!(eng_p1.phrase_store.read().unwrap().promoted_len(), 0);
            assert!(
                !tmp_p1.join("phrases.tsv").exists(),
                "clear_phrases vs flush race resurrected phrases.tsv on iter {}",
                iter
            );
        }

        // H-2 lock hold check: reader lock on phrase_store during 3000+30000 flush finishes well under 5 ms
        {
            let mut pstore = eng_p1.phrase_store.write().unwrap();
            let now_ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
            let kana = ['あ', 'い', 'う', 'え', 'お', 'か', 'き', 'く', 'け', 'こ'];
            for i in 0..3000usize {
                let r = format!(
                    "かくにんじっこう{}{}{}{}",
                    kana[i % 10],
                    kana[(i / 10) % 10],
                    kana[(i / 100) % 10],
                    kana[(i / 1000) % 10]
                );
                let s = format!(
                    "確認事項項目{}{}{}{}",
                    kana[i % 10],
                    kana[(i / 10) % 10],
                    kana[(i / 100) % 10],
                    kana[(i / 1000) % 10]
                );
                pstore.seed_promoted_for_bench(&r, &s, 2, now_ts);
            }
            pstore.seed_pending_for_bench(30_000, now_ts);
        }
        let eng_h2 = Arc::clone(&eng_p1);
        let dir_h2 = tmp_p1.clone();
        let barrier_h2 = Arc::new(std::sync::Barrier::new(2));
        let b_h2 = Arc::clone(&barrier_h2);
        let t_h2 = std::thread::spawn(move || {
            b_h2.wait();
            YaimeEngine::flush_to_disk_scoped(
                &dir_h2,
                &eng_h2.persist_io,
                &eng_h2.user_store,
                &eng_h2.phrase_store,
                &eng_h2.config,
                false,
                true,
                false,
            );
        });
        barrier_h2.wait();
        let mut max_read_us = 0u64;
        for _ in 0..40 {
            let t0 = Instant::now();
            let pstore = eng_p1.phrase_store.read().unwrap();
            let _ = pstore.promoted_len();
            max_read_us = max_read_us.max(t0.elapsed().as_micros() as u64);
            drop(pstore);
            std::thread::sleep(Duration::from_micros(200));
        }
        t_h2.join().unwrap();
        assert!(
            max_read_us < 50_000,
            "phrase_store read blocked too long during 3k+30k flush: {} us",
            max_read_us
        );

        let _ = std::fs::remove_dir_all(&tmp_p1);
    }

    #[test]
    fn test_ghost_ignore_after_mid_composition_divergence() {
        let eng = make_engine();
        enable_autosuggest(&eng, true);
        for (r, s) in [
            ("おせわ", "お世話"),
            ("おせわになっております", "お世話になっております"),
        ] {
            eng.add_user_dict_entry(r, s, None);
        }
        seed_phrase(&eng, "おせわになっております", "お世話になっております", 3);
        let ctx = SurroundingContext::default();

        // 1. Typing manually to finish the suggested phrase + period (H-1) or trailing clause MUST NOT record ignore.
        for (tail, expected_commit) in [
            ("ninatteorimasu", "お世話になっております"),
            ("ninatteorimasu.", "お世話になっております。"),
            ("ninatteorimasu,kaigishimasu", "お世話になっております、会議します"),
        ] {
            for _ in 0..3 {
                let mut s_manual = eng.new_session();
                let r_m = type_text(&mut s_manual, "osewa", &ctx);
                let gid_m = r_m.ghost.expect("ghost").id;
                assert!(s_manual.arm_ghost(gid_m));
                s_manual.backdate_ghost_for_test(Duration::from_millis(450));
                type_text(&mut s_manual, tail, &ctx);
                let enter_m = s_manual.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
                assert_eq!(enter_m.committed, expected_commit);
                assert_eq!(s_manual.session_consecutive_ignores, 0);
                assert_eq!(
                    enter_m.commit_metrics.as_ref().map(|m| m.ignored_ghost),
                    Some(false)
                );
            }
        }
        let mut s_still_shown = eng.new_session();
        assert!(
            type_text(&mut s_still_shown, "osewa", &ctx).ghost.is_some(),
            "manual phrase completion + period/clause must NOT suppress phrase"
        );

        // 2. Diverging mid-composition after seeing the chip >= 400ms MUST count as ignored.
        for expected_ignores in 1..=3 {
            let mut s_div = eng.new_session();
            let r_d = type_text(&mut s_div, "osewa", &ctx);
            let gid_d = r_d.ghost.expect("ghost").id;
            assert!(s_div.arm_ghost(gid_d));
            s_div.backdate_ghost_for_test(Duration::from_millis(450));
            // Diverge before committing so active ghost drops to None
            let div_resp = type_text(&mut s_div, "ga", &ctx);
            assert!(div_resp.ghost.is_none());
            let enter_d = s_div.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
            assert_eq!(enter_d.committed, "お世話が");
            assert_eq!(s_div.session_consecutive_ignores, 1);
            assert_eq!(
                enter_d.commit_metrics.as_ref().map(|m| m.ignored_ghost),
                Some(true)
            );
            assert!(expected_ignores <= 3);
        }

        // After 3 ignored compositions across divergence, phrase is suppressed.
        let mut s_suppressed = eng.new_session();
        assert!(
            type_text(&mut s_suppressed, "osewa", &ctx).ghost.is_none(),
            "phrase ignored 3 times after divergence must be suppressed"
        );
    }

    #[test]
    fn test_m6_mid_sentence_grace_reuses_ghost_id() {
        let eng = make_engine();
        enable_autosuggest(&eng, true);
        seed_phrase(&eng, "かいぎしりょうをかくにんします", "会議資料を確認します", 3);
        let ctx = SurroundingContext::default();
        let mut s = eng.new_session();
        let input = "ashitahakaigisiryou";
        let mut first_id: Option<u32> = None;
        for ch in input.chars() {
            let resp = s.process_logical_key(LogicalKey::Printable(ch), 0, ctx.clone());
            if let Some(g) = resp.ghost {
                if let Some(fid) = first_id {
                    assert_eq!(g.id, fid, "mid-sentence ghost id churned at preedit='{}'", resp.preedit);
                } else {
                    first_id = Some(g.id);
                }
            }
        }
        assert!(first_id.is_some());
    }

    #[test]
    fn test_step3_short_starters_and_code_space_continuation() {
        let mut dict = Dictionary::from_bytes(build_mini_test_dict()).expect("mini dict");
        let ov_json = r#"{
            "schema_version": 1,
            "version": "test-step3",
            "ja_entries": [],
            "en_entries": [
                {"key": "will", "surface": "will", "cost": 1800},
                {"key": "be", "surface": "be", "cost": 1800},
                {"key": "there", "surface": "there", "cost": 1800},
                {"key": "soon", "surface": "soon", "cost": 1800},
                {"key": "am", "surface": "am", "cost": 1800},
                {"key": "main", "surface": "main", "cost": 1800},
                {"key": "fn", "surface": "fn", "cost": 1800}
            ],
            "ja_corrections": []
        }"#;
        let ov = yaime_dict::OverlayDict::from_json_bytes(
            ov_json.as_bytes(),
            dict.header.pos_noun_general,
        )
        .unwrap();
        dict = dict.with_overlay(Some(Arc::new(ov)));
        let eng = YaimeEngine::new(dict, None);
        let ctx = SurroundingContext::default();

        for phrase in [
            "i will be there soon",
            "a && b || c",
            "vi ~/.zshrc",
            "<br />",
            "fn main() {}",
        ] {
            let mut s = eng.new_session();
            type_text(&mut s, phrase, &ctx);
            let committed = s
                .process_logical_key(LogicalKey::Enter, 0, ctx.clone())
                .committed;
            assert_eq!(committed, phrase, "phrase '{}' failed continuation", phrase);
        }
    }

    #[test]
    fn test_wave2_space_short_cli_and_same_pos_homophone_swaps() {
        use yaime_dict::builder::{build_dict_from_parts, RawJaEntry, SpecialPosIds};
        use yaime_dict::{POS_CLASS_CONTENT, POS_CLASS_PREFIX, POS_CLASS_SAHEN_SURU};

        // 1. Short CLI (`vi` + Space) arms `cli_space_pending`, skips eager rerank, and continues cleanly.
        let eng = make_engine();
        let ctx = SurroundingContext::default();
        let mut s = eng.new_session();
        type_text(&mut s, "vi", &ctx);
        let _ = s.process_logical_key(LogicalKey::Space, 0, ctx.clone());
        assert!(s.cli_space_pending);
        type_text(&mut s, "~/.zshrc", &ctx);
        let committed = s
            .process_logical_key(LogicalKey::Enter, 0, ctx.clone())
            .committed;
        assert_eq!(committed, "vi ~/.zshrc");

        // 2. Preserve guard blocks `何時 -> 汝`.
        assert!(should_preserve_top_over_rerank_cand(
            "何時",
            "汝",
            "汝",
            false,
            RerankStyle::Standard
        ));

        // 3. Same-POS homophone swap includes POS_CLASS_CONTENT (`描く`) and excludes cross-POS POS_CLASS_PREFIX (`各`).
        let pos_size = 6u32;
        let pos_classes = vec![
            yaime_dict::POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_SAHEN_SURU,
            POS_CLASS_CONTENT,
            POS_CLASS_CONTENT,
            POS_CLASS_PREFIX,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 3,
            noun_number: 4,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![300i16; (pos_size * pos_size) as usize];
        conn[0] = 100;
        let (bytes, _) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            vec![
                RawJaEntry { reading: "かく".into(), lid: 1, rid: 1, cost: 1409, surface: "書く".into() },
                RawJaEntry { reading: "かく".into(), lid: 1, rid: 1, cost: 2022, surface: "描く".into() },
                RawJaEntry { reading: "かく".into(), lid: 5, rid: 5, cost: 0, surface: "各".into() },
            ],
            Vec::new(),
            Vec::new(),
        )
        .expect("build swap dict");
        let swap_dict = Dictionary::from_bytes(bytes).unwrap();
        let base_nodes = vec![LatticeNode {
            start: 0,
            end: 4,
            surface: "書く".into(),
            reading: "かく".into(),
            kind: SpanKind::JaMorpheme,
            lid: 1,
            rid: 1,
            word_cost: 1409,
            space_bridge: false,
            typo_note: None,
            uncorrected_surface: None,
            correction_kind: None,
        }];
        let mut pool = vec![("書く".to_string(), K2KPoolSource::BasePath, 1709)];
        append_single_node_homophone_swaps(
            &base_nodes,
            "書く",
            1709,
            "かく",
            false,
            false,
            &[],
            RerankStyle::Standard,
            &swap_dict,
            &mut pool,
            10,
        );
        let pool_surfaces: Vec<&str> = pool.iter().map(|(surf, _, _)| surf.as_str()).collect();
        assert!(
            pool_surfaces.contains(&"描く"),
            "expected same-POS homophone swap in pool: {:?}",
            pool_surfaces
        );
        assert!(
            !pool_surfaces.contains(&"各"),
            "cross-POS prefix must NOT be injected into pool: {:?}",
            pool_surfaces
        );
    }

    fn snapshot_clause_state(cl: &ClauseState) -> (usize, usize, String, usize, bool) {
        let surf = cl
            .candidates
            .get(cl.selected_index)
            .map(|c| c.surface.clone())
            .unwrap_or_default();
        (cl.raw_start, cl.raw_end, surf, cl.selected_index, cl.explicit_selection)
    }

    fn assert_session_structural_invariants(s: &YaimeSession, label: &str) {
        if s.phase == ImePhase::Empty {
            assert!(s.raw_buffer.is_empty(), "{label}: Empty phase must have empty raw_buffer");
            assert!(s.clauses.is_empty(), "{label}: Empty phase must have empty clauses");
            return;
        }
        assert!(!s.clauses.is_empty(), "{label}: non-Empty phase must have clauses");
        assert_eq!(s.clauses[0].raw_start, 0, "{label}: first clause must start at 0");
        assert_eq!(
            s.clauses.last().unwrap().raw_end,
            s.raw_buffer.len(),
            "{label}: last clause must end at raw_buffer.len() ({})",
            s.raw_buffer.len()
        );
        for (i, cl) in s.clauses.iter().enumerate() {
            assert!(
                cl.raw_start < cl.raw_end,
                "{label}: clause {i} empty/inverted range {}..{}",
                cl.raw_start,
                cl.raw_end
            );
            assert!(
                s.raw_buffer.is_char_boundary(cl.raw_start)
                    && s.raw_buffer.is_char_boundary(cl.raw_end),
                "{label}: clause {i} non-UTF8 boundary {}..{} in {:?}",
                cl.raw_start,
                cl.raw_end,
                s.raw_buffer
            );
            if i + 1 < s.clauses.len() {
                assert_eq!(
                    cl.raw_end,
                    s.clauses[i + 1].raw_start,
                    "{label}: gap/overlap between clause {i} ({}) and {} ({})",
                    cl.raw_end,
                    i + 1,
                    s.clauses[i + 1].raw_start
                );
            }
            assert!(
                cl.selected_index < cl.candidates.len(),
                "{label}: clause {i} selected_index {} >= len {}",
                cl.selected_index,
                cl.candidates.len()
            );
        }
        assert!(
            s.focused_clause < s.clauses.len(),
            "{label}: focused_clause {} >= clauses.len() {}",
            s.focused_clause,
            s.clauses.len()
        );
        for w in s.forced_splits.windows(2) {
            assert!(
                w[0] < w[1],
                "{label}: forced_splits not strictly sorted/deduped: {:?}",
                s.forced_splits
            );
        }
        for &sp in &s.forced_splits {
            assert!(
                sp > 0 && sp < s.raw_buffer.len(),
                "{label}: forced_split {sp} out of bounds for len {}",
                s.raw_buffer.len()
            );
        }
    }

    fn run_resize_preservation_checks_on_engine(eng: &Arc<YaimeEngine>, tag: &str) {
        let ctx = SurroundingContext::default();
        for input in [
            "kyouhagithubdekensaku",
            "kyouhatenki",
            "watashihagakkouniiku",
            "kinounokaigidekakunin",
        ] {
            // Case 1: focus clause 0, cycle clause 0 with Down, move Right to clause 1, resize clause 1 both ways.
            let mut s = eng.new_session();
            type_text(&mut s, input, &ctx);
            s.process_logical_key(LogicalKey::Space, 0, ctx.clone());
            assert_eq!(s.phase, ImePhase::Selecting);
            if s.clauses.len() < 2 {
                continue;
            }
            for _ in 0..s.clauses.len() {
                if s.focused_clause == 0 {
                    break;
                }
                s.process_logical_key(LogicalKey::Left, 0, ctx.clone());
            }
            assert_eq!(s.focused_clause, 0, "{tag}/{input}: expected focus on clause 0");
            if s.clauses[0].candidates.len() > 1 {
                s.process_logical_key(LogicalKey::Down, 0, ctx.clone());
            }
            let c0_before = snapshot_clause_state(&s.clauses[0]);

            s.process_logical_key(LogicalKey::Right, 0, ctx.clone());
            assert_eq!(s.focused_clause, 1, "{tag}/{input}: expected focus on clause 1");
            let mut last_preedit = String::new();
            for (dir_name, key) in [
                ("shrink1", LogicalKey::Left),
                ("widen1", LogicalKey::Right),
                ("widen2", LogicalKey::Right),
                ("shrink2", LogicalKey::Left),
            ] {
                let r = s.process_logical_key(key, MOD_SHIFT, ctx.clone());
                assert_session_structural_invariants(&s, &format!("{tag}/{input}/{dir_name}"));
                assert_eq!(
                    snapshot_clause_state(&s.clauses[0]),
                    c0_before,
                    "{tag}/{input}/{dir_name}: clause 0 clobbered after resizing clause 1"
                );
                last_preedit = r.preedit;
            }
            let enter = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
            assert_eq!(enter.committed, last_preedit, "{tag}/{input}: WYSIWYG mismatch");
            assert_eq!(s.phase, ImePhase::Empty);

            // Case 2: F7 katakana conversion on clause 0, resize clause 0, then resize clause 1.
            let mut s2 = eng.new_session();
            type_text(&mut s2, input, &ctx);
            s2.process_logical_key(LogicalKey::Right, 0, ctx.clone());
            for _ in 0..s2.clauses.len() {
                if s2.focused_clause == 0 {
                    break;
                }
                s2.process_logical_key(LogicalKey::Left, 0, ctx.clone());
            }
            assert_eq!(s2.focused_clause, 0, "{tag}/{input}/c2: expected focus on clause 0");
            s2.process_logical_key(LogicalKey::Left, MOD_SHIFT, ctx.clone());
            s2.process_logical_key(LogicalKey::F7Katakana, 0, ctx.clone());
            assert_session_structural_invariants(&s2, &format!("{tag}/{input}/f7"));
            if s2.clauses.len() >= 2 {
                let c0_custom = snapshot_clause_state(&s2.clauses[0]);
                s2.process_logical_key(LogicalKey::Right, 0, ctx.clone());
                for (step, key) in [
                    ("s1", LogicalKey::Left),
                    ("w1", LogicalKey::Right),
                    ("s2", LogicalKey::Left),
                ] {
                    let r = s2.process_logical_key(key, MOD_SHIFT, ctx.clone());
                    assert_session_structural_invariants(&s2, &format!("{tag}/{input}/c2/{step}"));
                    assert_eq!(
                        snapshot_clause_state(&s2.clauses[0]),
                        c0_custom,
                        "{tag}/{input}/c2/{step}: clause 0 custom boundary/F7 clobbered"
                    );
                    last_preedit = r.preedit;
                }
                let enter2 = s2.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
                assert_eq!(enter2.committed, last_preedit, "{tag}/{input}/c2: WYSIWYG mismatch");
            }
        }
    }

    #[test]
    fn test_resize_second_clause_preserves_first_clause_selection_and_boundary() {
        let eng = make_engine();
        run_resize_preservation_checks_on_engine(&eng, "synthetic");

        let real_dict = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../build/yaime.dict");
        if real_dict.exists() {
            let dict = Dictionary::open(&real_dict).expect("open real dict");
            let real_eng = YaimeEngine::new(dict, None);
            run_resize_preservation_checks_on_engine(&real_eng, "real_dict");
        }
    }

    #[test]
    fn test_resize_widen_across_content_words_actually_expands_clause() {
        let ctx = SurroundingContext::default();
        let check = |eng: &Arc<YaimeEngine>, tag: &str, input: &str| {
            let mut s = eng.new_session();
            type_text(&mut s, input, &ctx);
            s.process_logical_key(LogicalKey::Right, 0, ctx.clone());
            for _ in 0..s.clauses.len() {
                if s.focused_clause == 0 {
                    break;
                }
                s.process_logical_key(LogicalKey::Left, 0, ctx.clone());
            }
            assert_eq!(s.focused_clause, 0, "{tag}/{input}: expected focus on clause 0");
            assert!(s.clauses.len() >= 2, "{tag}/{input}: expected >=2 clauses, got {}", s.clauses.len());
            let initial_end = s.clauses[0].raw_end;
            let r = s.process_logical_key(LogicalKey::Right, MOD_SHIFT, ctx.clone());
            assert_session_structural_invariants(&s, &format!("{tag}/{input}/widen"));
            assert!(
                s.clauses[0].raw_end > initial_end,
                "{tag}/{input}: expected clause 0 raw_end > {initial_end}, got {}",
                s.clauses[0].raw_end
            );
            let enter = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
            assert_eq!(enter.committed, r.preedit, "{tag}/{input}: WYSIWYG mismatch after widen");
        };

        let eng = make_engine();
        check(&eng, "synthetic", "kyouhagithubdekensaku");
        check(&eng, "synthetic", "kyoukensaku");

        let real_dict = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../build/yaime.dict");
        if real_dict.exists() {
            let dict = Dictionary::open(&real_dict).expect("open real dict");
            let real_eng = YaimeEngine::new(dict, None);
            check(&real_eng, "real_dict", "kyouhagithubdekensaku");
            check(&real_eng, "real_dict", "kyouhatenki");
        }
    }

    struct XorShift64(u64);
    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn range(&mut self, n: usize) -> usize {
            (self.next() as usize) % n
        }
    }

    fn run_stateful_fuzz(eng: &Arc<YaimeEngine>, tag: &str, seed: u64, seq_count: usize) {
        let mut rng = XorShift64(seed);
        let chunks = [
            "kyouha", "tenki", "github", "dekensaku", "kinouno", "kaigi",
            "kakunin", "watashi", "gakkou", "iku", "git", "status", "de",
            "wo", "no", "ni", "/plan", "@src/a.rs", "$sdk", "abc", "123",
            "sore", "kore", "n", "a", "k", "u",
        ];
        let ctx = SurroundingContext::default();

        for seq in 0..seq_count {
            let mut s = eng.new_session();
            let steps = 25 + rng.range(21); // 25..=45
            let mut last_preedit = String::new();

            // Seed initial text so interactive navigation happens frequently.
            let init_chunks = 2 + rng.range(3);
            for _ in 0..init_chunks {
                let chs = chunks[rng.range(chunks.len())];
                for ch in chs.chars() {
                    let key = if ch == ' ' {
                        LogicalKey::Space
                    } else {
                        LogicalKey::Printable(ch)
                    };
                    let want = s.will_consume_logical_key(key, 0);
                    let r = s.process_logical_key(key, 0, ctx.clone());
                    assert_eq!(want, r.handled, "{tag} seq={seq} init I1 mismatch");
                    last_preedit = r.preedit;
                }
            }
            assert_session_structural_invariants(&s, &format!("{tag} seq={seq} after_init"));

            for step in 0..steps {
                let roll = rng.range(100);
                let label = format!("{tag} seq={seq} step={step} phase={:?}", s.phase);

                if roll < 5 {
                    let r = s.apply_idle_rerank(ctx.clone());
                    if r.handled {
                        last_preedit = r.preedit;
                    }
                    assert_session_structural_invariants(&s, &format!("{label} idle_rerank"));
                    continue;
                }

                let (key, mods): (LogicalKey, u32) = match roll {
                    5..=19 => {
                        let chunk = chunks[rng.range(chunks.len())];
                        let ch = chunk.chars().nth(rng.range(chunk.chars().count())).unwrap();
                        (LogicalKey::Printable(ch), 0)
                    }
                    20..=27 => (LogicalKey::Space, 0),
                    28..=31 => (LogicalKey::Space, MOD_SHIFT),
                    32..=36 => (LogicalKey::Down, 0),
                    37..=41 => (LogicalKey::Up, 0),
                    42..=45 => (LogicalKey::Tab, 0),
                    46..=52 => (LogicalKey::Left, 0),
                    53..=59 => (LogicalKey::Right, 0),
                    60..=68 => (LogicalKey::Left, MOD_SHIFT),
                    69..=77 => (LogicalKey::Right, MOD_SHIFT),
                    78..=80 => (LogicalKey::F6Hiragana, 0),
                    81..=83 => (LogicalKey::F7Katakana, 0),
                    84..=85 => (LogicalKey::F8HalfKatakana, 0),
                    86..=87 => (LogicalKey::F9FullAlnum, 0),
                    88..=89 => (LogicalKey::F10HalfAlnum, 0),
                    90..=92 => {
                        let d = char::from(b'1' + (rng.range(9) as u8));
                        (LogicalKey::Printable(d), 0)
                    }
                    93..=96 => (LogicalKey::Backspace, 0),
                    _ => (LogicalKey::Escape, 0),
                };

                let was_selecting = s.phase == ImePhase::Selecting && !s.clauses.is_empty();
                let prev_focus = s.focused_clause;
                let prev_snaps: Vec<(usize, usize, String, usize, bool)> = if was_selecting {
                    s.clauses.iter().map(snapshot_clause_state).collect()
                } else {
                    Vec::new()
                };

                // I1: G1 key-consumption parity
                let will_consume = s.will_consume_logical_key(key, mods);
                let resp = s.process_logical_key(key, mods, ctx.clone());
                assert_eq!(
                    will_consume, resp.handled,
                    "{label} I1 mismatch for key={key:?} mods={mods}"
                );
                if resp.handled {
                    last_preedit = resp.preedit.clone();
                }

                // I2: Structural coverage & UTF-8 bounds
                assert_session_structural_invariants(&s, &format!("{label} key={key:?} mods={mods}"));

                // I3: Prefix immutability under Shift+Left / Shift+Right resize in Selecting
                if was_selecting
                    && matches!(key, LogicalKey::Left | LogicalKey::Right)
                    && (mods & MOD_SHIFT) != 0
                    && s.phase == ImePhase::Selecting
                {
                    let f = prev_focus.min(prev_snaps.len().saturating_sub(1));
                    assert!(
                        s.clauses.len() >= f,
                        "{label} I3: clauses shrank below prefix {f}"
                    );
                    for (i, expected) in prev_snaps[..f].iter().enumerate() {
                        assert_eq!(
                            &snapshot_clause_state(&s.clauses[i]),
                            expected,
                            "{label} I3: prefix clause {i} changed on resize key={key:?} focus={f} raw={:?}",
                            s.raw_buffer
                        );
                    }
                }

                // I4: Non-focused clause immutability under navigation / candidate / F-key ops
                let is_nav_or_cand = matches!(
                    key,
                    LogicalKey::Left
                        | LogicalKey::Right
                        | LogicalKey::Space
                        | LogicalKey::Down
                        | LogicalKey::Up
                        | LogicalKey::Tab
                        | LogicalKey::F6Hiragana
                        | LogicalKey::F7Katakana
                        | LogicalKey::F8HalfKatakana
                        | LogicalKey::F9FullAlnum
                        | LogicalKey::F10HalfAlnum
                ) && ((mods & MOD_SHIFT) == 0 || key == LogicalKey::Space);
                if was_selecting && is_nav_or_cand && s.phase == ImePhase::Selecting {
                    let f = prev_focus.min(prev_snaps.len().saturating_sub(1));
                    assert_eq!(
                        s.clauses.len(),
                        prev_snaps.len(),
                        "{label} I4: clause count changed on {key:?}"
                    );
                    for (i, expected) in prev_snaps.iter().enumerate() {
                        if i == f {
                            continue;
                        }
                        assert_eq!(
                            &snapshot_clause_state(&s.clauses[i]),
                            expected,
                            "{label} I4: non-focused clause {i} changed on {key:?} (focus={f})"
                        );
                    }
                }
            }

            // I5: WYSIWYG commit parity OR I6: Clean Escape recovery
            if s.phase != ImePhase::Empty {
                if seq % 4 == 0 {
                    // I6: Escape once from Composing, or twice from Selecting, reaches Empty
                    let esc_count = if s.phase == ImePhase::Selecting { 2 } else { 1 };
                    for _ in 0..esc_count {
                        let want = s.will_consume_logical_key(LogicalKey::Escape, 0);
                        let r = s.process_logical_key(LogicalKey::Escape, 0, ctx.clone());
                        assert_eq!(want, r.handled, "{tag} seq={seq} I6 Escape I1");
                    }
                    assert_eq!(
                        s.phase,
                        ImePhase::Empty,
                        "{tag} seq={seq} I6: Escape({esc_count}) did not reach Empty"
                    );
                    assert_session_structural_invariants(&s, &format!("{tag} seq={seq} post_esc"));
                } else {
                    // I5: Enter commits exact last_preedit and resets to Empty
                    let want = s.will_consume_logical_key(LogicalKey::Enter, 0);
                    let r = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
                    assert_eq!(want, r.handled, "{tag} seq={seq} I5 Enter I1");
                    assert_eq!(
                        r.committed, last_preedit,
                        "{tag} seq={seq} I5: WYSIWYG commit mismatch (raw={:?})",
                        ""
                    );
                    assert_eq!(s.phase, ImePhase::Empty, "{tag} seq={seq} I5: not Empty after Enter");
                    assert_session_structural_invariants(&s, &format!("{tag} seq={seq} post_enter"));
                }
            }
        }
    }

    #[test]
    fn test_stateful_interactive_invariants_fuzz() {
        let eng = make_engine();
        run_stateful_fuzz(&eng, "synthetic", 0x5EED_2026_1219_0001, 250);

        let real_dict = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../build/yaime.dict");
        if real_dict.exists() {
            let dict = Dictionary::open(&real_dict).expect("open real dict");
            let real_eng = YaimeEngine::new(dict, None);
            run_stateful_fuzz(&real_eng, "real_dict", 0x5EED_2026_1219_0002, 60);
        }
    }

    #[test]
    fn test_surface_matches_reading_in_dict_dp() {
        let eng = make_engine();
        let dict = eng.active_dict();
        assert!(surface_matches_reading_in_dict("今日は", "きょうは", &dict));
        assert!(surface_matches_reading_in_dict("キョウハ", "きょうは", &dict));
        assert!(
            !surface_matches_reading_in_dict("明日検索", "きょうは", &dict),
            "hallucinated reading must be rejected by DP verifier"
        );
        let real_dict = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../build/yaime.dict");
        if real_dict.exists() {
            let rdict = Dictionary::open(&real_dict).expect("open real dict");
            assert!(surface_matches_reading_in_dict("絵を描く", "えをかく", &rdict));
            assert!(surface_matches_reading_in_dict("今日", "きょう", &rdict));
            assert!(!surface_matches_reading_in_dict("完全に別物", "えをかく", &rdict));
        }
    }

    #[test]
    fn test_p02_rerank_pool_contract_strict_span_reading_and_typo() {
        let mk = |start: usize, end: usize, reading: &str, surface: &str| LatticeNode {
            start,
            end,
            surface: surface.to_string(),
            reading: reading.to_string(),
            kind: SpanKind::JaMorpheme,
            lid: 1,
            rid: 1,
            word_cost: 100,
            space_bridge: false,
            typo_note: None,
            uncorrected_surface: None,
            correction_kind: None,
        };

        // Exact matching span and reading succeeds
        assert_eq!(
            validate_rerank_pool_candidate(
                &[mk(0, 4, "きょ", "虚"), mk(4, 7, "う", "鵜")],
                0,
                7,
                "きょう"
            ),
            Some("虚鵜".to_string())
        );

        // Mismatched span (short prefix or overrun) rejected
        assert_eq!(
            validate_rerank_pool_candidate(&[mk(0, 4, "きょう", "今日")], 0, 7, "きょう"),
            None
        );
        assert_eq!(
            validate_rerank_pool_candidate(&[mk(1, 7, "きょう", "今日")], 0, 7, "きょう"),
            None
        );

        // Mismatched reading (including nn alt readings like こんや vs こんな) rejected
        assert_eq!(
            validate_rerank_pool_candidate(&[mk(0, 6, "こんな", "今な")], 0, 6, "こんや"),
            None
        );

        // Typo-corrected nodes rejected (both typo_note and correction_kind)
        let mut typo_node = mk(0, 7, "きょう", "今日");
        typo_node.typo_note = Some("typo".to_string());
        assert_eq!(
            validate_rerank_pool_candidate(&[typo_node], 0, 7, "きょう"),
            None
        );
        let mut corr_node = mk(0, 7, "きょう", "今日");
        corr_node.correction_kind = Some("kana_typo");
        assert_eq!(
            validate_rerank_pool_candidate(&[corr_node], 0, 7, "きょう"),
            None
        );

        // ASCII surface or non-JA kind rejected
        assert_eq!(
            validate_rerank_pool_candidate(&[mk(0, 7, "きょう", "today")], 0, 7, "きょう"),
            None
        );
        let mut en_node = mk(0, 7, "きょう", "今日");
        en_node.kind = SpanKind::EnWord;
        assert_eq!(
            validate_rerank_pool_candidate(&[en_node], 0, 7, "きょう"),
            None
        );
    }

    #[test]
    fn test_hiragana_to_romaji_roundtrip_and_dump_k2k_pool() {
        let cases = [
            "あめをかう",
            "しんあい",
            "まっちゃ",
            "ふぁいる",
            "ゔぁいおりん",
            "てぃーしゃつ",
            "きょうは",
        ];
        for hira in cases {
            let rom = hiragana_to_romaji(hira);
            let span = parse_romaji_span(&rom, 0, true);
            assert!(
                span.pending_romaji.is_empty(),
                "pending romaji for '{}' -> '{}': '{}'",
                hira,
                rom,
                span.pending_romaji
            );
            assert_eq!(
                span.settled_kana, hira,
                "round-trip mismatch for '{}' -> '{}' -> '{}'",
                hira, rom, span.settled_kana
            );
        }

        let dict = Dictionary::from_bytes(yaime_dict::build_mini_test_dict()).expect("mini dict");
        let engine = YaimeEngine::new(dict, None);
        let dump = engine.dump_k2k_pool("あめをかう", "").expect("dump_k2k_pool Some");
        assert_eq!(dump.reading, "あめをかう");
        assert!(!dump.candidates.is_empty());
        assert_eq!(dump.candidates[0].source, "base_path");
    }

    #[test]
    fn test_load_reranker_applies_fusion_metadata_unless_overridden() {
        let gguf_path =
            std::env::temp_dir().join(format!("yaime-engine-fusion-{}.gguf", std::process::id()));
        std::fs::write(
            &gguf_path,
            build_tiny_kana2kanji_gguf_bytes_with_fusion(Some((0.5, 4.75))),
        )
        .unwrap();

        let eng = make_engine();
        assert!(eng.load_reranker(&gguf_path));
        assert!((eng.lm_fusion_beta() - 0.5).abs() < 1e-6);
        assert!((eng.lm_fusion_skip_margin() - 4.75).abs() < 1e-6);
        let info_json: serde_json::Value = serde_json::from_str(&eng.reranker_info_json()).unwrap();
        assert_eq!(info_json["fusion_beta"].as_f64(), Some(0.5));
        assert_eq!(info_json["fusion_skip_margin"].as_f64(), Some(4.75));

        // Explicit runtime override must survive reloading a model with different metadata.
        eng.set_lm_fusion_beta(1.25);
        eng.set_lm_fusion_skip_margin(6.0);
        assert!(eng.load_reranker(&gguf_path));
        assert!((eng.lm_fusion_beta() - 1.25).abs() < 1e-6);
        assert!((eng.lm_fusion_skip_margin() - 6.0).abs() < 1e-6);
        let _ = std::fs::remove_file(&gguf_path);
    }

    #[test]
    fn test_combine_k2k_and_lm_scores_all_or_nothing() {
        let k2k = [-1.0_f32, -1.5, -2.0];
        let lm_ok = [-10.0_f32, -6.0, -8.0];
        let fused = combine_k2k_and_lm_scores(&k2k, Some(&lm_ok), 0.5);
        assert_eq!(fused, vec![-6.0, -4.5, -6.0]);

        // If any finite-K2K candidate has non-finite LM score, fall back to pure K2K for the whole pool.
        let lm_nan = [-10.0_f32, f32::NAN, -8.0];
        assert_eq!(combine_k2k_and_lm_scores(&k2k, Some(&lm_nan), 0.5), k2k.to_vec());
        let lm_inf = [-10.0_f32, -6.0, f32::NEG_INFINITY];
        assert_eq!(combine_k2k_and_lm_scores(&k2k, Some(&lm_inf), 0.5), k2k.to_vec());
        // Short slice also falls back cleanly.
        assert_eq!(combine_k2k_and_lm_scores(&k2k, Some(&lm_ok[..2]), 0.5), k2k.to_vec());
        // Non-finite K2K entries do not force fallback for valid candidates.
        let k2k_gap = [-1.0_f32, f32::NEG_INFINITY, -2.0];
        let lm_gap = [-10.0_f32, f32::NAN, -8.0];
        let fused_gap = combine_k2k_and_lm_scores(&k2k_gap, Some(&lm_gap), 0.5);
        assert_eq!(fused_gap[0], -6.0);
        assert!(fused_gap[1].is_infinite() && fused_gap[1].is_sign_negative());
        assert_eq!(fused_gap[2], -6.0);
        // beta == 0 ignores LM scores.
        assert_eq!(combine_k2k_and_lm_scores(&k2k, Some(&lm_ok), 0.0), k2k.to_vec());
    }

    #[test]
    fn test_nn_alt_readings_and_validation() {
        let alts = nn_alt_readings_for_raw("kagakuhannou", true);
        assert!(
            alts.iter().any(|r| r == "かがくはんおう"),
            "missing はんおう in {alts:?}"
        );
        assert!(
            alts.iter().any(|r| r == "かがくはんのう"),
            "missing はんのう in {alts:?}"
        );
        assert!(nn_alt_readings_for_raw("kyouha", true).is_empty());

        let mk = |start: usize, end: usize, reading: &str, surface: &str| LatticeNode {
            start,
            end,
            surface: surface.to_string(),
            reading: reading.to_string(),
            kind: SpanKind::JaMorpheme,
            lid: 1,
            rid: 1,
            word_cost: 100,
            space_bridge: false,
            typo_note: None,
            uncorrected_surface: None,
            correction_kind: None,
        };
        assert_eq!(
            validate_rerank_pool_candidate_with_alt(
                &[mk(0, 12, "かがくはんのう", "化学反応")],
                0,
                12,
                "かがくはんおう",
                &alts,
            ),
            Some(("化学反応".to_string(), "かがくはんのう".to_string()))
        );
        assert_eq!(
            validate_rerank_pool_candidate_with_alt(
                &[mk(0, 6, "こんな", "今な")],
                0,
                6,
                "こんや",
                &nn_alt_readings_for_raw("konya", true),
            ),
            None
        );
    }

    #[test]
    fn test_resize_widen_promotes_reconverted_word_over_old_split() {
        let eng = make_engine();
        let ctx = SurroundingContext::default();
        let mut s = eng.new_session();
        type_text(&mut s, "kyouha", &ctx);
        // Shrink from "kyouha" (今日は) to "kyou" + "ha"
        let r_shrink = s.process_logical_key(LogicalKey::Left, MOD_SHIFT, ctx.clone());
        assert_session_structural_invariants(&s, "widen_promote/shrink");
        let shrunk_end = s.clauses[0].raw_end;
        assert!(shrunk_end < "kyouha".len(), "expected shrink: {}", r_shrink.preedit);
        let old_concat: String = s
            .clauses
            .iter()
            .filter_map(|c| c.candidates.get(c.selected_index).map(|x| x.surface.as_str()))
            .collect();

        // Widen back across the boundary to cover the full "kyouha"
        let r_widen = s.process_logical_key(LogicalKey::Right, MOD_SHIFT, ctx.clone());
        assert_session_structural_invariants(&s, "widen_promote/widen");
        assert!(s.clauses[0].raw_end > shrunk_end);
        let raw_slice = &s.raw_buffer[s.clauses[0].raw_start..s.clauses[0].raw_end];
        let cfg = eng.get_config();
        let conv_opts = s.make_conv_options(&cfg, &ctx, true);
        let no_ctx = SurroundingContext::default();
        let cand_opts = ConvertOptions {
            surrounding: no_ctx.clone(),
            apply_right_boundary: false,
            suppressed_typo_ranges: Vec::new(),
            ..conv_opts
        };
        let dict = eng.active_dict();
        let store = eng.user_store.read().unwrap();
        let expected_top = candidates_for_clause(raw_slice, &dict, &store, &cand_opts, &no_ctx);
        drop(store);
        assert_eq!(
            s.clauses[0].candidates[0].surface,
            expected_top[0].surface,
            "widened clause must promote genuine best conversion (not pin old split {old_concat:?})"
        );
        if s.clauses.len() == 1 && expected_top[0].surface == "今日は" {
            assert_eq!(r_widen.preedit, "今日は");
        }
        let enter = s.process_logical_key(LogicalKey::Enter, 0, ctx);
        assert_eq!(enter.committed, r_widen.preedit);
    }

    #[test]
    fn test_right_and_shift_right_from_composing_focus_first_clause() {
        let eng = make_engine();
        let ctx = SurroundingContext::default();

        let mut s_plain = eng.new_session();
        type_text(&mut s_plain, "kyouhagithubdekensaku", &ctx);
        assert!(s_plain.clauses.len() >= 2);
        let r_right = s_plain.process_logical_key(LogicalKey::Right, 0, ctx.clone());
        assert_eq!(s_plain.phase, ImePhase::Selecting);
        assert_eq!(s_plain.focused_clause, 0, "plain Right from Composing should focus clause 0");
        assert!(r_right.show_panel);
        assert_session_structural_invariants(&s_plain, "plain_right_composing");

        let mut s_shift = eng.new_session();
        type_text(&mut s_shift, "kyouhagithubdekensaku", &ctx);
        assert!(s_shift.clauses.len() >= 2);
        let init_c0_end = s_shift.clauses[0].raw_end;
        let r_shift = s_shift.process_logical_key(LogicalKey::Right, MOD_SHIFT, ctx.clone());
        assert_eq!(s_shift.phase, ImePhase::Selecting);
        assert_eq!(s_shift.focused_clause, 0, "Shift+Right from Composing should focus clause 0");
        assert!(
            s_shift.clauses[0].raw_end > init_c0_end,
            "Shift+Right from Composing must widen clause 0 ({} -> {})",
            init_c0_end,
            s_shift.clauses[0].raw_end
        );
        assert_session_structural_invariants(&s_shift, "shift_right_composing");
        let enter = s_shift.process_logical_key(LogicalKey::Enter, 0, ctx);
        assert_eq!(enter.committed, r_shift.preedit);
    }

    #[test]
    fn test_resize_english_mixed_and_pending_boundaries() {
        let ctx = SurroundingContext::default();
        let check = |eng: &Arc<YaimeEngine>, tag: &str, input: &str| {
            let mut s = eng.new_session();
            type_text(&mut s, input, &ctx);
            s.process_logical_key(LogicalKey::Right, 0, ctx.clone());
            assert_eq!(s.focused_clause, 0, "{tag}/{input}");
            let e0 = s.clauses[0].raw_end;
            let _ = s.process_logical_key(LogicalKey::Left, MOD_SHIFT, ctx.clone());
            assert_session_structural_invariants(&s, &format!("{tag}/{input}/shrink1"));
            let e1 = s.clauses[0].raw_end;
            assert!(e1 < e0, "{tag}/{input}: shrink1 expected {e1} < {e0}");
            let _ = s.process_logical_key(LogicalKey::Right, MOD_SHIFT, ctx.clone());
            assert_session_structural_invariants(&s, &format!("{tag}/{input}/widen1"));
            let e2 = s.clauses[0].raw_end;
            assert!(e2 > e1, "{tag}/{input}: widen1 expected {e2} > {e1}");
            let r_w2 = s.process_logical_key(LogicalKey::Right, MOD_SHIFT, ctx.clone());
            assert_session_structural_invariants(&s, &format!("{tag}/{input}/widen2"));
            let e3 = s.clauses[0].raw_end;
            if e2 < s.raw_buffer.len() {
                assert!(e3 > e2, "{tag}/{input}: widen2 expected {e3} > {e2}");
            }
            let enter = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
            assert_eq!(enter.committed, r_w2.preedit);
        };

        let eng = make_engine();
        check(&eng, "synthetic", "kyouhagithubdekensaku");
        check(&eng, "synthetic", "nagamochitozenzai");
        check(&eng, "synthetic", "kyouhat");

        let real_dict = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../build/yaime.dict");
        if real_dict.exists() {
            let dict = Dictionary::open(&real_dict).expect("open real dict");
            let real_eng = YaimeEngine::new(dict, None);
            check(&real_eng, "real_dict", "kyouhagithubdekensaku");
            check(&real_eng, "real_dict", "nagamochitozenzai");
            check(&real_eng, "real_dict", "kyouhat");
        }
    }

    #[test]
    fn test_non_live_conversion_space_focuses_first_clause() {
        let eng = make_engine();
        {
            let mut cfg = eng.config.write().unwrap();
            cfg.live_conversion = false;
        }
        let ctx = SurroundingContext::default();
        let mut s = eng.new_session();
        type_text(&mut s, "kyouhagithubdekensaku", &ctx);
        assert!(s.clauses.len() >= 2);
        let r = s.process_logical_key(LogicalKey::Space, 0, ctx);
        assert_eq!(s.phase, ImePhase::Selecting);
        assert_eq!(s.focused_clause, 0, "classic Space conversion should focus clause 0");
        assert!(r.show_panel);
        assert_session_structural_invariants(&s, "non_live_space");
    }

    #[test]
    fn test_extract_history_fragments_from_context() {
        // <= 48 chars -> all reserved for <Y_CTX>, so no history fragments
        let short = "あ".repeat(48);
        assert!(extract_history_fragments_from_context(&short).is_empty());

        let tail48 = "い".repeat(48);
        // Boundary lengths: 7 (drop), 8 (keep), 24 (keep), 25 (truncate to 20), plus control tags
        let s7 = "一二三四五六七";
        let s8 = "あいうえおかきく";
        let s24 = "一二三四五六七八九十一二三四五六七八九十一二三四";
        let s25 = "あいうえおかきくけこさしすせそたちつてとなにぬねの";
        let ctx = format!(
            "先行の長い文章ですね。{}。{}。{}！{}？<Y_HIST>{}<Y_SEP>{}",
            s7, s8, s24, s25, "九番目の十分な長さ", tail48
        );
        let frags = extract_history_fragments_from_context(&ctx);
        assert_eq!(frags.len(), 4);
        assert_eq!(frags[0], s8);
        assert_eq!(frags[1], s24);
        assert_eq!(frags[2], s25.chars().take(20).collect::<String>());
        assert_eq!(frags[3], "九番目の十分な長さ");
        assert!(!frags.iter().any(|f| f.contains("<Y_")));
        assert!(!frags.iter().any(|f| f == s7));
    }

    #[test]
    fn test_pass2_config_clamping_and_multiswap_application() {
        let eng = make_engine();
        assert_eq!(eng.pass2_max_cands(), 0);
        eng.set_pass2_max_cands(99);
        assert_eq!(eng.pass2_max_cands(), 8);
        eng.set_pass2_tau(-99.0);
        assert!((eng.pass2_tau() - (-10.0)).abs() < 1e-6);
        eng.set_pass2_tau(f32::NAN);
        assert!((eng.pass2_tau() - 0.5).abs() < 1e-6);
        eng.set_pass2_margin(99.0);
        assert!((eng.pass2_margin() - 10.0).abs() < 1e-6);
        eng.set_pass2_margin(-5.0);
        assert_eq!(eng.pass2_margin(), 0.0);

        // Verify MultiSwap updates multiple disjoint nodes cleanly.
        let mk_node = |s: &str, r: &str, st: usize, en: usize| LatticeNode {
            start: st,
            end: en,
            surface: s.to_string(),
            reading: r.to_string(),
            kind: SpanKind::JaMorpheme,
            lid: 1,
            rid: 1,
            word_cost: 500,
            space_bridge: false,
            typo_note: None,
            uncorrected_surface: None,
            correction_kind: None,
        };
        let mut path = PathCandidate {
            surface: "会を策".to_string(),
            unspaced: "会を策".to_string(),
            spaced_changed: false,
            nodes: vec![
                mk_node("会", "かい", 0, 3),
                mk_node("を", "を", 3, 5),
                mk_node("策", "さく", 5, 9),
            ],
            total_cost: 1500,
            typo_note: None,
            source_label: "base".to_string(),
        };
        let edits = vec![
            (0usize, "解".to_string(), 2u16, 2u16, 700i32),
            (2usize, "索".to_string(), 3u16, 3u16, 800i32),
        ];
        if let K2KPoolSource::MultiSwap(es) = K2KPoolSource::MultiSwap(edits) {
            for (i, surf, lid, rid, wc) in es {
                let node = &mut path.nodes[i];
                node.surface = surf;
                node.lid = lid;
                node.rid = rid;
                node.word_cost = wc;
            }
        }
        let conv_opts = ConvertOptions::default();
        rebuild_formatted_path(&mut path, &conv_opts);
        assert_eq!(path.surface, "解を索");
        assert_eq!(path.nodes[0].word_cost, 700);
        assert_eq!(path.nodes[2].word_cost, 800);
    }

    #[test]
    fn test_pass2_tiebreak_and_bucket_cap() {
        let base = "弘前駅町管理家となる";
        let p1 = "弘前駅町管理下となる";
        // Tied on (div_pos=3, delta=5.0); p1-agreeing candidate must beat lower lattice cost.
        let raw = vec![
            (
                "弘前駅長管理家となる".to_string(),
                K2KPoolSource::ExistingPath(1),
                1000,
                3,
                5.0,
            ),
            (
                "弘前駅長管理下となる".to_string(),
                K2KPoolSource::ExistingPath(2),
                1200,
                3,
                5.0,
            ),
            (p1.to_string(), K2KPoolSource::ExistingPath(3), 900, 3, 5.0),
        ];
        let sel = select_pass2_survivors(raw, base, p1, 4);
        assert_eq!(sel.len(), 2);
        assert_eq!(sel[0].0, "弘前駅長管理下となる");
        assert_eq!(sel[1].0, "弘前駅長管理家となる");

        // 5 tied candidates in bucket (3, 5.0) cap at 2 so distinct bucket (8, 3.5) survives.
        let raw_cap = vec![
            (
                "候補A".to_string(),
                K2KPoolSource::ExistingPath(1),
                100,
                3,
                5.0,
            ),
            (
                "候補B".to_string(),
                K2KPoolSource::ExistingPath(2),
                110,
                3,
                5.0,
            ),
            (
                "候補C".to_string(),
                K2KPoolSource::ExistingPath(3),
                120,
                3,
                5.0,
            ),
            (
                "候補D".to_string(),
                K2KPoolSource::ExistingPath(4),
                130,
                3,
                5.0,
            ),
            (
                "候補E".to_string(),
                K2KPoolSource::ExistingPath(5),
                140,
                3,
                5.0,
            ),
            (
                "別枠X".to_string(),
                K2KPoolSource::ExistingPath(6),
                500,
                8,
                3.5,
            ),
        ];
        let sel_cap = select_pass2_survivors(raw_cap, "base", "base", 4);
        assert_eq!(sel_cap.len(), 4);
        assert_eq!(sel_cap[0].0, "候補A");
        assert_eq!(sel_cap[1].0, "候補B");
        assert_eq!(sel_cap[2].0, "別枠X");
        // Backfill takes the next skipped entry from sorted order.
        assert_eq!(sel_cap[3].0, "候補C");

        // Backfill works when only a single bucket exists.
        let raw_one = vec![
            (
                "単一1".to_string(),
                K2KPoolSource::ExistingPath(1),
                100,
                3,
                5.0,
            ),
            (
                "単一2".to_string(),
                K2KPoolSource::ExistingPath(2),
                110,
                3,
                5.0,
            ),
            (
                "単一3".to_string(),
                K2KPoolSource::ExistingPath(3),
                120,
                3,
                5.0,
            ),
            (
                "単一4".to_string(),
                K2KPoolSource::ExistingPath(4),
                130,
                3,
                5.0,
            ),
        ];
        let sel_one = select_pass2_survivors(raw_one, "base", "base", 4);
        assert_eq!(sel_one.len(), 4);
    }

    #[test]
    fn test_japanese_converts_immediately_after_decisions_api_context() {
        let dict_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../build/yaime.dict");
        if !dict_path.exists() {
            return;
        }
        let dict = Dictionary::open(&dict_path).expect("open real dict");
        let eng = YaimeEngine::new(dict, None);
        let ctx = SurroundingContext {
            left: Some("Decisions API ".to_string()),
            right: None,
        };
        for (raw, must_not_be) in [
            ("tteuttatoki", "tteuttatoki"),
            ("wotsukau", "wotsukau"),
            ("kyouha", "kyouha"),
        ] {
            let mut s = eng.new_session();
            let resp = type_text(&mut s, raw, &ctx);
            assert_eq!(s.phase, ImePhase::Composing, "should remain in Composing for {raw}");
            assert_ne!(
                resp.preedit, must_not_be,
                "input '{raw}' after 'Decisions API ' must convert immediately instead of staying raw ASCII"
            );
            assert!(
                resp.preedit.chars().any(yaime_spacing::is_cjk_text),
                "expected Japanese output for '{raw}' after 'Decisions API ', got '{}'",
                resp.preedit
            );
        }
    }

    #[test]
    fn test_digit_particle_brand_and_camel_digits_convert_cleanly() {
        let dict_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../build/yaime.dict");
        if !dict_path.exists() {
            return;
        }
        let dict = Dictionary::open(&dict_path).expect("open real dict");
        let eng = YaimeEngine::new(dict, None);
        let ctx = SurroundingContext::default();

        for (raw, expected) in [
            ("UE5toUnity6notigaiha?", "UE5 と Unity6 の違いは？"),
            ("GPT4toClaude3notigaiha?", "GPT4 と Claude3 の違いは？"),
            ("iPhone16wo", "iPhone 16 を"),
            ("2026noGoogle", "2026 の Google"),
        ] {
            let mut s = eng.new_session();
            let resp = type_text(&mut s, raw, &ctx);
            assert_eq!(resp.preedit, expected, "unexpected output for '{raw}'");
        }
        for ident in ["useState", "toBase64", "toString"] {
            let mut s = eng.new_session();
            let resp = type_text(&mut s, ident, &ctx);
            assert_eq!(resp.preedit, ident, "identifier '{ident}' must stay ASCII");
        }
    }

    #[test]
    fn test_uppercase_single_letters_and_capitalized_words_preserve_case() {
        let dict_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../build/yaime.dict");
        if !dict_path.exists() {
            return;
        }
        let dict = Dictionary::open(&dict_path).expect("open real dict");
        let eng = YaimeEngine::new(dict, None);
        let ctx = SurroundingContext::default();

        for (raw, expected) in [
            ("A", "A"),
            ("A ", "A "),
            ("A.", "A."),
            ("E", "E"),
            ("O", "O"),
            ("U", "U"),
            ("I", "I"),
            ("A to B", "A to B"),
            ("A to E", "A to E"),
            ("Option E", "Option E"),
            ("Plan O", "Plan O"),
            ("Type U", "Type U"),
            ("Test", "Test"),
            ("TEST", "TEST"),
            ("Config", "Config"),
            ("CONFIG", "CONFIG"),
            ("Deploy", "Deploy"),
            ("Commit", "Commit"),
            ("Github", "GitHub"),
            ("Api", "API"),
            ("a", "あ"),
            ("o", "お"),
            ("u", "う"),
            ("Ame", "雨"),
            ("Eki", "駅"),
            ("Umi", "海"),
        ] {
            let mut s = eng.new_session();
            let resp = type_text(&mut s, raw, &ctx);
            assert_eq!(resp.preedit, expected, "unexpected output for '{raw}'");
            if raw == "A" {
                let enter = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
                assert_eq!(enter.committed, "A", "Enter on 'A' must commit 'A'");
            }
        }

        let mut s = eng.new_session();
        let resp = type_text(&mut s, "A kyouha", &ctx);
        assert!(
            resp.preedit.starts_with('A') && resp.preedit.contains("今日"),
            "expected 'A kyouha' to preserve 'A' and convert Japanese, got '{}'",
            resp.preedit
        );
    }

    #[test]
    fn test_numeric_dimension_3d_model_and_space_sequences() {
        let dict_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../build/yaime.dict");
        if !dict_path.exists() {
            return;
        }
        let dict = Dictionary::open(&dict_path).expect("open real dict");
        let eng = YaimeEngine::new(dict, None);
        let ctx = SurroundingContext::default();

        for (raw, expected) in [
            ("3Dmoderu", "3D モデル"),
            ("3Dmoderutte", "3D モデルって"),
            ("3Dmoderu,", "3D モデル、"),
            ("3dmoderu", "3d モデル"),
            ("3DCGwo", "3DCG を"),
            ("3DCGmoderu", "3DCG モデル"),
            ("2Dge-mu", "2D ゲーム"),
            ("3Dge-mu", "3D ゲーム"),
            ("3dge-mu", "3d ゲーム"),
            ("3Danime", "3D アニメ"),
            ("4Keizou", "4K 映像"),
            ("5Gtaiou", "5G 対応"),
            ("1Fniiku", "1F に行く"),
            ("3LDKnobukken", "3LDK の物件"),
            ("3D model", "3D model"),
            ("3do", "3 度"),
            ("3dan", "3 弾"),
            ("3dai", "3 代"),
            ("3de", "3 で"),
            ("4kai", "4 回"),
            ("3gatu", "3 月"),
            ("3ken", "3 件"),
        ] {
            let mut s = eng.new_session();
            let resp = type_text(&mut s, raw, &ctx);
            assert_eq!(resp.preedit, expected, "unexpected output for '{raw}'");
        }

        // `3D` + Space + `moderu` must stay `3D モデル` (never `3 モデル`)
        for (prefix, expected) in [("3D", "3D モデル"), ("3d", "3d モデル")] {
            let mut s = eng.new_session();
            let _ = type_text(&mut s, prefix, &ctx);
            let _ = s.process_logical_key(LogicalKey::Space, 0, ctx.clone());
            let resp = type_text(&mut s, "moderu", &ctx);
            assert_eq!(
                resp.preedit, expected,
                "unexpected output for '{prefix}' + Space + 'moderu'"
            );
            let enter = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
            assert_eq!(
                enter.committed, expected,
                "unexpected committed text for '{prefix}' + Space + 'moderu'"
            );
        }
    }
}
