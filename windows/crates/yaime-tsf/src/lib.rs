//! Windows Text Services Framework (TSF) COM In-Process Server for YAIME.

pub mod candidate_window;

/// `{8F4C2A10-7D3B-4B9E-9A12-3E5F8A0D0301}`
pub const CLSID_YAIME_TIP_BYTES: u128 = 0x8F4C2A10_7D3B_4B9E_9A12_3E5F8A0D0301;
/// `{8F4C2A10-7D3B-4B9E-9A12-3E5F8A0D0302}`
pub const GUID_YAIME_PROFILE_BYTES: u128 = 0x8F4C2A10_7D3B_4B9E_9A12_3E5F8A0D0302;
/// `{8F4C2A10-7D3B-4B9E-9A12-3E5F8A0D0303}`
pub const GUID_YAIME_ATTR_INPUT_BYTES: u128 = 0x8F4C2A10_7D3B_4B9E_9A12_3E5F8A0D0303;
/// `{8F4C2A10-7D3B-4B9E-9A12-3E5F8A0D0304}`
pub const GUID_YAIME_ATTR_CONVERTED_BYTES: u128 = 0x8F4C2A10_7D3B_4B9E_9A12_3E5F8A0D0304;
/// `{8F4C2A10-7D3B-4B9E-9A12-3E5F8A0D0305}`
pub const GUID_YAIME_ATTR_TARGET_BYTES: u128 = 0x8F4C2A10_7D3B_4B9E_9A12_3E5F8A0D0305;
/// `{8F4C2A10-7D3B-4B9E-9A12-3E5F8A0D0310}`
pub const GUID_YAIME_PRESERVED_ALT_GRAVE_BYTES: u128 = 0x8F4C2A10_7D3B_4B9E_9A12_3E5F8A0D0310;
/// `{8F4C2A10-7D3B-4B9E-9A12-3E5F8A0D0311}`
pub const GUID_YAIME_PRESERVED_KANJI_BYTES: u128 = 0x8F4C2A10_7D3B_4B9E_9A12_3E5F8A0D0311;
/// `{8F4C2A10-7D3B-4B9E-9A12-3E5F8A0D0312}`
pub const GUID_YAIME_PRESERVED_OEM_AUTO_BYTES: u128 = 0x8F4C2A10_7D3B_4B9E_9A12_3E5F8A0D0312;
/// `{8F4C2A10-7D3B-4B9E-9A12-3E5F8A0D0313}`
pub const GUID_YAIME_PRESERVED_OEM_ENLW_BYTES: u128 = 0x8F4C2A10_7D3B_4B9E_9A12_3E5F8A0D0313;
/// `{8F4C2A10-7D3B-4B9E-9A12-3E5F8A0D0314}`
pub const GUID_YAIME_PRESERVED_IME_ON_BYTES: u128 = 0x8F4C2A10_7D3B_4B9E_9A12_3E5F8A0D0314;
/// `{8F4C2A10-7D3B-4B9E-9A12-3E5F8A0D0315}`
pub const GUID_YAIME_PRESERVED_IME_OFF_BYTES: u128 = 0x8F4C2A10_7D3B_4B9E_9A12_3E5F8A0D0315;
/// `{8F4C2A10-7D3B-4B9E-9A12-3E5F8A0D0316}`
pub const GUID_YAIME_PRESERVED_CTRL_SPACE_BYTES: u128 = 0x8F4C2A10_7D3B_4B9E_9A12_3E5F8A0D0316;

#[cfg(any(windows, test))]
const DEFAULT_WINDOWS_CODE_SAFE_EXES: &[&str] = &[
    "windowsterminal.exe",
    "wt.exe",
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "conhost.exe",
    "wezterm-gui.exe",
    "alacritty.exe",
    "mintty.exe",
    "warp.exe",
    "ghostty.exe",
    "kitty.exe",
    "hyper.exe",
];

#[cfg(any(windows, test))]
const DEFAULT_WINDOWS_AUTOSUGGEST_DENIED_EXES: &[&str] = &[
    // Terminals
    "windowsterminal.exe",
    "wt.exe",
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "conhost.exe",
    "wezterm-gui.exe",
    "alacritty.exe",
    "mintty.exe",
    "warp.exe",
    "ghostty.exe",
    "kitty.exe",
    "hyper.exe",
    // IDEs / Editors / Coding agents
    "code.exe",
    "code - insiders.exe",
    "cursor.exe",
    "windsurf.exe",
    "zed.exe",
    "devenv.exe",
    "idea64.exe",
    "pycharm64.exe",
    "goland64.exe",
    "rustrover64.exe",
    "webstorm64.exe",
    "clion64.exe",
    "rider64.exe",
    "studio64.exe",
    "orca.exe",
    "antigravity.exe",
    // Password managers / Launchers
    "1password.exe",
    "bitwarden.exe",
    "keepassxc.exe",
    "keepass.exe",
    "powertoys.powerlauncher.exe",
    "flow.launcher.exe",
];

#[cfg(any(windows, test))]
fn is_code_safe_exe(exe_lower: &str, configured_ids: &[String]) -> bool {
    let base_lower = exe_lower.trim().to_ascii_lowercase();
    if base_lower.is_empty() {
        return false;
    }
    if DEFAULT_WINDOWS_CODE_SAFE_EXES
        .iter()
        .any(|&d| d == base_lower)
    {
        return true;
    }
    let stem_lower = base_lower.strip_suffix(".exe").unwrap_or(&base_lower);
    configured_ids.iter().any(|id| {
        let cand = id.trim().to_ascii_lowercase();
        !cand.is_empty()
            && (cand == base_lower || cand.strip_suffix(".exe").unwrap_or(&cand) == stem_lower)
    })
}

#[cfg(any(windows, test))]
fn is_autosuggest_denied_exe(exe_lower: &str, configured_ids: &[String]) -> bool {
    let base_lower = exe_lower.trim().to_ascii_lowercase();
    if base_lower.is_empty() {
        return false;
    }
    if DEFAULT_WINDOWS_AUTOSUGGEST_DENIED_EXES
        .iter()
        .any(|&d| d == base_lower)
    {
        return true;
    }
    let stem_lower = base_lower.strip_suffix(".exe").unwrap_or(&base_lower);
    configured_ids.iter().any(|id| {
        let cand = id.trim().to_ascii_lowercase();
        if cand.is_empty() {
            return false;
        }
        if let Some(prefix) = cand.strip_suffix(".*") {
            base_lower == prefix
                || (base_lower.starts_with(prefix)
                    && base_lower.as_bytes().get(prefix.len()) == Some(&b'.'))
        } else {
            cand == base_lower || cand.strip_suffix(".exe").unwrap_or(&cand) == stem_lower
        }
    })
}

#[cfg(windows)]
mod tsf_win {
    use super::candidate_window::{CandidateViewModel, CandidateWindow};
    use super::{is_autosuggest_denied_exe, is_code_safe_exe};
    use super::{
        CLSID_YAIME_TIP_BYTES, GUID_YAIME_ATTR_CONVERTED_BYTES, GUID_YAIME_ATTR_INPUT_BYTES,
        GUID_YAIME_ATTR_TARGET_BYTES, GUID_YAIME_PRESERVED_ALT_GRAVE_BYTES,
        GUID_YAIME_PRESERVED_CTRL_SPACE_BYTES, GUID_YAIME_PRESERVED_IME_OFF_BYTES,
        GUID_YAIME_PRESERVED_IME_ON_BYTES, GUID_YAIME_PRESERVED_KANJI_BYTES,
        GUID_YAIME_PRESERVED_OEM_AUTO_BYTES, GUID_YAIME_PRESERVED_OEM_ENLW_BYTES,
        GUID_YAIME_PROFILE_BYTES,
    };
    use std::ffi::c_void;
    use std::mem::ManuallyDrop;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU32, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, Once, OnceLock, Weak};
    use windows::core::{implement, Error, IUnknown, Interface, BSTR, GUID, HRESULT, PCWSTR, PWSTR};
    use windows::Win32::Foundation::{
        CloseHandle, BOOL, CLASS_E_CLASSNOTAVAILABLE, CLASS_E_NOAGGREGATION, E_FAIL, E_INVALIDARG,
        E_NOINTERFACE, E_POINTER, FALSE, HINSTANCE, HMODULE, HWND, LPARAM, LRESULT, POINT, RECT,
        S_FALSE, S_OK, TRUE, WPARAM,
    };
    use windows::Win32::System::Com::{
        CoCreateInstance, CoTaskMemFree, IClassFactory, IClassFactory_Impl, CLSCTX_INPROC_SERVER,
    };
    use windows::Win32::System::LibraryLoader::{
        DisableThreadLibraryCalls, GetModuleFileNameW, GetModuleHandleExW, GetModuleHandleW,
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    };
    use windows::Win32::System::Registry::{
        RegCloseKey, RegCreateKeyExW, RegDeleteTreeW, RegSetValueExW, HKEY, HKEY_CURRENT_USER,
        HKEY_LOCAL_MACHINE, KEY_WRITE, REG_OPTION_NON_VOLATILE, REG_SZ,
    };
    use windows::Win32::System::SystemServices::{DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH};
    use windows::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetKeyboardLayout, GetKeyboardState, GetKeyState, ToUnicodeEx, HKL, VK_CONTROL, VK_LWIN,
        VK_MENU, VK_RWIN, VK_SHIFT,
    };
    use windows::Win32::UI::TextServices::{
        CLSID_TF_CategoryMgr, CLSID_TF_InputProcessorProfiles,
        GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION, GUID_COMPARTMENT_KEYBOARD_OPENCLOSE,
        GUID_PROP_ATTRIBUTE, GUID_PROP_INPUTSCOPE, GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER,
        GUID_TFCAT_TIPCAP_COMLESS, GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT,
        GUID_TFCAT_TIPCAP_INPUTMODECOMPARTMENT, GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT,
        GUID_TFCAT_TIPCAP_UIELEMENTENABLED, GUID_TFCAT_TIP_KEYBOARD, IEnumTfDisplayAttributeInfo,
        IEnumTfDisplayAttributeInfo_Impl, ITfCategoryMgr, ITfCompartmentEventSink,
        ITfCompartmentEventSink_Impl, ITfCompartmentMgr, ITfComposition, ITfCompositionSink,
        ITfCompositionSink_Impl, ITfContext, ITfContextComposition, ITfDisplayAttributeInfo,
        ITfDisplayAttributeInfo_Impl, ITfDisplayAttributeProvider,
        ITfDisplayAttributeProvider_Impl, ITfDocumentMgr, ITfEditSession, ITfEditSession_Impl,
        ITfInputProcessorProfileMgr, ITfInputScope, ITfKeyEventSink, ITfKeyEventSink_Impl,
        ITfKeystrokeMgr, ITfRange, ITfSource, ITfTextInputProcessorEx,
        ITfTextInputProcessorEx_Impl, ITfTextInputProcessor_Impl, ITfThreadMgr,
        ITfThreadMgrEventSink, ITfThreadMgrEventSink_Impl, ITfInsertAtSelection, InputScope,
        IS_PASSWORD, IS_PRIVATE, TF_AE_NONE,
        TF_ANCHOR_END, TF_ANCHOR_START, TF_ATTR_CONVERTED, TF_ATTR_INPUT,
        TF_ATTR_TARGET_CONVERTED, TF_CONVERSIONMODE_ALPHANUMERIC, TF_CONVERSIONMODE_FULLSHAPE,
        TF_CONVERSIONMODE_NATIVE, TF_CONVERSIONMODE_ROMAN, TF_CT_NONE, TF_DA_COLOR,
        TF_DEFAULT_SELECTION, TF_DISPLAYATTRIBUTE, TF_ES_ASYNCDONTCARE, TF_ES_READWRITE, TF_ES_SYNC,
        TF_IAS_QUERYONLY, TF_INVALID_COOKIE, TF_LS_DOT, TF_LS_SOLID, TF_MOD_ALT,
        TF_MOD_CONTROL, TF_MOD_IGNORE_ALL_MODIFIER, TF_PRESERVEDKEY, TF_SELECTION,
        TF_SELECTIONSTYLE,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, GetCursorPos, GetForegroundWindow,
        GetWindowLongPtrW, GetWindowThreadProcessId, KillTimer, PostMessageW, RegisterClassExW,
        SetTimer, SetWindowLongPtrW, GWLP_USERDATA, HWND_MESSAGE, WINDOW_EX_STYLE, WINDOW_STYLE,
        WM_APP, WM_NCDESTROY, WM_TIMER, WNDCLASSEXW,
    };
    use yaime_core::{
        EngineResponse, GhostSuggestion, IdleRerankJob, SurroundingContext, YaimeSession,
    };
    use yaime_win_kit::keymap::{
        modifiers_from_flags, normalize_win32_vk_with_config, sanitize_win32_chars, VK_IME_OFF,
        VK_IME_ON, VK_KANJI, VK_OEM_3, VK_OEM_AUTO, VK_OEM_ENLW, VK_SPACE,
    };
    use yaime_win_kit::{WinEngineHost, WinPaths};

    const CLSID_YAIME_TIP: GUID = GUID::from_u128(CLSID_YAIME_TIP_BYTES);
    const GUID_YAIME_PROFILE: GUID = GUID::from_u128(GUID_YAIME_PROFILE_BYTES);
    const GUID_YAIME_ATTR_INPUT: GUID = GUID::from_u128(GUID_YAIME_ATTR_INPUT_BYTES);
    const GUID_YAIME_ATTR_CONVERTED: GUID = GUID::from_u128(GUID_YAIME_ATTR_CONVERTED_BYTES);
    const GUID_YAIME_ATTR_TARGET: GUID = GUID::from_u128(GUID_YAIME_ATTR_TARGET_BYTES);
    const GUID_PRESERVED_ALT_GRAVE: GUID = GUID::from_u128(GUID_YAIME_PRESERVED_ALT_GRAVE_BYTES);
    const GUID_PRESERVED_KANJI: GUID = GUID::from_u128(GUID_YAIME_PRESERVED_KANJI_BYTES);
    const GUID_PRESERVED_OEM_AUTO: GUID = GUID::from_u128(GUID_YAIME_PRESERVED_OEM_AUTO_BYTES);
    const GUID_PRESERVED_OEM_ENLW: GUID = GUID::from_u128(GUID_YAIME_PRESERVED_OEM_ENLW_BYTES);
    const GUID_PRESERVED_IME_ON: GUID = GUID::from_u128(GUID_YAIME_PRESERVED_IME_ON_BYTES);
    const GUID_PRESERVED_IME_OFF: GUID = GUID::from_u128(GUID_YAIME_PRESERVED_IME_OFF_BYTES);
    const GUID_PRESERVED_CTRL_SPACE: GUID = GUID::from_u128(GUID_YAIME_PRESERVED_CTRL_SPACE_BYTES);

    struct PreservedKeyDef {
        guid: GUID,
        key: TF_PRESERVEDKEY,
        desc: &'static str,
    }

    const ALWAYS_PRESERVED_KEYS: &[PreservedKeyDef] = &[
        PreservedKeyDef {
            guid: GUID_PRESERVED_ALT_GRAVE,
            key: TF_PRESERVEDKEY {
                uVKey: VK_OEM_3 as u32,
                uModifiers: TF_MOD_ALT,
            },
            desc: "YAIME: IME ON/OFF (Alt+`)",
        },
        PreservedKeyDef {
            guid: GUID_PRESERVED_KANJI,
            key: TF_PRESERVEDKEY {
                uVKey: VK_KANJI as u32,
                uModifiers: TF_MOD_IGNORE_ALL_MODIFIER,
            },
            desc: "YAIME: IME ON/OFF (Kanji)",
        },
        PreservedKeyDef {
            guid: GUID_PRESERVED_OEM_AUTO,
            key: TF_PRESERVEDKEY {
                uVKey: VK_OEM_AUTO as u32,
                uModifiers: TF_MOD_IGNORE_ALL_MODIFIER,
            },
            desc: "YAIME: IME ON/OFF (Hankaku)",
        },
        PreservedKeyDef {
            guid: GUID_PRESERVED_OEM_ENLW,
            key: TF_PRESERVEDKEY {
                uVKey: VK_OEM_ENLW as u32,
                uModifiers: TF_MOD_IGNORE_ALL_MODIFIER,
            },
            desc: "YAIME: IME ON/OFF (Zenkaku)",
        },
        PreservedKeyDef {
            guid: GUID_PRESERVED_IME_ON,
            key: TF_PRESERVEDKEY {
                uVKey: VK_IME_ON as u32,
                uModifiers: 0,
            },
            desc: "YAIME: IME ON",
        },
        PreservedKeyDef {
            guid: GUID_PRESERVED_IME_OFF,
            key: TF_PRESERVEDKEY {
                uVKey: VK_IME_OFF as u32,
                uModifiers: 0,
            },
            desc: "YAIME: IME OFF",
        },
    ];

    const CTRL_SPACE_PRESERVED_KEY: PreservedKeyDef = PreservedKeyDef {
        guid: GUID_PRESERVED_CTRL_SPACE,
        key: TF_PRESERVEDKEY {
            uVKey: VK_SPACE as u32,
            uModifiers: TF_MOD_CONTROL,
        },
        desc: "YAIME: IME ON/OFF (Ctrl+Space)",
    };

    fn sync_ctrl_space_preserved_key(state: &Arc<Mutex<ServiceInner>>) {
        let (tm_opt, tid, want, currently_preserved) = {
            let Ok(st) = state.lock() else {
                return;
            };
            (
                st.thread_mgr.clone(),
                st.client_id,
                st.host.engine.get_config().ctrl_space_switch,
                st.ctrl_space_preserved,
            )
        };
        if want == currently_preserved {
            return;
        }
        let Some(tm) = tm_opt else {
            return;
        };
        let Ok(key_mgr) = tm.cast::<ITfKeystrokeMgr>() else {
            return;
        };
        if want {
            let desc_u16: Vec<u16> = CTRL_SPACE_PRESERVED_KEY.desc.encode_utf16().collect();
            let res = unsafe {
                key_mgr.PreserveKey(
                    tid,
                    &CTRL_SPACE_PRESERVED_KEY.guid,
                    &CTRL_SPACE_PRESERVED_KEY.key,
                    &desc_u16,
                )
            };
            if res.is_ok() {
                if let Ok(mut st) = state.lock() {
                    st.ctrl_space_preserved = true;
                }
            }
        } else {
            unsafe {
                let _ = key_mgr.UnpreserveKey(
                    &CTRL_SPACE_PRESERVED_KEY.guid,
                    &CTRL_SPACE_PRESERVED_KEY.key,
                );
            }
            if let Ok(mut st) = state.lock() {
                st.ctrl_space_preserved = false;
            }
        }
    }

    fn sync_windows_ime_compartments(
        tm: &ITfThreadMgr,
        tid: u32,
        direct_en: bool,
        flag: &AtomicBool,
    ) {
        let _guard = BoolGuard::enter(flag);
        if let Ok(mgr) = tm.cast::<ITfCompartmentMgr>() {
            if let Ok(c) = unsafe { mgr.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_OPENCLOSE) } {
                let _ = unsafe {
                    c.SetValue(
                        tid,
                        &windows_core::VARIANT::from(if direct_en { 0i32 } else { 1i32 }),
                    )
                };
            }
            if let Ok(c) =
                unsafe { mgr.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION) }
            {
                let conv = if direct_en {
                    TF_CONVERSIONMODE_ALPHANUMERIC as i32
                } else {
                    (TF_CONVERSIONMODE_NATIVE
                        | TF_CONVERSIONMODE_FULLSHAPE
                        | TF_CONVERSIONMODE_ROMAN) as i32
                };
                let _ = unsafe { c.SetValue(tid, &windows_core::VARIANT::from(conv)) };
            }
        }
    }

    const LANGID_JA: u16 = 0x0411;

    const TIMER_CLASS_NAME: &str = "YAIME_TSF_AsyncTimer";
    const IDT_IDLE_RERANK: usize = 1;
    const IDT_GHOST_SHOW: usize = 2;
    const IDT_GHOST_ARM: usize = 3;
    const IDT_GHOST_AUTOHIDE: usize = 4;
    const IDLE_RERANK_DELAY_MS: u32 = 180;
    const GHOST_SHOW_DELAY_MS: u32 = 150;
    const GHOST_ARM_DELAY_MS: u32 = 120;
    const GHOST_AUTO_HIDE_MS: u32 = 10_000;
    const WM_APP_IDLE_RERANK_DONE: u32 = WM_APP + 1;
    const VK_RIGHT_KEY: u16 = 0x27;

    static REGISTER_TIMER_CLASS: Once = Once::new();

    static DLL_INSTANCE: AtomicIsize = AtomicIsize::new(0);
    static COM_OBJECT_COUNT: AtomicU32 = AtomicU32::new(0);
    static GLOBAL_HOST: OnceLock<Arc<WinEngineHost>> = OnceLock::new();

    static EMPTY_UTF16: [u16; 1] = [0];

    struct BoolGuard<'a>(&'a AtomicBool);

    impl<'a> BoolGuard<'a> {
        fn enter(flag: &'a AtomicBool) -> Self {
            flag.store(true, Ordering::Release);
            Self(flag)
        }
    }

    impl Drop for BoolGuard<'_> {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
        }
    }

    fn s_false_result() -> windows_core::Result<()> {
        // `S_FALSE.ok()` evaluates to `Ok(())` -> `S_OK` in windows-result 0.2!
        Err(Error::from_hresult(S_FALSE))
    }

    unsafe fn write_com_out<T>(dst: *mut T, val: T) {
        // COM `[out]` slots contain uninitialized memory; never assign (`=` drops garbage).
        std::ptr::write(dst, val);
    }

    fn log_tsf_panic(site: &str, payload: &(dyn std::any::Any + Send)) {
        const MAX_LOG_BYTES: u64 = 65_536;
        let raw_msg = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("non-string panic");
        let sanitized: String = raw_msg
            .chars()
            .take(160)
            .map(|c| {
                if c.is_ascii_graphic() || c == ' ' {
                    c
                } else {
                    '?'
                }
            })
            .collect();
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let pid = std::process::id();
        let path = WinPaths::detect(None).data_dir.join("tsf_diag.log");
        if let Ok(meta) = std::fs::metadata(&path) {
            if meta.len() >= MAX_LOG_BYTES {
                return;
            }
        }
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            use std::io::Write;
            let _ = writeln!(f, "{ts} pid={pid} site={site} msg={sanitized}");
        }
    }

    fn guard_com_result<T>(
        site: &'static str,
        fallback: HRESULT,
        f: impl FnOnce() -> windows_core::Result<T>,
    ) -> windows_core::Result<T> {
        match catch_unwind(AssertUnwindSafe(f)) {
            Ok(res) => res,
            Err(err) => {
                log_tsf_panic(site, &err);
                Err(Error::from_hresult(fallback))
            }
        }
    }

    fn guard_hresult(
        site: &'static str,
        fallback: HRESULT,
        f: impl FnOnce() -> HRESULT,
    ) -> HRESULT {
        match catch_unwind(AssertUnwindSafe(f)) {
            Ok(hr) => hr,
            Err(err) => {
                log_tsf_panic(site, &err);
                fallback
            }
        }
    }

    unsafe fn clone_arc_from_raw<T>(ptr: *const T) -> Arc<T> {
        Arc::increment_strong_count(ptr);
        Arc::from_raw(ptr)
    }

    fn dll_hinstance() -> HINSTANCE {
        let raw = DLL_INSTANCE.load(Ordering::Acquire);
        if raw != 0 {
            return HINSTANCE(raw as *mut c_void);
        }
        let mut hmod = HMODULE::default();
        let ok = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                PCWSTR(timer_wnd_proc as *const () as *const u16),
                &mut hmod,
            )
        }
        .is_ok();
        if ok && !hmod.is_invalid() {
            return HINSTANCE(hmod.0);
        }
        let fallback = unsafe { GetModuleHandleW(PCWSTR::null()).unwrap_or_default() };
        HINSTANCE(fallback.0)
    }

    unsafe fn query_insert_at_selection(
        ias: &ITfInsertAtSelection,
        ec: u32,
    ) -> windows_core::Result<ITfRange> {
        let mut result__: *mut c_void = std::ptr::null_mut();
        (Interface::vtable(ias).InsertTextAtSelection)(
            Interface::as_raw(ias),
            ec,
            TF_IAS_QUERYONLY,
            PCWSTR::null(),
            0,
            &mut result__,
        )
        .and_then(|| windows_core::Type::from_abi(result__))
    }

    fn to_wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn guid_braced_string(g: &GUID) -> String {
        format!(
            "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
            g.data1,
            g.data2,
            g.data3,
            g.data4[0],
            g.data4[1],
            g.data4[2],
            g.data4[3],
            g.data4[4],
            g.data4[5],
            g.data4[6],
            g.data4[7],
        )
    }

    fn module_path() -> Option<PathBuf> {
        let raw = DLL_INSTANCE.load(Ordering::Acquire);
        if raw == 0 {
            return None;
        }
        let mut buf = vec![0u16; 1024];
        let len = unsafe { GetModuleFileNameW(HMODULE(raw as *mut c_void), &mut buf) } as usize;
        if len == 0 {
            return None;
        }
        Some(PathBuf::from(String::from_utf16_lossy(&buf[..len])))
    }

    fn shared_host() -> Arc<WinEngineHost> {
        Arc::clone(GLOBAL_HOST.get_or_init(|| {
            let install_hint = module_path().and_then(|p| p.parent().map(Path::to_path_buf));
            let paths = WinPaths::detect(install_hint);
            Arc::new(WinEngineHost::boot(paths))
        }))
    }

    fn foreground_exe_name_lower() -> Option<String> {
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.is_invalid() {
                return None;
            }
            let mut pid: u32 = 0;
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            if pid == 0 {
                return None;
            }
            let Ok(proc_handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else {
                return None;
            };
            let mut buf = vec![0u16; 1024];
            let mut len = buf.len() as u32;
            let ok = QueryFullProcessImageNameW(
                proc_handle,
                PROCESS_NAME_WIN32,
                PWSTR(buf.as_mut_ptr()),
                &mut len,
            )
            .is_ok();
            let _ = CloseHandle(proc_handle);
            if !ok || len == 0 {
                return None;
            }
            let full = String::from_utf16_lossy(&buf[..(len as usize).min(buf.len())]);
            let fname = Path::new(&full)
                .file_name()?
                .to_string_lossy()
                .to_ascii_lowercase();
            Some(fname)
        }
    }

    fn sync_app_policies_unlocked(state: &Arc<Mutex<ServiceInner>>, is_secure: bool) {
        let Some(host) = state.lock().ok().map(|st| Arc::clone(&st.host)) else {
            return;
        };
        let cfg = host.engine.get_config();
        let exe = foreground_exe_name_lower();
        let is_code_safe = exe
            .as_deref()
            .map(|e| is_code_safe_exe(e, &cfg.code_safe_bundle_ids))
            .unwrap_or(false);
        let is_denied = exe
            .as_deref()
            .map(|e| is_autosuggest_denied_exe(e, &cfg.autosuggest_denied_bundle_ids))
            .unwrap_or(false);
        if let Ok(mut st) = state.lock() {
            st.session.set_code_safe(is_code_safe);
            st.session
                .set_autosuggest_allowed(!is_secure && !is_code_safe && !is_denied);
        }
    }

    struct IdleRerankDoneMsg {
        generation: u64,
        job: IdleRerankJob,
    }

    struct TimerWindowContext {
        state: Weak<Mutex<ServiceInner>>,
        candidate_window: Weak<CandidateWindow>,
        timer_window: Weak<OnceLock<Arc<TsfTimerWindow>>>,
    }

    struct TsfTimerWindow {
        hwnd: Mutex<isize>,
        ctx: Arc<TimerWindowContext>,
    }

    impl TsfTimerWindow {
        fn new(ctx: Arc<TimerWindowContext>) -> Self {
            Self {
                hwnd: Mutex::new(0),
                ctx,
            }
        }

        fn ensure_hwnd(&self) -> Option<HWND> {
            let Ok(mut guard) = self.hwnd.lock() else {
                return None;
            };
            if *guard != 0 {
                return Some(HWND(*guard as *mut c_void));
            }
            let hinst = dll_hinstance();
            let class_w = to_wide_nul(TIMER_CLASS_NAME);
            REGISTER_TIMER_CLASS.call_once(|| unsafe {
                let wc = WNDCLASSEXW {
                    cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                    lpfnWndProc: Some(timer_wnd_proc),
                    hInstance: hinst,
                    lpszClassName: PCWSTR(class_w.as_ptr()),
                    ..Default::default()
                };
                let _ = RegisterClassExW(&wc);
            });
            let ctx_ptr = Arc::into_raw(Arc::clone(&self.ctx)) as isize;
            let title_w = to_wide_nul("YAIME Timer");
            let hwnd = unsafe {
                CreateWindowExW(
                    WINDOW_EX_STYLE(0),
                    PCWSTR(class_w.as_ptr()),
                    PCWSTR(title_w.as_ptr()),
                    WINDOW_STYLE(0),
                    0,
                    0,
                    0,
                    0,
                    HWND_MESSAGE,
                    None,
                    hinst,
                    None,
                )
            };
            let Ok(hwnd) = hwnd else {
                unsafe { drop(Arc::from_raw(ctx_ptr as *const TimerWindowContext)) };
                return None;
            };
            unsafe {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, ctx_ptr);
            }
            *guard = hwnd.0 as isize;
            Some(hwnd)
        }

        fn set_timer(&self, id: usize, ms: u32) {
            if let Some(hwnd) = self.ensure_hwnd() {
                unsafe {
                    let _ = SetTimer(hwnd, id, ms, None);
                }
            }
        }

        fn kill_timer(&self, id: usize) {
            let Ok(guard) = self.hwnd.lock() else {
                return;
            };
            if *guard != 0 {
                let hwnd = HWND(*guard as *mut c_void);
                unsafe {
                    let _ = KillTimer(hwnd, id);
                }
            }
        }

        fn cancel_all_timers(&self) {
            let Ok(guard) = self.hwnd.lock() else {
                return;
            };
            if *guard != 0 {
                let hwnd = HWND(*guard as *mut c_void);
                unsafe {
                    let _ = KillTimer(hwnd, IDT_IDLE_RERANK);
                    let _ = KillTimer(hwnd, IDT_GHOST_SHOW);
                    let _ = KillTimer(hwnd, IDT_GHOST_ARM);
                    let _ = KillTimer(hwnd, IDT_GHOST_AUTOHIDE);
                }
            }
        }

        fn destroy(&self) {
            let Ok(mut guard) = self.hwnd.lock() else {
                return;
            };
            let raw = std::mem::take(&mut *guard);
            if raw != 0 {
                let hwnd = HWND(raw as *mut c_void);
                unsafe {
                    let _ = KillTimer(hwnd, IDT_IDLE_RERANK);
                    let _ = KillTimer(hwnd, IDT_GHOST_SHOW);
                    let _ = KillTimer(hwnd, IDT_GHOST_ARM);
                    let _ = KillTimer(hwnd, IDT_GHOST_AUTOHIDE);
                    let _ = DestroyWindow(hwnd);
                }
            }
        }
    }

    impl Drop for TsfTimerWindow {
        fn drop(&mut self) {
            self.destroy();
        }
    }

    unsafe extern "system" fn timer_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        catch_unwind(AssertUnwindSafe(|| {
            let ctx_ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const TimerWindowContext;
            if ctx_ptr.is_null() {
                return DefWindowProcW(hwnd, msg, wparam, lparam);
            }
            match msg {
                WM_TIMER => {
                    let ctx_arc = clone_arc_from_raw(ctx_ptr);
                    let timer_id = wparam.0;
                    match timer_id {
                        IDT_IDLE_RERANK => {
                            let _ = KillTimer(hwnd, IDT_IDLE_RERANK);
                            let launch = ctx_arc.state.upgrade().and_then(|st_arc| {
                                let Ok(mut st) = st_arc.lock() else {
                                    return None;
                                };
                                let job = st.pending_idle_job.take()?;
                                let generation = st.idle_generation.load(Ordering::Acquire);
                                Some((generation, Arc::clone(&st.idle_generation), job))
                            });
                            if let Some((generation, gen_arc, mut job)) = launch {
                                let raw_hwnd = hwnd.0 as isize;
                                let _ = std::thread::Builder::new().spawn(move || {
                                    if let Err(err) = catch_unwind(AssertUnwindSafe(|| {
                                        job.run();
                                        if gen_arc.load(Ordering::Acquire) != generation {
                                            return;
                                        }
                                        let boxed =
                                            Box::new(IdleRerankDoneMsg { generation, job });
                                        let raw = Box::into_raw(boxed);
                                        let res = PostMessageW(
                                            HWND(raw_hwnd as *mut c_void),
                                            WM_APP_IDLE_RERANK_DONE,
                                            WPARAM(0),
                                            LPARAM(raw as isize),
                                        );
                                        if res.is_err() {
                                            drop(Box::from_raw(raw));
                                        }
                                    })) {
                                        log_tsf_panic("idle_rerank_thread", &err);
                                    }
                                });
                            }
                        }
                        IDT_GHOST_SHOW => {
                            let _ = KillTimer(hwnd, IDT_GHOST_SHOW);
                            let update_vm = ctx_arc.state.upgrade().and_then(|st_arc| {
                                let Ok(mut st) = st_arc.lock() else {
                                    return None;
                                };
                                if st.secure_context_raw != 0
                                    || st.composition.is_none()
                                    || !st.session.has_preedit()
                                {
                                    st.pending_ghost = None;
                                    st.displayed_ghost = None;
                                    st.displayed_ghost_armed = false;
                                    return None;
                                }
                                let ghost = st.pending_ghost.take()?;
                                st.displayed_ghost = Some(ghost.clone());
                                st.displayed_ghost_armed = false;
                                let (ax, ay_bot, ay_top) = st.last_anchor;
                                Some(CandidateViewModel {
                                    visible: true,
                                    anchor_x: ax,
                                    anchor_bottom_y: ay_bot,
                                    anchor_top_y: ay_top,
                                    mode_badge: st.last_mode_badge.clone(),
                                    page: 0,
                                    total_pages: 1,
                                    selected_index: 0,
                                    candidates: Vec::new(),
                                    correction_notice: None,
                                    ghost: Some(ghost),
                                    ghost_armed: false,
                                })
                            });
                            if let Some(vm) = update_vm {
                                if let Some(cw) = ctx_arc.candidate_window.upgrade() {
                                    cw.update(&vm);
                                }
                                let _ = SetTimer(hwnd, IDT_GHOST_ARM, GHOST_ARM_DELAY_MS, None);
                            }
                        }
                        IDT_GHOST_ARM => {
                            let _ = KillTimer(hwnd, IDT_GHOST_ARM);
                            let outcome = ctx_arc.state.upgrade().and_then(|st_arc| {
                                let Ok(mut st) = st_arc.lock() else {
                                    return None;
                                };
                                if st.secure_context_raw != 0
                                    || st.composition.is_none()
                                    || !st.session.has_preedit()
                                {
                                    st.displayed_ghost = None;
                                    st.displayed_ghost_armed = false;
                                    return Some(None);
                                }
                                let ghost = st.displayed_ghost.clone()?;
                                if st.session.arm_ghost(ghost.id) {
                                    st.displayed_ghost_armed = true;
                                    let (ax, ay_bot, ay_top) = st.last_anchor;
                                    Some(Some(CandidateViewModel {
                                        visible: true,
                                        anchor_x: ax,
                                        anchor_bottom_y: ay_bot,
                                        anchor_top_y: ay_top,
                                        mode_badge: st.last_mode_badge.clone(),
                                        page: 0,
                                        total_pages: 1,
                                        selected_index: 0,
                                        candidates: Vec::new(),
                                        correction_notice: None,
                                        ghost: Some(ghost),
                                        ghost_armed: true,
                                    }))
                                } else {
                                    st.displayed_ghost = None;
                                    st.displayed_ghost_armed = false;
                                    Some(None)
                                }
                            });
                            match outcome {
                                Some(Some(vm)) => {
                                    if let Some(cw) = ctx_arc.candidate_window.upgrade() {
                                        cw.update(&vm);
                                    }
                                    let _ = SetTimer(
                                        hwnd,
                                        IDT_GHOST_AUTOHIDE,
                                        GHOST_AUTO_HIDE_MS,
                                        None,
                                    );
                                }
                                Some(None) => {
                                    if let Some(cw) = ctx_arc.candidate_window.upgrade() {
                                        cw.hide();
                                    }
                                }
                                None => {}
                            }
                        }
                        IDT_GHOST_AUTOHIDE => {
                            let _ = KillTimer(hwnd, IDT_GHOST_AUTOHIDE);
                            if let Some(st_arc) = ctx_arc.state.upgrade() {
                                if let Ok(mut st) = st_arc.lock() {
                                    st.pending_ghost = None;
                                    st.displayed_ghost = None;
                                    st.displayed_ghost_armed = false;
                                    st.session.dismiss_ghost();
                                }
                            }
                            if let Some(cw) = ctx_arc.candidate_window.upgrade() {
                                cw.hide();
                            }
                        }
                        _ => {}
                    }
                    LRESULT(0)
                }
                WM_APP_IDLE_RERANK_DONE => {
                    if lparam.0 == 0 {
                        return LRESULT(0);
                    }
                    let msg_box = Box::from_raw(lparam.0 as *mut IdleRerankDoneMsg);
                    let ctx_arc = clone_arc_from_raw(ctx_ptr);
                    let req = (
                        ctx_arc.state.upgrade(),
                        ctx_arc.candidate_window.upgrade(),
                        ctx_arc.timer_window.upgrade().and_then(|l| l.get().cloned()),
                    );
                    if let (Some(st_arc), Some(cw), Some(tw)) = req {
                        let target = st_arc.lock().ok().and_then(|st| {
                            if st.idle_generation.load(Ordering::Acquire) != msg_box.generation
                                || st.secure_context_raw != 0
                                || st.composition.is_none()
                            {
                                return None;
                            }
                            Some((st.active_context.clone()?, st.client_id))
                        });
                        if let Some((pic, client_id)) = target {
                            let edit: ITfEditSession = IdleRerankEditSession {
                                state: st_arc,
                                candidate_window: cw,
                                timer_window: tw,
                                context: pic.clone(),
                                generation: msg_box.generation,
                                job: Mutex::new(Some(msg_box.job)),
                            }
                            .into();
                            let _ = pic.RequestEditSession(
                                client_id,
                                &edit,
                                TF_ES_ASYNCDONTCARE | TF_ES_READWRITE,
                            );
                        }
                    }
                    LRESULT(0)
                }
                WM_NCDESTROY => {
                    SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                    drop(Arc::from_raw(ctx_ptr));
                    DefWindowProcW(hwnd, msg, wparam, lparam)
                }
                _ => DefWindowProcW(hwnd, msg, wparam, lparam),
            }
        }))
        .unwrap_or_else(|err| {
            log_tsf_panic("timer_wnd_proc", &err);
            DefWindowProcW(hwnd, msg, wparam, lparam)
        })
    }

    fn cancel_ghost_state_locked(st: &mut ServiceInner, dismiss: bool) {
        st.pending_ghost = None;
        st.displayed_ghost = None;
        st.displayed_ghost_armed = false;
        if dismiss {
            st.session.dismiss_ghost();
        }
    }

    fn kill_ghost_timers(timer_window: &TsfTimerWindow) {
        timer_window.kill_timer(IDT_GHOST_SHOW);
        timer_window.kill_timer(IDT_GHOST_ARM);
        timer_window.kill_timer(IDT_GHOST_AUTOHIDE);
    }

    fn cancel_async_state_locked(st: &mut ServiceInner, dismiss_ghost: bool) {
        st.idle_generation.fetch_add(1, Ordering::AcqRel);
        st.pending_idle_job = None;
        cancel_ghost_state_locked(st, dismiss_ghost);
    }

    struct ServiceInner {
        host: Arc<WinEngineHost>,
        session: YaimeSession,
        thread_mgr: Option<ITfThreadMgr>,
        client_id: u32,
        active_context: Option<ITfContext>,
        composition: Option<ITfComposition>,
        thread_mgr_cookie: u32,
        openclose_cookie: u32,
        convmode_cookie: u32,
        ctrl_space_preserved: bool,
        in_compartment_update: Arc<AtomicBool>,
        secure_context_raw: usize,
        attr_input_atom: u32,
        attr_converted_atom: u32,
        attr_target_atom: u32,
        idle_generation: Arc<AtomicU64>,
        pending_idle_job: Option<IdleRerankJob>,
        last_surrounding: SurroundingContext,
        pending_ghost: Option<GhostSuggestion>,
        displayed_ghost: Option<GhostSuggestion>,
        displayed_ghost_armed: bool,
        last_anchor: (i32, i32, i32),
        last_mode_badge: String,
    }

    // SAFETY: TSF instantiates and accesses each `YaimeTextService` strictly on a single STA thread,
    // including candidate-popup `WM_LBUTTONDOWN` callbacks which run synchronously on that same thread.
    unsafe impl Send for ServiceInner {}

    impl ServiceInner {
        fn new(host: Arc<WinEngineHost>, in_compartment_update: Arc<AtomicBool>) -> Self {
            let session = host.engine.new_session();
            Self {
                host,
                session,
                thread_mgr: None,
                client_id: 0,
                active_context: None,
                composition: None,
                thread_mgr_cookie: TF_INVALID_COOKIE,
                openclose_cookie: TF_INVALID_COOKIE,
                convmode_cookie: TF_INVALID_COOKIE,
                ctrl_space_preserved: false,
                in_compartment_update,
                secure_context_raw: 0,
                attr_input_atom: 0,
                attr_converted_atom: 0,
                attr_target_atom: 0,
                idle_generation: Arc::new(AtomicU64::new(0)),
                pending_idle_job: None,
                last_surrounding: SurroundingContext::default(),
                pending_ghost: None,
                displayed_ghost: None,
                displayed_ghost_armed: false,
                last_anchor: (0, 0, 0),
                last_mode_badge: String::new(),
            }
        }
    }

    #[implement(
        ITfTextInputProcessorEx,
        ITfThreadMgrEventSink,
        ITfKeyEventSink,
        ITfCompositionSink,
        ITfDisplayAttributeProvider,
        ITfCompartmentEventSink
    )]
    struct YaimeTextService {
        state: Arc<Mutex<ServiceInner>>,
        in_compartment_update: Arc<AtomicBool>,
        candidate_window: Arc<CandidateWindow>,
        timer_window: Arc<TsfTimerWindow>,
    }

    impl Drop for YaimeTextService {
        fn drop(&mut self) {
            if let Err(err) = catch_unwind(AssertUnwindSafe(|| {
                self.timer_window.destroy();
                self.candidate_window.destroy();
            })) {
                log_tsf_panic("YaimeTextService::drop", &err);
            }
            COM_OBJECT_COUNT.fetch_sub(1, Ordering::AcqRel);
        }
    }

    impl YaimeTextService {
        fn new_com() -> windows_core::IUnknown {
            COM_OBJECT_COUNT.fetch_add(1, Ordering::AcqRel);
            let host = shared_host();
            let in_compartment_update = Arc::new(AtomicBool::new(false));
            let state = Arc::new(Mutex::new(ServiceInner::new(
                host,
                Arc::clone(&in_compartment_update),
            )));
            let state_for_click = Arc::downgrade(&state);
            let cw_holder: Arc<OnceLock<Arc<CandidateWindow>>> = Arc::new(OnceLock::new());
            let cw_for_click = Arc::downgrade(&cw_holder);
            let tw_holder: Arc<OnceLock<Arc<TsfTimerWindow>>> = Arc::new(OnceLock::new());
            let tw_for_click = Arc::downgrade(&tw_holder);

            let cand_win = Arc::new(CandidateWindow::new(Arc::new(move |page_local_idx| {
                if let Err(err) = catch_unwind(AssertUnwindSafe(|| {
                    let Some(st_arc) = state_for_click.upgrade() else {
                        return;
                    };
                    let Some(cw_lock) = cw_for_click.upgrade() else {
                        return;
                    };
                    let Some(cw) = cw_lock.get() else {
                        return;
                    };
                    let Some(tw_lock) = tw_for_click.upgrade() else {
                        return;
                    };
                    let Some(tw) = tw_lock.get() else {
                        return;
                    };
                    let (pic_opt, client_id) = match st_arc.lock() {
                        Ok(g) => (g.active_context.clone(), g.client_id),
                        Err(_) => return,
                    };
                    let Some(pic) = pic_opt else {
                        return;
                    };
                    let session: ITfEditSession = SelectCandidateEditSession {
                        state: Arc::clone(&st_arc),
                        candidate_window: Arc::clone(cw),
                        timer_window: Arc::clone(tw),
                        context: pic.clone(),
                        page_local_idx,
                    }
                    .into();
                    unsafe {
                        let _ =
                            pic.RequestEditSession(client_id, &session, TF_ES_SYNC | TF_ES_READWRITE);
                    }
                })) {
                    log_tsf_panic("candidate_click", &err);
                }
            })));
            let _ = cw_holder.set(Arc::clone(&cand_win));

            let timer_ctx = Arc::new(TimerWindowContext {
                state: Arc::downgrade(&state),
                candidate_window: Arc::downgrade(&cand_win),
                timer_window: Arc::downgrade(&tw_holder),
            });
            let timer_win = Arc::new(TsfTimerWindow::new(timer_ctx));
            let _ = tw_holder.set(Arc::clone(&timer_win));

            let svc = Self {
                state,
                in_compartment_update,
                candidate_window: cand_win,
                timer_window: timer_win,
            };
            svc.into()
        }
    }

    impl YaimeTextService_Impl {
        fn register_display_atoms(&self) {
            let Ok(cat_mgr): windows_core::Result<ITfCategoryMgr> =
                (unsafe { CoCreateInstance(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER) })
            else {
                return;
            };
            let (in_a, conv_a, tgt_a) = unsafe {
                (
                    cat_mgr.RegisterGUID(&GUID_YAIME_ATTR_INPUT).unwrap_or(0),
                    cat_mgr.RegisterGUID(&GUID_YAIME_ATTR_CONVERTED).unwrap_or(0),
                    cat_mgr.RegisterGUID(&GUID_YAIME_ATTR_TARGET).unwrap_or(0),
                )
            };
            if let Ok(mut st) = self.state.lock() {
                st.attr_input_atom = in_a;
                st.attr_converted_atom = conv_a;
                st.attr_target_atom = tgt_a;
            }
        }

        fn activate_common(&self, ptim: Option<&ITfThreadMgr>, tid: u32) -> windows_core::Result<()> {
            let Some(tm) = ptim else {
                return Err(E_INVALIDARG.into());
            };
            {
                let mut st = self.state.lock().map_err(|_| E_FAIL)?;
                st.thread_mgr = Some(tm.clone());
                st.client_id = tid;
            }
            self.register_display_atoms();

            let self_unknown: windows_core::IUnknown = unsafe { self.cast() }?;
            if let Ok(source) = tm.cast::<ITfSource>() {
                let cookie = unsafe {
                    source
                        .AdviseSink(&ITfThreadMgrEventSink::IID, &self_unknown)
                        .unwrap_or(TF_INVALID_COOKIE)
                };
                if let Ok(mut st) = self.state.lock() {
                    st.thread_mgr_cookie = cookie;
                }
            }

            if let Ok(key_mgr) = tm.cast::<ITfKeystrokeMgr>() {
                let sink: ITfKeyEventSink = unsafe { self.cast() }?;
                unsafe {
                    let _ = key_mgr.AdviseKeyEventSink(tid, &sink, true);
                }
                for def in ALWAYS_PRESERVED_KEYS {
                    let desc_u16: Vec<u16> = def.desc.encode_utf16().collect();
                    unsafe {
                        let _ = key_mgr.PreserveKey(tid, &def.guid, &def.key, &desc_u16);
                    }
                }
            }
            sync_ctrl_space_preserved_key(&self.state);

            if let Ok(comp_mgr) = tm.cast::<ITfCompartmentMgr>() {
                if let Ok(comp) = unsafe { comp_mgr.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_OPENCLOSE) } {
                    {
                        let _guard = BoolGuard::enter(&self.in_compartment_update);
                        let _ = unsafe { comp.SetValue(tid, &windows_core::VARIANT::from(1i32)) };
                    }
                    if let Ok(src) = comp.cast::<ITfSource>() {
                        let c = unsafe {
                            src.AdviseSink(&ITfCompartmentEventSink::IID, &self_unknown)
                                .unwrap_or(TF_INVALID_COOKIE)
                        };
                        if let Ok(mut st) = self.state.lock() {
                            st.openclose_cookie = c;
                        }
                    }
                }
                if let Ok(comp) = unsafe {
                    comp_mgr.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION)
                } {
                    let mode = (TF_CONVERSIONMODE_NATIVE
                        | TF_CONVERSIONMODE_FULLSHAPE
                        | TF_CONVERSIONMODE_ROMAN) as i32;
                    {
                        let _guard = BoolGuard::enter(&self.in_compartment_update);
                        let _ = unsafe { comp.SetValue(tid, &windows_core::VARIANT::from(mode)) };
                    }
                    if let Ok(src) = comp.cast::<ITfSource>() {
                        let c = unsafe {
                            src.AdviseSink(&ITfCompartmentEventSink::IID, &self_unknown)
                                .unwrap_or(TF_INVALID_COOKIE)
                        };
                        if let Ok(mut st) = self.state.lock() {
                            st.convmode_cookie = c;
                        }
                    }
                }
            }

            if let Ok(Some(doc)) = unsafe { tm.GetFocus() }.map(Some).or_else(|_| Ok::<_, windows_core::Error>(None)) {
                if let Ok(ctx) = unsafe { doc.GetTop() } {
                    if let Ok(mut st) = self.state.lock() {
                        st.active_context = Some(ctx);
                    }
                }
            }
            Ok(())
        }
    }

    impl ITfTextInputProcessor_Impl for YaimeTextService_Impl {
        fn Activate(&self, ptim: Option<&ITfThreadMgr>, tid: u32) -> windows_core::Result<()> {
            guard_com_result("Activate", E_FAIL, || self.activate_common(ptim, tid))
        }

        fn Deactivate(&self) -> windows_core::Result<()> {
            guard_com_result("Deactivate", S_OK, || {
                let (tm_opt, tid, tm_cookie, oc_cookie, cm_cookie, was_ctrl_space_preserved) = {
                    let Ok(mut st) = self.state.lock() else {
                        return Ok(());
                    };
                    cancel_async_state_locked(&mut st, true);
                    st.last_surrounding = SurroundingContext::default();
                    st.session.clear_preedit();
                    st.composition = None;
                    st.active_context = None;
                    (
                        st.thread_mgr.take(),
                        st.client_id,
                        std::mem::replace(&mut st.thread_mgr_cookie, TF_INVALID_COOKIE),
                        std::mem::replace(&mut st.openclose_cookie, TF_INVALID_COOKIE),
                        std::mem::replace(&mut st.convmode_cookie, TF_INVALID_COOKIE),
                        std::mem::replace(&mut st.ctrl_space_preserved, false),
                    )
                };
                self.timer_window.cancel_all_timers();
                self.timer_window.destroy();
                self.candidate_window.destroy();

                if let Some(tm) = tm_opt {
                    if let Ok(key_mgr) = tm.cast::<ITfKeystrokeMgr>() {
                        for def in ALWAYS_PRESERVED_KEYS {
                            unsafe {
                                let _ = key_mgr.UnpreserveKey(&def.guid, &def.key);
                            }
                        }
                        if was_ctrl_space_preserved {
                            unsafe {
                                let _ = key_mgr.UnpreserveKey(
                                    &CTRL_SPACE_PRESERVED_KEY.guid,
                                    &CTRL_SPACE_PRESERVED_KEY.key,
                                );
                            }
                        }
                        unsafe {
                            let _ = key_mgr.UnadviseKeyEventSink(tid);
                        }
                    }
                    if tm_cookie != TF_INVALID_COOKIE {
                        if let Ok(source) = tm.cast::<ITfSource>() {
                            unsafe {
                                let _ = source.UnadviseSink(tm_cookie);
                            }
                        }
                    }
                    if let Ok(comp_mgr) = tm.cast::<ITfCompartmentMgr>() {
                        if oc_cookie != TF_INVALID_COOKIE {
                            if let Ok(comp) = unsafe {
                                comp_mgr.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_OPENCLOSE)
                            } {
                                if let Ok(src) = comp.cast::<ITfSource>() {
                                    unsafe {
                                        let _ = src.UnadviseSink(oc_cookie);
                                    }
                                }
                            }
                        }
                        if cm_cookie != TF_INVALID_COOKIE {
                            if let Ok(comp) = unsafe {
                                comp_mgr
                                    .GetCompartment(&GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION)
                            } {
                                if let Ok(src) = comp.cast::<ITfSource>() {
                                    unsafe {
                                        let _ = src.UnadviseSink(cm_cookie);
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(())
            })
        }
    }

    impl ITfTextInputProcessorEx_Impl for YaimeTextService_Impl {
        fn ActivateEx(
            &self,
            ptim: Option<&ITfThreadMgr>,
            tid: u32,
            _dwflags: u32,
        ) -> windows_core::Result<()> {
            guard_com_result("ActivateEx", E_FAIL, || self.activate_common(ptim, tid))
        }
    }

    impl ITfThreadMgrEventSink_Impl for YaimeTextService_Impl {
        fn OnInitDocumentMgr(&self, _pdim: Option<&ITfDocumentMgr>) -> windows_core::Result<()> {
            Ok(())
        }

        fn OnUninitDocumentMgr(&self, _pdim: Option<&ITfDocumentMgr>) -> windows_core::Result<()> {
            Ok(())
        }

        fn OnSetFocus(
            &self,
            pdimfocus: Option<&ITfDocumentMgr>,
            _pdimprevfocus: Option<&ITfDocumentMgr>,
        ) -> windows_core::Result<()> {
            guard_com_result("ThreadMgr::OnSetFocus", S_OK, || {
                self.candidate_window.hide();
                self.timer_window.cancel_all_timers();
                let next_ctx = pdimfocus.and_then(|d| unsafe { d.GetTop() }.ok());
                let host = {
                    let Ok(mut st) = self.state.lock() else {
                        return Ok(());
                    };
                    cancel_async_state_locked(&mut st, true);
                    st.last_surrounding = SurroundingContext::default();
                    st.active_context = next_ctx;
                    st.session.clear_preedit();
                    st.composition = None;
                    Arc::clone(&st.host)
                };
                host.sync_if_needed();
                Ok(())
            })
        }

        fn OnPushContext(&self, pic: Option<&ITfContext>) -> windows_core::Result<()> {
            guard_com_result("OnPushContext", S_OK, || {
                if let Some(c) = pic {
                    if let Ok(mut st) = self.state.lock() {
                        st.active_context = Some(c.clone());
                    }
                }
                Ok(())
            })
        }

        fn OnPopContext(&self, _pic: Option<&ITfContext>) -> windows_core::Result<()> {
            guard_com_result("OnPopContext", S_OK, || {
                self.candidate_window.hide();
                Ok(())
            })
        }
    }

    fn win32_modifiers() -> u32 {
        unsafe {
            let shift = (GetKeyState(VK_SHIFT.0 as i32) as u16 & 0x8000) != 0;
            let ctrl = (GetKeyState(VK_CONTROL.0 as i32) as u16 & 0x8000) != 0;
            let alt = (GetKeyState(VK_MENU.0 as i32) as u16 & 0x8000) != 0;
            let win = (GetKeyState(VK_LWIN.0 as i32) as u16 & 0x8000) != 0
                || (GetKeyState(VK_RWIN.0 as i32) as u16 & 0x8000) != 0;
            modifiers_from_flags(shift, ctrl, alt, win)
        }
    }

    fn translate_vk_and_chars(
        wparam: WPARAM,
        lparam: LPARAM,
        ctrl_space_switch: bool,
    ) -> (u16, String, u32) {
        let raw_vk = (wparam.0 & 0xFFFF) as u16;
        let mods = win32_modifiers();
        let (vk, norm_mods) = normalize_win32_vk_with_config(raw_vk, mods, ctrl_space_switch);
        let mut kb_state = [0u8; 256];
        let mut chars = String::new();
        if unsafe { GetKeyboardState(&mut kb_state) }.is_ok() {
            let scancode = ((lparam.0 >> 16) & 0xFF) as u32;
            let hkl = unsafe { GetKeyboardLayout(0) };
            let mut buf = [0u16; 8];
            let rc = unsafe { ToUnicodeEx(vk as u32, scancode, &kb_state, &mut buf, 1 << 2, hkl) };
            if rc > 0 {
                let raw_str = String::from_utf16_lossy(&buf[..(rc as usize).min(buf.len())]);
                chars = sanitize_win32_chars(&raw_str, vk, norm_mods);
            }
        }
        (vk, chars, norm_mods)
    }

    impl ITfKeyEventSink_Impl for YaimeTextService_Impl {
        fn OnSetFocus(&self, fforeground: BOOL) -> windows_core::Result<()> {
            guard_com_result("KeyEvent::OnSetFocus", S_OK, || {
                if !fforeground.as_bool() {
                    if let Ok(mut st) = self.state.lock() {
                        cancel_async_state_locked(&mut st, true);
                        st.last_surrounding = SurroundingContext::default();
                        st.secure_context_raw = 0;
                    }
                    self.timer_window.cancel_all_timers();
                    self.candidate_window.hide();
                } else {
                    let host = {
                        let Ok(mut st) = self.state.lock() else {
                            return Ok(());
                        };
                        st.secure_context_raw = 0;
                        Arc::clone(&st.host)
                    };
                    host.sync_if_needed();
                    sync_ctrl_space_preserved_key(&self.state);
                    sync_app_policies_unlocked(&self.state, false);
                }
                Ok(())
            })
        }

        fn OnTestKeyDown(
            &self,
            pic: Option<&ITfContext>,
            wparam: WPARAM,
            lparam: LPARAM,
        ) -> windows_core::Result<BOOL> {
            let eaten = catch_unwind(AssertUnwindSafe(|| {
                let Ok(st) = self.state.lock() else {
                    return false;
                };
                let ctrl_space_switch = st.host.engine.get_config().ctrl_space_switch;
                let (vk, chars, mods) = translate_vk_and_chars(wparam, lparam, ctrl_space_switch);
                if let Some(ctx) = pic {
                    if st.secure_context_raw == ctx.as_raw() as usize {
                        return false;
                    }
                }
                st.session.will_consume_win32_key(vk, &chars, mods)
            }))
            .unwrap_or_else(|err| {
                log_tsf_panic("OnTestKeyDown", &err);
                false
            });
            Ok(if eaten { TRUE } else { FALSE })
        }

        fn OnTestKeyUp(
            &self,
            _pic: Option<&ITfContext>,
            _wparam: WPARAM,
            _lparam: LPARAM,
        ) -> windows_core::Result<BOOL> {
            Ok(FALSE)
        }

        fn OnKeyDown(
            &self,
            pic: Option<&ITfContext>,
            wparam: WPARAM,
            lparam: LPARAM,
        ) -> windows_core::Result<BOOL> {
            let eaten = catch_unwind(AssertUnwindSafe(|| {
                let Some(ctx) = pic else {
                    return false;
                };
                let is_repeat = (lparam.0 & (1isize << 30)) != 0;
                let host = {
                    let Ok(st) = self.state.lock() else {
                        return false;
                    };
                    Arc::clone(&st.host)
                };
                host.sync_if_needed();
                sync_ctrl_space_preserved_key(&self.state);
                let ctrl_space_switch = host.engine.get_config().ctrl_space_switch;
                let (vk, chars, mods) = translate_vk_and_chars(wparam, lparam, ctrl_space_switch);
                let client_id = {
                    let Ok(mut st) = self.state.lock() else {
                        return false;
                    };
                    st.active_context = Some(ctx.clone());
                    st.client_id
                };

                let consumed = Arc::new(AtomicU32::new(0));
                let edit_session: ITfEditSession = KeyEditSession {
                    state: Arc::clone(&self.state),
                    candidate_window: Arc::clone(&self.candidate_window),
                    timer_window: Arc::clone(&self.timer_window),
                    context: ctx.clone(),
                    vk,
                    chars,
                    mods,
                    is_repeat,
                    consumed: Arc::clone(&consumed),
                }
                .into();

                let _ = unsafe {
                    ctx.RequestEditSession(client_id, &edit_session, TF_ES_SYNC | TF_ES_READWRITE)
                };
                consumed.load(Ordering::Acquire) != 0
            }))
            .unwrap_or_else(|err| {
                log_tsf_panic("OnKeyDown", &err);
                false
            });
            Ok(if eaten { TRUE } else { FALSE })
        }

        fn OnKeyUp(
            &self,
            _pic: Option<&ITfContext>,
            _wparam: WPARAM,
            _lparam: LPARAM,
        ) -> windows_core::Result<BOOL> {
            Ok(FALSE)
        }

        fn OnPreservedKey(
            &self,
            pic: Option<&ITfContext>,
            rguid: *const GUID,
        ) -> windows_core::Result<BOOL> {
            let eaten = catch_unwind(AssertUnwindSafe(|| {
                if rguid.is_null() {
                    return false;
                }
                let host = {
                    let Ok(st) = self.state.lock() else {
                        return false;
                    };
                    Arc::clone(&st.host)
                };
                host.sync_if_needed();
                sync_ctrl_space_preserved_key(&self.state);
                let guid = unsafe { *rguid };
                let action_vk = if guid == GUID_PRESERVED_ALT_GRAVE
                    || guid == GUID_PRESERVED_KANJI
                    || guid == GUID_PRESERVED_OEM_AUTO
                    || guid == GUID_PRESERVED_OEM_ENLW
                {
                    VK_KANJI
                } else if guid == GUID_PRESERVED_CTRL_SPACE {
                    if !host.engine.get_config().ctrl_space_switch {
                        return false;
                    }
                    VK_KANJI
                } else if guid == GUID_PRESERVED_IME_ON {
                    VK_IME_ON
                } else if guid == GUID_PRESERVED_IME_OFF {
                    VK_IME_OFF
                } else {
                    return false;
                };

                let (ctx_opt, client_id, secure_raw) = {
                    let Ok(st) = self.state.lock() else {
                        return false;
                    };
                    let c = pic.cloned().or_else(|| st.active_context.clone());
                    (c, st.client_id, st.secure_context_raw)
                };

                let mut consumed_via_session = false;
                let mut blocked_secure = false;
                if let Some(ref ctx) = ctx_opt {
                    let ctx_raw = ctx.as_raw() as usize;
                    if secure_raw == ctx_raw {
                        blocked_secure = true;
                    } else {
                        let consumed = Arc::new(AtomicU32::new(0));
                        let edit_session: ITfEditSession = KeyEditSession {
                            state: Arc::clone(&self.state),
                            candidate_window: Arc::clone(&self.candidate_window),
                            timer_window: Arc::clone(&self.timer_window),
                            context: ctx.clone(),
                            vk: action_vk,
                            chars: String::new(),
                            mods: 0,
                            is_repeat: false,
                            consumed: Arc::clone(&consumed),
                        }
                        .into();
                        let _ = unsafe {
                            ctx.RequestEditSession(
                                client_id,
                                &edit_session,
                                TF_ES_SYNC | TF_ES_READWRITE,
                            )
                        };
                        consumed_via_session = consumed.load(Ordering::Acquire) != 0;
                        if !consumed_via_session {
                            if let Ok(st) = self.state.lock() {
                                blocked_secure = st.secure_context_raw == ctx_raw;
                            }
                        }
                    }
                }

                if !consumed_via_session && !blocked_secure {
                    let sync_info = {
                        let Ok(mut st) = self.state.lock() else {
                            return true;
                        };
                        let _ = st.session.process_win32_key(
                            action_vk,
                            "",
                            0,
                            SurroundingContext::default(),
                        );
                        let direct_en = st.session.is_direct_english();
                        st.thread_mgr
                            .clone()
                            .map(|tm| (tm, st.client_id, direct_en))
                    };
                    self.candidate_window.hide();
                    if let Some((tm, tid, direct_en)) = sync_info {
                        sync_windows_ime_compartments(
                            &tm,
                            tid,
                            direct_en,
                            &self.in_compartment_update,
                        );
                    }
                }
                true
            }))
            .unwrap_or_else(|err| {
                log_tsf_panic("OnPreservedKey", &err);
                false
            });
            Ok(if eaten { TRUE } else { FALSE })
        }
    }

    impl ITfCompositionSink_Impl for YaimeTextService_Impl {
        fn OnCompositionTerminated(
            &self,
            _ecwrite: u32,
            _pcomposition: Option<&ITfComposition>,
        ) -> windows_core::Result<()> {
            guard_com_result("Service::OnCompositionTerminated", S_OK, || {
                if let Ok(mut st) = self.state.lock() {
                    cancel_async_state_locked(&mut st, true);
                    st.last_surrounding = SurroundingContext::default();
                    st.composition = None;
                    st.session.clear_preedit();
                }
                self.timer_window.cancel_all_timers();
                self.candidate_window.hide();
                Ok(())
            })
        }
    }

    impl ITfCompartmentEventSink_Impl for YaimeTextService_Impl {
        fn OnChange(&self, rguid: *const GUID) -> windows_core::Result<()> {
            guard_com_result("Compartment::OnChange", S_OK, || {
                if rguid.is_null() {
                    return Ok(());
                }
                if self.in_compartment_update.load(Ordering::Acquire) {
                    return Ok(());
                }
                let guid = unsafe { *rguid };
                if guid != GUID_COMPARTMENT_KEYBOARD_OPENCLOSE {
                    return Ok(());
                }
                let tm_opt = self.state.lock().ok().and_then(|st| st.thread_mgr.clone());
                let Some(tm) = tm_opt else {
                    return Ok(());
                };
                if let Ok(mgr) = tm.cast::<ITfCompartmentMgr>() {
                    if let Ok(comp) =
                        unsafe { mgr.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_OPENCLOSE) }
                    {
                        if let Ok(val) = unsafe { comp.GetValue() } {
                            let open_val = i32::try_from(&val).unwrap_or(1);
                            let direct_en = open_val == 0;
                            if let Ok(mut st) = self.state.lock() {
                                if st.session.is_direct_english() != direct_en {
                                    let _ = st
                                        .session
                                        .set_direct_english(direct_en, SurroundingContext::default());
                                }
                            }
                        }
                    }
                }
                Ok(())
            })
        }
    }

    #[implement(ITfEditSession)]
    struct KeyEditSession {
        state: Arc<Mutex<ServiceInner>>,
        candidate_window: Arc<CandidateWindow>,
        timer_window: Arc<TsfTimerWindow>,
        context: ITfContext,
        vk: u16,
        chars: String,
        mods: u32,
        is_repeat: bool,
        consumed: Arc<AtomicU32>,
    }

    impl ITfEditSession_Impl for KeyEditSession_Impl {
        fn DoEditSession(&self, ec: u32) -> windows_core::Result<()> {
            let res = catch_unwind(AssertUnwindSafe(|| -> windows_core::Result<bool> {
                let comp_sink: ITfCompositionSink = YaimeCompositionSink {
                    state: Arc::downgrade(&self.state),
                    candidate_window: Arc::downgrade(&self.candidate_window),
                    timer_window: Arc::downgrade(&self.timer_window),
                }
                .into();
                let ctx_raw = self.context.as_raw() as usize;
                if is_password_or_private_context(&self.context, ec) {
                    let comp_opt = {
                        let mut st = self.state.lock().map_err(|_| E_FAIL)?;
                        st.secure_context_raw = ctx_raw;
                        cancel_async_state_locked(&mut st, true);
                        st.last_surrounding = SurroundingContext::default();
                        st.session.clear_preedit();
                        st.composition.take()
                    };
                    self.timer_window.cancel_all_timers();
                    sync_app_policies_unlocked(&self.state, true);
                    if let Some(comp) = comp_opt {
                        if let Ok(range) = unsafe { comp.GetRange() } {
                            unsafe {
                                clear_attr_property(&self.context, ec, &range);
                                let _ = range.SetText(ec, 0, &EMPTY_UTF16[..0]);
                            }
                        }
                        unsafe {
                            let _ = comp.EndComposition(ec);
                        }
                    }
                    self.candidate_window.hide();
                    return Ok(false);
                }

                let has_comp = {
                    let mut st = self.state.lock().map_err(|_| E_FAIL)?;
                    if st.secure_context_raw == ctx_raw {
                        st.secure_context_raw = 0;
                    }
                    st.composition.is_some()
                };
                if !has_comp {
                    sync_app_policies_unlocked(&self.state, false);
                }
                let surrounding = if has_comp {
                    SurroundingContext::default()
                } else {
                    read_surrounding_context(&self.context, ec)
                };
                let (kill_ghost, resp) = {
                    let mut st = self.state.lock().map_err(|_| E_FAIL)?;
                    let kill_ghost = self.is_repeat && self.vk == VK_RIGHT_KEY;
                    if kill_ghost {
                        cancel_ghost_state_locked(&mut st, true);
                    }
                    if !has_comp {
                        st.last_surrounding = surrounding.clone();
                    }
                    let resp = st
                        .session
                        .process_win32_key(self.vk, &self.chars, self.mods, surrounding);
                    (kill_ghost, resp)
                };
                if kill_ghost {
                    kill_ghost_timers(&self.timer_window);
                }
                if !resp.handled {
                    return Ok(false);
                }
                apply_engine_response(
                    &self.state,
                    &self.candidate_window,
                    &self.timer_window,
                    &self.context,
                    ec,
                    &resp,
                    &comp_sink,
                    true,
                )?;
                Ok(true)
            }));
            match res {
                Ok(Ok(true)) => self.consumed.store(1, Ordering::Release),
                Err(err) => log_tsf_panic("KeyEditSession::DoEditSession", &err),
                _ => {}
            }
            Ok(())
        }
    }

    #[implement(ITfEditSession)]
    struct SelectCandidateEditSession {
        state: Arc<Mutex<ServiceInner>>,
        candidate_window: Arc<CandidateWindow>,
        timer_window: Arc<TsfTimerWindow>,
        context: ITfContext,
        page_local_idx: usize,
    }

    impl ITfEditSession_Impl for SelectCandidateEditSession_Impl {
        fn DoEditSession(&self, ec: u32) -> windows_core::Result<()> {
            if let Err(err) = catch_unwind(AssertUnwindSafe(|| -> windows_core::Result<()> {
                let comp_sink: ITfCompositionSink = YaimeCompositionSink {
                    state: Arc::downgrade(&self.state),
                    candidate_window: Arc::downgrade(&self.candidate_window),
                    timer_window: Arc::downgrade(&self.timer_window),
                }
                .into();
                let resp = {
                    let mut st = self.state.lock().map_err(|_| E_FAIL)?;
                    st.session
                        .select_candidate_at(self.page_local_idx, SurroundingContext::default())
                };
                if resp.handled {
                    apply_engine_response(
                        &self.state,
                        &self.candidate_window,
                        &self.timer_window,
                        &self.context,
                        ec,
                        &resp,
                        &comp_sink,
                        true,
                    )?;
                }
                Ok(())
            })) {
                log_tsf_panic("SelectCandidateEditSession::DoEditSession", &err);
            }
            Ok(())
        }
    }

    #[implement(ITfEditSession)]
    struct IdleRerankEditSession {
        state: Arc<Mutex<ServiceInner>>,
        candidate_window: Arc<CandidateWindow>,
        timer_window: Arc<TsfTimerWindow>,
        context: ITfContext,
        generation: u64,
        job: Mutex<Option<IdleRerankJob>>,
    }

    impl ITfEditSession_Impl for IdleRerankEditSession_Impl {
        fn DoEditSession(&self, ec: u32) -> windows_core::Result<()> {
            if let Err(err) = catch_unwind(AssertUnwindSafe(|| -> windows_core::Result<()> {
                let comp_sink: ITfCompositionSink = YaimeCompositionSink {
                    state: Arc::downgrade(&self.state),
                    candidate_window: Arc::downgrade(&self.candidate_window),
                    timer_window: Arc::downgrade(&self.timer_window),
                }
                .into();
                let Some(job) = self.job.lock().ok().and_then(|mut g| g.take()) else {
                    return Ok(());
                };
                let resp = {
                    let mut st = self.state.lock().map_err(|_| E_FAIL)?;
                    if st.idle_generation.load(Ordering::Acquire) != self.generation
                        || st.secure_context_raw != 0
                        || st.composition.is_none()
                    {
                        return Ok(());
                    }
                    st.session.finish_idle_rerank(job)
                };
                if resp.handled {
                    apply_engine_response(
                        &self.state,
                        &self.candidate_window,
                        &self.timer_window,
                        &self.context,
                        ec,
                        &resp,
                        &comp_sink,
                        false,
                    )?;
                }
                Ok(())
            })) {
                log_tsf_panic("IdleRerankEditSession::DoEditSession", &err);
            }
            Ok(())
        }
    }

    #[implement(ITfCompositionSink)]
    struct YaimeCompositionSink {
        state: Weak<Mutex<ServiceInner>>,
        candidate_window: Weak<CandidateWindow>,
        timer_window: Weak<TsfTimerWindow>,
    }

    impl ITfCompositionSink_Impl for YaimeCompositionSink_Impl {
        fn OnCompositionTerminated(
            &self,
            _ecwrite: u32,
            pcomposition: Option<&ITfComposition>,
        ) -> windows_core::Result<()> {
            guard_com_result("CompositionSink::OnCompositionTerminated", S_OK, || {
                let mut cleared = false;
                if let Some(st_arc) = self.state.upgrade() {
                    if let Ok(mut st) = st_arc.lock() {
                        let matches = match (st.composition.as_ref(), pcomposition) {
                            (Some(active), Some(ended)) => active.as_raw() == ended.as_raw(),
                            (Some(_), None) => true,
                            (None, _) => false,
                        };
                        if matches {
                            cancel_async_state_locked(&mut st, true);
                            st.last_surrounding = SurroundingContext::default();
                            st.composition = None;
                            st.session.clear_preedit();
                            cleared = true;
                        }
                    }
                }
                if cleared {
                    if let Some(tw) = self.timer_window.upgrade() {
                        tw.cancel_all_timers();
                    }
                    if let Some(cw) = self.candidate_window.upgrade() {
                        cw.hide();
                    }
                }
                Ok(())
            })
        }
    }

    fn is_password_or_private_context(context: &ITfContext, ec: u32) -> bool {
        let mut sels: [TF_SELECTION; 1] = [TF_SELECTION {
            range: ManuallyDrop::new(None),
            style: TF_SELECTIONSTYLE {
                ase: TF_AE_NONE,
                fInterimChar: FALSE,
            },
        }];
        let mut fetched = 0u32;
        if unsafe { context.GetSelection(ec, TF_DEFAULT_SELECTION, &mut sels, &mut fetched) }
            .is_err()
            || fetched == 0
        {
            let _ = ManuallyDrop::into_inner(unsafe { std::ptr::read(&sels[0].range) });
            return false;
        }
        let sel_range_opt = ManuallyDrop::into_inner(unsafe { std::ptr::read(&sels[0].range) });
        let Some(sel_range) = sel_range_opt else {
            return false;
        };
        let Ok(prop) = (unsafe { context.GetAppProperty(&GUID_PROP_INPUTSCOPE) }) else {
            return false;
        };
        let Ok(var) = (unsafe { prop.GetValue(ec, &sel_range) }) else {
            return false;
        };
        let Ok(unk) = IUnknown::try_from(&var) else {
            return false;
        };
        let Ok(input_scope) = unk.cast::<ITfInputScope>() else {
            return false;
        };
        let mut scopes_ptr: *mut InputScope = std::ptr::null_mut();
        let mut count: u32 = 0;
        if unsafe { input_scope.GetInputScopes(&mut scopes_ptr, &mut count) }.is_err()
            || scopes_ptr.is_null()
            || count == 0
        {
            if !scopes_ptr.is_null() {
                unsafe { CoTaskMemFree(Some(scopes_ptr as *const c_void)) };
            }
            return false;
        }
        let slice = unsafe { std::slice::from_raw_parts(scopes_ptr, count as usize) };
        let is_sensitive = slice
            .iter()
            .any(|s| *s == IS_PASSWORD || *s == IS_PRIVATE);
        unsafe { CoTaskMemFree(Some(scopes_ptr as *const c_void)) };
        is_sensitive
    }

    fn read_surrounding_context(context: &ITfContext, ec: u32) -> SurroundingContext {
        let mut sels: [TF_SELECTION; 1] = [TF_SELECTION {
            range: ManuallyDrop::new(None),
            style: TF_SELECTIONSTYLE {
                ase: TF_AE_NONE,
                fInterimChar: FALSE,
            },
        }];
        let mut fetched = 0u32;
        if unsafe { context.GetSelection(ec, TF_DEFAULT_SELECTION, &mut sels, &mut fetched) }.is_err()
            || fetched == 0
        {
            let _ = ManuallyDrop::into_inner(unsafe { std::ptr::read(&sels[0].range) });
            return SurroundingContext::default();
        }
        let sel_range_opt = ManuallyDrop::into_inner(unsafe { std::ptr::read(&sels[0].range) });
        let Some(sel_range) = sel_range_opt else {
            return SurroundingContext::default();
        };

        let left = unsafe { sel_range.Clone() }
            .ok()
            .map(|left_r| unsafe {
                let _ = left_r.Collapse(ec, TF_ANCHOR_START);
                let mut moved = 0i32;
                let _ = left_r.ShiftStart(ec, -48, &mut moved, std::ptr::null());
                read_range_string(&left_r, ec)
            })
            .unwrap_or_default();

        let right = unsafe { sel_range.Clone() }
            .ok()
            .map(|right_r| unsafe {
                let _ = right_r.Collapse(ec, TF_ANCHOR_END);
                let mut moved = 0i32;
                let _ = right_r.ShiftEnd(ec, 24, &mut moved, std::ptr::null());
                read_range_string(&right_r, ec)
            })
            .unwrap_or_default();

        SurroundingContext {
            left: (!left.is_empty()).then_some(left),
            right: (!right.is_empty()).then_some(right),
        }
    }

    fn read_range_string(range: &ITfRange, ec: u32) -> String {
        let mut buf = vec![0u16; 96];
        let mut cch = 0u32;
        if unsafe { range.GetText(ec, 0, &mut buf, &mut cch) }.is_ok() && cch > 0 {
            let n = (cch as usize).min(buf.len());
            String::from_utf16_lossy(&buf[..n])
        } else {
            String::new()
        }
    }

    enum UiAction {
        None,
        Hide,
        Update(Box<CandidateViewModel>),
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_engine_response(
        state: &Arc<Mutex<ServiceInner>>,
        candidate_window: &CandidateWindow,
        timer_window: &TsfTimerWindow,
        context: &ITfContext,
        ec: u32,
        resp: &EngineResponse,
        comp_sink: &ITfCompositionSink,
        allow_schedule_idle: bool,
    ) -> windows_core::Result<()> {
        // Phase 1: snapshot state under brief lock; never hold `state` across COM/TSF/Win32 calls.
        let (mut existing_comp, mut comp_to_end, attr_in, attr_conv, attr_tgt, is_secure) = {
            let mut st = state.lock().map_err(|_| E_FAIL)?;
            st.idle_generation.fetch_add(1, Ordering::AcqRel);
            st.pending_idle_job = None;
            let comp_to_end = if !resp.committed.is_empty() || resp.preedit.is_empty() {
                st.composition.take()
            } else {
                None
            };
            let existing_comp = if comp_to_end.is_some() {
                None
            } else {
                st.composition.clone()
            };
            (
                existing_comp,
                comp_to_end,
                st.attr_input_atom,
                st.attr_converted_atom,
                st.attr_target_atom,
                st.secure_context_raw != 0,
            )
        };

        // Phase 2: cancel stale idle timer outside lock.
        timer_window.kill_timer(IDT_IDLE_RERANK);

        // Phase 3: perform all TSF/COM document edits outside lock.
        if !resp.committed.is_empty() {
            let committed_w: Vec<u16> = resp.committed.encode_utf16().collect();
            if let Some(comp) = comp_to_end.take() {
                if let Ok(range) = unsafe { comp.GetRange() } {
                    unsafe {
                        clear_attr_property(context, ec, &range);
                        let _ = range.SetText(ec, 0, &committed_w);
                        let _ = range.Collapse(ec, TF_ANCHOR_END);
                        let _ = set_caret_to_range(context, ec, &range);
                    }
                }
                unsafe {
                    let _ = comp.EndComposition(ec);
                }
            } else if let Ok(ias) = context.cast::<ITfInsertAtSelection>() {
                if let Ok(range) = unsafe {
                    ias.InsertTextAtSelection(
                        ec,
                        windows::Win32::UI::TextServices::INSERT_TEXT_AT_SELECTION_FLAGS(0),
                        &committed_w,
                    )
                } {
                    unsafe {
                        let _ = range.Collapse(ec, TF_ANCHOR_END);
                        let _ = set_caret_to_range(context, ec, &range);
                    }
                }
            }
            existing_comp = None;
        }

        let mut started_new_comp: Option<ITfComposition> = None;
        let mut anchor = (0i32, 0i32, 0i32);

        if !resp.preedit.is_empty() {
            let preedit_w: Vec<u16> = resp.preedit.encode_utf16().collect();
            let comp = if let Some(ref existing) = existing_comp {
                existing.clone()
            } else {
                let ias = context.cast::<ITfInsertAtSelection>()?;
                let ctx_comp = context.cast::<ITfContextComposition>()?;
                let insert_range = unsafe { query_insert_at_selection(&ias, ec) }?;
                let new_comp = unsafe { ctx_comp.StartComposition(ec, &insert_range, comp_sink) }?;
                started_new_comp = Some(new_comp.clone());
                new_comp
            };

            let range = unsafe { comp.GetRange() }?;
            unsafe {
                clear_attr_property(context, ec, &range);
                range.SetText(ec, 0, &preedit_w)?;
            }

            // Apply display attributes per clause
            let mut focused_end_utf16 = preedit_w.len() as i32;
            if let Ok(prop) = unsafe { context.GetProperty(&GUID_PROP_ATTRIBUTE) } {
                for clause in &resp.clauses {
                    let atom = if clause.focused {
                        focused_end_utf16 = (clause.start_utf16 + clause.len_utf16) as i32;
                        attr_tgt
                    } else {
                        attr_conv
                    };
                    let atom = if atom != 0 { atom } else { attr_in };
                    if atom != 0 {
                        if let Ok(cr) = unsafe { range.Clone() } {
                            let start_off = clause.start_utf16 as i32;
                            let end_off = (clause.start_utf16 + clause.len_utf16) as i32;
                            unsafe {
                                let _ = cr.Collapse(ec, TF_ANCHOR_START);
                                let mut moved = 0i32;
                                let _ = cr.ShiftEnd(ec, end_off, &mut moved, std::ptr::null());
                                let _ = cr.ShiftStart(ec, start_off, &mut moved, std::ptr::null());
                                let _ = prop.SetValue(
                                    ec,
                                    &cr,
                                    &windows_core::VARIANT::from(atom as i32),
                                );
                            }
                        }
                    }
                }
            }

            if let Ok(caret_range) = unsafe { range.Clone() } {
                unsafe {
                    let _ = caret_range.Collapse(ec, TF_ANCHOR_START);
                    let mut moved = 0i32;
                    let _ =
                        caret_range.ShiftEnd(ec, focused_end_utf16, &mut moved, std::ptr::null());
                    let _ = caret_range.Collapse(ec, TF_ANCHOR_END);
                    let _ = set_caret_to_range(context, ec, &caret_range);
                }
            }

            anchor = caret_screen_coords(context, ec, &range);
        } else if resp.committed.is_empty() {
            if let Some(comp) = comp_to_end.take() {
                if let Ok(range) = unsafe { comp.GetRange() } {
                    unsafe {
                        clear_attr_property(context, ec, &range);
                        let _ = range.SetText(ec, 0, &EMPTY_UTF16[..0]);
                        let _ = range.Collapse(ec, TF_ANCHOR_START);
                        let _ = set_caret_to_range(context, ec, &range);
                    }
                }
                unsafe {
                    let _ = comp.EndComposition(ec);
                }
            }
        }

        // Phase 4: commit updated state & compute UI/timer/compartment actions under brief lock.
        let (schedule_idle, kill_ghost, schedule_ghost_show, ui_action, comp_sync) = {
            let mut st = state.lock().map_err(|_| E_FAIL)?;
            if let Some(new_comp) = started_new_comp {
                st.composition = Some(new_comp);
            }
            let mut schedule_idle = false;
            let mut kill_ghost = false;
            let mut schedule_ghost_show = false;
            let ui_action = if !resp.preedit.is_empty() {
                let (ax, ay_bot, ay_top) = anchor;
                st.last_anchor = anchor;
                st.last_mode_badge = resp.mode_badge.clone();

                if allow_schedule_idle && !resp.show_panel {
                    if let Some(job) = st.session.prepare_idle_rerank(st.last_surrounding.clone()) {
                        st.pending_idle_job = Some(job);
                        schedule_idle = true;
                    }
                }

                if resp.show_panel && !resp.candidates.is_empty() {
                    cancel_ghost_state_locked(&mut st, true);
                    kill_ghost = true;
                    UiAction::Update(Box::new(CandidateViewModel {
                        visible: true,
                        anchor_x: ax,
                        anchor_bottom_y: ay_bot,
                        anchor_top_y: ay_top,
                        mode_badge: resp.mode_badge.clone(),
                        page: resp.page,
                        total_pages: resp.total_pages,
                        selected_index: resp.selected_index,
                        candidates: resp.candidates.clone(),
                        correction_notice: resp.correction_notice.clone(),
                        ghost: None,
                        ghost_armed: false,
                    }))
                } else if resp.correction_notice.is_some() {
                    cancel_ghost_state_locked(&mut st, true);
                    kill_ghost = true;
                    UiAction::Update(Box::new(CandidateViewModel {
                        visible: true,
                        anchor_x: ax,
                        anchor_bottom_y: ay_bot,
                        anchor_top_y: ay_top,
                        mode_badge: resp.mode_badge.clone(),
                        page: 0,
                        total_pages: 1,
                        selected_index: 0,
                        candidates: Vec::new(),
                        correction_notice: resp.correction_notice.clone(),
                        ghost: None,
                        ghost_armed: false,
                    }))
                } else if !is_secure && st.secure_context_raw == 0 {
                    if let Some(ref ghost) = resp.ghost {
                        if st.displayed_ghost.as_ref().map(|g| g.id) == Some(ghost.id) {
                            st.displayed_ghost = Some(ghost.clone());
                            UiAction::Update(Box::new(CandidateViewModel {
                                visible: true,
                                anchor_x: ax,
                                anchor_bottom_y: ay_bot,
                                anchor_top_y: ay_top,
                                mode_badge: resp.mode_badge.clone(),
                                page: 0,
                                total_pages: 1,
                                selected_index: 0,
                                candidates: Vec::new(),
                                correction_notice: None,
                                ghost: Some(ghost.clone()),
                                ghost_armed: st.displayed_ghost_armed,
                            }))
                        } else if st.pending_ghost.as_ref().map(|g| g.id) == Some(ghost.id) {
                            st.pending_ghost = Some(ghost.clone());
                            schedule_ghost_show = true;
                            UiAction::None
                        } else {
                            cancel_ghost_state_locked(&mut st, false);
                            kill_ghost = true;
                            st.pending_ghost = Some(ghost.clone());
                            schedule_ghost_show = true;
                            UiAction::Hide
                        }
                    } else {
                        cancel_ghost_state_locked(&mut st, true);
                        kill_ghost = true;
                        UiAction::Hide
                    }
                } else {
                    cancel_ghost_state_locked(&mut st, true);
                    kill_ghost = true;
                    UiAction::Hide
                }
            } else {
                st.last_surrounding = SurroundingContext::default();
                cancel_ghost_state_locked(&mut st, false);
                kill_ghost = true;
                UiAction::Hide
            };

            let comp_sync = if resp.mode_badge.contains("直接英数")
                || resp.mode_badge.contains("自動")
            {
                let direct_en = st.session.is_direct_english();
                st.thread_mgr.clone().map(|tm| {
                    (
                        tm,
                        st.client_id,
                        direct_en,
                        Arc::clone(&st.in_compartment_update),
                    )
                })
            } else {
                None
            };
            (schedule_idle, kill_ghost, schedule_ghost_show, ui_action, comp_sync)
        };

        // Phase 5: execute UI, timer, and compartment updates outside lock.
        if schedule_idle {
            timer_window.set_timer(IDT_IDLE_RERANK, IDLE_RERANK_DELAY_MS);
        }
        if kill_ghost {
            kill_ghost_timers(timer_window);
        }
        match ui_action {
            UiAction::None => {}
            UiAction::Hide => candidate_window.hide(),
            UiAction::Update(vm) => candidate_window.update(&vm),
        }
        if schedule_ghost_show {
            timer_window.set_timer(IDT_GHOST_SHOW, GHOST_SHOW_DELAY_MS);
        }

        // Sync Windows taskbar input indicator compartment on language toggle
        if let Some((tm, tid, direct_en, flag)) = comp_sync {
            sync_windows_ime_compartments(&tm, tid, direct_en, &flag);
        }

        Ok(())
    }

    unsafe fn clear_attr_property(context: &ITfContext, ec: u32, range: &ITfRange) {
        if let Ok(prop) = context.GetProperty(&GUID_PROP_ATTRIBUTE) {
            let _ = prop.Clear(ec, range);
        }
    }

    unsafe fn set_caret_to_range(
        context: &ITfContext,
        ec: u32,
        range: &ITfRange,
    ) -> windows_core::Result<()> {
        let sel = [TF_SELECTION {
            range: ManuallyDrop::new(Some(range.clone())),
            style: TF_SELECTIONSTYLE {
                ase: TF_AE_NONE,
                fInterimChar: FALSE,
            },
        }];
        let res = context.SetSelection(ec, &sel);
        let _ = ManuallyDrop::into_inner(std::ptr::read(&sel[0].range));
        res
    }

    fn caret_screen_coords(context: &ITfContext, ec: u32, range: &ITfRange) -> (i32, i32, i32) {
        if let Ok(view) = unsafe { context.GetActiveView() } {
            let mut rc = RECT::default();
            let mut clipped = FALSE;
            if unsafe { view.GetTextExt(ec, range, &mut rc, &mut clipped) }.is_ok()
                && (rc.left != 0 || rc.top != 0 || rc.bottom != 0)
            {
                return (rc.left, rc.bottom, rc.top);
            }
        }
        let mut pt = POINT::default();
        let _ = unsafe { GetCursorPos(&mut pt) };
        (pt.x, pt.y + 20, pt.y)
    }

    // ---- Display Attributes ----

    #[derive(Clone, Copy)]
    struct AttrSpec {
        guid: GUID,
        desc: &'static str,
        line_style: windows::Win32::UI::TextServices::TF_DA_LINESTYLE,
        bold: bool,
        attr: windows::Win32::UI::TextServices::TF_DA_ATTR_INFO,
    }

    const ATTRS: [AttrSpec; 3] = [
        AttrSpec {
            guid: GUID_YAIME_ATTR_INPUT,
            desc: "YAIME Input",
            line_style: TF_LS_DOT,
            bold: false,
            attr: TF_ATTR_INPUT,
        },
        AttrSpec {
            guid: GUID_YAIME_ATTR_CONVERTED,
            desc: "YAIME Converted",
            line_style: TF_LS_SOLID,
            bold: false,
            attr: TF_ATTR_CONVERTED,
        },
        AttrSpec {
            guid: GUID_YAIME_ATTR_TARGET,
            desc: "YAIME Target",
            line_style: TF_LS_SOLID,
            bold: true,
            attr: TF_ATTR_TARGET_CONVERTED,
        },
    ];

    impl ITfDisplayAttributeProvider_Impl for YaimeTextService_Impl {
        fn EnumDisplayAttributeInfo(&self) -> windows_core::Result<IEnumTfDisplayAttributeInfo> {
            guard_com_result("EnumDisplayAttributeInfo", E_FAIL, || {
                Ok(YaimeDisplayAttrEnum {
                    idx: Mutex::new(0),
                }
                .into())
            })
        }

        fn GetDisplayAttributeInfo(
            &self,
            guid: *const GUID,
        ) -> windows_core::Result<ITfDisplayAttributeInfo> {
            guard_com_result("GetDisplayAttributeInfo", E_FAIL, || {
                if guid.is_null() {
                    return Err(E_INVALIDARG.into());
                }
                let target = unsafe { *guid };
                let Some(spec) = ATTRS.iter().find(|s| s.guid == target).copied() else {
                    return Err(E_INVALIDARG.into());
                };
                Ok(YaimeDisplayAttrInfo { spec }.into())
            })
        }
    }

    #[implement(ITfDisplayAttributeInfo)]
    struct YaimeDisplayAttrInfo {
        spec: AttrSpec,
    }

    impl ITfDisplayAttributeInfo_Impl for YaimeDisplayAttrInfo_Impl {
        fn GetGUID(&self) -> windows_core::Result<GUID> {
            guard_com_result("DisplayAttrInfo::GetGUID", E_FAIL, || Ok(self.spec.guid))
        }

        fn GetDescription(&self) -> windows_core::Result<BSTR> {
            guard_com_result("DisplayAttrInfo::GetDescription", E_FAIL, || {
                Ok(BSTR::from(self.spec.desc))
            })
        }

        fn GetAttributeInfo(&self, pda: *mut TF_DISPLAYATTRIBUTE) -> windows_core::Result<()> {
            guard_com_result("DisplayAttrInfo::GetAttributeInfo", E_FAIL, || {
                if pda.is_null() {
                    return Err(E_POINTER.into());
                }
                let none = TF_DA_COLOR {
                    r#type: TF_CT_NONE,
                    ..Default::default()
                };
                unsafe {
                    write_com_out(
                        pda,
                        TF_DISPLAYATTRIBUTE {
                            crText: none,
                            crBk: none,
                            lsStyle: self.spec.line_style,
                            fBoldLine: if self.spec.bold { TRUE } else { FALSE },
                            crLine: none,
                            bAttr: self.spec.attr,
                        },
                    );
                }
                Ok(())
            })
        }

        fn SetAttributeInfo(&self, _pda: *const TF_DISPLAYATTRIBUTE) -> windows_core::Result<()> {
            Err(windows::Win32::Foundation::E_NOTIMPL.into())
        }

        fn Reset(&self) -> windows_core::Result<()> {
            Ok(())
        }
    }

    #[implement(IEnumTfDisplayAttributeInfo)]
    struct YaimeDisplayAttrEnum {
        idx: Mutex<usize>,
    }

    impl IEnumTfDisplayAttributeInfo_Impl for YaimeDisplayAttrEnum_Impl {
        fn Clone(&self) -> windows_core::Result<IEnumTfDisplayAttributeInfo> {
            guard_com_result("DisplayAttrEnum::Clone", E_FAIL, || {
                let cur = self.idx.lock().map(|g| *g).unwrap_or(0);
                Ok(YaimeDisplayAttrEnum {
                    idx: Mutex::new(cur),
                }
                .into())
            })
        }

        fn Next(
            &self,
            ulcount: u32,
            rginfo: *mut Option<ITfDisplayAttributeInfo>,
            pcfetched: *mut u32,
        ) -> windows_core::Result<()> {
            guard_com_result("DisplayAttrEnum::Next", E_FAIL, || {
                if ulcount > 0 && rginfo.is_null() {
                    return Err(E_POINTER.into());
                }
                if ulcount > 1 && pcfetched.is_null() {
                    return Err(E_INVALIDARG.into());
                }
                if !pcfetched.is_null() {
                    unsafe { write_com_out(pcfetched, 0) };
                }
                let mut fetched = 0u32;
                let mut idx_guard = self.idx.lock().map_err(|_| E_FAIL)?;
                while fetched < ulcount && *idx_guard < ATTRS.len() {
                    let info: ITfDisplayAttributeInfo = YaimeDisplayAttrInfo {
                        spec: ATTRS[*idx_guard],
                    }
                    .into();
                    unsafe {
                        write_com_out(rginfo.add(fetched as usize), Some(info));
                    }
                    *idx_guard += 1;
                    fetched += 1;
                }
                for i in fetched..ulcount {
                    unsafe {
                        write_com_out(rginfo.add(i as usize), None);
                    }
                }
                if !pcfetched.is_null() {
                    unsafe { write_com_out(pcfetched, fetched) };
                }
                if fetched == ulcount {
                    Ok(())
                } else {
                    s_false_result()
                }
            })
        }

        fn Reset(&self) -> windows_core::Result<()> {
            guard_com_result("DisplayAttrEnum::Reset", E_FAIL, || {
                if let Ok(mut g) = self.idx.lock() {
                    *g = 0;
                }
                Ok(())
            })
        }

        fn Skip(&self, ulcount: u32) -> windows_core::Result<()> {
            guard_com_result("DisplayAttrEnum::Skip", E_FAIL, || {
                let mut g = self.idx.lock().map_err(|_| E_FAIL)?;
                let next = g.saturating_add(ulcount as usize);
                *g = next.min(ATTRS.len());
                if next <= ATTRS.len() {
                    Ok(())
                } else {
                    s_false_result()
                }
            })
        }
    }

    // ---- COM ClassFactory & Server Exports ----

    #[implement(IClassFactory)]
    struct YaimeClassFactory;

    impl IClassFactory_Impl for YaimeClassFactory_Impl {
        fn CreateInstance(
            &self,
            punkouter: Option<&windows_core::IUnknown>,
            riid: *const GUID,
            ppvobject: *mut *mut c_void,
        ) -> windows_core::Result<()> {
            guard_com_result("ClassFactory::CreateInstance", E_FAIL, || {
                if ppvobject.is_null() {
                    return Err(E_POINTER.into());
                }
                unsafe { *ppvobject = std::ptr::null_mut() };
                if punkouter.is_some() {
                    return Err(CLASS_E_NOAGGREGATION.into());
                }
                if riid.is_null() {
                    return Err(E_INVALIDARG.into());
                }
                let obj = YaimeTextService::new_com();
                unsafe { obj.query(riid, ppvobject) }.ok()
            })
        }

        fn LockServer(&self, flock: BOOL) -> windows_core::Result<()> {
            guard_com_result("ClassFactory::LockServer", E_FAIL, || {
                if flock.as_bool() {
                    COM_OBJECT_COUNT.fetch_add(1, Ordering::AcqRel);
                } else {
                    COM_OBJECT_COUNT.fetch_sub(1, Ordering::AcqRel);
                }
                Ok(())
            })
        }
    }

    const TIP_CATEGORIES: [&GUID; 7] = [
        &GUID_TFCAT_TIP_KEYBOARD,
        &GUID_TFCAT_TIPCAP_INPUTMODECOMPARTMENT,
        &GUID_TFCAT_TIPCAP_UIELEMENTENABLED,
        &GUID_TFCAT_TIPCAP_COMLESS,
        &GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT,
        &GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT,
        &GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER,
    ];

    fn write_clsid_registry(root: HKEY, dll_path: &str) -> Result<(), u32> {
        let clsid_str = guid_braced_string(&CLSID_YAIME_TIP);
        let key_path = to_wide_nul(&format!("SOFTWARE\\Classes\\CLSID\\{clsid_str}"));
        let inproc_path = to_wide_nul(&format!(
            "SOFTWARE\\Classes\\CLSID\\{clsid_str}\\InprocServer32"
        ));
        let mut hkey = HKEY::default();
        let st = unsafe {
            RegCreateKeyExW(
                root,
                PCWSTR(key_path.as_ptr()),
                0,
                None,
                REG_OPTION_NON_VOLATILE,
                KEY_WRITE,
                None,
                &mut hkey,
                None,
            )
        };
        if st.0 != 0 {
            return Err(st.0);
        }
        let desc_w = to_wide_nul("YAIME Japanese IME");
        unsafe {
            let _ = RegSetValueExW(
                hkey,
                PCWSTR::null(),
                0,
                REG_SZ,
                Some(std::slice::from_raw_parts(
                    desc_w.as_ptr() as *const u8,
                    desc_w.len() * 2,
                )),
            );
            let _ = RegCloseKey(hkey);
        }

        let mut hinproc = HKEY::default();
        let st2 = unsafe {
            RegCreateKeyExW(
                root,
                PCWSTR(inproc_path.as_ptr()),
                0,
                None,
                REG_OPTION_NON_VOLATILE,
                KEY_WRITE,
                None,
                &mut hinproc,
                None,
            )
        };
        if st2.0 != 0 {
            return Err(st2.0);
        }
        let dll_w = to_wide_nul(dll_path);
        let apt_name = to_wide_nul("ThreadingModel");
        let apt_val = to_wide_nul("Apartment");
        unsafe {
            let _ = RegSetValueExW(
                hinproc,
                PCWSTR::null(),
                0,
                REG_SZ,
                Some(std::slice::from_raw_parts(
                    dll_w.as_ptr() as *const u8,
                    dll_w.len() * 2,
                )),
            );
            let _ = RegSetValueExW(
                hinproc,
                PCWSTR(apt_name.as_ptr()),
                0,
                REG_SZ,
                Some(std::slice::from_raw_parts(
                    apt_val.as_ptr() as *const u8,
                    apt_val.len() * 2,
                )),
            );
            let _ = RegCloseKey(hinproc);
        }
        Ok(())
    }

    /// Win32 DLL entry point invoked by the OS loader.
    ///
    /// # Safety
    /// Must only be invoked by the Windows PE loader with a valid `HINSTANCE`.
    #[no_mangle]
    pub unsafe extern "system" fn DllMain(
        hinst: HINSTANCE,
        reason: u32,
        _reserved: *mut c_void,
    ) -> BOOL {
        if reason == DLL_PROCESS_ATTACH {
            DLL_INSTANCE.store(hinst.0 as isize, Ordering::Release);
            let _ = DisableThreadLibraryCalls(HMODULE(hinst.0));
        } else if reason == DLL_PROCESS_DETACH {
            DLL_INSTANCE.store(0, Ordering::Release);
        }
        TRUE
    }

    /// COM class factory entrypoint returning `IClassFactory` for `CLSID_YAIME_TIP`.
    ///
    /// # Safety
    /// Caller must provide valid `rclsid`, `riid`, and writable `ppv` COM pointers.
    #[no_mangle]
    pub unsafe extern "system" fn DllGetClassObject(
        rclsid: *const GUID,
        riid: *const GUID,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        guard_hresult("DllGetClassObject", E_FAIL, || {
            if ppv.is_null() {
                return E_POINTER;
            }
            *ppv = std::ptr::null_mut();
            if rclsid.is_null() || riid.is_null() {
                return E_INVALIDARG;
            }
            if *rclsid != CLSID_YAIME_TIP {
                return CLASS_E_CLASSNOTAVAILABLE;
            }
            let factory: IClassFactory = YaimeClassFactory.into();
            let unk: windows_core::IUnknown = factory.into();
            unk.query(riid, ppv)
        })
    }

    /// Never allow COM to unload this DLL while worker threads or window classes may be live.
    ///
    /// # Safety
    /// Standard COM export contract; safe for COM runtime polling on the DLL module.
    #[no_mangle]
    pub unsafe extern "system" fn DllCanUnloadNow() -> HRESULT {
        S_FALSE
    }

    /// Registers YAIME's COM CLSID, Japanese TSF profile, and TSF capability categories.
    ///
    /// # Safety
    /// Standard `regsvr32` export; accesses Windows Registry and TSF COM singletons on STA.
    #[no_mangle]
    pub unsafe extern "system" fn DllRegisterServer() -> HRESULT {
        guard_hresult("DllRegisterServer", E_FAIL, || {
            let Some(dll_pb) = module_path() else {
                return E_FAIL;
            };
            let dll_str = dll_pb.to_string_lossy().to_string();
            if write_clsid_registry(HKEY_LOCAL_MACHINE, &dll_str).is_err()
                && write_clsid_registry(HKEY_CURRENT_USER, &dll_str).is_err()
            {
                return E_FAIL;
            }

            let Ok(profile_mgr): windows_core::Result<ITfInputProcessorProfileMgr> =
                CoCreateInstance(&CLSID_TF_InputProcessorProfiles, None, CLSCTX_INPROC_SERVER)
            else {
                return E_FAIL;
            };
            // Keep a trailing NUL byte in the backing buffer while passing the exact non-NUL length.
            let desc_buf = to_wide_nul("YAIME (日英自動IME)");
            let desc_len = desc_buf.len() - 1;
            let icon_pb = dll_pb
                .parent()
                .map(|p| p.join("yaime.ico"))
                .filter(|p| p.is_file())
                .unwrap_or(dll_pb);
            let icon_buf = to_wide_nul(&icon_pb.to_string_lossy());
            let icon_len = icon_buf.len() - 1;
            if profile_mgr
                .RegisterProfile(
                    &CLSID_YAIME_TIP,
                    LANGID_JA,
                    &GUID_YAIME_PROFILE,
                    &desc_buf[..desc_len],
                    &icon_buf[..icon_len],
                    0,
                    HKL::default(),
                    0,
                    true,
                    0,
                )
                .is_err()
            {
                return E_FAIL;
            }

            if let Ok(cat_mgr) = CoCreateInstance::<_, ITfCategoryMgr>(
                &CLSID_TF_CategoryMgr,
                None,
                CLSCTX_INPROC_SERVER,
            ) {
                for cat in TIP_CATEGORIES {
                    let _ = cat_mgr.RegisterCategory(&CLSID_YAIME_TIP, cat, &CLSID_YAIME_TIP);
                }
            }
            S_OK
        })
    }

    /// Unregisters YAIME's TSF categories, language profile, and COM CLSID keys.
    ///
    /// # Safety
    /// Standard `regsvr32 /u` export; accesses Windows Registry and TSF COM singletons on STA.
    #[no_mangle]
    pub unsafe extern "system" fn DllUnregisterServer() -> HRESULT {
        guard_hresult("DllUnregisterServer", E_FAIL, || {
            if let Ok(cat_mgr) = CoCreateInstance::<_, ITfCategoryMgr>(
                &CLSID_TF_CategoryMgr,
                None,
                CLSCTX_INPROC_SERVER,
            ) {
                for cat in TIP_CATEGORIES {
                    let _ = cat_mgr.UnregisterCategory(&CLSID_YAIME_TIP, cat, &CLSID_YAIME_TIP);
                }
            }
            if let Ok(profile_mgr) = CoCreateInstance::<_, ITfInputProcessorProfileMgr>(
                &CLSID_TF_InputProcessorProfiles,
                None,
                CLSCTX_INPROC_SERVER,
            ) {
                let _ = profile_mgr.UnregisterProfile(
                    &CLSID_YAIME_TIP,
                    LANGID_JA,
                    &GUID_YAIME_PROFILE,
                    0,
                );
            }

            let clsid_key = to_wide_nul(&format!(
                "SOFTWARE\\Classes\\CLSID\\{}",
                guid_braced_string(&CLSID_YAIME_TIP)
            ));
            let _ = RegDeleteTreeW(HKEY_LOCAL_MACHINE, PCWSTR(clsid_key.as_ptr()));
            let _ = RegDeleteTreeW(HKEY_CURRENT_USER, PCWSTR(clsid_key.as_ptr()));
            S_OK
        })
    }

    // Keep unused E_NOINTERFACE reference tidy for future custom QI extensions
    const _: HRESULT = E_NOINTERFACE;

    #[cfg(test)]
    mod win_tests {
        use super::*;

        #[test]
        fn test_s_false_error_preserves_hresult() {
            let hr: HRESULT = Err::<(), Error>(Error::from_hresult(S_FALSE)).into();
            assert_eq!(hr, S_FALSE);
            assert_ne!(hr, S_OK);
        }
    }
}

#[cfg(windows)]
pub use tsf_win::{DllCanUnloadNow, DllGetClassObject, DllMain, DllRegisterServer, DllUnregisterServer};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn test_tsf_guids_are_distinct() {
        let guids: HashSet<u128> = [
            CLSID_YAIME_TIP_BYTES,
            GUID_YAIME_PROFILE_BYTES,
            GUID_YAIME_ATTR_INPUT_BYTES,
            GUID_YAIME_ATTR_CONVERTED_BYTES,
            GUID_YAIME_ATTR_TARGET_BYTES,
        ]
        .into_iter()
        .collect();
        assert_eq!(guids.len(), 5);
    }

    #[test]
    fn test_windows_code_safe_exe_matching() {
        let configured = vec![
            "Code.exe".to_string(),
            "cursor".to_string(),
            "com.mitchellh.ghostty".to_string(),
        ];
        assert!(is_code_safe_exe("WindowsTerminal.exe", &configured));
        assert!(is_code_safe_exe("pwsh.exe", &[]));
        assert!(is_code_safe_exe("cmd.exe", &[]));
        assert!(is_code_safe_exe("code.exe", &configured));
        assert!(is_code_safe_exe("Cursor.exe", &configured));
        assert!(!is_code_safe_exe("notepad.exe", &configured));
        assert!(!is_code_safe_exe("", &configured));
    }

    #[test]
    fn test_windows_autosuggest_denied_exe_matching() {
        let configured = vec![
            "MyCustomEditor.exe".to_string(),
            "com.example.secret".to_string(),
            "com.jetbrains.*".to_string(),
        ];
        // Terminals
        assert!(is_autosuggest_denied_exe("WindowsTerminal.exe", &[]));
        assert!(is_autosuggest_denied_exe("pwsh.exe", &[]));
        // IDEs / Editors / Coding agents
        assert!(is_autosuggest_denied_exe("Code.exe", &[]));
        assert!(is_autosuggest_denied_exe("Cursor.exe", &[]));
        assert!(is_autosuggest_denied_exe("idea64.exe", &[]));
        assert!(is_autosuggest_denied_exe("rustrover64.exe", &[]));
        assert!(is_autosuggest_denied_exe("Orca.exe", &[]));
        // Password managers / launchers
        assert!(is_autosuggest_denied_exe("1Password.exe", &[]));
        assert!(is_autosuggest_denied_exe("Bitwarden.exe", &[]));
        assert!(is_autosuggest_denied_exe("KeePassXC.exe", &[]));
        // Configured overrides & wildcards
        assert!(is_autosuggest_denied_exe("mycustomeditor.exe", &configured));
        assert!(is_autosuggest_denied_exe("com.jetbrains.rider", &configured));
        // Normal apps allowed
        assert!(!is_autosuggest_denied_exe("notepad.exe", &configured));
        assert!(!is_autosuggest_denied_exe("slack.exe", &configured));
        assert!(!is_autosuggest_denied_exe("msedge.exe", &configured));
        assert!(!is_autosuggest_denied_exe("", &configured));
    }

    #[test]
    fn test_nsis_script_has_utf8_bom_and_valid_japanese() {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let nsi_path = manifest_dir.join("../../packaging/yaime.nsi");
        let raw = std::fs::read(&nsi_path).expect("read yaime.nsi");
        assert!(
            raw.starts_with(&[0xEF, 0xBB, 0xBF]),
            "yaime.nsi must start with UTF-8 BOM so NSIS 3 parses Japanese strings cleanly on CP1252 hosts"
        );
        let text = std::str::from_utf8(&raw[3..]).expect("yaime.nsi must be valid UTF-8");
        assert!(text.contains("Unicode True"));
        assert!(text.contains("YAIME — 日英自動切り替え IME"));
        assert!(text.contains("YAIME 設定.lnk"));
        assert!(text.contains("アンインストール.lnk"));
        assert!(text.contains("Delete \"$SMPROGRAMS\\YAIME\\*.lnk\""));
    }

    #[test]
    fn test_windows_build_scripts_pass_inputcharset_utf8() {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let ps1 = std::fs::read_to_string(manifest_dir.join("../../scripts/build-windows.ps1"))
            .expect("read build-windows.ps1");
        let sh = std::fs::read_to_string(manifest_dir.join("../../scripts/build-windows-cross.sh"))
            .expect("read build-windows-cross.sh");
        assert!(ps1.contains("\"/INPUTCHARSET\" \"UTF8\""));
        assert!(sh.contains("\"-INPUTCHARSET\" \"UTF8\""));
    }

    #[test]
    fn test_tsf_production_code_forbids_known_com_crash_patterns() {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let lib_full = std::fs::read_to_string(manifest_dir.join("src/lib.rs"))
            .expect("read src/lib.rs")
            .replace("\r\n", "\n");
        let cw_full = std::fs::read_to_string(manifest_dir.join("src/candidate_window.rs"))
            .expect("read src/candidate_window.rs")
            .replace("\r\n", "\n");

        // Strip test modules and comment-only lines so regression assertions inspect production code only.
        let lib_prod = lib_full
            .split("\n    #[cfg(test)]\n    mod win_tests")
            .next()
            .unwrap_or(&lib_full);
        let lib_prod = lib_prod
            .split("\n#[cfg(test)]\nmod tests")
            .next()
            .unwrap_or(lib_prod);

        for (name, src) in [("src/lib.rs", lib_prod), ("src/candidate_window.rs", cw_full.as_str())] {
            let code_lines: String = src
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n");
            for forbidden in [
                "S_FALSE.ok()",
                "*rginfo.",
                "let _ = Arc::into_raw(",
                "TF_IAS_QUERYONLY, &[]",
                "SetText(ec, 0, &[])",
            ] {
                assert!(
                    !code_lines.contains(forbidden),
                    "forbidden COM safety pattern `{forbidden}` found in {name}"
                );
            }
        }

        // DllCanUnloadNow must stay unconditionally S_FALSE (never return S_OK).
        let unload_idx = lib_prod
            .find("pub unsafe extern \"system\" fn DllCanUnloadNow()")
            .expect("DllCanUnloadNow export missing");
        let unload_body = &lib_prod[unload_idx..];
        let body_end = unload_body.find("\n    }\n").expect("DllCanUnloadNow closing brace");
        let unload_fn = &unload_body[..body_end];
        assert!(unload_fn.contains("S_FALSE"));
        assert!(!unload_fn.contains("S_OK"));
    }
}
