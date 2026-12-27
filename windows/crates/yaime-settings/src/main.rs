#![cfg_attr(windows, windows_subsystem = "windows")]

#[cfg(windows)]
mod app {
    use serde::Deserialize;
    use std::ffi::c_void;
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex, OnceLock};
    use yaime_core::{PackMetadata, ProfileKeyword, UserProfile};
    use windows::core::{PCWSTR, PWSTR};
    use windows::Win32::Foundation::{
        CloseHandle, GetLastError, COLORREF, ERROR_ALREADY_EXISTS, HWND, LPARAM, LRESULT, POINT,
        RECT, WAIT_OBJECT_0, WPARAM,
    };
    use windows::Win32::Graphics::Gdi::{
        CreateFontW, CreateSolidBrush, DeleteObject, CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS,
        DEFAULT_CHARSET, DEFAULT_PITCH, FF_SWISS, FW_NORMAL, FW_SEMIBOLD, HFONT,
    };
    use windows::Win32::System::DataExchange::{CloseClipboard, GetClipboardData, OpenClipboard};
    use windows::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    use windows::Win32::System::Memory::{GlobalLock, GlobalUnlock};
    use windows::Win32::System::Ole::CF_UNICODETEXT;
    use windows::Win32::System::Registry::{
        RegCloseKey, RegCreateKeyExW, RegDeleteValueW, RegOpenKeyExW, RegQueryValueExW,
        RegSetValueExW, HKEY, HKEY_CURRENT_USER, KEY_READ, KEY_WRITE, REG_OPTION_NON_VOLATILE,
        REG_SZ,
    };
    use windows::Win32::System::Threading::{
        CreateMutexW, GetCurrentProcessId, GetExitCodeProcess, OpenProcess, WaitForSingleObject,
        INFINITE, PROCESS_SYNCHRONIZE,
    };
    use windows::Win32::UI::Controls::{
        InitCommonControlsEx, BST_CHECKED, ICC_STANDARD_CLASSES, ICC_TAB_CLASSES,
        INITCOMMONCONTROLSEX, NMHDR, TCIF_TEXT, TCITEMW, TCM_GETCURSEL, TCM_INSERTITEMW,
        TCM_SETCURSEL, TCN_SELCHANGE,
    };
    use windows::Win32::UI::HiDpi::{
        SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
    };
    use windows::Win32::UI::Shell::{
        ShellExecuteExW, ShellExecuteW, Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD,
        NIM_DELETE, NOTIFYICONDATAW, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, BM_GETCHECK, BM_SETCHECK, CreatePopupMenu, CreateWindowExW, DefWindowProcW,
        DestroyMenu, DestroyWindow, DispatchMessageW, FindWindowW, GetClientRect, GetCursorPos,
        GetMessageW, GetWindowTextW, LoadIconW, MessageBoxW, PostMessageW, PostQuitMessage,
        RegisterClassExW, SendMessageW, SetForegroundWindow, SetTimer, SetWindowTextW, ShowWindow,
        TrackPopupMenu, TranslateMessage, BS_AUTOCHECKBOX, BS_PUSHBUTTON, CBS_DROPDOWNLIST,
        CB_ADDSTRING, CB_GETCURSEL, CB_SETCURSEL, ES_AUTOHSCROLL, HMENU, IDYES, LB_ADDSTRING,
        LB_GETCURSEL, LB_RESETCONTENT, LBS_NOTIFY, MB_ICONERROR, MB_ICONINFORMATION, MB_OK,
        MB_YESNO, MF_SEPARATOR, MF_STRING, MSG, SW_HIDE, SW_RESTORE, SW_SHOW, TPM_BOTTOMALIGN,
        TPM_LEFTALIGN, WM_APP, WM_CLOSE, WM_COMMAND, WM_CREATE, WM_CTLCOLORBTN, WM_CTLCOLORSTATIC,
        WM_DESTROY, WM_LBUTTONDBLCLK, WM_NOTIFY, WM_RBUTTONUP, WM_SETFONT, WM_TIMER, WNDCLASSEXW,
        WS_BORDER, WS_CAPTION, WS_CHILD, WS_CLIPCHILDREN, WS_MINIMIZEBOX, WS_OVERLAPPED,
        WS_SYSMENU, WS_TABSTOP, WS_VISIBLE, WS_VSCROLL,
    };
    use yaime_win_kit::ota::{
        winhttp::WinHttpFetcher, AppUpdateCheckResult, APP_BUILD, APP_VERSION,
        DEFAULT_ALLOWED_HOST, DEFAULT_DICT_MANIFEST_URL, DEFAULT_WIN_UPDATE_URL,
        EMBEDDED_DICT_PUBLIC_KEY_B64,
    };
    use yaime_win_kit::{
        check_windows_app_update, download_verified_installer, sync_dictionary_and_model,
        ActiveDictCacheState, WinEngineHost, WinPaths,
    };

    const CLASS_NAME: &str = "YAIME_Settings_MainWindow";
    const WINDOW_TITLE: &str = "YAIME 設定・辞書管理";
    const MUTEX_NAME: &str = "Local\\YAIME.Settings.SingleInstance";
    const RUN_KEY_PATH: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Run";
    const RUN_VALUE_NAME: &str = "YAIME";

    const IDI_APP_ICON: usize = 101;
    const WM_TRAYICON: u32 = WM_APP + 1;
    const WM_OTA_RESULT: u32 = WM_APP + 2;
    const WM_APPUPDATE_RESULT: u32 = WM_APP + 3;
    const WM_APPUPDATE_INSTALL_DONE: u32 = WM_APP + 4;
    const MANUAL_WINDOWS_DOWNLOAD_URL: &str = "https://yaime.caprer.co.jp/windows/";
    const TIMER_BG_OTA: usize = 1;

    const IDM_TRAY_OPEN: usize = 1001;
    const IDM_TRAY_SYNC_DICT: usize = 1002;
    const IDM_TRAY_CHECK_APP: usize = 1003;
    const IDM_TRAY_OPEN_DIR: usize = 1004;
    const IDM_TRAY_EXIT: usize = 1005;

    const IDC_TAB: usize = 2000;
    const IDC_CHK_LIVE: usize = 2101;
    const IDC_CHK_AUTO_EN: usize = 2102;
    const IDC_CHK_TYPO: usize = 2103;
    const IDC_CHK_RERANKER: usize = 2106;
    const IDC_COMBO_STYLE: usize = 2107;
    const IDC_CHK_AUTOSTART: usize = 2108;
    const IDC_BTN_SAVE_CFG: usize = 2109;
    const IDC_LBL_STYLE: usize = 2110;
    const IDC_LBL_CFG_STATUS: usize = 2111;
    const IDC_CHK_AGENT_NOT: usize = 2112;
    const IDC_CHK_CORR_BADGE: usize = 2113;
    const IDC_LBL_SPACING: usize = 2114;
    const IDC_COMBO_SPACING: usize = 2115;
    const IDC_CHK_CODE_SAFE_ASCII: usize = 2116;
    const IDC_CHK_AUTOSUGGEST: usize = 2117;
    const IDC_CHK_CTRL_SPACE: usize = 2118;

    const IDC_LBL_PROF_HDR: usize = 2501;
    const IDC_CHK_PROF_ENABLED: usize = 2502;
    const IDC_CHK_ROLE_BASE: usize = 2510;
    const IDC_LBL_PROF_KW: usize = 2520;
    const IDC_PROF_KEYWORDS: usize = 2521;
    const IDC_LBL_PROF_AVOID: usize = 2522;
    const IDC_PROF_AVOID: usize = 2523;
    const IDC_BTN_SAVE_PROF: usize = 2524;
    const IDC_LBL_PROF_STATUS: usize = 2525;
    const IDC_CHK_PACKS_ENABLED: usize = 2530;
    const IDC_PACKS_LIST: usize = 2531;
    const IDC_BTN_PACK_TOGGLE: usize = 2532;
    const IDC_BTN_PACK_PURGE: usize = 2533;

    const IDC_DICT_LIST: usize = 2201;
    const IDC_DICT_READING: usize = 2202;
    const IDC_DICT_SURFACE: usize = 2203;
    const IDC_DICT_NOTE: usize = 2204;
    const IDC_BTN_DICT_ADD: usize = 2205;
    const IDC_BTN_DICT_DEL: usize = 2206;
    const IDC_BTN_DICT_CLIP_TSV: usize = 2207;
    const IDC_LBL_DICT_HDR: usize = 2208;

    const IDC_LEARN_LIST: usize = 2301;
    const IDC_BTN_LEARN_DEL: usize = 2302;
    const IDC_BTN_LEARN_CLEAR: usize = 2303;
    const IDC_LBL_LEARN_HDR: usize = 2304;
    const IDC_LBL_PHRASE_INFO: usize = 2305;
    const IDC_BTN_PHRASE_CLEAR: usize = 2306;

    const IDC_UPD_INFO: usize = 2401;
    const IDC_BTN_SYNC_NOW: usize = 2402;
    const IDC_BTN_APP_UPDATE: usize = 2403;
    const IDC_BTN_OPEN_DIR: usize = 2404;
    const IDC_UPD_PROGRESS: usize = 2405;

    const STYLE_KEYS: [&str; 4] = ["standard", "formal", "casual", "none"];
    const STYLE_LABELS: [&str; 4] = [
        "標準（バランス重視）",
        "硬め（ビジネス・丁寧文）",
        "やわらかめ（日常会話）",
        "指定なし（生スコア）",
    ];
    const SPACING_LABELS: [&str; 3] = [
        "技術文書・推奨（英字・数字）",
        "英字のみ（数字は詰める）",
        "入れない（CSS text-autospace 向け）",
    ];
    const ROLE_DEFS: [(&str, &str); 4] = [
        ("engineer", "エンジニア"),
        ("finance", "金融"),
        ("hr", "人事"),
        ("writer", "執筆"),
    ];

    struct AsyncMsg<T>(Result<T, String>);

    struct AppState {
        host: Arc<WinEngineHost>,
        main_hwnd: isize,
        ui_font: isize,
        bold_font: isize,
        bg_brush: isize,
        tab_hwnd: isize,
        current_tab: usize,
        tab0: Vec<isize>,
        tab1: Vec<isize>,
        tab2: Vec<isize>,
        tab3: Vec<isize>,
        tab4: Vec<isize>,
        packs_rows: Vec<PackMetadata>,
        dict_rows: Vec<(String, String)>,
        learn_rows: Vec<(String, String)>,
        sync_in_flight: bool,
        start_minimized: bool,
    }

    static APP: OnceLock<Mutex<AppState>> = OnceLock::new();

    fn to_wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn current_exe_path() -> Option<PathBuf> {
        let mut buf = vec![0u16; 1024];
        let n = unsafe { GetModuleFileNameW(None, &mut buf) } as usize;
        (n > 0).then(|| PathBuf::from(String::from_utf16_lossy(&buf[..n])))
    }

    fn wait_for_previous_pid() {
        let args: Vec<String> = std::env::args().collect();
        let mut i = 1;
        while i + 1 < args.len() {
            if args[i] == "--wait-pid" {
                if let Ok(pid) = args[i + 1].parse::<u32>() {
                    if pid != 0 && pid != unsafe { GetCurrentProcessId() } {
                        unsafe {
                            if let Ok(h) = OpenProcess(PROCESS_SYNCHRONIZE, false, pid) {
                                let _ = WaitForSingleObject(h, 10_000);
                                let _ = CloseHandle(h);
                            }
                        }
                    }
                }
                break;
            }
            i += 1;
        }
    }

    pub fn run() {
        unsafe {
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            let icc = INITCOMMONCONTROLSEX {
                dwSize: std::mem::size_of::<INITCOMMONCONTROLSEX>() as u32,
                dwICC: ICC_TAB_CLASSES | ICC_STANDARD_CLASSES,
            };
            let _ = InitCommonControlsEx(&icc);
        }

        wait_for_previous_pid();

        let mutex_w = to_wide_nul(MUTEX_NAME);
        let _mutex = unsafe { CreateMutexW(None, false, PCWSTR(mutex_w.as_ptr())) };
        if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
            let cls_w = to_wide_nul(CLASS_NAME);
            let title_w = to_wide_nul(WINDOW_TITLE);
            if let Ok(existing) =
                unsafe { FindWindowW(PCWSTR(cls_w.as_ptr()), PCWSTR(title_w.as_ptr())) }
            {
                if !existing.0.is_null() {
                    unsafe {
                        let _ = ShowWindow(existing, SW_RESTORE);
                        let _ = SetForegroundWindow(existing);
                    }
                }
            }
            return;
        }

        let start_minimized = std::env::args().any(|a| a == "--tray");
        let exe_dir = current_exe_path().and_then(|p| p.parent().map(|d| d.to_path_buf()));
        let paths = WinPaths::detect(exe_dir);
        let host = Arc::new(WinEngineHost::boot(paths));

        let ui_font = unsafe { create_font(15, false) };
        let bold_font = unsafe { create_font(15, true) };
        let bg_brush = unsafe { CreateSolidBrush(COLORREF(0x00F6F5F3)) };

        let _ = APP.set(Mutex::new(AppState {
            host,
            main_hwnd: 0,
            ui_font: ui_font.0 as isize,
            bold_font: bold_font.0 as isize,
            bg_brush: bg_brush.0 as isize,
            tab_hwnd: 0,
            current_tab: 0,
            tab0: Vec::new(),
            tab1: Vec::new(),
            tab2: Vec::new(),
            tab3: Vec::new(),
            tab4: Vec::new(),
            packs_rows: Vec::new(),
            dict_rows: Vec::new(),
            learn_rows: Vec::new(),
            sync_in_flight: false,
            start_minimized,
        }));

        let hinst = unsafe { GetModuleHandleW(PCWSTR::null()).unwrap_or_default() };
        let cls_w = to_wide_nul(CLASS_NAME);
        let icon = unsafe {
            LoadIconW(hinst, PCWSTR(IDI_APP_ICON as *const u16)).unwrap_or_default()
        };
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(wnd_proc),
            hInstance: hinst.into(),
            hIcon: icon,
            hIconSm: icon,
            hbrBackground: bg_brush,
            lpszClassName: PCWSTR(cls_w.as_ptr()),
            ..Default::default()
        };
        unsafe {
            let _ = RegisterClassExW(&wc);
        }

        let title_w = to_wide_nul(WINDOW_TITLE);
        let hwnd = unsafe {
            CreateWindowExW(
                Default::default(),
                PCWSTR(cls_w.as_ptr()),
                PCWSTR(title_w.as_ptr()),
                WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_CLIPCHILDREN,
                160,
                120,
                660,
                540,
                None,
                None,
                hinst,
                None,
            )
        };
        let Ok(hwnd) = hwnd else {
            return;
        };

        unsafe {
            if !start_minimized {
                let _ = ShowWindow(hwnd, SW_SHOW);
            }
            let mut msg = MSG::default();
            while GetMessageW(&mut msg, None, 0, 0).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            let _ = DeleteObject(ui_font);
            let _ = DeleteObject(bold_font);
            let _ = DeleteObject(bg_brush);
        }
    }

    unsafe fn create_font(px: i32, bold: bool) -> HFONT {
        let face = to_wide_nul("Yu Gothic UI");
        CreateFontW(
            -px,
            0,
            0,
            0,
            if bold { FW_SEMIBOLD.0 as i32 } else { FW_NORMAL.0 as i32 },
            0,
            0,
            0,
            DEFAULT_CHARSET.0 as u32,
            OUT_DEFAULT_PRECIS(),
            CLIP_DEFAULT_PRECIS.0 as u32,
            CLEARTYPE_QUALITY.0 as u32,
            (DEFAULT_PITCH.0 | FF_SWISS.0) as u32,
            PCWSTR(face.as_ptr()),
        )
    }

    #[allow(non_snake_case)]
    const fn OUT_DEFAULT_PRECIS() -> u32 {
        windows::Win32::Graphics::Gdi::OUT_DEFAULT_PRECIS.0 as u32
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn add_ctrl(
        parent: HWND,
        class: &str,
        text: &str,
        style: u32,
        ex_style: u32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        id: usize,
        font: HFONT,
    ) -> HWND {
        let cls_w = to_wide_nul(class);
        let txt_w = to_wide_nul(text);
        let child = CreateWindowExW(
            windows::Win32::UI::WindowsAndMessaging::WINDOW_EX_STYLE(ex_style),
            PCWSTR(cls_w.as_ptr()),
            PCWSTR(txt_w.as_ptr()),
            windows::Win32::UI::WindowsAndMessaging::WINDOW_STYLE(style | WS_CHILD.0),
            x,
            y,
            w,
            h,
            parent,
            HMENU(id as *mut c_void),
            None,
            None,
        )
        .unwrap_or_default();
        if !child.0.is_null() {
            SendMessageW(child, WM_SETFONT, WPARAM(font.0 as usize), LPARAM(1));
        }
        child
    }

    unsafe fn build_ui(hwnd: HWND) {
        let mut rc = RECT::default();
        let _ = GetClientRect(hwnd, &mut rc);

        let (ui_font, bold_font) = {
            let g = APP.get().unwrap().lock().unwrap();
            (
                HFONT(g.ui_font as *mut c_void),
                HFONT(g.bold_font as *mut c_void),
            )
        };

        let tab_cls = to_wide_nul("SysTabControl32");
        let empty = to_wide_nul("");
        let tab = CreateWindowExW(
            Default::default(),
            PCWSTR(tab_cls.as_ptr()),
            PCWSTR(empty.as_ptr()),
            WS_CHILD | WS_VISIBLE | WS_TABSTOP,
            12,
            10,
            rc.right - 24,
            rc.bottom - 22,
            hwnd,
            HMENU(IDC_TAB as *mut c_void),
            None,
            None,
        )
        .unwrap_or_default();
        SendMessageW(tab, WM_SETFONT, WPARAM(ui_font.0 as usize), LPARAM(1));

        for (i, label) in ["基本・AI設定", "プロフィール・パック", "ユーザー辞書", "学習履歴", "更新・状態"].iter().enumerate() {
            let mut label_w = to_wide_nul(label);
            let tie = TCITEMW {
                mask: TCIF_TEXT,
                pszText: PWSTR(label_w.as_mut_ptr()),
                ..Default::default()
            };
            SendMessageW(tab, TCM_INSERTITEMW, WPARAM(i), LPARAM(&tie as *const _ as isize));
        }

        // Tab 0: General & AI
        let c_live = add_ctrl(hwnd, "BUTTON", "ライブ変換（入力中に自動で漢字変換）", BS_AUTOCHECKBOX as u32 | WS_TABSTOP.0, 0, 28, 46, 596, 22, IDC_CHK_LIVE, ui_font);
        let c_en = add_ctrl(hwnd, "BUTTON", "日英自動切り替え（英単語・コード自動判定）", BS_AUTOCHECKBOX as u32 | WS_TABSTOP.0, 0, 28, 72, 596, 22, IDC_CHK_AUTO_EN, ui_font);
        let c_agent = add_ctrl(hwnd, "BUTTON", "AI エージェント記法保護 (/plan, @path, $skill)", BS_AUTOCHECKBOX as u32 | WS_TABSTOP.0, 0, 28, 98, 596, 22, IDC_CHK_AGENT_NOT, ui_font);
        let c_code_safe_ascii = add_ctrl(hwnd, "BUTTON", "Code-Safe 時（ターミナル等）は英字入力を優先", BS_AUTOCHECKBOX as u32 | WS_TABSTOP.0, 0, 28, 124, 596, 22, IDC_CHK_CODE_SAFE_ASCII, ui_font);
        let c_typo = add_ctrl(hwnd, "BUTTON", "軽微なタイプミスを自動補正", BS_AUTOCHECKBOX as u32 | WS_TABSTOP.0, 0, 28, 150, 596, 22, IDC_CHK_TYPO, ui_font);
        let c_badge = add_ctrl(hwnd, "BUTTON", "誤字を自動補正したときに小さな通知を表示する", BS_AUTOCHECKBOX as u32 | WS_TABSTOP.0, 0, 28, 176, 596, 22, IDC_CHK_CORR_BADGE, ui_font);
        let c_autosuggest = add_ctrl(hwnd, "BUTTON", "ゴースト補完（ローカル確定履歴・→ で受容・既定 OFF）", BS_AUTOCHECKBOX as u32 | WS_TABSTOP.0, 0, 28, 202, 596, 22, IDC_CHK_AUTOSUGGEST, ui_font);
        let lbl_sp = add_ctrl(hwnd, "STATIC", "和欧スペース:", 0, 0, 28, 234, 130, 22, IDC_LBL_SPACING, ui_font);
        let combo_sp = add_ctrl(hwnd, "COMBOBOX", "", CBS_DROPDOWNLIST as u32 | WS_TABSTOP.0, 0, 166, 230, 320, 140, IDC_COMBO_SPACING, ui_font);
        for lbl in SPACING_LABELS {
            let w = to_wide_nul(lbl);
            SendMessageW(combo_sp, CB_ADDSTRING, WPARAM(0), LPARAM(w.as_ptr() as isize));
        }
        let c_rr = add_ctrl(hwnd, "BUTTON", "AI かな漢字変換・文脈リランキング（100% ローカル・重み: CC BY-SA 4.0）", BS_AUTOCHECKBOX as u32 | WS_TABSTOP.0, 0, 28, 268, 596, 22, IDC_CHK_RERANKER, bold_font);
        let lbl_st = add_ctrl(hwnd, "STATIC", "文体プリセット:", 0, 0, 28, 300, 130, 22, IDC_LBL_STYLE, ui_font);
        let combo = add_ctrl(hwnd, "COMBOBOX", "", CBS_DROPDOWNLIST as u32 | WS_TABSTOP.0, 0, 166, 296, 320, 140, IDC_COMBO_STYLE, ui_font);
        for lbl in STYLE_LABELS {
            let w = to_wide_nul(lbl);
            SendMessageW(combo, CB_ADDSTRING, WPARAM(0), LPARAM(w.as_ptr() as isize));
        }
        let c_auto = add_ctrl(hwnd, "BUTTON", "Windows サインイン時にトレイ常駐を自動起動", BS_AUTOCHECKBOX as u32 | WS_TABSTOP.0, 0, 28, 334, 596, 22, IDC_CHK_AUTOSTART, ui_font);
        let c_ctrl_space = add_ctrl(hwnd, "BUTTON", "Ctrl + Space で直接英数 / 自動を切り替える（英字キーボード向け・Alt+` は常時有効）", BS_AUTOCHECKBOX as u32 | WS_TABSTOP.0, 0, 28, 360, 596, 22, IDC_CHK_CTRL_SPACE, ui_font);
        let btn_save = add_ctrl(hwnd, "BUTTON", "設定を保存してIMEへ反映", BS_PUSHBUTTON as u32 | WS_TABSTOP.0, 0, 28, 394, 220, 32, IDC_BTN_SAVE_CFG, bold_font);
        let lbl_cfg_st = add_ctrl(hwnd, "STATIC", "", 0, 0, 260, 401, 364, 22, IDC_LBL_CFG_STATUS, ui_font);

        // Tab 1: Structured Profile & Community Packs
        let lbl_prof = add_ctrl(hwnd, "STATIC", "構造化プロフィール最適化（端末内 profile.json・最大 3 職種）:", 0, 0, 28, 46, 596, 20, IDC_LBL_PROF_HDR, bold_font);
        let c_prof_en = add_ctrl(hwnd, "BUTTON", "構造化プロフィール最適化を有効にする（端末内のみ）", BS_AUTOCHECKBOX as u32 | WS_TABSTOP.0, 0, 28, 70, 596, 22, IDC_CHK_PROF_ENABLED, ui_font);
        let mut role_hwnds = Vec::with_capacity(ROLE_DEFS.len());
        for (idx, (_, label)) in ROLE_DEFS.iter().enumerate() {
            let row = (idx / 4) as i32;
            let col = (idx % 4) as i32;
            let h = add_ctrl(
                hwnd,
                "BUTTON",
                label,
                BS_AUTOCHECKBOX as u32 | WS_TABSTOP.0,
                0,
                28 + col * 148,
                98 + row * 24,
                140,
                22,
                IDC_CHK_ROLE_BASE + idx,
                ui_font,
            );
            role_hwnds.push(h);
        }
        let lbl_kw = add_ctrl(hwnd, "STATIC", "専門語 (カンマ区切り、例: おるか:Orca, Caprer):", 0, 0, 28, 152, 260, 22, IDC_LBL_PROF_KW, ui_font);
        let ed_kw = add_ctrl(hwnd, "EDIT", "", ES_AUTOHSCROLL as u32 | WS_BORDER.0 | WS_TABSTOP.0, 0, 294, 150, 330, 24, IDC_PROF_KEYWORDS, ui_font);
        let lbl_avoid = add_ctrl(hwnd, "STATIC", "避けたい誤変換語 (カンマ区切り):", 0, 0, 28, 182, 260, 22, IDC_LBL_PROF_AVOID, ui_font);
        let ed_avoid = add_ctrl(hwnd, "EDIT", "", ES_AUTOHSCROLL as u32 | WS_BORDER.0 | WS_TABSTOP.0, 0, 294, 180, 330, 24, IDC_PROF_AVOID, ui_font);
        let btn_prof_save = add_ctrl(hwnd, "BUTTON", "プロフィールを保存", BS_PUSHBUTTON as u32 | WS_TABSTOP.0, 0, 28, 214, 170, 28, IDC_BTN_SAVE_PROF, bold_font);
        let lbl_prof_st = add_ctrl(hwnd, "STATIC", "", 0, 0, 208, 219, 416, 22, IDC_LBL_PROF_STATUS, ui_font);

        let c_packs_en = add_ctrl(hwnd, "BUTTON", "共有辞書パック機能を有効にする（既定 OFF・最大 5 パック）", BS_AUTOCHECKBOX as u32 | WS_TABSTOP.0, 0, 28, 252, 596, 22, IDC_CHK_PACKS_ENABLED, bold_font);
        let packs_list = add_ctrl(hwnd, "LISTBOX", "", LBS_NOTIFY as u32 | WS_VSCROLL.0 | WS_BORDER.0 | WS_TABSTOP.0, 0, 28, 278, 596, 148, IDC_PACKS_LIST, ui_font);
        let btn_pack_toggle = add_ctrl(hwnd, "BUTTON", "選択パックを ON/OFF", BS_PUSHBUTTON as u32 | WS_TABSTOP.0, 0, 28, 434, 190, 30, IDC_BTN_PACK_TOGGLE, bold_font);
        let btn_pack_purge = add_ctrl(hwnd, "BUTTON", "選択パック由来の学習を削除", BS_PUSHBUTTON as u32 | WS_TABSTOP.0, 0, 230, 434, 240, 30, IDC_BTN_PACK_PURGE, ui_font);

        // Tab 2: User Dictionary
        let lbl_d = add_ctrl(hwnd, "STATIC", "登録語一覧（読み | 表記 | コメント）:", 0, 0, 28, 52, 596, 20, IDC_LBL_DICT_HDR, bold_font);
        let d_list = add_ctrl(hwnd, "LISTBOX", "", LBS_NOTIFY as u32 | WS_VSCROLL.0 | WS_BORDER.0 | WS_TABSTOP.0, 0, 28, 76, 596, 238, IDC_DICT_LIST, ui_font);
        let d_read = add_ctrl(hwnd, "EDIT", "", ES_AUTOHSCROLL as u32 | WS_BORDER.0 | WS_TABSTOP.0, 0, 28, 326, 145, 26, IDC_DICT_READING, ui_font);
        let d_surf = add_ctrl(hwnd, "EDIT", "", ES_AUTOHSCROLL as u32 | WS_BORDER.0 | WS_TABSTOP.0, 0, 181, 326, 195, 26, IDC_DICT_SURFACE, ui_font);
        let d_note = add_ctrl(hwnd, "EDIT", "", ES_AUTOHSCROLL as u32 | WS_BORDER.0 | WS_TABSTOP.0, 0, 384, 326, 240, 26, IDC_DICT_NOTE, ui_font);
        let btn_d_add = add_ctrl(hwnd, "BUTTON", "追加 / 上書き", BS_PUSHBUTTON as u32 | WS_TABSTOP.0, 0, 28, 366, 140, 30, IDC_BTN_DICT_ADD, bold_font);
        let btn_d_del = add_ctrl(hwnd, "BUTTON", "選択語を削除", BS_PUSHBUTTON as u32 | WS_TABSTOP.0, 0, 176, 366, 140, 30, IDC_BTN_DICT_DEL, ui_font);
        let btn_d_tsv = add_ctrl(hwnd, "BUTTON", "クリップボードのTSVを取り込む", BS_PUSHBUTTON as u32 | WS_TABSTOP.0, 0, 324, 366, 280, 30, IDC_BTN_DICT_CLIP_TSV, ui_font);

        // Tab 3: Learning History
        let lbl_l = add_ctrl(hwnd, "STATIC", "最近の学習候補（読み → 表記 / 回数）:", 0, 0, 28, 52, 596, 20, IDC_LBL_LEARN_HDR, bold_font);
        let l_list = add_ctrl(hwnd, "LISTBOX", "", LBS_NOTIFY as u32 | WS_VSCROLL.0 | WS_BORDER.0 | WS_TABSTOP.0, 0, 28, 76, 596, 268, IDC_LEARN_LIST, ui_font);
        let btn_l_del = add_ctrl(hwnd, "BUTTON", "選択項目を削除", BS_PUSHBUTTON as u32 | WS_TABSTOP.0, 0, 28, 356, 160, 30, IDC_BTN_LEARN_DEL, ui_font);
        let btn_l_clr = add_ctrl(hwnd, "BUTTON", "学習履歴をすべてリセット", BS_PUSHBUTTON as u32 | WS_TABSTOP.0, 0, 200, 356, 220, 30, IDC_BTN_LEARN_CLEAR, ui_font);
        let lbl_phrase_info = add_ctrl(hwnd, "STATIC", "ゴースト補完の学習フレーズ: 0 件（端末内のみ）", 0, 0, 28, 406, 340, 24, IDC_LBL_PHRASE_INFO, ui_font);
        let btn_phrase_clr = add_ctrl(hwnd, "BUTTON", "ゴースト補完履歴をすべて削除", BS_PUSHBUTTON as u32 | WS_TABSTOP.0, 0, 376, 400, 248, 30, IDC_BTN_PHRASE_CLEAR, ui_font);

        // Tab 4: Updates & Status
        let upd_info = add_ctrl(hwnd, "STATIC", "", 0, 0, 28, 56, 596, 165, IDC_UPD_INFO, ui_font);
        let btn_sync = add_ctrl(hwnd, "BUTTON", "辞書・AIモデルを今すぐ更新", BS_PUSHBUTTON as u32 | WS_TABSTOP.0, 0, 28, 236, 240, 32, IDC_BTN_SYNC_NOW, bold_font);
        let btn_app_upd = add_ctrl(hwnd, "BUTTON", "アプリのアップデートを確認", BS_PUSHBUTTON as u32 | WS_TABSTOP.0, 0, 280, 236, 220, 32, IDC_BTN_APP_UPDATE, ui_font);
        let btn_dir = add_ctrl(hwnd, "BUTTON", "データフォルダを開く", BS_PUSHBUTTON as u32 | WS_TABSTOP.0, 0, 28, 280, 200, 30, IDC_BTN_OPEN_DIR, ui_font);
        let upd_prog = add_ctrl(hwnd, "STATIC", "", 0, 0, 28, 326, 596, 62, IDC_UPD_PROGRESS, ui_font);

        // Placeholder hints inside user dict Edit fields
        set_text(d_read, "読み (例: やいめ)");
        set_text(d_surf, "表記 (例: YAIME)");
        set_text(d_note, "コメント (任意)");

        {
            let mut g = APP.get().unwrap().lock().unwrap();
            g.main_hwnd = hwnd.0 as isize;
            g.tab_hwnd = tab.0 as isize;
            g.tab0 = [c_live, c_en, c_agent, c_code_safe_ascii, c_typo, c_badge, c_autosuggest, lbl_sp, combo_sp, c_rr, lbl_st, combo, c_auto, c_ctrl_space, btn_save, lbl_cfg_st].iter().map(|h| h.0 as isize).collect();
            let mut t1 = vec![lbl_prof.0 as isize, c_prof_en.0 as isize];
            t1.extend(role_hwnds.iter().map(|h| h.0 as isize));
            t1.extend([lbl_kw, ed_kw, lbl_avoid, ed_avoid, btn_prof_save, lbl_prof_st, c_packs_en, packs_list, btn_pack_toggle, btn_pack_purge].iter().map(|h| h.0 as isize));
            g.tab1 = t1;
            g.tab2 = [lbl_d, d_list, d_read, d_surf, d_note, btn_d_add, btn_d_del, btn_d_tsv].iter().map(|h| h.0 as isize).collect();
            g.tab3 = [lbl_l, l_list, btn_l_del, btn_l_clr, lbl_phrase_info, btn_phrase_clr].iter().map(|h| h.0 as isize).collect();
            g.tab4 = [upd_info, btn_sync, btn_app_upd, btn_dir, upd_prog].iter().map(|h| h.0 as isize).collect();
        }

        // Install system tray icon
        let hinst = GetModuleHandleW(PCWSTR::null()).unwrap_or_default();
        let icon = LoadIconW(hinst, PCWSTR(IDI_APP_ICON as *const u16)).unwrap_or_default();
        let mut nid = NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: hwnd,
            uID: 1,
            uFlags: NIF_ICON | NIF_MESSAGE | NIF_TIP,
            uCallbackMessage: WM_TRAYICON,
            hIcon: icon,
            ..Default::default()
        };
        let tip = "YAIME — 日本語・英語自動切り替え IME";
        for (dst, ch) in nid.szTip.iter_mut().zip(tip.encode_utf16()) {
            *dst = ch;
        }
        let _ = Shell_NotifyIconW(NIM_ADD, &nid);

        SendMessageW(tab, TCM_SETCURSEL, WPARAM(0), LPARAM(0));
        switch_tab(hwnd, 0);
        populate_all_fields(hwnd);
        // Periodic background OTA check (first after 20s, then timer repeats)
        let _ = SetTimer(hwnd, TIMER_BG_OTA, 20_000, None);
    }

    unsafe fn switch_tab(hwnd: HWND, idx: usize) {
        let groups = {
            let mut g = APP.get().unwrap().lock().unwrap();
            g.current_tab = idx;
            [
                g.tab0.clone(),
                g.tab1.clone(),
                g.tab2.clone(),
                g.tab3.clone(),
                g.tab4.clone(),
            ]
        };
        for (gi, ctrls) in groups.iter().enumerate() {
            let show = if gi == idx { SW_SHOW } else { SW_HIDE };
            for &c in ctrls {
                let _ = ShowWindow(HWND(c as *mut c_void), show);
            }
        }
        if idx == 1 {
            populate_profile_and_packs(hwnd);
        } else if idx == 2 {
            populate_user_dict(hwnd);
        } else if idx == 3 {
            populate_learning(hwnd);
        } else if idx == 4 {
            populate_status_info(hwnd);
        }
    }

    unsafe fn populate_all_fields(hwnd: HWND) {
        let (cfg, paths) = {
            let g = APP.get().unwrap().lock().unwrap();
            (g.host.engine.get_config(), g.host.paths.clone())
        };
        set_checked(hwnd, IDC_CHK_LIVE, cfg.live_conversion);
        set_checked(hwnd, IDC_CHK_AUTO_EN, cfg.auto_english);
        set_checked(hwnd, IDC_CHK_AGENT_NOT, cfg.agent_notation);
        set_checked(hwnd, IDC_CHK_CODE_SAFE_ASCII, cfg.code_safe_ascii_first);
        set_checked(hwnd, IDC_CHK_TYPO, cfg.typo_correction);
        set_checked(hwnd, IDC_CHK_CORR_BADGE, cfg.show_correction_badge);
        set_checked(hwnd, IDC_CHK_AUTOSUGGEST, cfg.autosuggest_enabled);
        let sp_idx = match (cfg.cjk_latin_spacing, cfg.space_around_digits) {
            (true, true) => 0usize,
            (true, false) => 1usize,
            _ => 2usize,
        };
        if let Ok(combo_sp) = ctrl_hwnd(hwnd, IDC_COMBO_SPACING) {
            SendMessageW(combo_sp, CB_SETCURSEL, WPARAM(sp_idx), LPARAM(0));
        }
        set_checked(hwnd, IDC_CHK_RERANKER, cfg.neural_reranker_enabled);
        let style_idx = STYLE_KEYS
            .iter()
            .position(|&k| k == cfg.reranker_style)
            .unwrap_or(0);
        if let Ok(combo) = ctrl_hwnd(hwnd, IDC_COMBO_STYLE) {
            SendMessageW(combo, CB_SETCURSEL, WPARAM(style_idx), LPARAM(0));
        }
        set_checked(hwnd, IDC_CHK_AUTOSTART, is_autostart_enabled());
        set_checked(hwnd, IDC_CHK_CTRL_SPACE, cfg.ctrl_space_switch);
        populate_profile_and_packs(hwnd);
        populate_user_dict(hwnd);
        populate_learning(hwnd);
        populate_status_info_with(&paths);
    }

    unsafe fn populate_profile_and_packs(hwnd: HWND) {
        let (profile_json, packs_json, cfg) = {
            let g = APP.get().unwrap().lock().unwrap();
            (
                g.host.engine.get_profile_json(),
                g.host.engine.list_packs_json(),
                g.host.engine.get_config(),
            )
        };
        let profile: UserProfile = serde_json::from_str(&profile_json).unwrap_or_default();
        set_checked(hwnd, IDC_CHK_PROF_ENABLED, profile.enabled);
        for (idx, (key, _)) in ROLE_DEFS.iter().enumerate() {
            let active = profile.roles.iter().any(|r| r == key);
            set_checked(hwnd, IDC_CHK_ROLE_BASE + idx, active);
        }
        if let Ok(ed_kw) = ctrl_hwnd(hwnd, IDC_PROF_KEYWORDS) {
            let kw_str = profile
                .keywords
                .iter()
                .map(|kw| {
                    if kw.reading.is_empty() {
                        kw.surface.clone()
                    } else {
                        format!("{}:{}", kw.reading, kw.surface)
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            set_text(ed_kw, &kw_str);
        }
        if let Ok(ed_avoid) = ctrl_hwnd(hwnd, IDC_PROF_AVOID) {
            set_text(ed_avoid, &profile.avoid.join(", "));
        }

        set_checked(hwnd, IDC_CHK_PACKS_ENABLED, cfg.packs_enabled);
        let packs: Vec<PackMetadata> = serde_json::from_str(&packs_json).unwrap_or_default();
        if let Ok(lb) = ctrl_hwnd(hwnd, IDC_PACKS_LIST) {
            SendMessageW(lb, LB_RESETCONTENT, WPARAM(0), LPARAM(0));
            for p in &packs {
                let mark = if p.enabled { "[有効]" } else { "[無効]" };
                let line = to_wide_nul(&format!(
                    "{} {} ({}JA / {}EN · {})",
                    mark, p.title, p.ja_count, p.en_count, p.license
                ));
                SendMessageW(lb, LB_ADDSTRING, WPARAM(0), LPARAM(line.as_ptr() as isize));
            }
            if packs.is_empty() {
                let empty_w = to_wide_nul("共有パック未取得（「更新・状態」タブから辞書更新を実行してください）");
                SendMessageW(lb, LB_ADDSTRING, WPARAM(0), LPARAM(empty_w.as_ptr() as isize));
            }
        }
        APP.get().unwrap().lock().unwrap().packs_rows = packs;
    }

    #[derive(Deserialize)]
    struct UserRow {
        reading: String,
        surface: String,
        note: Option<String>,
    }

    #[derive(Deserialize)]
    struct LearnRow {
        reading: String,
        surface: String,
        frequency: usize,
    }

    unsafe fn populate_user_dict(hwnd: HWND) {
        let json = {
            let g = APP.get().unwrap().lock().unwrap();
            g.host.engine.list_user_dict_json()
        };
        let rows: Vec<UserRow> = serde_json::from_str(&json).unwrap_or_default();
        let Ok(lb) = ctrl_hwnd(hwnd, IDC_DICT_LIST) else {
            return;
        };
        SendMessageW(lb, LB_RESETCONTENT, WPARAM(0), LPARAM(0));
        let mut keys = Vec::with_capacity(rows.len());
        for r in rows {
            let note_part = r
                .note
                .as_deref()
                .filter(|n| !n.is_empty())
                .map(|n| format!(" ({n})"))
                .unwrap_or_default();
            let line = to_wide_nul(&format!("{}   →   {}{}", r.reading, r.surface, note_part));
            SendMessageW(lb, LB_ADDSTRING, WPARAM(0), LPARAM(line.as_ptr() as isize));
            keys.push((r.reading, r.surface));
        }
        APP.get().unwrap().lock().unwrap().dict_rows = keys;
    }

    unsafe fn populate_learning(hwnd: HWND) {
        let (json, phrases_json) = {
            let g = APP.get().unwrap().lock().unwrap();
            (
                g.host.engine.list_learning_json(),
                g.host.engine.list_phrases_json(),
            )
        };
        let rows: Vec<LearnRow> = serde_json::from_str(&json).unwrap_or_default();
        if let Ok(lb) = ctrl_hwnd(hwnd, IDC_LEARN_LIST) {
            SendMessageW(lb, LB_RESETCONTENT, WPARAM(0), LPARAM(0));
            let mut keys = Vec::with_capacity(rows.len());
            for r in rows {
                let line = to_wide_nul(&format!(
                    "{}   →   {}   ({}回)",
                    r.reading, r.surface, r.frequency
                ));
                SendMessageW(lb, LB_ADDSTRING, WPARAM(0), LPARAM(line.as_ptr() as isize));
                keys.push((r.reading, r.surface));
            }
            APP.get().unwrap().lock().unwrap().learn_rows = keys;
        }
        let phrase_count = serde_json::from_str::<Vec<serde_json::Value>>(&phrases_json)
            .map(|v| v.len())
            .unwrap_or(0);
        if let Ok(lbl) = ctrl_hwnd(hwnd, IDC_LBL_PHRASE_INFO) {
            set_text(
                lbl,
                &format!("ゴースト補完の学習フレーズ: {phrase_count} 件（端末内のみ）"),
            );
        }
    }

    unsafe fn populate_status_info(hwnd: HWND) {
        let paths = APP.get().unwrap().lock().unwrap().host.paths.clone();
        populate_status_info_with(&paths);
        let _ = hwnd;
    }

    unsafe fn populate_status_info_with(paths: &WinPaths) {
        let g = APP.get().unwrap().lock().unwrap();
        let hwnd = HWND(g.main_hwnd as *mut c_void);
        let state = ActiveDictCacheState::load(paths);
        let cfg = g.host.engine.get_config();
        let packs: Vec<PackMetadata> =
            serde_json::from_str(&g.host.engine.list_packs_json()).unwrap_or_default();
        let enabled_pack_cnt = packs.iter().filter(|p| p.enabled).count();
        let rr_txt = match g.host.engine.get_reranker_info() {
            Some(info) if info.ready => {
                format!("{} ({} / {}L)", info.model_name, info.quant_type, info.layers)
            }
            _ => "未適用（下の更新ボタンで自動取得）".to_string(),
        };
        drop(g);

        let packs_line = match state.packs_version.as_deref() {
            Some(ver) => format!(
                "{}（{} / 有効 {}/{} 件）",
                ver,
                if cfg.packs_enabled { "ON" } else { "OFF" },
                enabled_pack_cnt,
                packs.len()
            ),
            None => "未取得".to_string(),
        };

        let txt = format!(
            "YAIME Windows バージョン: {}\r\n\
             基本辞書 (base): {}\r\n\
             クラウド補強辞書 (overlay): {}\r\n\
             共有辞書パック (packs): {}\r\n\
             AI 変換モデル: {}\r\n\
             モデル帰属: CC BY-SA 4.0（ATTRIBUTION.md / yaime.caprer.co.jp/licenses/#neural-converter）\r\n\
             データ保存先: {}",
            APP_VERSION,
            state.base_version.as_deref().unwrap_or("同梱版 (bundled)"),
            state.overlay_version.as_deref().unwrap_or("なし"),
            packs_line,
            rr_txt,
            paths.data_dir.display()
        );
        if let Ok(lbl) = ctrl_hwnd(hwnd, IDC_UPD_INFO) {
            set_text(lbl, &txt);
        }
    }

    unsafe fn ctrl_hwnd(parent: HWND, id: usize) -> windows::core::Result<HWND> {
        windows::Win32::UI::WindowsAndMessaging::GetDlgItem(parent, id as i32)
    }

    unsafe fn set_text(hwnd: HWND, s: &str) {
        let w = to_wide_nul(s);
        let _ = SetWindowTextW(hwnd, PCWSTR(w.as_ptr()));
    }

    unsafe fn get_text(hwnd: HWND) -> String {
        let mut buf = vec![0u16; 2048];
        let n = GetWindowTextW(hwnd, &mut buf) as usize;
        String::from_utf16_lossy(&buf[..n.min(buf.len())])
            .trim()
            .to_string()
    }

    unsafe fn is_checked(hwnd: HWND, id: usize) -> bool {
        ctrl_hwnd(hwnd, id)
            .map(|c| SendMessageW(c, BM_GETCHECK, WPARAM(0), LPARAM(0)).0 == BST_CHECKED.0 as isize)
            .unwrap_or(false)
    }

    unsafe fn set_checked(hwnd: HWND, id: usize, val: bool) {
        if let Ok(c) = ctrl_hwnd(hwnd, id) {
            SendMessageW(
                c,
                BM_SETCHECK,
                WPARAM(if val { BST_CHECKED.0 as usize } else { 0 }),
                LPARAM(0),
            );
        }
    }

    fn is_autostart_enabled() -> bool {
        let path_w = to_wide_nul(RUN_KEY_PATH);
        let name_w = to_wide_nul(RUN_VALUE_NAME);
        let mut hkey = HKEY::default();
        if unsafe { RegOpenKeyExW(HKEY_CURRENT_USER, PCWSTR(path_w.as_ptr()), 0, KEY_READ, &mut hkey) }.0 != 0 {
            return false;
        }
        let mut sz: u32 = 0;
        let rc = unsafe {
            RegQueryValueExW(hkey, PCWSTR(name_w.as_ptr()), None, None, None, Some(&mut sz))
        };
        unsafe {
            let _ = RegCloseKey(hkey);
        }
        rc.0 == 0 && sz > 0
    }

    fn set_autostart_enabled(enable: bool) {
        let path_w = to_wide_nul(RUN_KEY_PATH);
        let name_w = to_wide_nul(RUN_VALUE_NAME);
        let mut hkey = HKEY::default();
        if unsafe {
            RegCreateKeyExW(
                HKEY_CURRENT_USER,
                PCWSTR(path_w.as_ptr()),
                0,
                None,
                REG_OPTION_NON_VOLATILE,
                KEY_WRITE,
                None,
                &mut hkey,
                None,
            )
        }
        .0 != 0
        {
            return;
        }
        if enable {
            if let Some(exe) = current_exe_path() {
                let cmd_w = to_wide_nul(&format!("\"{}\" --tray", exe.display()));
                unsafe {
                    let _ = RegSetValueExW(
                        hkey,
                        PCWSTR(name_w.as_ptr()),
                        0,
                        REG_SZ,
                        Some(std::slice::from_raw_parts(
                            cmd_w.as_ptr() as *const u8,
                            cmd_w.len() * 2,
                        )),
                    );
                }
            }
        } else {
            unsafe {
                let _ = RegDeleteValueW(hkey, PCWSTR(name_w.as_ptr()));
            }
        }
        unsafe {
            let _ = RegCloseKey(hkey);
        }
    }

    unsafe fn save_config(hwnd: HWND) {
        let style_idx = ctrl_hwnd(hwnd, IDC_COMBO_STYLE)
            .map(|c| SendMessageW(c, CB_GETCURSEL, WPARAM(0), LPARAM(0)).0.max(0) as usize)
            .unwrap_or(0)
            .min(STYLE_KEYS.len() - 1);
        let sp_idx = ctrl_hwnd(hwnd, IDC_COMBO_SPACING)
            .map(|c| SendMessageW(c, CB_GETCURSEL, WPARAM(0), LPARAM(0)).0.max(0) as usize)
            .unwrap_or(0)
            .min(2);
        let (cjk_latin_spacing, space_around_digits) = match sp_idx {
            0 => (true, true),
            1 => (true, false),
            _ => (false, false),
        };

        set_autostart_enabled(is_checked(hwnd, IDC_CHK_AUTOSTART));
        {
            let g = APP.get().unwrap().lock().unwrap();
            let mut cfg = g.host.engine.get_config();
            cfg.live_conversion = is_checked(hwnd, IDC_CHK_LIVE);
            cfg.auto_english = is_checked(hwnd, IDC_CHK_AUTO_EN);
            cfg.agent_notation = is_checked(hwnd, IDC_CHK_AGENT_NOT);
            cfg.code_safe_ascii_first = is_checked(hwnd, IDC_CHK_CODE_SAFE_ASCII);
            cfg.typo_correction = is_checked(hwnd, IDC_CHK_TYPO);
            cfg.show_correction_badge = is_checked(hwnd, IDC_CHK_CORR_BADGE);
            cfg.autosuggest_enabled = is_checked(hwnd, IDC_CHK_AUTOSUGGEST);
            cfg.cjk_latin_spacing = cjk_latin_spacing;
            cfg.space_around_digits = space_around_digits;
            cfg.neural_reranker_enabled = is_checked(hwnd, IDC_CHK_RERANKER);
            cfg.reranker_style = STYLE_KEYS[style_idx].to_string();
            cfg.ctrl_space_switch = is_checked(hwnd, IDC_CHK_CTRL_SPACE);
            if let Ok(json) = serde_json::to_string(&cfg) {
                let _ = g.host.engine.update_config_json(&json);
            }
            g.host.paths.bump_reload_stamp();
            if g.host.engine.get_config().neural_reranker_enabled {
                if let Some(rr) = ActiveDictCacheState::load(&g.host.paths)
                    .reranker_file
                    .map(|f| g.host.paths.models_dir.join(f))
                    .filter(|p| p.is_file())
                    .or_else(|| {
                        let p = g.host.paths.active_reranker_path();
                        p.is_file().then_some(p)
                    })
                {
                    let _ = g.host.engine.load_reranker(&rr);
                }
            } else {
                g.host.engine.unload_reranker();
            }
        }
        if let Ok(lbl) = ctrl_hwnd(hwnd, IDC_LBL_CFG_STATUS) {
            set_text(lbl, "設定を保存しました。全アプリへ即時反映されます。");
        }
    }

    unsafe fn save_profile(hwnd: HWND) {
        let mut roles = Vec::new();
        let mut truncated_roles = false;
        for (idx, (key, _)) in ROLE_DEFS.iter().enumerate() {
            if is_checked(hwnd, IDC_CHK_ROLE_BASE + idx) {
                if roles.len() < 3 {
                    roles.push((*key).to_string());
                } else {
                    set_checked(hwnd, IDC_CHK_ROLE_BASE + idx, false);
                    truncated_roles = true;
                }
            }
        }
        let kw_raw = ctrl_hwnd(hwnd, IDC_PROF_KEYWORDS)
            .map(|h| get_text(h))
            .unwrap_or_default();
        let keywords: Vec<ProfileKeyword> = kw_raw
            .split([',', '、'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|entry| {
                if let Some((r, s)) = entry.split_once(':').or_else(|| entry.split_once('：')) {
                    ProfileKeyword {
                        reading: r.trim().to_string(),
                        surface: s.trim().to_string(),
                    }
                } else {
                    ProfileKeyword {
                        reading: String::new(),
                        surface: entry.to_string(),
                    }
                }
            })
            .filter(|kw| !kw.surface.is_empty())
            .collect();

        let avoid_raw = ctrl_hwnd(hwnd, IDC_PROF_AVOID)
            .map(|h| get_text(h))
            .unwrap_or_default();
        let avoid: Vec<String> = avoid_raw
            .split([',', '、'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();

        let profile = UserProfile {
            version: 1,
            enabled: is_checked(hwnd, IDC_CHK_PROF_ENABLED),
            roles,
            keywords,
            avoid,
        };

        let result = if let Ok(json) = serde_json::to_string(&profile) {
            let g = APP.get().unwrap().lock().unwrap();
            let res = g.host.engine.update_profile_json(&json);
            if res.is_ok() {
                g.host.paths.bump_reload_stamp();
            }
            res
        } else {
            Err("serialize failed".to_string())
        };

        if let Ok(lbl) = ctrl_hwnd(hwnd, IDC_LBL_PROF_STATUS) {
            match result {
                Ok(_) if truncated_roles => {
                    set_text(lbl, "職種は最大 3 件までです（先頭 3 件で保存しました）");
                }
                Ok(_) => {
                    set_text(lbl, "プロフィール設定を保存しました。");
                }
                Err(e) => {
                    set_text(lbl, &format!("保存エラー: {e}"));
                }
            }
        }
    }

    unsafe fn handle_packs_enabled_toggle(hwnd: HWND) {
        let enabled = is_checked(hwnd, IDC_CHK_PACKS_ENABLED);
        {
            let g = APP.get().unwrap().lock().unwrap();
            let mut cfg = g.host.engine.get_config();
            cfg.packs_enabled = enabled;
            if let Ok(json) = serde_json::to_string(&cfg) {
                let _ = g.host.engine.update_config_json(&json);
            }
            g.host.paths.bump_reload_stamp();
        }
        populate_profile_and_packs(hwnd);
        populate_status_info(hwnd);
        if let Ok(lbl) = ctrl_hwnd(hwnd, IDC_LBL_PROF_STATUS) {
            set_text(
                lbl,
                if enabled {
                    "共有辞書パック機能を有効化しました。"
                } else {
                    "共有辞書パック機能を無効化しました。"
                },
            );
        }
    }

    unsafe fn handle_pack_row_toggle(hwnd: HWND) {
        let Ok(lb) = ctrl_hwnd(hwnd, IDC_PACKS_LIST) else {
            return;
        };
        let sel = SendMessageW(lb, LB_GETCURSEL, WPARAM(0), LPARAM(0)).0;
        if sel < 0 {
            return;
        }
        let pack_opt = {
            let g = APP.get().unwrap().lock().unwrap();
            g.packs_rows.get(sel as usize).cloned()
        };
        let Some(pack) = pack_opt else {
            return;
        };
        let status_msg = {
            let g = APP.get().unwrap().lock().unwrap();
            let mut cfg = g.host.engine.get_config();
            if let Some(pos) = cfg.enabled_packs.iter().position(|s| s == &pack.slug) {
                cfg.enabled_packs.remove(pos);
                if let Ok(json) = serde_json::to_string(&cfg) {
                    let _ = g.host.engine.update_config_json(&json);
                }
                g.host.paths.bump_reload_stamp();
                format!("「{}」を OFF にしました。", pack.title)
            } else if cfg.enabled_packs.len() >= 5 {
                "パックは最大 5 つまで同時に有効化できます。".to_string()
            } else {
                cfg.packs_enabled = true;
                cfg.enabled_packs.push(pack.slug.clone());
                if let Ok(json) = serde_json::to_string(&cfg) {
                    let _ = g.host.engine.update_config_json(&json);
                }
                g.host.paths.bump_reload_stamp();
                format!("「{}」を ON にしました。", pack.title)
            }
        };
        populate_profile_and_packs(hwnd);
        populate_status_info(hwnd);
        if let Ok(lbl) = ctrl_hwnd(hwnd, IDC_LBL_PROF_STATUS) {
            set_text(lbl, &status_msg);
        }
    }

    unsafe fn handle_pack_purge_learning(hwnd: HWND) {
        let Ok(lb) = ctrl_hwnd(hwnd, IDC_PACKS_LIST) else {
            return;
        };
        let sel = SendMessageW(lb, LB_GETCURSEL, WPARAM(0), LPARAM(0)).0;
        if sel < 0 {
            return;
        }
        let pack_opt = {
            let g = APP.get().unwrap().lock().unwrap();
            g.packs_rows.get(sel as usize).cloned()
        };
        let Some(pack) = pack_opt else {
            return;
        };
        let removed = {
            let g = APP.get().unwrap().lock().unwrap();
            let count = g.host.engine.purge_pack_learning(&pack.slug);
            g.host.paths.bump_reload_stamp();
            count
        };
        populate_learning(hwnd);
        if let Ok(lbl) = ctrl_hwnd(hwnd, IDC_LBL_PROF_STATUS) {
            set_text(
                lbl,
                &format!("「{}」由来の学習候補 {removed} 件を削除しました。", pack.title),
            );
        }
    }

    unsafe fn handle_add_user_dict(hwnd: HWND) {
        let (Ok(er), Ok(es), Ok(en)) = (
            ctrl_hwnd(hwnd, IDC_DICT_READING),
            ctrl_hwnd(hwnd, IDC_DICT_SURFACE),
            ctrl_hwnd(hwnd, IDC_DICT_NOTE),
        ) else {
            return;
        };
        let r = get_text(er);
        let s = get_text(es);
        let n = get_text(en);
        if r.is_empty() || s.is_empty() || r.starts_with("読み (") || s.starts_with("表記 (") {
            return;
        }
        let note_opt = (!n.is_empty() && !n.starts_with("コメント (")).then_some(n.as_str());
        {
            let g = APP.get().unwrap().lock().unwrap();
            let _ = g.host.engine.add_user_dict_entry(&r, &s, note_opt);
            g.host.paths.bump_reload_stamp();
        }
        set_text(er, "");
        set_text(es, "");
        set_text(en, "");
        populate_user_dict(hwnd);
    }

    unsafe fn handle_del_user_dict(hwnd: HWND) {
        let Ok(lb) = ctrl_hwnd(hwnd, IDC_DICT_LIST) else {
            return;
        };
        let sel = SendMessageW(lb, LB_GETCURSEL, WPARAM(0), LPARAM(0)).0;
        if sel < 0 {
            return;
        }
        let pair = {
            let g = APP.get().unwrap().lock().unwrap();
            g.dict_rows.get(sel as usize).cloned()
        };
        if let Some((reading, surface)) = pair {
            let g = APP.get().unwrap().lock().unwrap();
            let _ = g.host.engine.remove_user_dict_entry(&reading, &surface);
            g.host.paths.bump_reload_stamp();
        }
        populate_user_dict(hwnd);
    }

    unsafe fn handle_import_clipboard_tsv(hwnd: HWND) {
        if OpenClipboard(hwnd).is_err() {
            return;
        }
        let mut tsv_text = String::new();
        if let Ok(handle) = GetClipboardData(CF_UNICODETEXT.0 as u32) {
            let ptr = GlobalLock(windows::Win32::Foundation::HGLOBAL(handle.0)) as *const u16;
            if !ptr.is_null() {
                let mut len = 0usize;
                while *ptr.add(len) != 0 {
                    len += 1;
                }
                tsv_text = String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len));
                let _ = GlobalUnlock(windows::Win32::Foundation::HGLOBAL(handle.0));
            }
        }
        let _ = CloseClipboard();

        if tsv_text.trim().is_empty() {
            let title = to_wide_nul("YAIME ユーザー辞書");
            let msg = to_wide_nul("クリップボードに TSV テキスト（読み<TAB>表記）が見つかりません。");
            MessageBoxW(hwnd, PCWSTR(msg.as_ptr()), PCWSTR(title.as_ptr()), MB_OK | MB_ICONINFORMATION);
            return;
        }
        let imported = {
            let g = APP.get().unwrap().lock().unwrap();
            let n = g.host.engine.import_user_dict_tsv(&tsv_text);
            if n > 0 {
                g.host.paths.bump_reload_stamp();
            }
            n
        };
        populate_user_dict(hwnd);
        let title = to_wide_nul("YAIME ユーザー辞書");
        let msg = to_wide_nul(&format!("クリップボードから {imported} 件を取り込みました。"));
        MessageBoxW(hwnd, PCWSTR(msg.as_ptr()), PCWSTR(title.as_ptr()), MB_OK | MB_ICONINFORMATION);
    }

    unsafe fn handle_del_learning(hwnd: HWND) {
        let Ok(lb) = ctrl_hwnd(hwnd, IDC_LEARN_LIST) else {
            return;
        };
        let sel = SendMessageW(lb, LB_GETCURSEL, WPARAM(0), LPARAM(0)).0;
        if sel < 0 {
            return;
        }
        let pair = {
            let g = APP.get().unwrap().lock().unwrap();
            g.learn_rows.get(sel as usize).cloned()
        };
        if let Some((reading, surface)) = pair {
            let g = APP.get().unwrap().lock().unwrap();
            let _ = g.host.engine.remove_learning_entry(&reading, &surface);
            g.host.paths.bump_reload_stamp();
        }
        populate_learning(hwnd);
    }

    unsafe fn handle_clear_learning(hwnd: HWND) {
        let title = to_wide_nul("学習履歴のリセット");
        let msg = to_wide_nul("学習履歴をすべて削除してもよろしいですか？（ユーザー辞書は保持されます）");
        if MessageBoxW(hwnd, PCWSTR(msg.as_ptr()), PCWSTR(title.as_ptr()), MB_YESNO | MB_ICONINFORMATION) != IDYES {
            return;
        }
        {
            let g = APP.get().unwrap().lock().unwrap();
            let _ = g.host.engine.clear_learning();
            g.host.paths.bump_reload_stamp();
        }
        populate_learning(hwnd);
    }

    unsafe fn handle_clear_phrases(hwnd: HWND) {
        let title = to_wide_nul("ゴースト補完履歴の削除");
        let msg = to_wide_nul("端末内に学習したゴースト補完フレーズをすべて削除してもよろしいですか？");
        if MessageBoxW(hwnd, PCWSTR(msg.as_ptr()), PCWSTR(title.as_ptr()), MB_YESNO | MB_ICONINFORMATION) != IDYES {
            return;
        }
        {
            let g = APP.get().unwrap().lock().unwrap();
            let _ = g.host.engine.clear_phrases();
            g.host.paths.bump_reload_stamp();
        }
        populate_learning(hwnd);
    }

    fn spawn_ota_sync(hwnd: HWND, force: bool) {
        let (host, raw_hwnd) = {
            let mut g = APP.get().unwrap().lock().unwrap();
            if g.sync_in_flight {
                return;
            }
            g.sync_in_flight = true;
            (Arc::clone(&g.host), hwnd.0 as isize)
        };
        if force {
            if let Ok(lbl) = unsafe { ctrl_hwnd(hwnd, IDC_UPD_PROGRESS) } {
                unsafe { set_text(lbl, "署名付きマニフェスト・辞書・AI モデルを確認しています...") };
            }
        }
        std::thread::spawn(move || {
            let fetcher = WinHttpFetcher;
            let res = sync_dictionary_and_model(
                &fetcher,
                &host.paths,
                Some(&host.engine),
                DEFAULT_DICT_MANIFEST_URL,
                EMBEDDED_DICT_PUBLIC_KEY_B64,
                force,
            )
            .map(|o| o.summary)
            .map_err(|e| e.to_string());
            let boxed = Box::new(AsyncMsg(res));
            unsafe {
                let _ = PostMessageW(
                    HWND(raw_hwnd as *mut c_void),
                    WM_OTA_RESULT,
                    WPARAM(usize::from(force)),
                    LPARAM(Box::into_raw(boxed) as isize),
                );
            }
        });
    }

    fn spawn_app_update_check(hwnd: HWND) {
        if let Ok(lbl) = unsafe { ctrl_hwnd(hwnd, IDC_UPD_PROGRESS) } {
            unsafe { set_text(lbl, "最新の Windows リリースを確認しています...") };
        }
        let paths = APP.get().unwrap().lock().unwrap().host.paths.clone();
        let raw_hwnd = hwnd.0 as isize;
        std::thread::spawn(move || {
            let fetcher = WinHttpFetcher;
            let res = check_windows_app_update(
                &fetcher,
                &paths,
                DEFAULT_WIN_UPDATE_URL,
                APP_VERSION,
                APP_BUILD,
            )
            .map_err(|e| e.to_string());
            let boxed = Box::new(AsyncMsg(res));
            let ptr = Box::into_raw(boxed);
            unsafe {
                if PostMessageW(
                    HWND(raw_hwnd as *mut c_void),
                    WM_APPUPDATE_RESULT,
                    WPARAM(0),
                    LPARAM(ptr as isize),
                )
                .is_err()
                {
                    let _ = Box::from_raw(ptr);
                }
            }
        });
    }

    fn spawn_app_update_install(hwnd: HWND, info: AppUpdateCheckResult) {
        if let Ok(lbl) = unsafe { ctrl_hwnd(hwnd, IDC_UPD_PROGRESS) } {
            unsafe { set_text(lbl, &format!("v{} をダウンロード・検証しています...", info.latest_version)) };
        }
        let paths = APP.get().unwrap().lock().unwrap().host.paths.clone();
        let raw_hwnd = hwnd.0 as isize;
        std::thread::spawn(move || {
            let result = (|| -> Result<(), String> {
                let fetcher = WinHttpFetcher;
                let dest_dir = paths.data_dir.join("updates");
                let verified = download_verified_installer(
                    &fetcher,
                    &info.download_url,
                    DEFAULT_ALLOWED_HOST,
                    &info.sha256,
                    info.bytes,
                    &dest_dir,
                )
                .map_err(|e| e.to_string())?;

                // Hold `verified` (FILE_SHARE_READ lock) alive until elevated setup exits.
                let verb = to_wide_nul("runas");
                let file = to_wide_nul(&verified.path.display().to_string());
                let params = to_wide_nul("/S /UPDATE");
                let mut sei = SHELLEXECUTEINFOW {
                    cbSize: std::mem::size_of::<SHELLEXECUTEINFOW>() as u32,
                    fMask: SEE_MASK_NOCLOSEPROCESS,
                    hwnd: HWND(raw_hwnd as *mut c_void),
                    lpVerb: PCWSTR(verb.as_ptr()),
                    lpFile: PCWSTR(file.as_ptr()),
                    lpParameters: PCWSTR(params.as_ptr()),
                    nShow: SW_SHOW.0,
                    ..Default::default()
                };
                unsafe {
                    ShellExecuteExW(&mut sei).map_err(|e| format!("UAC / 起動キャンセルまたは失敗: {e}"))?;
                    if sei.hProcess.is_invalid() || sei.hProcess.0.is_null() {
                        return Err("インストーラプロセスの取得に失敗しました".to_string());
                    }
                    let wait = WaitForSingleObject(sei.hProcess, INFINITE);
                    let mut exit_code: u32 = 1;
                    let _ = GetExitCodeProcess(sei.hProcess, &mut exit_code);
                    let _ = CloseHandle(sei.hProcess);
                    if wait != WAIT_OBJECT_0 || exit_code != 0 {
                        return Err(format!("インストーラが異常終了しました (code={exit_code})"));
                    }
                }
                drop(verified);
                Ok(())
            })();

            let boxed = Box::new(AsyncMsg(result.map(|_| info.latest_version)));
            let ptr = Box::into_raw(boxed);
            unsafe {
                if PostMessageW(
                    HWND(raw_hwnd as *mut c_void),
                    WM_APPUPDATE_INSTALL_DONE,
                    WPARAM(0),
                    LPARAM(ptr as isize),
                )
                .is_err()
                {
                    let _ = Box::from_raw(ptr);
                }
            }
        });
    }

    unsafe fn show_tray_menu(hwnd: HWND) {
        let Ok(menu) = CreatePopupMenu() else {
            return;
        };
        let items = [
            (IDM_TRAY_OPEN, "設定・辞書管理を開く..."),
            (IDM_TRAY_SYNC_DICT, "辞書・AIモデルを今すぐ更新"),
            (IDM_TRAY_CHECK_APP, "アプリのアップデートを確認"),
            (IDM_TRAY_OPEN_DIR, "データフォルダを開く"),
        ];
        for (id, text) in items {
            let w = to_wide_nul(text);
            let _ = AppendMenuW(menu, MF_STRING, id, PCWSTR(w.as_ptr()));
        }
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
        let exit_w = to_wide_nul("YAIME 常駐マネージャを終了");
        let _ = AppendMenuW(menu, MF_STRING, IDM_TRAY_EXIT, PCWSTR(exit_w.as_ptr()));

        let mut pt = POINT::default();
        let _ = GetCursorPos(&mut pt);
        let _ = SetForegroundWindow(hwnd);
        let _ = TrackPopupMenu(menu, TPM_BOTTOMALIGN | TPM_LEFTALIGN, pt.x, pt.y, 0, hwnd, None);
        let _ = DestroyMenu(menu);
    }

    unsafe fn open_url_or_dir(hwnd: HWND, target: &str) {
        let op = to_wide_nul("open");
        let t = to_wide_nul(target);
        ShellExecuteW(hwnd, PCWSTR(op.as_ptr()), PCWSTR(t.as_ptr()), PCWSTR::null(), PCWSTR::null(), SW_SHOW);
    }

    unsafe fn open_verified_update_url(hwnd: HWND, raw_url: &str) {
        let safe_target = if super::is_allowed_update_url(raw_url) {
            raw_url
        } else {
            MANUAL_WINDOWS_DOWNLOAD_URL
        };
        open_url_or_dir(hwnd, safe_target);
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_CREATE => {
                build_ui(hwnd);
                LRESULT(0)
            }
            WM_CTLCOLORSTATIC | WM_CTLCOLORBTN => {
                if let Some(app) = APP.get() {
                    if let Ok(g) = app.lock() {
                        return LRESULT(g.bg_brush);
                    }
                }
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            WM_NOTIFY => {
                let hdr = &*(lparam.0 as *const NMHDR);
                if hdr.idFrom == IDC_TAB && hdr.code == TCN_SELCHANGE {
                    let tab = HWND(APP.get().unwrap().lock().unwrap().tab_hwnd as *mut c_void);
                    let idx = SendMessageW(tab, TCM_GETCURSEL, WPARAM(0), LPARAM(0)).0.max(0) as usize;
                    switch_tab(hwnd, idx);
                }
                LRESULT(0)
            }
            WM_COMMAND => {
                let id = wparam.0 & 0xFFFF;
                match id {
                    IDC_BTN_SAVE_CFG => save_config(hwnd),
                    IDC_BTN_SAVE_PROF => save_profile(hwnd),
                    IDC_CHK_PACKS_ENABLED => handle_packs_enabled_toggle(hwnd),
                    IDC_BTN_PACK_TOGGLE => handle_pack_row_toggle(hwnd),
                    IDC_BTN_PACK_PURGE => handle_pack_purge_learning(hwnd),
                    IDC_BTN_DICT_ADD => handle_add_user_dict(hwnd),
                    IDC_BTN_DICT_DEL => handle_del_user_dict(hwnd),
                    IDC_BTN_DICT_CLIP_TSV => handle_import_clipboard_tsv(hwnd),
                    IDC_BTN_LEARN_DEL => handle_del_learning(hwnd),
                    IDC_BTN_LEARN_CLEAR => handle_clear_learning(hwnd),
                    IDC_BTN_PHRASE_CLEAR => handle_clear_phrases(hwnd),
                    IDC_BTN_SYNC_NOW | IDM_TRAY_SYNC_DICT => spawn_ota_sync(hwnd, true),
                    IDC_BTN_APP_UPDATE | IDM_TRAY_CHECK_APP => spawn_app_update_check(hwnd),
                    IDC_BTN_OPEN_DIR | IDM_TRAY_OPEN_DIR => {
                        let dir = APP.get().unwrap().lock().unwrap().host.paths.data_dir.display().to_string();
                        open_url_or_dir(hwnd, &dir);
                    }
                    IDM_TRAY_OPEN => {
                        let _ = ShowWindow(hwnd, SW_RESTORE);
                        let _ = SetForegroundWindow(hwnd);
                        populate_status_info(hwnd);
                    }
                    IDM_TRAY_EXIT => {
                        let _ = DestroyWindow(hwnd);
                    }
                    _ => {}
                }
                LRESULT(0)
            }
            WM_TRAYICON => {
                let event = (lparam.0 & 0xFFFF) as u32;
                if event == WM_LBUTTONDBLCLK {
                    let _ = ShowWindow(hwnd, SW_RESTORE);
                    let _ = SetForegroundWindow(hwnd);
                } else if event == WM_RBUTTONUP {
                    show_tray_menu(hwnd);
                }
                LRESULT(0)
            }
            WM_TIMER => {
                if wparam.0 == TIMER_BG_OTA {
                    // Reschedule every 12 hours after the initial startup check
                    let _ = SetTimer(hwnd, TIMER_BG_OTA, 12 * 3600 * 1000, None);
                    spawn_ota_sync(hwnd, false);
                }
                LRESULT(0)
            }
            WM_OTA_RESULT => {
                let boxed = Box::from_raw(lparam.0 as *mut AsyncMsg<String>);
                let show_dialog = wparam.0 != 0;
                APP.get().unwrap().lock().unwrap().sync_in_flight = false;
                let msg_text = match boxed.0 {
                    Ok(summary) => {
                        populate_profile_and_packs(hwnd);
                        populate_status_info(hwnd);
                        summary
                    }
                    Err(err) => format!("更新エラー: {err}"),
                };
                if let Ok(lbl) = ctrl_hwnd(hwnd, IDC_UPD_PROGRESS) {
                    set_text(lbl, &msg_text);
                }
                if show_dialog && !APP.get().unwrap().lock().unwrap().start_minimized {
                    let t = to_wide_nul("YAIME 辞書・AI更新");
                    let m = to_wide_nul(&msg_text);
                    MessageBoxW(hwnd, PCWSTR(m.as_ptr()), PCWSTR(t.as_ptr()), MB_OK | MB_ICONINFORMATION);
                }
                LRESULT(0)
            }
            WM_APPUPDATE_RESULT => {
                let boxed = Box::from_raw(lparam.0 as *mut AsyncMsg<AppUpdateCheckResult>);
                match boxed.0 {
                    Ok(info) if info.update_available => {
                        let text = format!(
                            "新しい YAIME v{} が公開されています（現在 v{}）。\n署名・ハッシュを検証した上で今すぐアップデートしますか？（UAC 確認が 1 回表示されます）",
                            info.latest_version, info.current_version
                        );
                        if let Ok(lbl) = ctrl_hwnd(hwnd, IDC_UPD_PROGRESS) {
                            set_text(lbl, &format!("新バージョン v{} が利用可能です。", info.latest_version));
                        }
                        let t = to_wide_nul("YAIME アップデート");
                        let m = to_wide_nul(&text);
                        if MessageBoxW(hwnd, PCWSTR(m.as_ptr()), PCWSTR(t.as_ptr()), MB_YESNO | MB_ICONINFORMATION) == IDYES {
                            spawn_app_update_install(hwnd, info);
                        }
                    }
                    Ok(info) => {
                        let msg_text = format!("最新の YAIME v{} を使用中です。", info.current_version);
                        if let Ok(lbl) = ctrl_hwnd(hwnd, IDC_UPD_PROGRESS) {
                            set_text(lbl, &msg_text);
                        }
                        let t = to_wide_nul("YAIME アップデート");
                        let m = to_wide_nul(&msg_text);
                        MessageBoxW(hwnd, PCWSTR(m.as_ptr()), PCWSTR(t.as_ptr()), MB_OK | MB_ICONINFORMATION);
                    }
                    Err(err) => {
                        let msg_text = format!(
                            "署名付きアップデート確認に失敗しました: {err}\n手動ダウンロードページを開きますか？"
                        );
                        if let Ok(lbl) = ctrl_hwnd(hwnd, IDC_UPD_PROGRESS) {
                            set_text(lbl, &format!("確認失敗: {err}"));
                        }
                        let t = to_wide_nul("YAIME アップデート");
                        let m = to_wide_nul(&msg_text);
                        if MessageBoxW(hwnd, PCWSTR(m.as_ptr()), PCWSTR(t.as_ptr()), MB_YESNO | MB_ICONERROR) == IDYES {
                            open_verified_update_url(hwnd, MANUAL_WINDOWS_DOWNLOAD_URL);
                        }
                    }
                }
                LRESULT(0)
            }
            WM_APPUPDATE_INSTALL_DONE => {
                let boxed = Box::from_raw(lparam.0 as *mut AsyncMsg<String>);
                match boxed.0 {
                    Ok(ver) => {
                        if let Ok(lbl) = ctrl_hwnd(hwnd, IDC_UPD_PROGRESS) {
                            set_text(lbl, &format!("v{ver} へ更新しました。設定マネージャを再起動します..."));
                        }
                        if let Some(exe_path) = current_exe_path() {
                            let my_pid = GetCurrentProcessId();
                            let _ = std::process::Command::new(exe_path)
                                .arg("--tray")
                                .arg("--wait-pid")
                                .arg(my_pid.to_string())
                                .spawn();
                        }
                        let t = to_wide_nul("YAIME アップデート完了");
                        let m = to_wide_nul(&format!(
                            "YAIME v{ver} への更新が完了しました。\n起動中の各アプリは再起動後から新バージョンになります（サインアウトは不要です）。"
                        ));
                        MessageBoxW(hwnd, PCWSTR(m.as_ptr()), PCWSTR(t.as_ptr()), MB_OK | MB_ICONINFORMATION);
                        let _ = DestroyWindow(hwnd);
                    }
                    Err(err) => {
                        let msg_text = format!(
                            "自動アップデートに失敗しました: {err}\n手動ダウンロードページを開きますか？"
                        );
                        if let Ok(lbl) = ctrl_hwnd(hwnd, IDC_UPD_PROGRESS) {
                            set_text(lbl, &format!("更新失敗: {err}"));
                        }
                        let t = to_wide_nul("YAIME アップデート");
                        let m = to_wide_nul(&msg_text);
                        if MessageBoxW(hwnd, PCWSTR(m.as_ptr()), PCWSTR(t.as_ptr()), MB_YESNO | MB_ICONERROR) == IDYES {
                            open_verified_update_url(hwnd, MANUAL_WINDOWS_DOWNLOAD_URL);
                        }
                    }
                }
                LRESULT(0)
            }
            WM_CLOSE => {
                let _ = ShowWindow(hwnd, SW_HIDE);
                LRESULT(0)
            }
            WM_DESTROY => {
                let nid = NOTIFYICONDATAW {
                    cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
                    hWnd: hwnd,
                    uID: 1,
                    ..Default::default()
                };
                let _ = Shell_NotifyIconW(NIM_DELETE, &nid);
                PostQuitMessage(0);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }
}

/// Restricts external browser launches from update manifests strictly to `https://yaime.caprer.co.jp/`.
pub(crate) fn is_allowed_update_url(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.starts_with("https://yaime.caprer.co.jp/")
        && !trimmed.contains("..")
        && !trimmed.contains('\\')
}

fn main_entry() {
    #[cfg(windows)]
    app::run();
    #[cfg(not(windows))]
    println!("yaime-settings is a Windows desktop application.");
}

fn main() {
    main_entry();
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_settings_crate_compiles() {
        let _ = super::main_entry as fn();
    }

    #[test]
    fn test_is_allowed_update_url_blocks_unsafe_schemes_and_hosts() {
        assert!(super::is_allowed_update_url("https://yaime.caprer.co.jp/windows/"));
        assert!(super::is_allowed_update_url("https://yaime.caprer.co.jp/downloads/windows/YAIME-0.7.0-1-x64-setup.exe"));
        assert!(!super::is_allowed_update_url("http://yaime.caprer.co.jp/windows/"));
        assert!(!super::is_allowed_update_url("https://evil.example/setup.exe"));
        assert!(!super::is_allowed_update_url("file:///C:/Windows/System32/cmd.exe"));
        assert!(!super::is_allowed_update_url("\\\\attacker\\share\\evil.exe"));
        assert!(!super::is_allowed_update_url("ms-msdt:/id"));
        assert!(!super::is_allowed_update_url("https://yaime.caprer.co.jp/../evil"));
    }
}
