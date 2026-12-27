#![cfg(windows)]

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;
use windows::core::{Interface, GUID, HRESULT, PCSTR, PCWSTR};
use windows::Win32::Foundation::{
    CLASS_E_CLASSNOTAVAILABLE, E_INVALIDARG, E_POINTER, FALSE, HINSTANCE, HWND, LPARAM, LRESULT,
    S_FALSE, S_OK, TRUE, WPARAM,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoUninitialize, IClassFactory, CLSCTX_INPROC_SERVER,
    COINIT_APARTMENTTHREADED,
};
use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};
use windows::Win32::UI::TextServices::{
    CLSID_TF_InputProcessorProfiles, CLSID_TF_ThreadMgr, GUID_COMPARTMENT_KEYBOARD_OPENCLOSE,
    ITfCompartmentMgr, ITfCompositionSink, ITfContext, ITfDisplayAttributeInfo,
    ITfDisplayAttributeProvider, ITfInputProcessorProfiles, ITfKeyEventSink,
    ITfTextInputProcessorEx, ITfThreadMgr, TF_DISPLAYATTRIBUTE,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, PeekMessageW,
    RegisterClassExW, SendMessageW, TranslateMessage, MSG, PM_REMOVE, WINDOW_EX_STYLE,
    WINDOW_STYLE, WM_CHAR, WM_KEYDOWN, WNDCLASSEXW, WS_CHILD, WS_OVERLAPPEDWINDOW,
};
use yaime_tsf::{
    CLSID_YAIME_TIP_BYTES, GUID_YAIME_PRESERVED_ALT_GRAVE_BYTES,
    GUID_YAIME_PRESERVED_CTRL_SPACE_BYTES, GUID_YAIME_PROFILE_BYTES,
};

const CLSID_YAIME_TIP: GUID = GUID::from_u128(CLSID_YAIME_TIP_BYTES);
const GUID_YAIME_PROFILE: GUID = GUID::from_u128(GUID_YAIME_PROFILE_BYTES);
const GUID_PRESERVED_ALT_GRAVE: GUID = GUID::from_u128(GUID_YAIME_PRESERVED_ALT_GRAVE_BYTES);
const GUID_PRESERVED_CTRL_SPACE: GUID = GUID::from_u128(GUID_YAIME_PRESERVED_CTRL_SPACE_BYTES);
const LANGID_JA: u16 = 0x0411;
const POISON_PTR: usize = 0xDEAD_BEEF_DEAD_BEEF;

type DllGetClassObjectFn =
    unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT;
type DllCanUnloadNowFn = unsafe extern "system" fn() -> HRESULT;

fn to_wide_nul(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn resolve_tsf_dll_path() -> Option<PathBuf> {
    if let Some(raw) = std::env::var_os("YAIME_TSF_DLL_PATH") {
        let p = PathBuf::from(raw);
        assert!(
            p.is_file(),
            "YAIME_TSF_DLL_PATH is set but file does not exist: {}",
            p.display()
        );
        return Some(p);
    }
    let exe = std::env::current_exe().ok()?;
    let mut dir = exe.parent()?;
    for _ in 0..4 {
        for cand in [
            dir.join("yaime_tsf.dll"),
            dir.join("release").join("yaime_tsf.dll"),
            dir.join("x86_64-pc-windows-msvc")
                .join("release")
                .join("yaime_tsf.dll"),
        ] {
            if cand.is_file() {
                return Some(cand);
            }
        }
        dir = dir.parent()?;
    }
    None
}

fn load_tsf_exports(path: &Path) -> (DllGetClassObjectFn, DllCanUnloadNowFn) {
    let path_w = to_wide_nul(&path.to_string_lossy());
    // Intentionally never FreeLibrary: DllCanUnloadNow always returns S_FALSE.
    let hmod = unsafe { LoadLibraryW(PCWSTR(path_w.as_ptr())) }
        .unwrap_or_else(|e| panic!("LoadLibraryW({}) failed: {e}", path.display()));
    let get_class_obj = unsafe { GetProcAddress(hmod, PCSTR(c"DllGetClassObject".as_ptr().cast())) }
        .expect("missing export DllGetClassObject");
    let can_unload = unsafe { GetProcAddress(hmod, PCSTR(c"DllCanUnloadNow".as_ptr().cast())) }
        .expect("missing export DllCanUnloadNow");
    let get_class_obj: DllGetClassObjectFn = unsafe { std::mem::transmute(get_class_obj) };
    let can_unload: DllCanUnloadNowFn = unsafe { std::mem::transmute(can_unload) };
    (get_class_obj, can_unload)
}

fn create_class_factory(get_class_obj: DllGetClassObjectFn) -> IClassFactory {
    let mut raw: *mut c_void = std::ptr::null_mut();
    let hr = unsafe { get_class_obj(&CLSID_YAIME_TIP, &IClassFactory::IID, &mut raw) };
    assert_eq!(hr, S_OK, "DllGetClassObject failed: {hr:?}");
    assert!(!raw.is_null(), "DllGetClassObject returned null factory");
    unsafe { IClassFactory::from_raw(raw) }
}

fn create_instance<T: Interface>(factory: &IClassFactory) -> T {
    unsafe { factory.CreateInstance(None) }
        .unwrap_or_else(|e| panic!("IClassFactory::CreateInstance failed: {e}"))
}

fn run_sta_with_watchdog(timeout_secs: u64, name: &'static str, f: impl FnOnce() + Send + 'static) {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        unsafe { CoUninitialize() };
        let _ = tx.send(res);
    });
    match rx.recv_timeout(Duration::from_secs(timeout_secs)) {
        Ok(Ok(())) => {}
        Ok(Err(payload)) => std::panic::resume_unwind(payload),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("{name} timed out after {timeout_secs}s (possible deadlock or S_FALSE infinite loop)");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            panic!("{name} STA worker terminated unexpectedly");
        }
    }
}

fn pump_messages(max_msgs: usize) {
    unsafe {
        let mut msg = MSG::default();
        for _ in 0..max_msgs {
            if !PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                break;
            }
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

unsafe extern "system" fn dummy_host_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    DefWindowProcW(hwnd, msg, wparam, lparam)
}

#[test]
fn test_com_class_factory_and_poisoned_display_attr_enum() {
    let Some(dll_path) = resolve_tsf_dll_path() else {
        eprintln!("SKIP: yaime_tsf.dll not found and YAIME_TSF_DLL_PATH is unset");
        return;
    };
    run_sta_with_watchdog(15, "test_com_class_factory_and_poisoned_display_attr_enum", move || {
        let (get_class_obj, can_unload) = load_tsf_exports(&dll_path);
        assert_eq!(unsafe { can_unload() }, S_FALSE);

        // Wrong CLSID must return CLASS_E_CLASSNOTAVAILABLE.
        let wrong_clsid = GUID::from_u128(0x11111111_2222_3333_4444_555555555555);
        let mut raw_wrong: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { get_class_obj(&wrong_clsid, &IClassFactory::IID, &mut raw_wrong) },
            CLASS_E_CLASSNOTAVAILABLE
        );
        assert!(raw_wrong.is_null());

        let factory = create_class_factory(get_class_obj);
        let provider: ITfDisplayAttributeProvider = create_instance(&factory);
        let enum_attr = unsafe { provider.EnumDisplayAttributeInfo() }
            .expect("EnumDisplayAttributeInfo failed");

        // Call raw Next() vtable with poisoned uninitialized [out] slot to catch `*ptr = Some(...)` Drop UB.
        let next_fn = Interface::vtable(&enum_attr).Next;
        let enum_raw = Interface::as_raw(&enum_attr);
        let mut count = 0usize;
        for _ in 0..8 {
            let mut raw_slot: usize = POISON_PTR;
            let mut fetched = u32::MAX;
            let hr = unsafe {
                next_fn(
                    enum_raw,
                    1,
                    (&mut raw_slot as *mut usize).cast::<*mut c_void>(),
                    &mut fetched,
                )
            };
            if hr == S_FALSE {
                assert_eq!(fetched, 0, "S_FALSE must report fetched == 0");
                assert_eq!(
                    raw_slot, 0,
                    "unfilled [out] slot must be zeroed instead of left poisoned"
                );
                break;
            }
            assert_eq!(hr, S_OK, "unexpected HRESULT from Next(): {hr:?}");
            assert_eq!(fetched, 1);
            assert_ne!(raw_slot, 0);
            assert_ne!(raw_slot, POISON_PTR);
            let info = unsafe { ITfDisplayAttributeInfo::from_raw(raw_slot as *mut c_void) };
            let _guid = unsafe { info.GetGUID() }.expect("GetGUID failed");
            let desc = unsafe { info.GetDescription() }.expect("GetDescription failed");
            assert!(!desc.is_empty(), "display attribute description must be non-empty");

            // Poison TF_DISPLAYATTRIBUTE destination buffer before GetAttributeInfo.
            let mut attr_buf = std::mem::MaybeUninit::<TF_DISPLAYATTRIBUTE>::uninit();
            unsafe {
                std::ptr::write_bytes(attr_buf.as_mut_ptr(), 0xAA, 1);
                info.GetAttributeInfo(attr_buf.as_mut_ptr())
                    .expect("GetAttributeInfo failed");
                let _attr = attr_buf.assume_init();
            }
            count += 1;
        }
        assert_eq!(count, 3, "expected exactly 3 YAIME display attributes");

        // Verify Reset / Clone / Skip / invalid argument handling.
        unsafe { enum_attr.Reset() }.expect("Reset failed");
        unsafe { enum_attr.Skip(1) }.expect("Skip(1) failed");
        let cloned = unsafe { enum_attr.Clone() }.expect("Clone failed");
        unsafe { cloned.Skip(2) }.expect("cloned Skip(2) should reach end with S_FALSE? or S_OK");
        let mut after_clone = 0u32;
        let mut slot: usize = POISON_PTR;
        let hr_end = unsafe {
            (Interface::vtable(&cloned).Next)(
                Interface::as_raw(&cloned),
                1,
                (&mut slot as *mut usize).cast::<*mut c_void>(),
                &mut after_clone,
            )
        };
        assert_eq!(hr_end, S_FALSE);
        assert_eq!(after_clone, 0);
        assert_eq!(slot, 0);

        let hr_skip_past =
            unsafe { (Interface::vtable(&enum_attr).Skip)(enum_raw, 5) };
        assert_eq!(hr_skip_past, S_FALSE);

        let mut dummy_fetched = 0u32;
        let hr_null_out = unsafe { next_fn(enum_raw, 2, std::ptr::null_mut(), &mut dummy_fetched) };
        assert_eq!(hr_null_out, E_POINTER);

        let mut two_slots = [0usize; 2];
        let hr_null_fetched = unsafe {
            next_fn(
                enum_raw,
                2,
                two_slots.as_mut_ptr().cast::<*mut c_void>(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(hr_null_fetched, E_INVALIDARG);

        drop(cloned);
        drop(enum_attr);
        drop(provider);
        drop(factory);
        assert_eq!(unsafe { can_unload() }, S_FALSE);
    });
}

#[test]
fn test_real_tsf_lifecycle_keys_and_compartment_reentrancy() {
    let Some(dll_path) = resolve_tsf_dll_path() else {
        eprintln!("SKIP: yaime_tsf.dll not found and YAIME_TSF_DLL_PATH is unset");
        return;
    };
    run_sta_with_watchdog(20, "test_real_tsf_lifecycle_keys_and_compartment_reentrancy", move || {
        let (get_class_obj, can_unload) = load_tsf_exports(&dll_path);
        let factory = create_class_factory(get_class_obj);
        let tip: ITfTextInputProcessorEx = create_instance(&factory);
        let key_sink: ITfKeyEventSink = tip.cast().expect("QI ITfKeyEventSink failed");
        let comp_sink: ITfCompositionSink = tip.cast().expect("QI ITfCompositionSink failed");

        let tm: ITfThreadMgr =
            unsafe { CoCreateInstance(&CLSID_TF_ThreadMgr, None, CLSCTX_INPROC_SERVER) }
                .expect("CoCreateInstance(CLSID_TF_ThreadMgr) failed");
        let tid = unsafe { tm.Activate() }.expect("ITfThreadMgr::Activate failed");
        unsafe { tip.ActivateEx(&tm, tid, 0) }.expect("tip.ActivateEx failed");

        let doc = unsafe { tm.CreateDocumentMgr() }.expect("CreateDocumentMgr failed");
        let mut ctx_opt: Option<ITfContext> = None;
        let mut ec = 0u32;
        unsafe {
            doc.CreateContext(
                tid,
                0,
                None::<&windows::core::IUnknown>,
                &mut ctx_opt,
                &mut ec,
            )
        }
        .expect("CreateContext failed");
        let ctx = ctx_opt.expect("CreateContext returned None");
        unsafe { doc.Push(&ctx) }.expect("doc.Push failed");
        unsafe { tm.SetFocus(&doc) }.expect("tm.SetFocus failed");

        unsafe { key_sink.OnSetFocus(TRUE) }.expect("key_sink.OnSetFocus(TRUE) failed");

        // Trigger VK_KANJI twice (exercises direct-EN toggle -> compartment SetValue -> synchronous OnChange).
        for vk in [0x19usize, 0x19, 0x41, 0x49, 0x20, 0x0D, 0x1B] {
            let _eaten = unsafe { key_sink.OnTestKeyDown(&ctx, WPARAM(vk), LPARAM(0)) }
                .expect("OnTestKeyDown failed");
            let _ = unsafe { key_sink.OnKeyDown(&ctx, WPARAM(vk), LPARAM(0)) };
        }

        // Exercise external compartment updates.
        if let Ok(comp_mgr) = tm.cast::<ITfCompartmentMgr>() {
            if let Ok(comp) =
                unsafe { comp_mgr.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_OPENCLOSE) }
            {
                let _ = unsafe { comp.SetValue(tid, &windows::core::VARIANT::from(0i32)) };
                let _ = unsafe { comp.SetValue(tid, &windows::core::VARIANT::from(1i32)) };

                // Exercise real OnPreservedKey handling for Alt+` and Ctrl+Space.
                assert_eq!(
                    unsafe { key_sink.OnPreservedKey(&ctx, std::ptr::null()) }
                        .expect("OnPreservedKey(null) failed"),
                    FALSE
                );
                let unknown_guid = GUID::from_u128(0x22222222_3333_4444_5555_666666666666);
                assert_eq!(
                    unsafe { key_sink.OnPreservedKey(&ctx, &unknown_guid) }
                        .expect("OnPreservedKey(unknown) failed"),
                    FALSE
                );

                for (label, guid) in [
                    ("Alt+`", GUID_PRESERVED_ALT_GRAVE),
                    ("Ctrl+Space", GUID_PRESERVED_CTRL_SPACE),
                ] {
                    assert_eq!(
                        unsafe { key_sink.OnPreservedKey(&ctx, &guid) }
                            .unwrap_or_else(|e| panic!("OnPreservedKey({label} off) failed: {e}")),
                        TRUE
                    );
                    let val_off = unsafe { comp.GetValue() }.expect("GetValue(off) failed");
                    assert_eq!(
                        i32::try_from(&val_off).unwrap_or(-1),
                        0,
                        "{label} first press should switch OPENCLOSE to 0 (direct English)"
                    );
                    assert_eq!(
                        unsafe { key_sink.OnPreservedKey(&ctx, &guid) }
                            .unwrap_or_else(|e| panic!("OnPreservedKey({label} on) failed: {e}")),
                        TRUE
                    );
                    let val_on = unsafe { comp.GetValue() }.expect("GetValue(on) failed");
                    assert_eq!(
                        i32::try_from(&val_on).unwrap_or(-1),
                        1,
                        "{label} second press should switch OPENCLOSE back to 1 (auto Japanese)"
                    );
                }
            }
        }

        pump_messages(32);
        let _ = unsafe { comp_sink.OnCompositionTerminated(0, None) };
        let _ = unsafe { key_sink.OnSetFocus(FALSE) };
        let _ = unsafe { tip.Deactivate() };
        let _ = unsafe { doc.Pop(0) };
        let _ = unsafe { tm.Deactivate() };
        assert_eq!(unsafe { can_unload() }, S_FALSE);
    });
}

#[test]
fn test_win32_edit_host_window_smoke() {
    let Some(dll_path) = resolve_tsf_dll_path() else {
        eprintln!("SKIP: yaime_tsf.dll not found and YAIME_TSF_DLL_PATH is unset");
        return;
    };
    run_sta_with_watchdog(15, "test_win32_edit_host_window_smoke", move || {
        let (get_class_obj, _can_unload) = load_tsf_exports(&dll_path);
        let factory = create_class_factory(get_class_obj);
        let tip: ITfTextInputProcessorEx = create_instance(&factory);

        let tm: ITfThreadMgr =
            unsafe { CoCreateInstance(&CLSID_TF_ThreadMgr, None, CLSCTX_INPROC_SERVER) }
                .expect("CoCreateInstance(CLSID_TF_ThreadMgr) failed");
        let tid = unsafe { tm.Activate() }.expect("ITfThreadMgr::Activate failed");
        unsafe { tip.ActivateEx(&tm, tid, 0) }.expect("tip.ActivateEx failed");
        let doc = unsafe { tm.CreateDocumentMgr() }.expect("CreateDocumentMgr failed");

        let hinst = HINSTANCE(unsafe { GetModuleHandleW(PCWSTR::null()) }.unwrap_or_default().0);
        let cls_w = to_wide_nul("YAIME_SmokeHost");
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(dummy_host_wnd_proc),
            hInstance: hinst,
            lpszClassName: PCWSTR(cls_w.as_ptr()),
            ..Default::default()
        };
        unsafe {
            let _ = RegisterClassExW(&wc);
        }
        let title_w = to_wide_nul("YAIME Host");
        let host_hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                PCWSTR(cls_w.as_ptr()),
                PCWSTR(title_w.as_ptr()),
                WS_OVERLAPPEDWINDOW,
                0,
                0,
                320,
                200,
                None,
                None,
                hinst,
                None,
            )
        }
        .expect("CreateWindowExW host failed");
        let edit_cls = to_wide_nul("EDIT");
        let empty = to_wide_nul("");
        let edit_hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                PCWSTR(edit_cls.as_ptr()),
                PCWSTR(empty.as_ptr()),
                WINDOW_STYLE(WS_CHILD.0),
                0,
                0,
                280,
                120,
                host_hwnd,
                None,
                hinst,
                None,
            )
        }
        .expect("CreateWindowExW EDIT failed");

        let _ = unsafe { tm.AssociateFocus(edit_hwnd, &doc) };
        unsafe {
            let _ = SendMessageW(edit_hwnd, WM_KEYDOWN, WPARAM(0x41), LPARAM(0));
            let _ = SendMessageW(edit_hwnd, WM_CHAR, WPARAM(b'a' as usize), LPARAM(0));
            let _ = SendMessageW(edit_hwnd, WM_KEYDOWN, WPARAM(0x20), LPARAM(0));
        }
        pump_messages(32);

        unsafe {
            let _ = DestroyWindow(host_hwnd);
        }
        let _ = unsafe { tip.Deactivate() };
        let _ = unsafe { tm.Deactivate() };
    });
}

#[test]
fn test_installed_tsf_profile_readback() {
    if std::env::var("YAIME_VERIFY_INSTALLED_TSF").as_deref() != Ok("1") {
        eprintln!("SKIP: YAIME_VERIFY_INSTALLED_TSF != 1");
        return;
    }
    run_sta_with_watchdog(15, "test_installed_tsf_profile_readback", || {
        let profiles: ITfInputProcessorProfiles = unsafe {
            CoCreateInstance(&CLSID_TF_InputProcessorProfiles, None, CLSCTX_INPROC_SERVER)
        }
        .expect("CoCreateInstance(CLSID_TF_InputProcessorProfiles) failed");
        let desc = unsafe {
            profiles.GetLanguageProfileDescription(&CLSID_YAIME_TIP, LANGID_JA, &GUID_YAIME_PROFILE)
        }
        .expect("GetLanguageProfileDescription failed");
        assert_eq!(desc.to_string(), "YAIME (日英自動IME)");
    });
}
