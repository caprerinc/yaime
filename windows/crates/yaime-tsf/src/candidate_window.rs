//! DPI-aware, non-activating popup candidate window for Windows TSF.

use yaime_core::{CandidateDisplay, CorrectionNotice, GhostSuggestion};

/// Snapshot of UI data rendered inside the candidate window.
#[derive(Debug, Clone, Default)]
pub struct CandidateViewModel {
    pub visible: bool,
    pub anchor_x: i32,
    pub anchor_bottom_y: i32,
    pub anchor_top_y: i32,
    pub mode_badge: String,
    pub page: usize,
    pub total_pages: usize,
    pub selected_index: usize,
    pub candidates: Vec<CandidateDisplay>,
    pub correction_notice: Option<CorrectionNotice>,
    pub ghost: Option<GhostSuggestion>,
    pub ghost_armed: bool,
}

#[cfg(not(windows))]
pub struct CandidateWindow;

#[cfg(not(windows))]
impl CandidateWindow {
    pub fn new(_on_select: std::sync::Arc<dyn Fn(usize) + Send + Sync>) -> Self {
        Self
    }

    pub fn update(&self, _vm: &CandidateViewModel) {}

    pub fn hide(&self) {}

    pub fn destroy(&self) {}
}

#[cfg(windows)]
mod win_impl {
    use super::CandidateViewModel;
    use std::ffi::c_void;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::{Arc, Mutex, Once};
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::{
        COLORREF, HINSTANCE, HMODULE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM,
    };
    use windows::Win32::Graphics::Gdi::{
        BeginPaint, CreateFontW, CreatePen, CreateSolidBrush, DeleteObject, DrawTextW, EndPaint,
        FillRect, GetMonitorInfoW, InvalidateRect, MonitorFromPoint, RoundRect, SelectObject,
        SetBkMode, SetTextColor, CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS, DEFAULT_CHARSET,
        DEFAULT_PITCH, DT_END_ELLIPSIS, DT_LEFT, DT_NOPREFIX, DT_RIGHT, DT_SINGLELINE, DT_VCENTER,
        FF_SWISS,
        FW_NORMAL, FW_SEMIBOLD, HFONT, MONITORINFO, MONITOR_DEFAULTTONEAREST, OUT_DEFAULT_PRECIS,
        PAINTSTRUCT, PS_SOLID, TRANSPARENT,
    };
    use windows::Win32::System::LibraryLoader::{
        GetModuleHandleExW, GetModuleHandleW, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
        GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    };
    use windows::Win32::UI::HiDpi::GetDpiForWindow;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        TrackMouseEvent, TME_LEAVE, TRACKMOUSEEVENT,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, GetClientRect, GetWindowLongPtrW,
        LoadCursorW, RegisterClassExW, SetWindowDisplayAffinity, SetWindowLongPtrW, SetWindowPos,
        ShowWindow, GWLP_USERDATA, HWND_TOPMOST, IDC_ARROW, SWP_NOACTIVATE, SWP_SHOWWINDOW,
        SW_HIDE, SW_SHOWNOACTIVATE, WDA_EXCLUDEFROMCAPTURE, WM_ERASEBKGND, WM_LBUTTONDOWN,
        WM_MOUSEMOVE, WM_NCDESTROY, WM_PAINT, WNDCLASSEXW, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
        WS_EX_TOPMOST, WS_POPUP,
    };

    const WM_MOUSELEAVE: u32 = 0x02A3;

    const CLASS_NAME: &str = "YAIME_TSF_CandidatePopup";
    const HEADER_H_DIP: i32 = 28;
    const ROW_H_DIP: i32 = 30;
    const PAD_DIP: i32 = 8;
    const POPUP_W_DIP: i32 = 340;
    const PILL_H_DIP: i32 = 30;

    static REGISTER_CLASS: Once = Once::new();

    struct WindowState {
        vm: CandidateViewModel,
        hovered: Option<usize>,
        tracking_leave: bool,
        on_select: Arc<dyn Fn(usize) + Send + Sync>,
    }

    pub struct CandidateWindow {
        hwnd: Mutex<isize>,
        state: Arc<Mutex<WindowState>>,
    }

    fn to_wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe fn clone_arc_from_raw<T>(ptr: *const T) -> Arc<T> {
        Arc::increment_strong_count(ptr);
        Arc::from_raw(ptr)
    }

    fn dll_hinstance() -> HINSTANCE {
        let mut hmod = HMODULE::default();
        let ok = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                PCWSTR(wnd_proc as *const () as *const u16),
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

    fn scale(dip: i32, dpi: u32) -> i32 {
        (dip * (dpi as i32) + 48) / 96
    }

    fn row_at_point(y: i32, dpi: u32, count: usize) -> Option<usize> {
        let header_h = scale(HEADER_H_DIP, dpi);
        let row_h = scale(ROW_H_DIP, dpi).max(1);
        let pad = scale(PAD_DIP, dpi);
        let rel = y - (header_h + pad / 2);
        if rel < 0 {
            return None;
        }
        let idx = (rel / row_h) as usize;
        (idx < count).then_some(idx)
    }

    impl CandidateWindow {
        pub fn new(on_select: Arc<dyn Fn(usize) + Send + Sync>) -> Self {
            Self {
                hwnd: Mutex::new(0),
                state: Arc::new(Mutex::new(WindowState {
                    vm: CandidateViewModel::default(),
                    hovered: None,
                    tracking_leave: false,
                    on_select,
                })),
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
            let class_w = to_wide_nul(CLASS_NAME);
            REGISTER_CLASS.call_once(|| unsafe {
                let wc = WNDCLASSEXW {
                    cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                    lpfnWndProc: Some(wnd_proc),
                    hInstance: hinst,
                    hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
                    lpszClassName: PCWSTR(class_w.as_ptr()),
                    ..Default::default()
                };
                let _ = RegisterClassExW(&wc);
            });

            let state_ptr = Arc::into_raw(Arc::clone(&self.state)) as isize;
            let title_w = to_wide_nul("YAIME Candidates");
            let hwnd = unsafe {
                CreateWindowExW(
                    WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                    PCWSTR(class_w.as_ptr()),
                    PCWSTR(title_w.as_ptr()),
                    WS_POPUP,
                    0,
                    0,
                    POPUP_W_DIP,
                    120,
                    None,
                    None,
                    hinst,
                    None,
                )
            };
            let Ok(hwnd) = hwnd else {
                unsafe { drop(Arc::from_raw(state_ptr as *const Mutex<WindowState>)) };
                return None;
            };
            unsafe {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr);
                let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
            }
            *guard = hwnd.0 as isize;
            Some(hwnd)
        }

        pub fn update(&self, vm: &CandidateViewModel) {
            let has_candidates = !vm.candidates.is_empty();
            let has_correction_pill = !has_candidates && vm.correction_notice.is_some();
            let has_ghost_pill = !has_candidates && !has_correction_pill && vm.ghost.is_some();
            let has_pill = has_correction_pill || has_ghost_pill;
            if !vm.visible || (!has_candidates && !has_pill) {
                self.hide();
                return;
            }
            let Some(hwnd) = self.ensure_hwnd() else {
                return;
            };
            if let Ok(mut st) = self.state.lock() {
                st.vm = vm.clone();
                st.hovered = None;
            }
            let dpi = unsafe { GetDpiForWindow(hwnd) }.max(96);
            let width = scale(POPUP_W_DIP, dpi);
            let height = if has_pill {
                scale(PILL_H_DIP, dpi)
            } else {
                scale(
                    HEADER_H_DIP + PAD_DIP + (vm.candidates.len() as i32) * ROW_H_DIP + PAD_DIP,
                    dpi,
                )
            };

            let (x, y) = clamp_to_work_area(
                vm.anchor_x,
                vm.anchor_bottom_y + scale(4, dpi),
                vm.anchor_top_y - scale(4, dpi),
                width,
                height,
            );
            unsafe {
                let _ = SetWindowPos(
                    hwnd,
                    HWND_TOPMOST,
                    x,
                    y,
                    width,
                    height,
                    SWP_NOACTIVATE | SWP_SHOWWINDOW,
                );
                let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                let _ = InvalidateRect(hwnd, None, true);
            }
        }

        pub fn hide(&self) {
            let Ok(guard) = self.hwnd.lock() else {
                return;
            };
            if *guard != 0 {
                let hwnd = HWND(*guard as *mut c_void);
                unsafe {
                    let _ = ShowWindow(hwnd, SW_HIDE);
                }
            }
        }

        pub fn destroy(&self) {
            let Ok(mut guard) = self.hwnd.lock() else {
                return;
            };
            let raw = std::mem::take(&mut *guard);
            if raw != 0 {
                let hwnd = HWND(raw as *mut c_void);
                unsafe {
                    let _ = DestroyWindow(hwnd);
                }
            }
        }
    }

    impl Drop for CandidateWindow {
        fn drop(&mut self) {
            self.destroy();
        }
    }

    fn clamp_to_work_area(
        anchor_x: i32,
        below_y: i32,
        above_bottom_y: i32,
        w: i32,
        h: i32,
    ) -> (i32, i32) {
        let pt = POINT {
            x: anchor_x,
            y: below_y,
        };
        let mon = unsafe { MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST) };
        let mut info = MONITORINFO {
            cbSize: std::mem::size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        if !unsafe { GetMonitorInfoW(mon, &mut info) }.as_bool() {
            return (anchor_x.max(0), below_y.max(0));
        }
        let work = info.rcWork;
        let x = anchor_x.min(work.right - w - 8).max(work.left + 8);
        let y = if below_y + h <= work.bottom - 8 {
            below_y.max(work.top + 8)
        } else {
            (above_bottom_y - h).max(work.top + 8)
        };
        (x, y)
    }

    fn create_ui_font(height_px: i32, semibold: bool) -> HFONT {
        let face = to_wide_nul("Yu Gothic UI");
        unsafe {
            CreateFontW(
                -height_px,
                0,
                0,
                0,
                if semibold { FW_SEMIBOLD.0 as i32 } else { FW_NORMAL.0 as i32 },
                0,
                0,
                0,
                DEFAULT_CHARSET.0 as u32,
                OUT_DEFAULT_PRECIS.0 as u32,
                CLIP_DEFAULT_PRECIS.0 as u32,
                CLEARTYPE_QUALITY.0 as u32,
                (DEFAULT_PITCH.0 | FF_SWISS.0) as u32,
                PCWSTR(face.as_ptr()),
            )
        }
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        catch_unwind(AssertUnwindSafe(|| {
            let state_ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const Mutex<WindowState>;
            match msg {
                WM_ERASEBKGND => LRESULT(1),
                WM_PAINT => {
                    let mut ps = PAINTSTRUCT::default();
                    let hdc = BeginPaint(hwnd, &mut ps);
                    if !state_ptr.is_null() {
                        let st_arc = clone_arc_from_raw(state_ptr);
                        let _ = catch_unwind(AssertUnwindSafe(|| {
                            if let Ok(st) = st_arc.lock() {
                                paint_candidates(hwnd, hdc, &st);
                            }
                        }));
                    }
                    let _ = EndPaint(hwnd, &ps);
                    LRESULT(0)
                }
                WM_MOUSEMOVE if !state_ptr.is_null() => {
                    let dpi = GetDpiForWindow(hwnd).max(96);
                    let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as i32;
                    let st_arc = clone_arc_from_raw(state_ptr);
                    let changed = if let Ok(mut st) = st_arc.lock() {
                        if !st.tracking_leave {
                            let mut tme = TRACKMOUSEEVENT {
                                cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                                dwFlags: TME_LEAVE,
                                hwndTrack: hwnd,
                                dwHoverTime: 0,
                            };
                            let _ = TrackMouseEvent(&mut tme);
                            st.tracking_leave = true;
                        }
                        let next = row_at_point(y, dpi, st.vm.candidates.len());
                        if st.hovered != next {
                            st.hovered = next;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if changed {
                        let _ = InvalidateRect(hwnd, None, false);
                    }
                    LRESULT(0)
                }
                WM_MOUSELEAVE if !state_ptr.is_null() => {
                    let st_arc = clone_arc_from_raw(state_ptr);
                    if let Ok(mut st) = st_arc.lock() {
                        st.tracking_leave = false;
                        st.hovered = None;
                    }
                    let _ = InvalidateRect(hwnd, None, false);
                    LRESULT(0)
                }
                WM_LBUTTONDOWN if !state_ptr.is_null() => {
                    let dpi = GetDpiForWindow(hwnd).max(96);
                    let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as i32;
                    let st_arc = clone_arc_from_raw(state_ptr);
                    let action = st_arc.lock().ok().and_then(|st| {
                        row_at_point(y, dpi, st.vm.candidates.len())
                            .map(|idx| (idx, Arc::clone(&st.on_select)))
                    });
                    drop(st_arc);
                    if let Some((idx, cb)) = action {
                        cb(idx);
                    }
                    LRESULT(0)
                }
                WM_NCDESTROY if !state_ptr.is_null() => {
                    SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                    drop(Arc::from_raw(state_ptr));
                    DefWindowProcW(hwnd, msg, wparam, lparam)
                }
                _ => DefWindowProcW(hwnd, msg, wparam, lparam),
            }
        }))
        .unwrap_or_else(|_| DefWindowProcW(hwnd, msg, wparam, lparam))
    }

    unsafe fn paint_candidates(
        hwnd: HWND,
        hdc: windows::Win32::Graphics::Gdi::HDC,
        st: &WindowState,
    ) {
        let mut rc = RECT::default();
        let _ = GetClientRect(hwnd, &mut rc);
        let dpi = GetDpiForWindow(hwnd).max(96);
        let pad = scale(PAD_DIP, dpi);
        let header_h = scale(HEADER_H_DIP, dpi);
        let row_h = scale(ROW_H_DIP, dpi);

        let bg_brush = CreateSolidBrush(COLORREF(0x00FFFFFF));
        let border_pen = CreatePen(PS_SOLID, 1, COLORREF(0x00EEDCD6));
        let sel_brush = CreateSolidBrush(COLORREF(0x00CB4A2B)); // #2B4ACB (BGR)
        let hover_brush = CreateSolidBrush(COLORREF(0x00FAF3EE));
        let header_bg = CreateSolidBrush(COLORREF(0x00F8F5F3));

        FillRect(hdc, &rc, bg_brush);
        let old_brush = SelectObject(hdc, header_bg);
        let old_pen = SelectObject(hdc, border_pen);
        let _ = RoundRect(hdc, rc.left, rc.top, rc.right, rc.bottom, scale(10, dpi), scale(10, dpi));

        let hdr_rect = RECT {
            left: rc.left + 1,
            top: rc.top + 1,
            right: rc.right - 1,
            bottom: header_h,
        };
        FillRect(hdc, &hdr_rect, header_bg);

        let small_font = create_ui_font(scale(11, dpi), true);
        let main_font = create_ui_font(scale(14, dpi), false);
        let main_bold = create_ui_font(scale(14, dpi), true);
        let old_font = SelectObject(hdc, small_font);
        SetBkMode(hdc, TRANSPARENT);

        if st.vm.candidates.is_empty() {
            if let Some(notice) = st.vm.correction_notice.as_ref() {
                let pill_bg = CreateSolidBrush(COLORREF(0x00ECF6FF));
                let pill_border = CreatePen(PS_SOLID, 1, COLORREF(0x0052A6E5));
                SelectObject(hdc, pill_bg);
                SelectObject(hdc, pill_border);
                let _ = RoundRect(hdc, rc.left, rc.top, rc.right, rc.bottom, scale(8, dpi), scale(8, dpi));
                let mut pill_rc = RECT {
                    left: rc.left + pad,
                    top: rc.top,
                    right: rc.right - pad,
                    bottom: rc.bottom,
                };
                SetTextColor(hdc, COLORREF(0x001D4E89));
                let orig = if notice.original_surface.is_empty() {
                    notice.raw_fragment.as_str()
                } else {
                    notice.original_surface.as_str()
                };
                let pill_text = format!(
                    "自動補正: {} → {} · Spaceで戻す",
                    orig, notice.corrected_surface
                );
                let mut pill_w: Vec<u16> = pill_text.encode_utf16().collect();
                DrawTextW(hdc, &mut pill_w, &mut pill_rc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
                SelectObject(hdc, old_font);
                SelectObject(hdc, old_brush);
                SelectObject(hdc, old_pen);
                let _ = DeleteObject(pill_bg);
                let _ = DeleteObject(pill_border);
                let _ = DeleteObject(small_font);
                let _ = DeleteObject(main_font);
                let _ = DeleteObject(main_bold);
                let _ = DeleteObject(bg_brush);
                let _ = DeleteObject(border_pen);
                let _ = DeleteObject(sel_brush);
                let _ = DeleteObject(hover_brush);
                let _ = DeleteObject(header_bg);
                return;
            } else if let Some(ghost) = st.vm.ghost.as_ref() {
                let (bg_col, border_col, text_col) = if st.vm.ghost_armed {
                    (
                        COLORREF(0x00FDF7F2),
                        COLORREF(0x00CB4A2B),
                        COLORREF(0x00332018),
                    )
                } else {
                    (
                        COLORREF(0x00F8F6F4),
                        COLORREF(0x00D8CFC8),
                        COLORREF(0x007A7066),
                    )
                };
                let pill_bg = CreateSolidBrush(bg_col);
                let pill_border = CreatePen(PS_SOLID, 1, border_col);
                SelectObject(hdc, pill_bg);
                SelectObject(hdc, pill_border);
                let _ = RoundRect(
                    hdc,
                    rc.left,
                    rc.top,
                    rc.right,
                    rc.bottom,
                    scale(8, dpi),
                    scale(8, dpi),
                );
                let mut pill_rc = RECT {
                    left: rc.left + pad,
                    top: rc.top,
                    right: rc.right - pad,
                    bottom: rc.bottom,
                };
                SelectObject(hdc, if st.vm.ghost_armed { main_font } else { small_font });
                SetTextColor(hdc, text_col);
                let pill_text = format!("{}  ·  → で確定", ghost.surface);
                let mut pill_w: Vec<u16> = pill_text.encode_utf16().collect();
                DrawTextW(
                    hdc,
                    &mut pill_w,
                    &mut pill_rc,
                    DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS,
                );
                SelectObject(hdc, old_font);
                SelectObject(hdc, old_brush);
                SelectObject(hdc, old_pen);
                let _ = DeleteObject(pill_bg);
                let _ = DeleteObject(pill_border);
                let _ = DeleteObject(small_font);
                let _ = DeleteObject(main_font);
                let _ = DeleteObject(main_bold);
                let _ = DeleteObject(bg_brush);
                let _ = DeleteObject(border_pen);
                let _ = DeleteObject(sel_brush);
                let _ = DeleteObject(hover_brush);
                let _ = DeleteObject(header_bg);
                return;
            }
        }

        let mut hdr_left = hdr_rect;
        hdr_left.left += pad;
        let badge_owned: String;
        let badge_text = if let Some(notice) = st.vm.correction_notice.as_ref() {
            let orig = if notice.original_surface.is_empty() {
                notice.raw_fragment.as_str()
            } else {
                notice.original_surface.as_str()
            };
            badge_owned = format!("自動補正: {}→{}", orig, notice.corrected_surface);
            badge_owned.as_str()
        } else if st.vm.mode_badge.is_empty() {
            "YAIME"
        } else {
            st.vm.mode_badge.as_str()
        };
        SetTextColor(hdc, COLORREF(0x008A5533));
        let mut badge_w: Vec<u16> = badge_text.encode_utf16().collect();
        DrawTextW(hdc, &mut badge_w, &mut hdr_left, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);

        let mut hdr_right = hdr_rect;
        hdr_right.right -= pad;
        let page_str = format!("{}/{}", st.vm.page + 1, st.vm.total_pages.max(1));
        SetTextColor(hdc, COLORREF(0x007A7066));
        let mut page_w: Vec<u16> = page_str.encode_utf16().collect();
        DrawTextW(hdc, &mut page_w, &mut hdr_right, DT_RIGHT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);

        let mut y = header_h + pad / 2;
        for (i, cand) in st.vm.candidates.iter().enumerate() {
            let row_rc = RECT {
                left: rc.left + pad / 2,
                top: y,
                right: rc.right - pad / 2,
                bottom: y + row_h,
            };
            let is_sel = i == st.vm.selected_index;
            let is_hover = !is_sel && st.hovered == Some(i);
            if is_sel {
                SelectObject(hdc, sel_brush);
                let _ = RoundRect(hdc, row_rc.left, row_rc.top, row_rc.right, row_rc.bottom, scale(6, dpi), scale(6, dpi));
            } else if is_hover {
                SelectObject(hdc, hover_brush);
                let _ = RoundRect(hdc, row_rc.left, row_rc.top, row_rc.right, row_rc.bottom, scale(6, dpi), scale(6, dpi));
            }

            let num_rc = RECT {
                left: row_rc.left + scale(8, dpi),
                top: row_rc.top,
                right: row_rc.left + scale(26, dpi),
                bottom: row_rc.bottom,
            };
            SelectObject(hdc, small_font);
            SetTextColor(hdc, if is_sel { COLORREF(0x00F5E4DA) } else { COLORREF(0x0094897D) });
            let mut idx_w: Vec<u16> = format!("{}", i + 1).encode_utf16().collect();
            DrawTextW(hdc, &mut idx_w, &mut { num_rc }, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);

            let surf_rc = RECT {
                left: row_rc.left + scale(28, dpi),
                top: row_rc.top,
                right: row_rc.right - scale(76, dpi),
                bottom: row_rc.bottom,
            };
            SelectObject(hdc, if is_sel { main_bold } else { main_font });
            SetTextColor(hdc, if is_sel { COLORREF(0x00FFFFFF) } else { COLORREF(0x00332018) });
            let mut surf_w: Vec<u16> = cand.surface.encode_utf16().collect();
            DrawTextW(hdc, &mut surf_w, &mut { surf_rc }, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);

            let tag = if !cand.annotation.is_empty() {
                cand.annotation.as_str()
            } else {
                cand.source.as_str()
            };
            if !tag.is_empty() {
                let tag_rc = RECT {
                    left: row_rc.right - scale(82, dpi),
                    top: row_rc.top,
                    right: row_rc.right - scale(8, dpi),
                    bottom: row_rc.bottom,
                };
                SelectObject(hdc, small_font);
                SetTextColor(hdc, if is_sel { COLORREF(0x00FFE8DA) } else { COLORREF(0x009A8C7D) });
                let mut tag_w: Vec<u16> = tag.encode_utf16().collect();
                DrawTextW(hdc, &mut tag_w, &mut { tag_rc }, DT_RIGHT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
            }
            y += row_h;
        }

        SelectObject(hdc, old_font);
        SelectObject(hdc, old_brush);
        SelectObject(hdc, old_pen);
        let _ = DeleteObject(small_font);
        let _ = DeleteObject(main_font);
        let _ = DeleteObject(main_bold);
        let _ = DeleteObject(bg_brush);
        let _ = DeleteObject(border_pen);
        let _ = DeleteObject(sel_brush);
        let _ = DeleteObject(hover_brush);
        let _ = DeleteObject(header_bg);
    }
}

#[cfg(windows)]
pub use win_impl::CandidateWindow;
