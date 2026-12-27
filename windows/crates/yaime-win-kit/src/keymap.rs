use yaime_core::{MOD_COMMAND, MOD_CONTROL, MOD_OPTION, MOD_SHIFT};

/// Win32 VK_* constants relevant to IME control and layout handling.
pub const VK_SHIFT: u16 = 0x10;
pub const VK_CONTROL: u16 = 0x11;
pub const VK_MENU: u16 = 0x12;
pub const VK_KANA: u16 = 0x15;
pub const VK_IME_ON: u16 = 0x16;
pub const VK_JUNJA: u16 = 0x17;
pub const VK_FINAL: u16 = 0x18;
pub const VK_KANJI: u16 = 0x19;
pub const VK_IME_OFF: u16 = 0x1A;
pub const VK_CONVERT: u16 = 0x1C;
pub const VK_NONCONVERT: u16 = 0x1D;
pub const VK_SPACE: u16 = 0x20;
pub const VK_LWIN: u16 = 0x5B;
pub const VK_RWIN: u16 = 0x5C;
pub const VK_OEM_3: u16 = 0xC0;
pub const VK_OEM_ATTN: u16 = 0xF0;
pub const VK_OEM_FINISH: u16 = 0xF1;
pub const VK_OEM_COPY: u16 = 0xF2;
pub const VK_OEM_AUTO: u16 = 0xF3;
pub const VK_OEM_ENLW: u16 = 0xF4;

/// Normalizes Win32 virtual keys and modifier masks before passing to `yaime_core::YaimeSession`.
/// Maps US keyboard `Alt+\`` (`Alt+~`) to `VK_KANJI` (`0x19` = language toggle), matching Microsoft IME.
pub fn normalize_win32_vk(vk: u16, modifiers: u32) -> (u16, u32) {
    normalize_win32_vk_with_config(vk, modifiers, false)
}

/// Normalizes Win32 virtual keys with optional bare `Ctrl+Space` language toggle support.
/// `Ctrl+Shift+Space` and `Ctrl+Alt+Space` are left untouched so IDE parameter hints are preserved.
pub fn normalize_win32_vk_with_config(
    vk: u16,
    modifiers: u32,
    ctrl_space_switch: bool,
) -> (u16, u32) {
    let alt_only = (modifiers & MOD_OPTION) != 0 && (modifiers & (MOD_CONTROL | MOD_COMMAND)) == 0;
    if vk == VK_OEM_3 && alt_only {
        return (VK_KANJI, modifiers & !MOD_OPTION);
    }
    let ctrl_only = (modifiers & MOD_CONTROL) != 0
        && (modifiers & (MOD_OPTION | MOD_COMMAND | MOD_SHIFT)) == 0;
    if ctrl_space_switch && vk == VK_SPACE && ctrl_only {
        return (VK_KANJI, 0);
    }
    if matches!(vk, VK_KANJI | VK_OEM_AUTO | VK_OEM_ENLW | VK_KANA) {
        return (VK_KANJI, modifiers & !MOD_OPTION);
    }
    (vk, modifiers)
}

/// Builds YAIME's cross-platform modifier bitmask from Win32 key state flags.
pub fn modifiers_from_flags(shift: bool, ctrl: bool, alt: bool, win: bool) -> u32 {
    let mut mods = 0u32;
    if shift {
        mods |= MOD_SHIFT;
    }
    if ctrl {
        mods |= MOD_CONTROL;
    }
    if alt {
        mods |= MOD_OPTION;
    }
    if win {
        mods |= MOD_COMMAND;
    }
    mods
}

/// Returns `true` when Win32 `ToUnicodeEx` produced a single clean ASCII printable/punctuation byte
/// appropriate for engine input rather than control characters.
pub fn sanitize_win32_chars(raw: &str, vk: u16, modifiers: u32) -> String {
    if (modifiers & (MOD_CONTROL | MOD_OPTION | MOD_COMMAND)) != 0 {
        return String::new();
    }
    if matches!(vk, 0x08 | 0x09 | 0x0D | 0x1B | 0x20) {
        return String::new();
    }
    let mut chars = raw.chars();
    if let (Some(ch), None) = (chars.next(), chars.next()) {
        if ch.is_ascii_graphic() {
            return ch.to_string();
        }
    }
    String::new()
}
