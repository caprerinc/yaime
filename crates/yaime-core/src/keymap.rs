pub const MOD_SHIFT: u32 = 1 << 0;
pub const MOD_CONTROL: u32 = 1 << 1;
pub const MOD_OPTION: u32 = 1 << 2;
pub const MOD_COMMAND: u32 = 1 << 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicalKey {
    Printable(char),
    Enter,
    Space,
    Backspace,
    Escape,
    Tab,
    Up,
    Down,
    Left,
    Right,
    F6Hiragana,
    F7Katakana,
    F8HalfKatakana,
    F9FullAlnum,
    F10HalfAlnum,
    SwitchToEnglish,
    SwitchToJapanese,
    ToggleLanguage,
    Unknown,
}

impl LogicalKey {
    /// Translates macOS `NSEvent.keyCode` + `characters` + YAIME modifier bits.
    /// Includes Emacs-style Ctrl bindings active during composition.
    pub fn from_macos(keycode: u16, chars: &str, modifiers: u32) -> Self {
        if (modifiers & MOD_CONTROL) != 0 && (modifiers & (MOD_COMMAND | MOD_OPTION)) == 0 {
            return match keycode {
                0x04 => Self::Backspace,      // Ctrl+H
                0x05 => Self::Escape,         // Ctrl+G
                0x2E | 0x26 => Self::Enter,   // Ctrl+M / Ctrl+J
                0x2D => Self::Down,           // Ctrl+N
                0x23 => Self::Up,             // Ctrl+P
                0x03 => Self::Right,          // Ctrl+F
                0x0B => Self::Left,           // Ctrl+B
                0x28 => Self::F7Katakana,     // Ctrl+K
                0x25 => Self::F10HalfAlnum,   // Ctrl+L
                _ => Self::Unknown,
            };
        }

        match keycode {
            0x24 | 0x4C => Self::Enter,
            0x30 => Self::Tab,
            0x31 => Self::Space,
            0x33 => Self::Backspace,
            0x35 => Self::Escape,
            0x61 => Self::F6Hiragana,
            0x62 => Self::F7Katakana,
            0x64 => Self::F8HalfKatakana,
            0x65 => Self::F9FullAlnum,
            0x6D => Self::F10HalfAlnum,
            0x66 => Self::SwitchToEnglish,
            0x68 => Self::SwitchToJapanese,
            0x7B => Self::Left,
            0x7C => Self::Right,
            0x7D => Self::Down,
            0x7E => Self::Up,
            _ => Self::printable_from_chars(chars),
        }
    }

    /// Translates Windows TSF / Win32 `VK_*` + Unicode character.
    pub fn from_windows_vk(vk: u16, chars: &str, modifiers: u32) -> Self {
        if (modifiers & MOD_CONTROL) != 0 && (modifiers & (MOD_COMMAND | MOD_OPTION)) == 0 {
            return match vk {
                0x48 => Self::Backspace,    // Ctrl+H
                0x47 => Self::Escape,       // Ctrl+G
                0x4D | 0x4A => Self::Enter, // Ctrl+M / Ctrl+J
                0x4E => Self::Down,         // Ctrl+N
                0x50 => Self::Up,           // Ctrl+P
                0x46 => Self::Right,        // Ctrl+F
                0x42 => Self::Left,         // Ctrl+B
                0x4B => Self::F7Katakana,   // Ctrl+K
                0x4C => Self::F10HalfAlnum, // Ctrl+L
                _ => Self::Unknown,
            };
        }

        match vk {
            0x08 => Self::Backspace,
            0x09 => Self::Tab,
            0x0D => Self::Enter,
            0x1B => Self::Escape,
            0x20 => Self::Space,
            0x25 => Self::Left,
            0x26 => Self::Up,
            0x27 => Self::Right,
            0x28 => Self::Down,
            0x75 => Self::F6Hiragana,
            0x76 => Self::F7Katakana,
            0x77 => Self::F8HalfKatakana,
            0x78 => Self::F9FullAlnum,
            0x79 => Self::F10HalfAlnum,
            0x16 | 0x1C | 0xF2 => Self::SwitchToJapanese,
            0x1A | 0x1D => Self::SwitchToEnglish,
            0x19 | 0xF3 | 0xF4 => Self::ToggleLanguage,
            _ => Self::printable_from_chars(chars),
        }
    }

    fn printable_from_chars(chars: &str) -> Self {
        let mut it = chars.chars();
        if let (Some(ch), None) = (it.next(), it.next()) {
            if ch.is_ascii_graphic() {
                return Self::Printable(ch);
            }
        }
        Self::Unknown
    }
}
