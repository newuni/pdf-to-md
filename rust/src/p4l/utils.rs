//! Character predicates shared by the pymupdf4llm stages, mirroring
//! `pymupdf4llm/helpers/utils.py`.

use super::font::{FZ_STEXT_FILLED, FZ_STEXT_STROKED};
use super::span::Span;

/// Tesseract's font for OCR text layers.
const TESSERACT_FONT_NAME: &str = "GlyphLessFont";

/// The characters `is_white` treats as blank, i.e. `WHITE_CHARS` in
/// `utils.py`: the control characters plus every Unicode space it lists.
pub fn is_white_char(c: char) -> bool {
    let n = c as u32;
    if n <= 32 {
        return true;
    }
    matches!(
        n,
        0x00a0 | 0x2000..=0x200a | 0x202f | 0x205f | 0x3000
    )
}

/// `is_white`: true when every character of the text is blank. An empty
/// string counts as white, which is what drops empty spans from the lines.
pub fn is_white(text: &str) -> bool {
    text.chars().all(is_white_char)
}

/// `str.strip()`: drop the leading and trailing blank characters.
pub fn strip(text: &str) -> &str {
    text.trim_matches(is_white_char)
}

/// `white_spaces.issuperset(text)` (table.py L228): every character is one of
/// the six `string.whitespace` characters. An empty text counts as white,
/// which is what drops empty spans. Unlike `is_white`, it does not cover the
/// Unicode spaces.
pub fn is_ascii_white(text: &str) -> bool {
    text.chars()
        .all(|c| matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{0b}' | '\u{0c}'))
}

/// `startswith_bullet`: the first character is one of `BULLETS` and either the
/// whole text is that character or a space follows it.
pub fn startswith_bullet(text: &str) -> bool {
    let mut chars = text.chars();
    let first = match chars.next() {
        Some(c) => c,
        None => return false,
    };
    if !is_bullet(first) {
        return false;
    }
    if text.chars().count() == 1 {
        return true;
    }
    chars.next() == Some(' ')
}

/// `BULLETS` in `utils.py`.
pub fn is_bullet(c: char) -> bool {
    let n = c as u32;
    matches!(
        n,
        0x2a | 0x2d | 0x3e | 0x6f | 0xb6 | 0xb7 | 0x2010..=0x2015 | 0x2020..=0x2022 | 0x2212
            | 0x2219 | 0xf0a7 | 0xf0b7 | 0xfffd
    ) || (0x25a0..0x2600).contains(&n)
}

/// `is_ocr_text`: the text came from an OCR layer, i.e. it is neither stroked
/// nor filled (PDF rendering mode 3), or Tesseract named it.
pub fn is_ocr_text(span: &Span) -> bool {
    if span.font == TESSERACT_FONT_NAME {
        return true;
    }
    span.char_flags & FZ_STEXT_STROKED == 0 && span.char_flags & FZ_STEXT_FILLED == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_covers_controls_and_unicode_spaces() {
        assert!(is_white("   "));
        assert!(is_white("\u{a0}\u{2009}"));
        assert!(is_white(""));
        assert!(!is_white(" a "));
    }

    #[test]
    fn bullets_need_a_following_space() {
        assert!(startswith_bullet("- item"));
        assert!(startswith_bullet("*"));
        assert!(!startswith_bullet("1. item"));
        assert!(!startswith_bullet(""));
    }
}