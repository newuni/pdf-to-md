//! MuPDF's structured-text device, ported to Rust.
//!
//! `fz_add_stext_char_imp` in `source/fitz/stext-device.c` decides, per
//! character, whether it joins the current line, opens a new one, or starts a
//! new paragraph. The constants and tie-breaks below are transcribed from
//! that file so the Rust output matches MuPDF's character grouping exactly.

/// Characters per paragraph break, in em fractions.
const PARAGRAPH_DIST: f64 = 1.5;
/// Motion small enough to ignore within a line.
const SPACE_DIST: f64 = 0.15;
/// Motion large enough to warrant a synthetic space.
const SPACE_MAX_DIST: f64 = 0.8;
/// Baseline deviation still treated as the same line.
const BASE_MAX_DIST: f64 = 0.8;
/// Overlap small enough to read as the same glyph drawn twice.
const FAKE_BOLD_MAX_DIST: f64 = 0.1;

/// MuPDF's `fz_stext_char` flag bits.
pub const FZ_STEXT_SYNTHETIC: u32 = 4;
pub const FZ_STEXT_SYNTHETIC_LARGE: u32 = 512;

use super::font::{FZ_STEXT_BOLD, FZ_STEXT_FILLED, FZ_STEXT_STROKED};

/// `FAKEBOLD_THRESHOLD_RECIP` in `stext-device.c`.
const FAKEBOLD_THRESHOLD_RECIP: f64 = 1.0 / FAKE_BOLD_MAX_DIST;

/// `is_within_fake_bold_distance`: overlap small enough to read as the same
/// glyph drawn twice.
fn within_fake_bold_distance(a: f64, b: f64, size: f64) -> bool {
    FAKEBOLD_THRESHOLD_RECIP * (a - b).abs() < size
}

/// `merge_color`: blend `col` on top of `old`, as MuPDF does when a repeat
/// draw lands on an existing char.
fn merge_color(old: u32, col: u32) -> u32 {
    let a = (col >> 24) & 0xFF;
    let mul = a + (a >> 7);
    let blend = |n: u32, o: u32| {
        let v = (mul as i64) * n as i64 + (256 - mul as i64) * o as i64;
        ((v >> 8) & 0xFF) as u32
    };
    let b = blend(col & 0xFF, old & 0xFF);
    let g = blend((col >> 8) & 0xFF, (old >> 8) & 0xFF);
    let r = blend((col >> 16) & 0xFF, (old >> 16) & 0xFF);
    let a2 = blend(0xFF, (old >> 24) & 0xFF);
    (a2 << 24) | (r << 16) | (g << 8) | b
}

/// One character, as MuPDF records it.
#[derive(Debug, Clone, PartialEq)]
pub struct Char {
    pub c: char,
    /// Origin in page coordinates (y down, like pymupdf's `Rect`).
    pub origin: (f64, f64),
    /// Character bbox in page coordinates.
    pub bbox: (f64, f64, f64, f64),
    pub size: f32,
    pub font: String,
    /// pymupdf's span `flags` bits.
    pub flags: u32,
    /// MuPDF's `fz_stext_char` flags, minus the synthetic bit.
    pub char_flags: u32,
    pub color: u32,
    /// Ascender and descender in em fractions, as the font reports them.
    pub ascender: f32,
    pub descender: f32,
}

/// One line of characters.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    pub chars: Vec<Char>,
    /// Normalised motion direction, in page coordinates.
    pub dir: (f64, f64),
    pub wmode: i32,
    pub bidi: i32,
}

/// One block of lines.
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub lines: Vec<Line>,
}

/// The device state: where the pen is and what the last character was.
#[derive(Debug, Default)]
pub struct Stext {
    pub blocks: Vec<Block>,
    pen: (f64, f64),
    lag_pen: (f64, f64),
    lag_size: f64,
    lastchar: char,
    lastbidi: i32,
    start: (f64, f64),
    maybe_bullet: bool,
}

impl Stext {
    pub fn new() -> Self {
        Self::default()
    }

    /// The lines of every block, in emission order.
    pub fn lines(&self) -> impl Iterator<Item = &Line> {
        self.blocks.iter().flat_map(|b| b.lines.iter())
    }

    /// `dev->pen`: where the next character will be placed.
    pub fn pen(&self) -> (f64, f64) {
        self.pen
    }

    /// Feed one character. `trm` is the text matrix in page coordinates,
    /// `adv` the advance in text-space units, `size` its expansion.
    ///
    /// The argument list mirrors `fz_add_stext_char_imp` in MuPDF, so it is
    /// deliberately long: keeping the parameters in the same order makes the
    /// port auditable against the C source.
    #[allow(clippy::too_many_arguments)]
    pub fn add_char(
        &mut self,
        c: char,
        filler: bool,
        trm: [f64; 6],
        adv: f64,
        size: f64,
        font: &str,
        flags: u32,
        char_flags: u32,
        color: u32,
        ascender: f32,
        descender: f32,
        wmode: i32,
        bidi: i32,
        force_new_line: bool,
    ) {
        let bidi = bidi & 1;
        let mut dir = if wmode == 0 { (1.0, 0.0) } else { (0.0, -1.0) };
        dir = transform_vector(dir, trm);
        let ndir = normalize_vector(dir);

        let lag_size = if self.lag_size > 0.0 {
            self.lag_size.min(size)
        } else {
            size
        };

        // Where the glyph starts (p) and stops (q), in page coordinates.
        let (p, q) = if wmode == 0 {
            (
                (trm[4], trm[5]),
                (trm[4] + adv * dir.0, trm[5] + adv * dir.1),
            )
        } else {
            (
                (trm[4] - adv * dir.0, trm[5] - adv * dir.1),
                (trm[4], trm[5]),
            )
        };

        // `check_for_fake_bold`, with `FZ_STEXT_COLLECT_STYLES` on: a repeat
        // draw of the same glyph at the same place merges into the existing
        // char (flags OR-ed in, color blended) instead of adding a new one.
        // MuPDF also requires a real glyph here; this port never computes
        // gids, so every character qualifies.
        if let Some((bi, li, ci)) = self.find_fake_bold(c, p, size, font) {
            let prev_bold =
                ci > 0 && self.blocks[bi].lines[li].chars[ci - 1].char_flags & FZ_STEXT_BOLD != 0;
            let next_bold = ci + 1 < self.blocks[bi].lines[li].chars.len()
                && self.blocks[bi].lines[li].chars[ci + 1].char_flags & FZ_STEXT_BOLD != 0;
            let fill_to_stroke = {
                let ch = &self.blocks[bi].lines[li].chars[ci];
                ch.char_flags & (FZ_STEXT_FILLED | FZ_STEXT_STROKED) == FZ_STEXT_FILLED
                    && char_flags & (FZ_STEXT_FILLED | FZ_STEXT_STROKED) == FZ_STEXT_STROKED
            };
            let ch = &mut self.blocks[bi].lines[li].chars[ci];
            ch.char_flags |= char_flags;
            if !fill_to_stroke {
                if c == ' ' {
                    if prev_bold || next_bold {
                        ch.char_flags |= FZ_STEXT_BOLD;
                    }
                } else {
                    ch.char_flags |= FZ_STEXT_BOLD;
                }
                ch.color = merge_color(ch.color, color);
            }
            return;
        }

        // `glyph == -1`: a filler for a one-to-many ToUnicode mapping. MuPDF
        // places it at the pen without advancing it, and never breaks a line
        // for it; the pen keeps the position the real glyph left behind.
        let on_line = self.current_line().is_some();
        if filler && on_line {
            let (px, py) = self.pen;
            self.push_char(
                c,
                &(px, py),
                &(px, py),
                trm,
                size,
                font,
                flags,
                char_flags,
                color,
                ascender,
                descender,
                0,
            );
            self.lastchar = c;
            self.lastbidi = bidi;
            return;
        }

        let mut new_para = false;
        // Every branch below assigns this, mirroring MuPDF's `new_line = 1`.
        let new_line: bool;
        let mut add_space = 0u8;

        if let Some(line) = self.current_line() {
            let rotated = line.dir.0 != ndir.0 || line.dir.1 != ndir.1;
            let dot = line.dir.0 * ndir.0 + line.dir.1 * ndir.1;
            if rotated || dot < 0.999 {
                new_para = true;
                new_line = true;
            } else {
                let delta = (p.0 - self.pen.0, p.1 - self.pen.1);
                let spacing = (ndir.0 * delta.0 + ndir.1 * delta.1) / size;
                let base_offset = (-ndir.1 * delta.0 + ndir.0 * delta.1) / lag_size;
                if base_offset.abs() < BASE_MAX_DIST {
                    if bidi == 1 {
                        let logical = (p.0 - self.lag_pen.0, p.1 - self.lag_pen.1);
                        let logical_spacing =
                            (ndir.0 * logical.0 + ndir.1 * logical.1) / size + adv;
                        if logical_spacing.abs() < SPACE_DIST || spacing.abs() < SPACE_DIST {
                            new_line = false;
                        } else if logical_spacing < 0.0 && logical_spacing > -SPACE_MAX_DIST {
                            if wmode == 0 && may_add_space(self.lastchar) {
                                add_space = 1;
                            }
                            new_line = false;
                        } else if spacing < 0.0 && spacing > -SPACE_MAX_DIST {
                            new_line = false;
                        } else if spacing > 0.0 && spacing < SPACE_MAX_DIST {
                            if wmode == 0 && may_add_space(self.lastchar) {
                                add_space = 1 + (spacing > SPACE_DIST * 2.0) as u8;
                            }
                            new_line = false;
                        } else {
                            new_line = true;
                        }
                    } else if spacing.abs() < SPACE_DIST
                        || (spacing < 0.0 && spacing > -SPACE_MAX_DIST)
                    {
                        new_line = false;
                    } else if spacing > 0.0 && spacing < SPACE_MAX_DIST {
                        if wmode == 0 && may_add_space(self.lastchar) {
                            add_space = 1 + (spacing > SPACE_DIST * 2.0) as u8;
                        }
                        new_line = false;
                    } else {
                        new_line = true;
                    }
                } else if base_offset.abs() <= PARAGRAPH_DIST {
                    if wmode == 0 {
                        let delta_start = (p.0 - self.start.0, p.1 - self.start.1);
                        let delta_start = (ndir.0 * delta_start.0 + ndir.1 * delta_start.1) / size;
                        if delta_start > 0.5 && !self.maybe_bullet {
                            new_para = true;
                        }
                    }
                    new_line = true;
                } else {
                    new_para = true;
                    new_line = true;
                }
            }
        } else {
            new_line = true;
        }

        if std::env::var_os("PDF_TO_MD_RAG_LINES").is_some() {
            eprintln!(
                "    {:?} new_line={} new_para={} size={:.4} lag={:.4} pen=({:.3}, {:.3}) p=({:.3}, {:.3}) adv={:.4} dir=({:.4}, {:.4}) trm={:?}",
                c, new_line, new_para, size, lag_size, self.pen.0, self.pen.1, p.0, p.1, adv, dir.0, dir.1, trm
            );
        }
        if new_para || self.current_block().is_none() {
            self.blocks.push(Block { lines: Vec::new() });
        }
        if new_line || force_new_line || self.current_line().is_none() {
            let block = self.blocks.last_mut().expect("block pushed above");
            block.lines.push(Line {
                chars: Vec::new(),
                dir: ndir,
                wmode,
                bidi,
            });
            self.start = p;
            self.maybe_bullet = if c == '\u{0}' {
                true
            } else {
                plausible_bullet(c)
            };
        }

        if c != ' ' && add_space > 0 {
            self.push_char(
                ' ',
                &p,
                &p,
                trm,
                size,
                font,
                flags,
                char_flags,
                color,
                ascender,
                descender,
                FZ_STEXT_SYNTHETIC | ((add_space > 1) as u32 * FZ_STEXT_SYNTHETIC_LARGE),
            );
        }
        self.push_char(
            c, &p, &q, trm, size, font, flags, char_flags, color, ascender, descender, 0,
        );

        self.lastchar = c;
        self.lastbidi = bidi;
        self.lag_pen = p;
        self.lag_size = size;
        self.pen = q;
    }

    #[allow(clippy::too_many_arguments)]
    fn push_char(
        &mut self,
        c: char,
        p: &(f64, f64),
        q: &(f64, f64),
        trm: [f64; 6],
        size: f64,
        font: &str,
        flags: u32,
        char_flags: u32,
        color: u32,
        ascender: f32,
        descender: f32,
        synthetic: u32,
    ) {
        let vertical = self.wmode_vertical();
        let a = transform_vector((0.0, if vertical { 0.0 } else { ascender as f64 }), trm);
        let d = transform_vector((0.0, if vertical { 0.0 } else { descender as f64 }), trm);
        let ch = Char {
            c,
            origin: (p.0, p.1),
            bbox: (
                p.0 + d.0.min(a.0),
                p.1 + d.1.min(a.1),
                (q.0 + d.0).max(q.0 + a.0),
                (q.1 + d.1).max(q.1 + a.1),
            ),
            size: size as f32,
            font: font.to_string(),
            flags,
            char_flags: char_flags | synthetic,
            color,
            ascender,
            descender,
        };
        let block = self.blocks.last_mut().expect("block pushed above");
        block
            .lines
            .last_mut()
            .expect("line pushed above")
            .chars
            .push(ch);
    }

    fn current_block(&self) -> Option<&Block> {
        self.blocks.last()
    }

    fn current_line(&self) -> Option<&Line> {
        self.blocks.last()?.lines.last()
    }

    /// `check_for_fake_bold`'s scan: the first already-emitted char that
    /// matches this draw. `font_equiv` compares names; this port never
    /// computes font digests, so the name is the whole check.
    fn find_fake_bold(
        &self,
        c: char,
        p: (f64, f64),
        size: f64,
        font: &str,
    ) -> Option<(usize, usize, usize)> {
        for (bi, block) in self.blocks.iter().enumerate() {
            for (li, line) in block.lines.iter().enumerate() {
                for (ci, ch) in line.chars.iter().enumerate() {
                    if ch.c == c
                        && ch.font == font
                        && within_fake_bold_distance(ch.origin.0, p.0, size)
                        && within_fake_bold_distance(ch.origin.1, p.1, size)
                    {
                        return Some((bi, li, ci));
                    }
                }
            }
        }
        None
    }

    fn wmode_vertical(&self) -> bool {
        self.current_line().map(|l| l.wmode != 0).unwrap_or(false)
    }
}

/// Bullets MuPDF treats as list markers.
fn plausible_bullet(c: char) -> bool {
    matches!(
        c,
        '*' | '\u{00b7}'
            | '\u{2022}'
            | '\u{2023}'
            | '\u{2043}'
            | '\u{204c}'
            | '\u{204d}'
            | '\u{2219}'
            | '\u{25c9}'
            | '\u{25cb}'
            | '\u{25cf}'
            | '\u{25d8}'
            | '\u{25e6}'
            | '\u{2619}'
            | '\u{261a}'
            | '\u{261b}'
            | '\u{261c}'
            | '\u{261d}'
            | '\u{261e}'
            | '\u{261f}'
            | '\u{2765}'
            | '\u{2767}'
            | '\u{29be}'
            | '\u{29bf}'
            | '\u{2660}'
            | '\u{2661}'
            | '\u{2662}'
            | '\u{2663}'
            | '\u{2664}'
            | '\u{2665}'
            | '\u{2666}'
            | '\u{2667}'
            | '\u{fffd}'
    ) || c.is_ascii_digit()
}

/// Whether a synthetic space may follow this character.
fn may_add_space(lastchar: char) -> bool {
    let c = lastchar as u32;
    lastchar != ' ' && (c < 0x700 || (0x2000..=0x20cf).contains(&c))
}

/// One coordinate, as MuPDF's `fz_matrix` and `fz_point` hold it.
fn f32_of(v: f64) -> f32 {
    v as f32
}

/// `fz_transform_vector`: a direction vector, not a point.
pub fn transform_vector(p: (f64, f64), m: [f64; 6]) -> (f64, f64) {
    let (px, py) = (f32_of(p.0), f32_of(p.1));
    let m = m.map(f32_of);
    (
        f64::from(px * m[0] + py * m[2]),
        f64::from(px * m[1] + py * m[3]),
    )
}

/// `fz_transform_point`: a position, so the translation applies too.
pub fn transform_point(p: (f64, f64), m: [f64; 6]) -> (f64, f64) {
    let (px, py) = (f32_of(p.0), f32_of(p.1));
    let m = m.map(f32_of);
    (
        f64::from(px * m[0] + py * m[2] + m[4]),
        f64::from(px * m[1] + py * m[3] + m[5]),
    )
}

/// `fz_normalize_vector`.
pub fn normalize_vector(p: (f64, f64)) -> (f64, f64) {
    let (px, py) = (f32_of(p.0), f32_of(p.1));
    let len = (px * px + py * py).sqrt();
    if len != 0.0 {
        (f64::from(px / len), f64::from(py / len))
    } else {
        p
    }
}

/// `fz_matrix_expansion`.
pub fn expansion(m: [f64; 6]) -> f64 {
    let m = m.map(f32_of);
    f64::from((m[0] * m[3] - m[1] * m[2]).abs().sqrt())
}

/// `fz_pre_translate(m, n)`: shift `m`'s origin by `n`'s translation, in the
/// units `m` itself scales.
pub fn pre_translate(m: [f64; 6], tx: f64, ty: f64) -> [f64; 6] {
    let m = m.map(f32_of);
    let (tx, ty) = (f32_of(tx), f32_of(ty));
    [
        f64::from(m[0]),
        f64::from(m[1]),
        f64::from(m[2]),
        f64::from(m[3]),
        f64::from(m[4] + tx * m[0] + ty * m[2]),
        f64::from(m[5] + tx * m[1] + ty * m[3]),
    ]
}

/// `fz_concat(one, two)`: `two` applies first.
pub fn concat(one: [f64; 6], two: [f64; 6]) -> [f64; 6] {
    let a = one.map(f32_of);
    let b = two.map(f32_of);
    [
        f64::from(a[0] * b[0] + a[1] * b[2]),
        f64::from(a[0] * b[1] + a[1] * b[3]),
        f64::from(a[2] * b[0] + a[3] * b[2]),
        f64::from(a[2] * b[1] + a[3] * b[3]),
        f64::from(a[4] * b[0] + a[5] * b[2] + b[4]),
        f64::from(a[4] * b[1] + a[5] * b[3] + b[5]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDENTITY64: [f64; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

    #[test]
    fn geometry_is_single_precision() {
        // MuPDF stores every coordinate as a 32-bit float, so a number the
        // stream spells `123.485` reaches us as its nearest `f32`.
        assert_eq!(
            transform_point((123.485, 0.0), IDENTITY64).0,
            123.48500061035156
        );
    }

    #[test]
    fn concat_applies_the_second_matrix_first() {
        // Scale by 2, then translate by (3, 4).
        let m = concat(
            [2.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 1.0, 3.0, 4.0],
        );
        assert_eq!(m, [2.0, 0.0, 0.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn expansion_is_the_determinant_magnitude() {
        assert!((expansion([2.0, 0.0, 0.0, 2.0, 0.0, 0.0]) - 2.0).abs() < 1e-9);
        assert!((expansion([1.0, 0.0, 0.0, -1.0, 0.0, 0.0]) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn bullets_and_spaces_follow_mupdf() {
        assert!(plausible_bullet('\u{2022}'));
        assert!(plausible_bullet('7'));
        assert!(!plausible_bullet('a'));
        assert!(may_add_space('a'));
        assert!(!may_add_space(' '));
    }
}
#[cfg(test)]
mod pre_translate_tests {
    use super::*;

    /// `fz_pre_translate` scales the shift by the matrix, so a `Tm` that scales
    /// the text moves the pen by the glyph advance and not by one em.
    ///
    /// `arando-circulos-confianza.pdf` sets `Tm` to `58.66667 0 0 -58.66667`
    /// and `Tf` to 1: adding the advance unscaled left every glyph on top of
    /// the previous one.
    #[test]
    fn a_translation_is_scaled_by_the_matrix() {
        let m = [58.66667, 0.0, 0.0, -58.66667, 9.0, 121.1884];
        let moved = pre_translate(m, 0.589, 0.0);
        assert!((moved[4] - (9.0 + 0.589 * 58.66667)).abs() < 1e-3);
        assert!((moved[5] - 121.1884).abs() < 1e-3);
    }
}
